"""
PruneSID: Prune Redundancy, Preserve Essence: Vision Token Compression in VLMs via Synergistic Importance-Diversity
Paper: https://arxiv.org/abs/2603.09480 (ICLR 2026)
GitHub: https://github.com/ZhengyaoFang/PruneSID

LLaVA-OneVision-1.5 adaptation for evaluation system.
Adapted from Qwen2.5-VL implementation to support LLaVA-OV architecture.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union
from transformers.utils import logging

logger = logging.get_logger(__name__)

# Type import for model-level forward
from llavaonevision1_5.modeling_llavaonevision1_5 import LLaVAOneVision1_5_ModelOutputWithPast


def pca_group(features, min_components=32):
    """
    PruneSID PCA grouping algorithm.

    Groups tokens using PCA on token dimension.

    Args:
        features: Vision tokens [N_tokens, D_features]
        min_components: Number of PCA components (K = N/4 in paper)

    Returns:
        V: PCA components (absolute values) [D_features, min_components]
        belong_components: Group assignment for each token [N_tokens]
    """
    standard_features = torch.sigmoid(features.to(torch.float32)).permute(1, 0)
    U, S, V = torch.pca_lowrank(standard_features, q=min_components)
    V = torch.abs(V)
    belong_components = torch.argmax(V, dim=1)
    return V, belong_components


def nms(similarity_matrix, scores, threshold):
    """
    PruneSID Non-Maximum Suppression for redundancy removal.

    Args:
        similarity_matrix: Pairwise similarity matrix [N, N]
        scores: Importance scores for each token [N]
        threshold: NMS threshold

    Returns:
        keep: List of indices to keep
    """
    keep = []
    while scores.sum() > 0:
        max_idx = scores.argmax(axis=0)
        scores[max_idx] = 0
        keep.append(max_idx)
        condition = similarity_matrix[max_idx] > threshold
        scores[condition] = 0
    return keep


def prunesid_compress_vision_tokens(
    hidden_states: torch.Tensor,
    need_token_num_ratio: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    PruneSID vision token compression algorithm.

    Args:
        hidden_states: Vision tokens from encoder [N_tokens, D_features]
        need_token_num_ratio: Token retention ratio (e.g., 0.3 for 30%)

    Returns:
        hidden_states: Compressed vision tokens
        important_indices: Indices of selected tokens or None
    """
    N = hidden_states.shape[0]

    # Calculate number of tokens to keep
    need_token_num = max(round(N * need_token_num_ratio), 16)

    # If too few tokens, return as-is
    if N <= 16:
        return hidden_states, None

    # Step 1: PCA grouping
    min_components = min(max(need_token_num // 4, 8), N // 2)
    V, belong_components = pca_group(hidden_states, min_components=min_components)

    # Step 2: Compute importance scores (sum of PCA weights)
    importance_scores = V.sum(dim=1)  # [D_features]

    # Step 3: Compute similarity matrix
    normalized_features = F.normalize(hidden_states, p=2, dim=-1)
    similarity_matrix = torch.matmul(normalized_features, normalized_features.t())

    # Step 4: NMS to remove redundancy
    keep_indices = nms(similarity_matrix, importance_scores.clone(), threshold=0.9)

    # Ensure we have enough tokens
    if len(keep_indices) < need_token_num:
        # Fallback: use top-k by importance
        _, topk_indices = torch.topk(importance_scores, k=need_token_num, dim=0)
        keep_indices = topk_indices.tolist()
    elif len(keep_indices) > need_token_num:
        # Trim to exact number
        keep_indices = keep_indices[:need_token_num]

    # Compress tokens
    keep_indices = torch.tensor(keep_indices, device=hidden_states.device, dtype=torch.long)
    compressed_tokens = hidden_states[keep_indices]

    return compressed_tokens, keep_indices


def llavaov15_vision_tower_forward_prunesid(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    is_verifying: bool = False
) -> torch.Tensor:
    """
    PruneSID-enhanced vision tower forward for LLaVA-OV.

    Applies PCA-based importance + diversity token selection.
    """
    from llavaonevision1_5.modeling_llavaonevision1_5 import RiceTransformerPretrainedModel
    import torch.nn.functional as F

    # Get budget
    budget = getattr(RiceTransformerPretrainedModel, 'budgets', 1.0)
    if isinstance(budget, (list, tuple)):
        budget = budget[0]

    # Standard vision encoding
    hidden_states = self.patch_embed(hidden_states)
    rotary_pos_emb = self.rot_pos_emb(grid_thw)
    img_feats = hidden_states.shape[0]

    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
    cu = cu_seqlens.to(torch.long)
    num_segments = cu.numel() - 1
    cls_token = self.class_embedding.to(hidden_states.dtype).unsqueeze(0)

    total_patches = cu[-1].item()
    new_total = total_patches + num_segments
    D = hidden_states.size(-1)
    new_hidden = hidden_states.new_empty((new_total, D))
    new_rotary_pos_emb = rotary_pos_emb.new_empty((new_total, rotary_pos_emb.shape[-1]))

    write_ptr = 0
    new_cu = [0]
    for i in range(1, num_segments + 1):
        seg_start = cu[i-1].item()
        seg_end = cu[i].item()
        seg_len = seg_end - seg_start
        new_hidden[write_ptr] = cls_token
        new_rotary_pos_emb[write_ptr] = self.class_pos_emb
        new_hidden[write_ptr + 1: write_ptr + 1 + seg_len] = hidden_states[seg_start:seg_end]
        new_rotary_pos_emb[write_ptr + 1: write_ptr + 1 + seg_len] = rotary_pos_emb[seg_start:seg_end]
        write_ptr += 1 + seg_len
        new_cu.append(write_ptr)

    hidden_states = new_hidden
    cu_seqlens = torch.tensor(new_cu, device=hidden_states.device, dtype=torch.int32)
    rotary_pos_emb = new_rotary_pos_emb

    hidden_states = self.pre_layernorm(hidden_states)

    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    # Run transformer blocks
    for blk in self.blocks:
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)

    # Extract class tokens and restore original structure
    new_hidden = hidden_states.new_empty((img_feats, D))
    for i in range(1, num_segments + 1):
        seg_start = cu[i-1].item()
        seg_end = cu[i].item()
        new_hidden[seg_start:seg_end] = hidden_states[seg_start+1:seg_end+1]
    hidden_states = new_hidden

    if is_verifying:
        return hidden_states

    # Apply spatial merge FIRST (before compression)
    hidden_states = self.merger(hidden_states)

    # NOW apply PruneSID compression after spatial merge
    if budget < 1.0:
        total_tokens = hidden_states.shape[0]
        compressed_tokens, keep_indices = prunesid_compress_vision_tokens(
            hidden_states, budget
        )

        if keep_indices is not None and compressed_tokens.shape[0] < total_tokens:
            image_feature_length = total_tokens
            logger.info(f"PruneSID: Compressed {total_tokens} -> {compressed_tokens.shape[0]} tokens (budget={budget})")

            return compressed_tokens, keep_indices, image_feature_length

    # If no compression, return all tokens with dummy indices
    image_feature_length = hidden_states.shape[0]
    keep_indices = torch.arange(image_feature_length, device=hidden_states.device)
    return hidden_states, keep_indices, image_feature_length


def llavaov15_vlmodel_forward_prunesid(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, LLaVAOneVision1_5_ModelOutputWithPast]:
    """PruneSID-enhanced model forward for LLaVA-OV."""
    from copy import deepcopy

    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        selected_indices = None  # Track if we compressed

        if pixel_values is not None:
            # PruneSID vision tower returns tuple
            image_embeds, keep_indices, total_token_num = self.get_image_features(pixel_values, image_grid_thw)

            # Find image token positions and keep only selected ones
            origin_image_indices = torch.where(input_ids == self.config.image_token_id)[1]
            retain_image_indices = origin_image_indices[keep_indices]
            origin_text_indices = torch.where(input_ids != self.config.image_token_id)[1]
            combined_indices = torch.cat((retain_image_indices, origin_text_indices))
            selected_indices, _ = torch.sort(combined_indices)

            # Reconstruct inputs with compressed tokens
            input_ids = input_ids[:, selected_indices]
            inputs_embeds = inputs_embeds[:, selected_indices, :]

            mask = input_ids == self.config.image_token_id
            mask_expanded = mask.unsqueeze(-1).expand_as(inputs_embeds)
            image_mask = mask_expanded.to(inputs_embeds.device)

            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
            n_video_features = video_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_video_tokens != n_video_features:
                raise ValueError(
                    f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                )
            video_mask = (
                (input_ids == self.config.video_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        # Update position_ids, cache_position, and attention_mask for compressed sequence
        # IMPORTANT: Do this AFTER both image and video processing (like VisionZip does)
        if selected_indices is not None and inputs_embeds.shape[1] != 1:
            if position_ids is not None:
                position_ids = position_ids[:, selected_indices]
            if cache_position is not None:
                cache_position = cache_position[selected_indices]
            if attention_mask is not None:
                attention_mask = attention_mask[:, selected_indices]

    # Call original model forward with compressed inputs
    outputs = self.language_model(
        input_id=None,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
    )

    return outputs
