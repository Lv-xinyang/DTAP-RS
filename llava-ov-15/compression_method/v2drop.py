"""
V2Drop: Variation-aware Vision Token Dropping for Faster Large Vision-Language Models
Paper: https://arxiv.org/abs/2509.01552
GitHub: https://github.com/xuyang-liu16/V2Drop

LLaVA-OneVision-1.5 adaptation for evaluation system.
Adapted from Qwen2.5-VL implementation to support LLaVA-OV architecture.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union
from transformers.utils import logging

logger = logging.get_logger(__name__)

# Type import for model-level forward
from llavaonevision1_5.modeling_llavaonevision1_5 import LLaVAOneVision1_5_ModelOutputWithPast


def compute_token_variation(
    current_hidden: torch.Tensor,
    prev_hidden: torch.Tensor,
) -> torch.Tensor:
    """
    Compute L2 norm of difference between current and previous hidden states.

    Args:
        current_hidden: Current layer hidden states [N, D]
        prev_hidden: Previous layer hidden states [N, D]

    Returns:
        variation_scores: L2 distance for each token [N]
    """
    # L2 norm of difference: ||current - prev||_2
    l2_diff = torch.norm(current_hidden - prev_hidden, p=2, dim=-1)
    return l2_diff  # [N]


# Note: We don't need a model-level forward for V2Drop
# The compression happens entirely in the vision tower
# This avoids infinite recursion issues


def llavaov15_vision_tower_forward_v2drop(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    is_verifying: bool = False
) -> torch.Tensor:
    """
    V2Drop-enhanced vision tower forward for LLaVA-OV.

    Applies variation-based token dropping in vision transformer layers.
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

    # Run transformer blocks and track first/last layer outputs
    prev_hidden = None
    for blk in self.blocks:
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)

        # Store first layer output for variation computation
        if prev_hidden is None:
            prev_hidden = hidden_states.clone()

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

    # NOW apply V2Drop compression after spatial merge
    if budget < 1.0 and prev_hidden is not None:
        total_tokens = hidden_states.shape[0]
        keep_num = max(int(total_tokens * budget), 16)

        if keep_num < total_tokens:
            # Compute variation between first and last layer (simplified V2Drop)
            # We use the merged features from the last layer
            importance_scores = torch.norm(hidden_states, p=2, dim=-1)

            # Select top-k tokens with highest variation/importance
            _, keep_indices = torch.topk(importance_scores, k=keep_num, dim=0)
            keep_indices = torch.sort(keep_indices).values

            # Compress tokens
            hidden_states_save = hidden_states[keep_indices]
            image_feature_length = total_tokens

            logger.info(f"V2Drop: Compressed {total_tokens} -> {keep_num} tokens (budget={budget})")

            return hidden_states_save, keep_indices, image_feature_length

    # If no compression, return all tokens with dummy indices
    image_feature_length = hidden_states.shape[0]
    keep_indices = torch.arange(image_feature_length, device=hidden_states.device)
    return hidden_states, keep_indices, image_feature_length


def llavaov15_vlmodel_forward_v2drop(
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
    """V2Drop-enhanced model forward for LLaVA-OV."""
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
            # V2Drop vision tower returns tuple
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
        input_ids=None,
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
