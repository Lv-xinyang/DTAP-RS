import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, SlidingWindowCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    is_torchdynamo_compiling,
    logging,
    replace_return_docstrings,
)
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLVisionConfig


if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
    from flash_attn.layers.rotary import apply_rotary_emb

else:
    flash_attn_varlen_func = None
    apply_rotary_emb = None


if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward
else:
    flash_attn_varlen_func = None
logger = logging.get_logger(__name__)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast
from copy import deepcopy
from torch import vmap
from torch.func import grad
from torch.autograd import Function

# ============================================================================
# Differentiable TopK (DiffTopK)
# ============================================================================
sigmoid = torch.sigmoid
sigmoid_grad = vmap(vmap(grad(sigmoid)))

class TopK(Function):
    """Differentiable top-k selection using binary search on sigmoid threshold."""
    @staticmethod
    def forward(ctx, xs, k):
        ts, ps = _find_ts(xs, k)
        ctx.save_for_backward(xs, ts)
        return ps

    @staticmethod
    def backward(ctx, grad_output):
        xs, ts = ctx.saved_tensors
        v = sigmoid_grad(xs + ts)
        s = v.sum(dim=1, keepdims=True)
        uv = grad_output * v
        t1 = - uv.sum(dim=1, keepdims=True) * v / s
        return t1 + uv, None

@torch.no_grad()
def _find_ts(xs, k):
    """Binary search for threshold t to select exactly k tokens."""
    b, n = xs.shape
    assert 0 < k < n
    lo = -xs.max(dim=1, keepdims=True).values - 10
    hi = -xs.min(dim=1, keepdims=True).values + 10
    for _ in range(64):
        mid = (hi + lo)/2
        mask = sigmoid(xs + mid).sum(dim=1) < k
        lo[mask] = mid[mask]
        hi[~mask] = mid[~mask]
    ts = (lo + hi)/2
    return ts, sigmoid(xs + ts)

topk = TopK.apply

# ============================================================================
# Rotary Position Embedding
# ============================================================================
def apply_rotary_pos_emb_flashatt(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(q.dtype).chunk(2, dim=-1)[0].contiguous()
    sin = sin.to(q.dtype).chunk(2, dim=-1)[0].contiguous()
    q_embed = apply_rotary_emb(q, cos, sin).type_as(q)
    k_embed = apply_rotary_emb(k, cos, sin).type_as(k)
    return q_embed, k_embed


# ============================================================================
# Vision Tower Forward with Token Selection
# ============================================================================
def qwen25vl_vision_tower_forward_selector(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    text_context: Optional[torch.Tensor] = None,
    force_full_visual: bool = False
) -> torch.Tensor:
    """
    Vision tower forward with learnable token selection.

    Args:
        hidden_states: Input patch embeddings [seq_len, hidden_size]
        grid_thw: Temporal, height, width for each image [num_images, 3]
        text_context: Text embeddings for text-aware scoring [B, L, D_t] (optional)
        force_full_visual: If True, skip pruning (Teacher mode)

    Returns:
        Tuple of (hidden_states, soft_mask, hard_mask)
    """
    # Patch embedding and position encoding
    hidden_states = self.patch_embed(hidden_states)
    rotary_pos_emb = self.rot_pos_emb(grid_thw)
    window_index, cu_window_seqlens = self.get_window_index(grid_thw)
    cu_window_seqlens = torch.tensor(
        cu_window_seqlens,
        device=hidden_states.device,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

    # Window-based processing
    seq_len, _ = hidden_states.size()
    hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
    hidden_states = hidden_states[window_index, :, :]
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
    rotary_pos_emb = rotary_pos_emb[window_index, :, :]
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    # Transformer blocks
    for layer_num, blk in enumerate(self.blocks):
        if layer_num in self.fullatt_block_indexes:
            cu_seqlens_now = cu_seqlens
        else:
            cu_seqlens_now = cu_window_seqlens
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens_now, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings)

    hidden_states = self.merger(hidden_states)
    reverse_indices = torch.argsort(window_index)
    hidden_states = hidden_states[reverse_indices, :]

    # ============================================================================
    # Token Selection
    # ============================================================================

    # Teacher mode: return all tokens
    if force_full_visual:
        full_mask = torch.ones(
            hidden_states.shape[0],
            device=hidden_states.device,
            dtype=hidden_states.dtype
        )
        return hidden_states, full_mask, full_mask

    # Calculate importance scores
    num_images = grid_thw.shape[0]

    # Get merge stride (spatial_merge_unit=4 means stride=2)
    if hasattr(self.config, 'spatial_merge_size'):
        merge_stride = self.config.spatial_merge_size
    else:
        merge_stride = int(self.spatial_merge_unit ** 0.5)
    if merge_stride < 2:
        merge_stride = 2

    # Handle text-context batch alignment
    if text_context is not None:
        batch_size = text_context.shape[0]
        if num_images == batch_size:
            use_shared_text = False
        elif num_images > batch_size:
            use_shared_text = True
            if not hasattr(self, '_multiimage_warned'):
                print(f"Info: Multi-image scenario detected ({num_images} images in batch of {batch_size}), sharing text embeddings")
                self._multiimage_warned = True
        else:
            print(f"Warning: Batch size mismatch (images={num_images}, batch={batch_size}), using visual-only scoring")
            text_context = None
            use_shared_text = False
    else:
        use_shared_text = False

    # Score each image separately
    all_scores = []
    start_idx = 0

    for i in range(num_images):
        t, h, w = grid_thw[i].tolist()
        h_new = h // merge_stride
        w_new = w // merge_stride
        n_tokens = t * h_new * w_new

        img_feats = hidden_states[start_idx:start_idx + n_tokens]
        img_feats_input = img_feats.unsqueeze(0)

        curr_text_embeds = None
        if text_context is not None:
            if use_shared_text:
                curr_text_embeds = text_context[0:1]
            else:
                batch_idx = min(i, batch_size - 1)
                curr_text_embeds = text_context[batch_idx:batch_idx+1]

        # Calculate importance score
        if hasattr(self.importance_scorer, 'text_gate') and curr_text_embeds is not None:
            score = self.importance_scorer(
                img_feats_input,
                text_embeds=curr_text_embeds
            ).squeeze(0)
        else:
            score = self.importance_scorer(img_feats_input).squeeze(0)

        all_scores.append(score)
        start_idx += n_tokens

    learned_scores = torch.cat(all_scores, dim=0)

    # Save scores for BCE loss (keep gradients)
    self._last_learned_scores = learned_scores

    # Verify token count
    total_tokens_actual = hidden_states.shape[0]
    total_tokens_scores = learned_scores.shape[0]
    if total_tokens_scores != total_tokens_actual:
        raise RuntimeError(
            f"[CRITICAL ERROR] Token count mismatch! "
            f"Expected: {total_tokens_actual}, Got: {total_tokens_scores}"
        )

    # Apply selection
    total_tokens = learned_scores.shape[0]
    k = int(total_tokens * self.budgets)

    if self.training:
        # Training: differentiable soft selection
        scores_for_topk = learned_scores
        img_mask = topk(scores_for_topk.unsqueeze(0), k).squeeze(0)
        img_mask_expanded = img_mask.unsqueeze(1).expand(-1, hidden_states.shape[-1])
        hidden_states_new = img_mask_expanded * hidden_states
        hidden_states_new = hidden_states_new.type(hidden_states.dtype)

        # Auxiliary hard mask for constraint loss
        with torch.no_grad():
            constraint_topk_indices = learned_scores.topk(k, dim=0).indices
            constraint_img_mask = torch.zeros_like(learned_scores, device=learned_scores.device)
            constraint_img_mask.scatter_(dim=-1, index=constraint_topk_indices, value=1.0)

        return hidden_states_new, img_mask, constraint_img_mask
    else:
        # Inference: hard selection
        _, topk_indices = learned_scores.topk(k, dim=0)
        hard_mask = torch.zeros_like(learned_scores)
        hard_mask.scatter_(dim=0, index=topk_indices, value=1.0)
        hard_mask_expanded = hard_mask.unsqueeze(1)
        hidden_states_pruned = hidden_states * hard_mask_expanded
        return hidden_states_pruned, hard_mask, hard_mask


# ============================================================================
# Model Forward with Three-Loss System
# ============================================================================
def qwen25vl_generation_forward_selector(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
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
    second_per_grid_ts: Optional[torch.Tensor] = None,
    force_full_visual: bool = False,
) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:
    """
    Forward pass with Three-Loss System:
    1. CE Loss: Task performance (always computed)
    2. Cascade Matryoshka BCE Loss: Sparsity regularization (student mode only)
    3. KL Distillation Loss: Teacher-student knowledge transfer (student mode only)
    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # Embeddings
    if inputs_embeds is None:
        inputs_embeds = self.model.embed_tokens(input_ids)
        if pixel_values is not None:
            pixel_values = pixel_values.type(self.visual.dtype)

            # Text-aware token selection
            text_context = None
            if hasattr(self.visual, 'importance_scorer') and hasattr(self.visual.importance_scorer, 'text_gate'):
                text_context = self.model.embed_tokens(input_ids)

            image_embeds, img_mask, constraint_img_mask = self.visual(
                pixel_values,
                grid_thw=image_grid_thw,
                text_context=text_context,
                force_full_visual=force_full_visual
            )

            n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
            n_image_features = image_embeds.shape[0]
            if n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )

            mask = input_ids == self.config.image_token_id
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            image_mask = mask_expanded.to(inputs_embeds.device)

            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
            video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
            n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
            n_video_features = video_embeds.shape[0]
            if n_video_tokens != n_video_features:
                raise ValueError(
                    f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                )

            mask = input_ids == self.config.video_token_id
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            video_mask = mask_expanded.to(inputs_embeds.device)

            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

    # Position IDs
    if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
        if (
            (cache_position is not None and cache_position[0] == 0)
            or self.rope_deltas is None
            or (past_key_values is None or past_key_values.get_seq_length() == 0)
        ):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                second_per_grid_ts,
                attention_mask,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, seq_length, _ = inputs_embeds.shape
            delta = (
                (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                if cache_position is not None
                else 0
            )
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            if cache_position is not None:
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    # Model forward
    outputs = self.model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position
    )

    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)

    # ============================================================================
    # Three-Loss System
    # ============================================================================
    loss = None
    ce_loss = None
    bce_loss = None

    if labels is not None:
        # Loss 1: CE Loss (Task Performance)
        logits = logits.float()
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss()
        shift_logits = shift_logits.view(-1, self.config.vocab_size)
        shift_labels = shift_labels.view(-1)
        shift_labels = shift_labels.to(shift_logits.device)
        ce_loss = loss_fct(shift_logits, shift_labels)
        loss = ce_loss

        # Loss 2: Cascade Matryoshka BCE Loss (Sparsity)
        # Only in student mode (not teacher mode)
        if pixel_values is not None and not force_full_visual:
            if hasattr(self.visual, '_last_learned_scores') and self.visual._last_learned_scores is not None:
                scores = self.visual._last_learned_scores
                self.visual._last_learned_scores = None

                total_tokens = scores.shape[0]

                # Cascade budgets: 30% -> 20% -> 10%
                budgets = [0.3, 0.2, 0.1]
                bce_losses = []
                soft_masks_dict = {}

                # Fusion weight for hard vs soft labels
                gamma_hard = 0.5

                for i, budget_ratio in enumerate(budgets):
                    k_target = int(total_tokens * budget_ratio)

                    # Ground truth (hard mask)
                    with torch.no_grad():
                        _, topk_idx = torch.topk(scores.detach(), k=k_target, dim=0)
                        m_hard = torch.zeros_like(scores)
                        m_hard.scatter_(dim=-1, index=topk_idx, value=1.0)

                    # Prediction (soft mask)
                    m_soft = topk(scores.unsqueeze(0), k_target).squeeze(0)
                    soft_masks_dict[budget_ratio] = m_soft

                    # Compute loss
                    if i == 0:
                        # Anchor level (30%): learn from ground truth
                        loss = F.binary_cross_entropy(m_soft, m_hard)
                    else:
                        # Distillation level (20%, 10%): learn from teacher
                        teacher_budget = budgets[i - 1]
                        teacher_soft_mask = soft_masks_dict[teacher_budget].detach()

                        # Marginal probability scaling
                        scale_ratio = budget_ratio / teacher_budget
                        m_teacher_soft = teacher_soft_mask * scale_ratio
                        m_teacher_soft = torch.clamp(m_teacher_soft, 0.0, 1.0)

                        hard_bce = F.binary_cross_entropy(m_soft, m_hard)
                        soft_bce = F.binary_cross_entropy(m_soft, m_teacher_soft)

                        loss = gamma_hard * hard_bce + (1.0 - gamma_hard) * soft_bce

                    bce_losses.append(loss)

                # Average cascade BCE loss
                matryoshka_bce_loss = torch.stack(bce_losses).mean()
                weighted_bce_loss = self.regularization_weight * matryoshka_bce_loss
                loss += weighted_bce_loss
                bce_loss = matryoshka_bce_loss
            else:
                # Fallback to single-budget BCE
                bce_loss = F.binary_cross_entropy(img_mask, constraint_img_mask)
                weighted_bce_loss = self.regularization_weight * bce_loss
                loss += weighted_bce_loss

    # Return
    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    result = Qwen2_5_VLCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=self.rope_deltas,
    )

    result.ce_loss = ce_loss
    result.bce_loss = bce_loss
    result.reg_weight = self.regularization_weight

    return result
