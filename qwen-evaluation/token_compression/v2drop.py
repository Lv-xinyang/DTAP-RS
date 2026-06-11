"""
V2Drop: Variation-aware Vision Token Dropping for Faster Large Vision-Language Models
Paper: https://arxiv.org/abs/2509.01552
GitHub: https://github.com/xuyang-liu16/V2Drop

Qwen2.5-VL adaptation for evaluation system.
Adapted from original implementation to support budget-based token compression.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union

from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils import logging

logger = logging.get_logger(__name__)


def compute_token_variation(
    current_hidden: torch.Tensor,
    prev_hidden: torch.Tensor,
) -> torch.Tensor:
    """
    Compute L2 norm of difference between current and previous hidden states.

    Args:
        current_hidden: Current layer hidden states [B, seq_len, D]
        prev_hidden: Previous layer hidden states [B, seq_len, D]

    Returns:
        variation_scores: L2 distance for each token [B, seq_len]
    """
    # L2 norm of difference: ||current - prev||_2
    l2_diff = torch.norm(current_hidden - prev_hidden, p=2, dim=-1)
    return l2_diff  # [B, seq_len]


def qwen25vl_flash_attention_forward_v2drop(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """
    V2Drop-enhanced flash attention forward for Qwen2.5-VL.

    Computes attention and stores query states for variation computation.
    """
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

    # Because the input can be padded, the absolute sequence length depends on the max position id.
    cos, sin = position_embeddings
    from qwen25vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    query_states, key_states = apply_multimodal_rotary_pos_emb(
        query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
    )

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    # repeat k/v heads if n_kv_heads < n_heads
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    dropout_rate = 0.0 if not self.training else self.attention_dropout

    # Cast to target dtype
    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    # Reshape for Flash Attention
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    from transformers.modeling_flash_attention_utils import _flash_attention_forward

    if (
        self.config.use_sliding_window
        and getattr(self.config, "sliding_window", None) is not None
        and self.layer_idx >= self.config.max_window_layers
    ):
        sliding_window = self.config.sliding_window
    else:
        sliding_window = None

    attn_output = _flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        q_len,
        dropout=dropout_rate,
        sliding_window=sliding_window,
        is_causal=self.is_causal,
        use_top_left_mask=self._flash_attn_uses_top_left_mask,
    )

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    # Store query states for variation computation (only for specific layers)
    if self.layer_idx in getattr(self, 'v2drop_layers', set()):
        self.last_query_states = query_states.permute(0, 2, 1, 3)  # [B, seq_len, n_heads, head_dim]

    return attn_output, attn_weights, past_key_value, self.last_query_states if self.layer_idx in getattr(self, 'v2drop_layers', set()) else None


def qwen25vl_model_forward_v2drop(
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
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, BaseModelOutputWithPast]:
    """
    V2Drop-enhanced forward pass for Qwen2.5-VL language model.

    Progressively drops vision tokens with minimal variation at specified layers.
    Adapted to use budget parameter for compression ratio.

    V2Drop drops tokens at layers with keep ratios determined by budget.
    Default strategy: apply at layer 10 with budget-based keep ratio.
    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache

    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # Check that we have exactly one of input_ids or inputs_embeds
    # During generation, input_ids may be None if inputs_embeds is provided
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training:
        if use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
            )
            use_cache = False

    # Initialize cache
    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache()

    # Get input embeddings
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    batch_size, seq_length = inputs_embeds.shape[:2]

    # Setup cache position
    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    # Setup position IDs (3D for Qwen2.5-VL: temporal, height, width)
    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.dim() == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    # Create causal mask
    causal_mask = self._update_causal_mask(
        attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
    )

    hidden_states = inputs_embeds

    # Create position embeddings to be shared across the decoder layers
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    # Decoder layers
    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None

    # V2Drop configuration
    # Apply token dropping at a single layer with budget-based keep ratio
    v2drop_target_layer = getattr(self, '_v2drop_target_layer', 10)  # Default: layer 10
    budget = getattr(self, '_v2drop_budget', 1.0)  # Default: no compression

    # Initialize previous hidden states storage
    if not hasattr(self, '_v2drop_prev_hidden'):
        self._v2drop_prev_hidden = None
    if not hasattr(self, '_v2drop_token_count'):
        self._v2drop_token_count = 0

    # Detect image tokens in sequence
    # For Qwen2.5-VL, use text_image_mask if available
    if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
        # text_image_mask: True for text, False for image
        text_image_mask = self.text_image_mask[0] if self.text_image_mask.dim() > 1 else self.text_image_mask
        vision_indices = torch.where(text_image_mask == False)[0]
        if len(vision_indices) > 0:
            self._v2drop_token_count = len(vision_indices)
        else:
            self._v2drop_token_count = 0
    else:
        # Fallback: heuristic for long sequences
        if seq_length > 512:
            estimated_image_tokens = min(576, seq_length - 128)
            self._v2drop_token_count = estimated_image_tokens
        else:
            self._v2drop_token_count = 0

    # Configure attention layers for V2Drop
    v2drop_layers = {v2drop_target_layer}
    for layer in self.layers:
        if hasattr(layer.self_attn, 'v2drop_layers'):
            layer.self_attn.v2drop_layers = v2drop_layers

    for decoder_layer in self.layers:
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        # Gradient checkpointing
        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                causal_mask,
                position_ids,
                past_key_values,
                output_attentions,
                use_cache,
                cache_position,
                position_embeddings,
            )
        else:
            # V2Drop: Apply token dropping at target layer
            current_layer = decoder_layer.self_attn.layer_idx

            # CRITICAL: Only apply during prefill stage (long sequences), not during generation
            # Detection: prefill has long seq_len (> 100), generation has seq_len=1
            is_prefill_stage = seq_length > 100

            if (current_layer == v2drop_target_layer and
                is_prefill_stage and
                self._v2drop_token_count > 0 and
                self._v2drop_prev_hidden is not None and
                budget < 1.0):

                device = hidden_states.device

                # Identify vision token indices
                if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
                    text_image_mask = self.text_image_mask[0] if self.text_image_mask.dim() > 1 else self.text_image_mask
                    text_indices = torch.where(text_image_mask == True)[0]
                    vision_indices = torch.where(text_image_mask == False)[0]
                else:
                    # Fallback: heuristic
                    text_end = min(128, seq_length)
                    text_indices = torch.arange(text_end, device=device)
                    vision_indices = torch.arange(text_end, min(text_end + self._v2drop_token_count, seq_length), device=device)

                if len(vision_indices) > 0:
                    # Compute token variation
                    current_vision = hidden_states[:, vision_indices, :]
                    prev_vision = self._v2drop_prev_hidden[:, vision_indices, :]

                    # L2 difference as variation metric
                    l2_diff = compute_token_variation(current_vision, prev_vision)  # [B, num_vision]

                    # Average across batch (assuming batch_size=1 for inference)
                    l2_diff_avg = l2_diff.mean(dim=0)  # [num_vision]

                    # Select top-k tokens with highest variation based on budget
                    k = max(1, int(len(vision_indices) * budget))
                    _, topk_indices = torch.topk(l2_diff_avg, k=k, largest=True)

                    # Map back to original indices
                    selected_vision_indices = vision_indices[topk_indices]

                    # Keep text tokens + selected vision tokens + remaining tokens after vision
                    keep_indices = torch.cat([
                        text_indices,  # Text tokens
                        selected_vision_indices,  # High-variation vision tokens
                    ])
                    keep_indices = keep_indices.sort().values

                    # Update hidden states
                    hidden_states = hidden_states[:, keep_indices, :]

                    # Update position IDs
                    position_ids = position_ids[:, :, keep_indices]

                    # CRITICAL: Recompute position embeddings after pruning
                    # Qwen2.5-VL uses rotary embeddings which depend on position
                    position_embeddings = self.rotary_emb(hidden_states, position_ids)

                    # NOTE: Don't update cache_position - it's managed by the generation loop
                    # and updating it here can cause index out of bounds errors

                    # Update attention mask
                    if causal_mask is not None:
                        if causal_mask.ndim == 2:
                            causal_mask = causal_mask[:, keep_indices]
                        elif causal_mask.ndim == 4:
                            causal_mask = causal_mask[:, :, keep_indices, :][:, :, :, keep_indices]

                    # Update text_image_mask
                    if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
                        self.text_image_mask = self.text_image_mask[:, keep_indices]

                    # Update token count and seq_length
                    seq_length = hidden_states.shape[1]
                    self._v2drop_token_count = selected_vision_indices.shape[0]

                    logger.info(f"V2Drop at layer {current_layer}: kept {k}/{len(vision_indices)} tokens (budget={budget}), new seq_length={seq_length}")

            # Store current hidden states for next layer's variation computation
            self._v2drop_prev_hidden = hidden_states.clone()

            # Standard layer forward pass
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        hidden_states = layer_outputs[0]

        if use_cache:
            next_decoder_cache = layer_outputs[2 if output_attentions else 1]

        if output_attentions:
            all_self_attns += (layer_outputs[1],)

    hidden_states = self.norm(hidden_states)

    # Add hidden states from the last decoder layer
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = next_decoder_cache if use_cache else None

    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
