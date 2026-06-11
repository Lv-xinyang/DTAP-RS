"""
V2Drop: Variation-aware Vision Token Dropping for Faster Large Vision-Language Models
Paper: https://arxiv.org/abs/2509.01552
GitHub: https://github.com/xuyang-liu16/V2Drop

This module implements V2Drop for Qwen2.5-VL models.
V2Drop progressively removes visual tokens with minimal variation during LLM processing.

Key Idea: Token-wise variation intuitively reflects vision token importance.
Tokens with minimal variation across layers are dropped.

Implementation adapted from original LLaVA implementation to Qwen2.5-VL architecture.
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


def qwen25vl_language_model_forward_v2drop(
    self,
    input_ids: Optional[torch.LongTensor] = None,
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

    Target layers and keep ratios (from V2Drop paper):
    - Layer 3: keep 50% (0.5)
    - Layer 17: keep 50% (0.5)
    - Layer 22: keep 0% (0.0) - final pruning

    These layers are empirically chosen based on variation patterns.
    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache

    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is None):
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
    # Target layers for token dropping based on variation
    target_layer_indices = {3, 17, 22}

    # Keep ratios for each target layer (from V2Drop paper)
    layer_keep_ratios = {
        3: 0.5,   # Keep 50% at layer 3
        17: 0.5,  # Keep 50% at layer 17
        22: 0.0,  # Keep 0% at layer 22 (final aggressive pruning)
    }

    # Initialize previous hidden states storage
    if not hasattr(self, '_v2drop_prev_hidden'):
        self._v2drop_prev_hidden = None
    if not hasattr(self, '_v2drop_token_count'):
        self._v2drop_token_count = 0

    # Detect image tokens in sequence
    # For Qwen2.5-VL, image tokens typically come after text tokens
    # We'll detect them based on sequence length and structure
    if seq_length > 512:  # Heuristic: long sequences likely contain images
        # Estimate image token count (typical Qwen2.5-VL: ~576 tokens per image)
        estimated_image_tokens = min(576, seq_length - 128)  # Conservative estimate
        self._v2drop_token_count = estimated_image_tokens
    else:
        self._v2drop_token_count = 0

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
            # V2Drop: Apply token dropping at target layers
            if (decoder_layer.self_attn.layer_idx in target_layer_indices and
                seq_length > 1 and
                self._v2drop_token_count > 0 and
                self._v2drop_prev_hidden is not None):

                current_layer = decoder_layer.self_attn.layer_idx
                keep_ratio = layer_keep_ratios[current_layer]

                # Skip if keep_ratio is 1.0 (no pruning)
                if keep_ratio < 1.0:
                    device = hidden_states.device

                    # Identify vision token indices
                    # For Qwen2.5-VL: vision tokens typically start after initial text tokens
                    # Assuming first ~128 tokens are text, rest may include vision tokens
                    text_end = 128  # Conservative estimate
                    image_start = text_end
                    image_end = min(text_end + self._v2drop_token_count, seq_length)

                    if image_end > image_start:
                        # Compute token variation
                        candidate_indices = torch.arange(image_start, image_end, device=device)

                        current_candidates = hidden_states[:, candidate_indices, :]
                        prev_candidates = self._v2drop_prev_hidden[:, candidate_indices, :]

                        # L2 difference as variation metric
                        l2_diff = compute_token_variation(current_candidates, prev_candidates)  # [B, num_candidates]

                        # Average across batch (assuming batch_size=1 for inference)
                        l2_diff_avg = l2_diff.mean(dim=0)  # [num_candidates]

                        # Select top-k tokens with highest variation
                        k = max(1, int(candidate_indices.shape[0] * keep_ratio))
                        _, topk_indices = torch.topk(l2_diff_avg, k=k, largest=True)

                        # Map back to original indices
                        selected_indices = candidate_indices[topk_indices]

                        # Keep text tokens + selected vision tokens + remaining tokens
                        keep_indices = torch.cat([
                            torch.arange(image_start, device=device),  # Text tokens
                            selected_indices,  # High-variation vision tokens
                            torch.arange(image_end, seq_length, device=device)  # Remaining tokens
                        ])
                        keep_indices = keep_indices.sort().values

                        # Update hidden states
                        hidden_states = hidden_states[:, keep_indices, :]

                        # Update position IDs
                        position_ids = position_ids[:, :, keep_indices]

                        # Update attention mask
                        if causal_mask is not None:
                            if causal_mask.ndim == 2:
                                causal_mask = causal_mask[:, keep_indices]
                            elif causal_mask.ndim == 4:
                                causal_mask = causal_mask[:, :, keep_indices, :][:, :, :, keep_indices]

                        # Update cache
                        if use_cache and past_key_values is not None:
                            layer_idx = decoder_layer.self_attn.layer_idx
                            if layer_idx < len(past_key_values):
                                past_key, past_value = past_key_values.to_legacy_cache()[layer_idx]
                                if past_key is not None and past_value is not None:
                                    past_key = past_key[:, :, keep_indices, :]
                                    past_value = past_value[:, :, keep_indices, :]
                                    # Update in legacy cache format
                                    if isinstance(past_key_values, DynamicCache):
                                        past_key_values.key_cache[layer_idx] = past_key
                                        past_key_values.value_cache[layer_idx] = past_value

                        # Update token count for next layer
                        self._v2drop_token_count = selected_indices.shape[0]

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


def apply_v2drop_monkeypatch(model):
    """
    Apply V2Drop monkeypatch to Qwen2.5-VL model.

    This function replaces the language model's forward method with V2Drop-enhanced version.

    Args:
        model: Qwen2.5-VL model to patch
    """
    logger.info("Applying V2Drop monkeypatch to language model...")

    # Store original forward method
    if not hasattr(model.language_model, '_original_forward_v2drop'):
        model.language_model._original_forward_v2drop = model.language_model.forward

    # Apply patched forward
    model.language_model.forward = qwen25vl_language_model_forward_v2drop.__get__(model.language_model, type(model.language_model))

    # Initialize V2Drop state
    model.language_model._v2drop_prev_hidden = None
    model.language_model._v2drop_token_count = 0

    logger.info("V2Drop monkeypatch applied successfully!")
    logger.info("Target layers for token dropping: {3, 17, 22}")
    logger.info("Keep ratios: Layer 3: 50%, Layer 17: 50%, Layer 22: 0%")


def remove_v2drop_monkeypatch(model):
    """
    Remove V2Drop monkeypatch and restore original forward method.

    Args:
        model: Qwen2.5-VL model to unpatch
    """
    logger.info("Removing V2Drop monkeypatch...")

    if hasattr(model.language_model, '_original_forward_v2drop'):
        model.language_model.forward = model.language_model._original_forward_v2drop
        delattr(model.language_model, '_original_forward_v2drop')
        delattr(model.language_model, '_v2drop_prev_hidden')
        delattr(model.language_model, '_v2drop_token_count')

        logger.info("V2Drop monkeypatch removed successfully!")
    else:
        logger.warning("No V2Drop monkeypatch found to remove.")
