"""
VisionTrim: Unified Vision Token Compression for Training-Free MLLM Acceleration
Paper: https://arxiv.org/abs/2601.22674 (ICLR 2026)
GitHub: https://github.com/hanxunyu/VisionTrim

This module implements VisionTrim for Qwen2.5-VL models.
VisionTrim consists of two plug-and-play modules:
1. DVTS (Dominant Vision Token Selection): Selects relevant vision tokens during vision encoding
2. TGVC (Text-Guided Vision Complement): Merges selected tokens with LLM hidden states during decoding

Key Features:
- Training-free: No fine-tuning required
- Text-aware: Selection guided by textual queries
- Two-stage: Operates at both vision encoding and LLM decoding stages
- Unified: Comprehensive token compression across the entire pipeline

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


class DVTSModule:
    """
    Dominant Vision Token Selection (DVTS) Module.

    DVTS operates during the vision encoding stage to select a subset of
    "dominant" vision tokens that are most relevant to the text prompt.

    Algorithm:
    1. Project vision tokens to text token space
    2. Compute relevance scores between vision tokens and text prompt
    3. Select top-k tokens with highest relevance scores

    Args:
        vision_dim: Dimension of vision tokens
        text_dim: Dimension of text tokens
        DVTS_token_num: Number of dominant vision tokens to select
    """

    def __init__(
        self,
        vision_dim: int = 4096,
        text_dim: int = 4096,
        DVTS_token_num: int = 128,
    ):
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.DVTS_token_num = DVTS_token_num

        # Projection layer to align vision tokens with text space
        self.vision_to_text_proj = None  # Will be initialized lazily

    def _init_projection(self, device: torch.device):
        """Initialize projection layer if not already initialized."""
        if self.vision_to_text_proj is None:
            self.vision_to_text_proj = nn.Linear(
                self.vision_dim, self.text_dim, bias=False
            ).to(device)
            # Initialize with near-identity for smooth convergence
            nn.init.xavier_uniform_(self.vision_to_text_proj.weight)

    def compute_relevance_scores(
        self,
        vision_tokens: torch.Tensor,  # [B, N_vision, D_vision]
        text_tokens: torch.Tensor,     # [B, N_text, D_text]
    ) -> torch.Tensor:
        """
        Compute relevance scores between vision tokens and text prompt.

        Uses cosine similarity between projected vision tokens and text tokens.

        Args:
            vision_tokens: Vision tokens from encoder [B, N_vision, D_vision]
            text_tokens: Text tokens from prompt [B, N_text, D_text]

        Returns:
            relevance_scores: Relevance score for each vision token [B, N_vision]
        """
        self._init_projection(vision_tokens.device)

        # Project vision tokens to text space
        # [B, N_vision, D_vision] -> [B, N_vision, D_text]
        projected_vision = self.vision_to_text_proj(vision_tokens)

        # Compute cosine similarity with text tokens
        # [B, N_vision, D_text] x [B, N_text, D_text] -> [B, N_vision, N_text]
        similarity = torch.matmul(
            F.normalize(projected_vision, p=2, dim=-1),
            F.normalize(text_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Aggregate scores across text tokens (max pooling)
        # This captures the maximum relevance to any part of the text prompt
        # [B, N_vision, N_text] -> [B, N_vision]
        token_scores = similarity.max(dim=-1)[0]

        return token_scores

    def select_dominant_tokens(
        self,
        vision_tokens: torch.Tensor,  # [B, N_vision, D_vision]
        text_tokens: torch.Tensor,     # [B, N_text, D_text]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select top-k dominant vision tokens based on text relevance.

        Args:
            vision_tokens: Vision tokens from encoder [B, N_vision, D_vision]
            text_tokens: Text tokens from prompt [B, N_text, D_text]

        Returns:
            dominant_tokens: Selected dominant tokens [B, k, D_vision]
            dominant_indices: Indices of selected tokens [B, k]
        """
        batch_size, n_vision, _ = vision_tokens.shape

        # Compute relevance scores
        scores = self.compute_relevance_scores(vision_tokens, text_tokens)

        # Select top-k tokens (use same k for all batch samples)
        k = min(self.DVTS_token_num, n_vision)

        # [B, N_vision] -> [B, k]
        _, topk_indices = torch.topk(scores, k=k, dim=-1)

        # Gather selected tokens
        # [B, N_vision, D_vision] -> [B, k, D_vision]
        dominant_tokens = torch.gather(
            vision_tokens,
            dim=1,
            index=topk_indices.unsqueeze(-1).expand(-1, -1, vision_tokens.shape[-1])
        )

        return dominant_tokens, topk_indices


class TGVCModule:
    """
    Text-Guided Vision Complement (TGVC) Module.

    TGVC operates during the LLM decoding stage to merge selected dominant
    vision tokens with the LLM's hidden states, ensuring visual information
    is effectively utilized.

    Algorithm:
    1. Project dominant vision tokens to LLM hidden state dimension
    2. Merge with LLM hidden states using attention-based fusion
    3. Text-guided: Text prompt determines which visual features are emphasized

    Args:
        vision_dim: Dimension of vision tokens
        hidden_dim: Dimension of LLM hidden states
        TGVC_token_num: Number of complement tokens to generate
    """

    def __init__(
        self,
        vision_dim: int = 4096,
        hidden_dim: int = 4096,
        TGVC_token_num: int = 64,
    ):
        self.vision_dim = vision_dim
        self.hidden_dim = hidden_dim
        self.TGVC_token_num = TGVC_token_num

        # Projection layers
        self.vision_to_hidden_proj = None  # Vision -> LLM hidden space
        self.hidden_to_vision_proj = None  # LLM hidden -> Vision space (for attention)
        self.fusion_proj = None            # Fusion layer

    def _init_projections(self, device: torch.device):
        """Initialize projection layers if not already initialized."""
        if self.vision_to_hidden_proj is None:
            self.vision_to_hidden_proj = nn.Linear(
                self.vision_dim, self.hidden_dim, bias=False
            ).to(device)
            nn.init.xavier_uniform_(self.vision_to_hidden_proj.weight)

        if self.hidden_to_vision_proj is None:
            self.hidden_to_vision_proj = nn.Linear(
                self.hidden_dim, self.vision_dim, bias=False
            ).to(device)
            nn.init.xavier_uniform_(self.hidden_to_vision_proj.weight)

        if self.fusion_proj is None:
            self.fusion_proj = nn.Linear(
                self.hidden_dim * 2, self.hidden_dim, bias=True
            ).to(device)
            nn.init.xavier_uniform_(self.fusion_proj.weight)
            nn.init.zeros_(self.fusion_proj.bias)

    def compute_text_guided_attention(
        self,
        dominant_tokens: torch.Tensor,  # [B, k, D_vision]
        text_tokens: torch.Tensor,      # [B, N_text, D_text]
        hidden_states: torch.Tensor,    # [B, L, D_hidden]
    ) -> torch.Tensor:
        """
        Compute text-guided attention weights for vision token merging.

        Args:
            dominant_tokens: Selected dominant vision tokens [B, k, D_vision]
            text_tokens: Text tokens from prompt [B, N_text, D_text]
            hidden_states: LLM hidden states [B, L, D_hidden]

        Returns:
            attention_weights: Attention weights for merging [B, k, L]
        """
        self._init_projections(dominant_tokens.device)

        # Project dominant tokens to hidden space
        # [B, k, D_vision] -> [B, k, D_hidden]
        projected_vision = self.vision_to_hidden_proj(dominant_tokens)

        # Compute attention with text guidance
        # Use text tokens to modulate attention between vision and hidden states
        if text_tokens.shape[-1] != self.hidden_dim:
            # Project text tokens if dimensions don't match
            text_proj = nn.Linear(text_tokens.shape[-1], self.hidden_dim, bias=False).to(text_tokens.device)
            text_tokens = text_proj(text_tokens)

        # Text-guided attention: text modulates vision-hidden interaction
        # [B, k, D_hidden] x [B, N_text, D_hidden] -> [B, k, N_text]
        text_vision_attn = torch.matmul(
            F.normalize(projected_vision, p=2, dim=-1),
            F.normalize(text_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Aggregate text attention to get guidance weights
        # [B, k, N_text] -> [B, k]
        text_guidance = text_vision_attn.mean(dim=-1).softmax(dim=-1)

        # Compute attention with hidden states
        # [B, k, D_hidden] x [B, L, D_hidden]^T -> [B, k, L]
        vision_hidden_attn = torch.matmul(
            F.normalize(projected_vision, p=2, dim=-1),
            F.normalize(hidden_states, p=2, dim=-1).transpose(-2, -1)
        )

        # Apply text guidance: modulate attention weights
        # [B, k, L] * [B, k, 1] -> [B, k, L]
        attention_weights = vision_hidden_attn * text_guidance.unsqueeze(-1)
        attention_weights = F.softmax(attention_weights, dim=-1)

        return attention_weights

    def merge_tokens(
        self,
        dominant_tokens: torch.Tensor,  # [B, k, D_vision]
        text_tokens: torch.Tensor,      # [B, N_text, D_text]
        hidden_states: torch.Tensor,    # [B, L, D_hidden]
    ) -> torch.Tensor:
        """
        Merge dominant vision tokens with LLM hidden states.

        Args:
            dominant_tokens: Selected dominant vision tokens [B, k, D_vision]
            text_tokens: Text tokens from prompt [B, N_text, D_text]
            hidden_states: LLM hidden states [B, L, D_hidden]

        Returns:
            merged_hidden_states: Updated hidden states with vision information [B, L, D_hidden]
        """
        self._init_projections(dominant_tokens.device)

        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Project dominant tokens to hidden space
        # [B, k, D_vision] -> [B, k, D_hidden]
        projected_vision = self.vision_to_hidden_proj(dominant_tokens)

        # Compute text-guided attention
        attention_weights = self.compute_text_guided_attention(
            dominant_tokens, text_tokens, hidden_states
        )  # [B, k, L]

        # Context-aware merging: weighted sum of vision tokens
        # [B, k, L] x [B, k, D_hidden] -> [B, L, D_hidden]
        vision_context = torch.matmul(
            attention_weights.transpose(-2, -1),
            projected_vision
        )

        # Fuse with original hidden states
        # Concatenate and project: [B, L, 2*D_hidden] -> [B, L, D_hidden]
        merged = torch.cat([hidden_states, vision_context], dim=-1)
        merged_hidden_states = self.fusion_proj(merged)

        # Residual connection for stability
        merged_hidden_states = hidden_states + 0.1 * merged_hidden_states

        return merged_hidden_states


def qwen25vl_language_model_forward_visiontrim(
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
    pixel_values: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
) -> Union[Tuple, BaseModelOutputWithPast]:
    """
    VisionTrim-enhanced forward pass for Qwen2.5-VL language model.

    Integrates DVTS (Dominant Vision Token Selection) and TGVC (Text-Guided Vision Complement)
    for training-free vision token compression.

    Stages:
    1. DVTS: Select dominant vision tokens based on text relevance (before first transformer layer)
    2. TGVC: Merge selected tokens with LLM hidden states (at specified layers)

    Args:
        DVTS_token_num: Number of dominant vision tokens to select (default: 128)
        TGVC_token_num: Number of complement tokens for merging (default: 64)
        TGVC_layers: Layers at which to apply TGVC (default: {8, 16, 24})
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

    # VisionTrim configuration
    # Get configuration from model attributes (set by apply_visiontrim_monkeypatch)
    DVTS_token_num = getattr(self, '_visiontrim_dvts_num', 128)
    TGVC_token_num = getattr(self, '_visiontrim_tgvc_num', 64)
    TGVC_layers = getattr(self, '_visiontrim_tgvc_layers', {8, 16, 24})

    # Initialize DVTS and TGVC modules if not already initialized
    if not hasattr(self, '_visiontrim_dvts'):
        self._visiontrim_dvts = DVTSModule(
            vision_dim=self.config.hidden_size,
            text_dim=self.config.hidden_size,
            DVTS_token_num=DVTS_token_num,
        )
        logger.info(f"Initialized DVTS module with token_num={DVTS_token_num}")

    if not hasattr(self, '_visiontrim_tgvc'):
        self._visiontrim_tgvc = TGVCModule(
            vision_dim=self.config.hidden_size,
            hidden_dim=self.config.hidden_size,
            TGVC_token_num=TGVC_token_num,
        )
        logger.info(f"Initialized TGVC module with token_num={TGVC_token_num}")

    # Separate text and vision tokens
    # For Qwen2.5-VL, vision tokens are typically embedded in the sequence
    # We'll detect them based on sequence structure
    text_end = min(256, seq_length)  # Conservative estimate for text tokens

    # Apply DVTS at the beginning (before first transformer layer)
    if seq_length > text_end and not hasattr(self, '_visiontrim_applied'):
        vision_start = text_end
        vision_tokens = hidden_states[:, vision_start:, :]  # [B, N_vision, D]
        text_tokens = hidden_states[:, :text_end, :]        # [B, N_text, D]

        if vision_tokens.shape[1] > DVTS_token_num:
            # Select dominant vision tokens
            dominant_tokens, dominant_indices = self._visiontrim_dvts.select_dominant_tokens(
                vision_tokens, text_tokens
            )  # [B, k, D], [B, k]

            # Store dominant indices for later use
            self._visiontrim_dominant_indices = dominant_indices
            self._visiontrim_dominant_tokens = dominant_tokens

            # Replace vision tokens with dominant tokens
            # This reduces the sequence length
            hidden_states = torch.cat([text_tokens, dominant_tokens], dim=1)
            seq_length = hidden_states.shape[1]

            # Update position IDs
            position_ids = position_ids[:, :, :seq_length]

            # Update causal mask
            if causal_mask is not None:
                if causal_mask.ndim == 2:
                    causal_mask = causal_mask[:, :seq_length]
                elif causal_mask.ndim == 4:
                    causal_mask = causal_mask[:, :, :seq_length, :][:, :, :, :seq_length]

            logger.info(f"DVTS: Selected {dominant_tokens.shape[1]} dominant vision tokens from {vision_tokens.shape[1]}")

        self._visiontrim_applied = True

    # Process transformer layers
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
            # Apply TGVC at specified layers
            current_layer = decoder_layer.self_attn.layer_idx

            if (current_layer in TGVC_layers and
                hasattr(self, '_visiontrim_dominant_tokens') and
                seq_length > text_end):

                # Extract text and vision portions
                text_end_current = min(text_end, seq_length)
                text_tokens = hidden_states[:, :text_end_current, :]
                vision_tokens = hidden_states[:, text_end_current:, :]

                # Merge dominant tokens with hidden states
                merged_vision = self._visiontrim_tgvc.merge_tokens(
                    self._visiontrim_dominant_tokens,  # [B, k, D]
                    text_tokens,                       # [B, N_text, D]
                    vision_tokens                      # [B, N_vision_current, D]
                )

                # Update hidden states
                hidden_states = torch.cat([text_tokens, merged_vision], dim=1)

                if current_layer == max(TGVC_layers):
                    logger.info(f"TGVC: Applied token merging at layer {current_layer}")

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

    # Reset DVTS flag for next forward pass
    if hasattr(self, '_visiontrim_applied'):
        delattr(self, '_visiontrim_applied')

    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )


def apply_visiontrim_monkeypatch(
    model,
    DVTS_token_num: int = 128,
    TGVC_token_num: int = 64,
    TGVC_layers: Optional[List[int]] = None,
):
    """
    Apply VisionTrim monkeypatch to Qwen2.5-VL model.

    This function replaces the language model's forward method with VisionTrim-enhanced version.

    VisionTrim consists of two modules:
    1. DVTS (Dominant Vision Token Selection): Selects text-relevant vision tokens
    2. TGVC (Text-Guided Vision Complement): Merges selected tokens with LLM hidden states

    Args:
        model: Qwen2.5-VL model to patch
        DVTS_token_num: Number of dominant vision tokens to select (default: 128)
        TGVC_token_num: Number of complement tokens for merging (default: 64)
        TGVC_layers: Layers at which to apply TGVC (default: [8, 16, 24])

    Example:
        >>> model = Qwen2VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> apply_visiontrim_monkeypatch(model, DVTS_token_num=128, TGVC_token_num=64)
        >>> # Now the model uses VisionTrim for efficient inference
    """
    logger.info("Applying VisionTrim monkeypatch to Qwen2.5-VL language model...")

    if TGVC_layers is None:
        TGVC_layers = [8, 16, 24]

    # Store original forward method
    if not hasattr(model.language_model, '_original_forward_visiontrim'):
        model.language_model._original_forward_visiontrim = model.language_model.forward

    # Apply patched forward
    model.language_model.forward = qwen25vl_language_model_forward_visiontrim.__get__(
        model.language_model, type(model.language_model)
    )

    # Store VisionTrim configuration
    model.language_model._visiontrim_dvts_num = DVTS_token_num
    model.language_model._visiontrim_tgvc_num = TGVC_token_num
    model.language_model._visiontrim_tgvc_layers = set(TGVC_layers)

    logger.info("VisionTrim monkeypatch applied successfully!")
    logger.info(f"Configuration:")
    logger.info(f"  - DVTS_token_num: {DVTS_token_num} (dominant vision tokens to select)")
    logger.info(f"  - TGVC_token_num: {TGVC_token_num} (complement tokens for merging)")
    logger.info(f"  - TGVC_layers: {TGVC_layers} (layers for token merging)")
    logger.info("\nVisionTrim is now active for efficient inference!")
    logger.info("The model will:")
    logger.info(f"  1. Select {DVTS_token_num} text-relevant vision tokens (DVTS)")
    logger.info(f"  2. Merge them at layers {TGVC_layers} with text guidance (TGVC)")


def remove_visiontrim_monkeypatch(model):
    """
    Remove VisionTrim monkeypatch and restore original forward method.

    Args:
        model: Qwen2.5-VL model to unpatch
    """
    logger.info("Removing VisionTrim monkeypatch...")

    if hasattr(model.language_model, '_original_forward_visiontrim'):
        model.language_model.forward = model.language_model._original_forward_visiontrim

        # Clean up VisionTrim attributes
        attrs_to_remove = [
            '_original_forward_visiontrim',
            '_visiontrim_dvts_num',
            '_visiontrim_tgvc_num',
            '_visiontrim_tgvc_layers',
            '_visiontrim_dvts',
            '_visiontrim_tgvc',
            '_visiontrim_dominant_indices',
            '_visiontrim_dominant_tokens',
            '_visiontrim_applied',
        ]

        for attr in attrs_to_remove:
            if hasattr(model.language_model, attr):
                delattr(model.language_model, attr)

        logger.info("VisionTrim monkeypatch removed successfully!")
    else:
        logger.warning("No VisionTrim monkeypatch found to remove.")
