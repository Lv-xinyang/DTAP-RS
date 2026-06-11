"""
VisionTrim: Unified Vision Token Compression for Training-Free MLLM Acceleration
Paper: https://arxiv.org/abs/2601.22674 (ICLR 2026)
GitHub: https://github.com/hanxunyu/VisionTrim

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


class DVTSModule:
    """
    Dominant Vision Token Selection (DVTS) Module.

    DVTS operates during the vision encoding stage to select a subset of
    "dominant" vision tokens that are most relevant to the text prompt.

    Args:
        vision_dim: Dimension of vision tokens
        text_dim: Dimension of text tokens
        DVTS_token_num: Number of dominant vision tokens to select (computed from budget)
    """

    def __init__(
        self,
        vision_dim: int = 4096,
        text_dim: int = 4096,
        total_vision_tokens: int = 576,
        budget: float = 0.3,
    ):
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.total_vision_tokens = total_vision_tokens
        self.budget = budget

        # Compute number of tokens to select based on budget
        self.DVTS_token_num = max(1, int(total_vision_tokens * budget))

        # Projection layer to align vision tokens with text space
        self.vision_to_text_proj = None  # Will be initialized lazily

    def _init_projection(self, device: torch.device, dtype: torch.dtype):
        """Initialize projection layer if not already initialized."""
        if self.vision_to_text_proj is None:
            self.vision_to_text_proj = nn.Linear(
                self.vision_dim, self.text_dim, bias=False
            ).to(device=device, dtype=dtype)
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
        self._init_projection(vision_tokens.device, vision_tokens.dtype)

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
        _, topk_indices_local = torch.topk(scores, k=k, dim=-1)

        # Map local indices back to global indices
        dominant_indices = topk_indices_local

        # Gather selected tokens
        # [B, N_vision, D_vision] -> [B, k, D_vision]
        dominant_tokens = torch.gather(
            vision_tokens,
            dim=1,
            index=dominant_indices.unsqueeze(-1).expand(-1, -1, vision_tokens.shape[-1])
        )

        return dominant_tokens, dominant_indices


class TGVCModule:
    """
    Text-Guided Vision Complement (TGVC) Module.

    TGVC operates during the decoding stage to merge remaining vision tokens
    into selected dominant tokens, guided by the current text context.

    This enables context-aware token merging that adapts as generation progresses.

    Args:
        vision_dim: Dimension of vision tokens
        merge_strategy: Strategy for merging ("weighted_sum", "attention", "similarity")
        temperature: Temperature for softmax in similarity-based merging
    """

    def __init__(
        self,
        vision_dim: int = 4096,
        merge_strategy: str = "weighted_sum",
        temperature: float = 5.0,
    ):
        self.vision_dim = vision_dim
        self.merge_strategy = merge_strategy
        self.temperature = temperature

    def merge_tokens(
        self,
        selected_tokens: torch.Tensor,      # [B, N_selected, D]
        remaining_tokens: torch.Tensor,      # [B, N_remaining, D]
        text_context: torch.Tensor,          # [B, N_text, D]
    ) -> torch.Tensor:
        """
        Merge remaining vision tokens into selected tokens using text-guided strategy.

        This method implements the core TGVC algorithm: remaining tokens are merged
        into selected tokens based on their relevance to the current text context.

        Args:
            selected_tokens: Currently selected dominant tokens [B, N_selected, D]
            remaining_tokens: Remaining tokens to be merged [B, N_remaining, D]
            text_context: Current text context including generated tokens [B, N_text, D]

        Returns:
            enhanced_tokens: Selected tokens enhanced with merged information [B, N_selected, D]
        """
        if remaining_tokens.shape[1] == 0:
            # No remaining tokens to merge
            return selected_tokens

        if self.merge_strategy == "weighted_sum":
            return self._weighted_sum_merge(selected_tokens, remaining_tokens, text_context)
        elif self.merge_strategy == "attention":
            return self._attention_merge(selected_tokens, remaining_tokens, text_context)
        elif self.merge_strategy == "similarity":
            return self._similarity_merge(selected_tokens, remaining_tokens)
        else:
            raise ValueError(f"Unknown merge strategy: {self.merge_strategy}")

    def _weighted_sum_merge(
        self,
        selected_tokens: torch.Tensor,
        remaining_tokens: torch.Tensor,
        text_context: torch.Tensor
    ) -> torch.Tensor:
        """
        Text-guided weighted sum merging.

        Algorithm:
        1. Compute relevance of each remaining token to text context
        2. Compute similarity between remaining and selected tokens
        3. Combine: text-guided token similarity
        4. For each remaining token, find best match in selected tokens
        5. Merge using weighted sum

        This ensures that remaining tokens are merged into the most relevant
        selected tokens, guided by the current text context.
        """
        B, N_selected, D = selected_tokens.shape
        N_remaining = remaining_tokens.shape[1]

        # Step 1: Compute text relevance for remaining tokens
        # [B, N_remaining, D] x [B, N_text, D] -> [B, N_remaining, N_text]
        text_sim = torch.matmul(
            F.normalize(remaining_tokens, p=2, dim=-1),
            F.normalize(text_context, p=2, dim=-1).transpose(-2, -1)
        )

        # Max pooling: most relevant to any text token
        # This captures how relevant each remaining token is to the text
        text_relevance = text_sim.max(dim=-1)[0]  # [B, N_remaining]

        # Step 2: Compute similarity between remaining and selected tokens
        # [B, N_remaining, D] x [B, N_selected, D] -> [B, N_remaining, N_selected]
        token_sim = torch.matmul(
            F.normalize(remaining_tokens, p=2, dim=-1),
            F.normalize(selected_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Step 3: Combine text relevance with token similarity
        # This is the key "text-guided" aspect
        # We weight token similarity by text relevance
        combined_scores = token_sim * text_relevance.unsqueeze(-1)  # [B, N_remaining, N_selected]

        # Step 4: Find best match for each remaining token
        best_match_idx = combined_scores.argmax(dim=-1)  # [B, N_remaining]
        best_match_scores = combined_scores.max(dim=-1)[0]  # [B, N_remaining]

        # Step 5: Merge remaining tokens into selected tokens
        enhanced_tokens = selected_tokens.clone()

        for b in range(B):
            for r in range(N_remaining):
                target_idx = best_match_idx[b, r]
                weight = best_match_scores[b, r].clamp(0, 1)  # Ensure [0, 1]

                # Weighted sum: add contribution from remaining token
                enhanced_tokens[b, target_idx] += weight * remaining_tokens[b, r]

        return enhanced_tokens

    def _attention_merge(
        self,
        selected_tokens: torch.Tensor,
        remaining_tokens: torch.Tensor,
        text_context: torch.Tensor
    ) -> torch.Tensor:
        """
        Attention-based merging.

        Algorithm:
        1. Use text context as query to attend to all tokens
        2. Compute attention weights for selected and remaining tokens
        3. Distribute remaining tokens to selected based on attention-guided similarity

        This method uses the current text context to guide which tokens are important
        and how remaining tokens should be merged.
        """
        # Concatenate selected and remaining tokens
        all_tokens = torch.cat([selected_tokens, remaining_tokens], dim=1)  # [B, N_selected + N_remaining, D]

        # Use text as query, tokens as key/value
        # [B, N_text, D] x [B, N_tokens, D] -> [B, N_text, N_tokens]
        attn_weights = torch.matmul(
            F.normalize(text_context, p=2, dim=-1),
            F.normalize(all_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Scale by sqrt(dim) and softmax
        attn_weights = F.softmax(attn_weights / math.sqrt(self.vision_dim), dim=-1)

        # Aggregate attention weights for each token
        # Higher attention = more important to text context
        token_importance = attn_weights.sum(dim=1)  # [B, N_tokens]

        # Split back
        N_selected = selected_tokens.shape[1]
        selected_importance = token_importance[:, :N_selected]
        remaining_importance = token_importance[:, N_selected:]

        # Normalize remaining importance to get distribution
        remaining_weights = remaining_importance / (remaining_importance.sum(dim=-1, keepdim=True) + 1e-8)

        # Distribute remaining tokens to selected based on similarity
        # [B, N_remaining, D] x [B, N_selected, D] -> [B, N_remaining, N_selected]
        sim_matrix = torch.matmul(
            F.normalize(remaining_tokens, p=2, dim=-1),
            F.normalize(selected_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Weight similarity by importance (attention-guided)
        weighted_sim = sim_matrix * remaining_weights.unsqueeze(-1)

        # Merge: weighted sum based on attention-guided similarity
        enhanced_tokens = selected_tokens.clone()

        B = selected_tokens.shape[0]
        N_remaining = remaining_tokens.shape[1]

        for b in range(B):
            for r in range(N_remaining):
                # Find best match
                best_idx = weighted_sim[b, r].argmax()
                weight = weighted_sim[b, r, best_idx].clamp(0, 1)

                # Merge
                enhanced_tokens[b, best_idx] += weight * remaining_tokens[b, r]

        return enhanced_tokens

    def _similarity_merge(
        self,
        selected_tokens: torch.Tensor,
        remaining_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Similarity-based merging (simpler version).

        Algorithm:
        1. Compute token-to-token similarity
        2. Apply softmax with temperature to get merging distribution
        3. Weighted sum: merge each remaining token into selected tokens

        This is a simpler but effective strategy that doesn't explicitly use text context
        in the merging (text context was already used in DVTS selection).
        """
        # Compute token-to-token similarity
        # [B, N_remaining, D] x [B, N_selected, D] -> [B, N_remaining, N_selected]
        sim_matrix = torch.matmul(
            F.normalize(remaining_tokens, p=2, dim=-1),
            F.normalize(selected_tokens, p=2, dim=-1).transpose(-2, -1)
        )

        # Apply softmax with temperature to get distribution
        # Higher temperature = softer distribution
        merge_weights = F.softmax(sim_matrix * self.temperature, dim=-1)

        # Merge: weighted sum
        # [B, N_selected, N_remaining] x [B, N_remaining, D] -> [B, N_selected, D]
        merged_remaining = torch.matmul(
            merge_weights.transpose(-2, -1),  # [B, N_selected, N_remaining]
            remaining_tokens
        )

        # Add merged remaining tokens to selected tokens
        enhanced_tokens = selected_tokens + merged_remaining

        return enhanced_tokens


def qwen25vl_model_forward_visiontrim(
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
    VisionTrim-enhanced forward pass for Qwen2.5-VL language model.

    Integrates DVTS (Dominant Vision Token Selection) for training-free vision token compression.
    Adapted to use budget parameter for compression ratio.

    VisionTrim selects text-relevant vision tokens at the beginning of the LLM processing.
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

    # VisionTrim configuration
    budget = getattr(self, '_visiontrim_budget', 1.0)  # Default: no compression
    tgvc_enabled = getattr(self, '_visiontrim_tgvc_enabled', False)  # Enable TGVC
    tgvc_strategy = getattr(self, '_visiontrim_tgvc_strategy', 'weighted_sum')  # TGVC strategy

    # Initialize DVTS module if not already initialized
    if not hasattr(self, '_visiontrim_dvts'):
        # Estimate total vision tokens
        if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
            text_image_mask = self.text_image_mask[0] if self.text_image_mask.dim() > 1 else self.text_image_mask
            total_vision_tokens = (text_image_mask == False).sum().item()
        else:
            # Fallback: conservative estimate
            total_vision_tokens = min(576, seq_length - 128)

        self._visiontrim_dvts = DVTSModule(
            vision_dim=self.config.hidden_size,
            text_dim=self.config.hidden_size,
            total_vision_tokens=total_vision_tokens,
            budget=budget,
        )
        logger.info(f"Initialized VisionTrim DVTS with budget={budget}, selecting {self._visiontrim_dvts.DVTS_token_num} tokens")

    # Initialize TGVC module if enabled and not already initialized
    if tgvc_enabled and not hasattr(self, '_visiontrim_tgvc'):
        self._visiontrim_tgvc = TGVCModule(
            vision_dim=self.config.hidden_size,
            merge_strategy=tgvc_strategy,
            temperature=5.0,
        )
        logger.info(f"Initialized VisionTrim TGVC with strategy={tgvc_strategy}")

    # Separate text and vision tokens
    # For Qwen2.5-VL, vision tokens are embedded in the sequence
    if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
        text_image_mask = self.text_image_mask[0] if self.text_image_mask.dim() > 1 else self.text_image_mask
        text_indices = torch.where(text_image_mask == True)[0]
        vision_indices = torch.where(text_image_mask == False)[0]
    else:
        # Fallback: heuristic
        text_end = min(256, seq_length)
        text_indices = torch.arange(text_end, device=hidden_states.device)
        vision_indices = torch.arange(text_end, seq_length, device=hidden_states.device)

    # Apply DVTS at the beginning (before first transformer layer)
    # CRITICAL: Only apply during prefill stage (long sequences), not during generation
    # Detection: prefill has long seq_len (> 100), generation has seq_len=1
    is_prefill_stage = seq_length > 100  # Heuristic to detect prefill vs generation

    if len(vision_indices) > 0 and budget < 1.0 and is_prefill_stage and not hasattr(self, '_visiontrim_applied'):
        vision_tokens = hidden_states[:, vision_indices, :]  # [B, N_vision, D]
        text_tokens = hidden_states[:, text_indices, :]        # [B, N_text, D]

        # BUG FIX: Add minimum token check (like PruneSID)
        min_tokens = max(16, self._visiontrim_dvts.DVTS_token_num)
        if vision_tokens.shape[1] > min_tokens:
            # Select dominant vision tokens
            dominant_tokens, dominant_indices_local = self._visiontrim_dvts.select_dominant_tokens(
                vision_tokens, text_tokens
            )  # [B, k, D], [B, k]

            # ===== TGVC: Cache remaining tokens for decoding stage =====
            if tgvc_enabled and hasattr(self, '_visiontrim_tgvc'):
                # Extract remaining tokens for TGVC
                batch_size = vision_tokens.shape[0]
                remaining_tokens_list = []
                remaining_indices_list = []

                for b in range(batch_size):
                    # Create mask for selected tokens
                    selected_mask = torch.zeros(vision_tokens.shape[1], dtype=torch.bool, device=vision_tokens.device)
                    selected_mask[dominant_indices_local[b]] = True

                    # Extract remaining tokens and indices
                    remaining_indices_local = torch.where(~selected_mask)[0]
                    remaining_tokens = vision_tokens[b, remaining_indices_local, :]  # [N_remaining, D]

                    remaining_tokens_list.append(remaining_tokens)
                    remaining_indices_list.append(remaining_indices_local)

                # Cache for TGVC (use first batch for simplicity, assuming batch_size=1)
                self._tgvc_remaining_tokens = remaining_tokens_list[0] if batch_size == 1 else remaining_tokens_list
                self._tgvc_selected_indices_local = dominant_indices_local[0] if batch_size == 1 else dominant_indices_local
                self._tgvc_vision_indices = vision_indices
                self._tgvc_text_indices = text_indices
                self._tgvc_enabled = True

                logger.info(f"VisionTrim: Cached {self._tgvc_remaining_tokens.shape[0] if hasattr(self._tgvc_remaining_tokens, 'shape') else 0} remaining tokens for TGVC")
            # ===== End TGVC caching =====

            # Map local indices back to global indices
            batch_size = hidden_states.shape[0]

            # BUG FIX: Assert batch_size == 1 (like PruneSID)
            assert batch_size == 1, f"VisionTrim currently only supports batch_size=1, got {batch_size}"

            dominant_indices_global = []
            for b in range(batch_size):
                dominant_indices_global.append(vision_indices[dominant_indices_local[b]])
            dominant_indices_global = torch.stack(dominant_indices_global, dim=0)  # [B, k]

            # For simplicity, use the first batch's indices (assuming batch_size=1 for evaluation)
            selected_vision_indices = dominant_indices_global[0]

            # Keep text tokens + selected vision tokens
            keep_indices = torch.cat([text_indices, selected_vision_indices])
            keep_indices = keep_indices.sort().values

            # Replace hidden states with selected tokens
            hidden_states = hidden_states[:, keep_indices, :]
            seq_length = hidden_states.shape[1]

            # Update position IDs
            position_ids = position_ids[:, :, keep_indices]

            # CRITICAL: Recompute position embeddings after pruning
            # Qwen2.5-VL uses rotary embeddings which depend on position
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            # NOTE: Don't update cache_position - it's managed by the generation loop
            # and updating it here can cause index out of bounds errors

            # Update causal mask
            if causal_mask is not None:
                if causal_mask.ndim == 2:
                    causal_mask = causal_mask[:, keep_indices]
                elif causal_mask.ndim == 4:
                    causal_mask = causal_mask[:, :, keep_indices, :][:, :, :, keep_indices]

            # Update text_image_mask
            if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
                self.text_image_mask = self.text_image_mask[:, keep_indices]

            logger.info(f"VisionTrim: Selected {dominant_tokens.shape[1]} dominant vision tokens from {vision_tokens.shape[1]} (budget={budget}), new seq_length={seq_length}")

        self._visiontrim_applied = True

    # ===== TGVC: Decoding stage - Merge remaining tokens =====
    # Apply TGVC during generation (not prefill)
    if not is_prefill_stage and tgvc_enabled and hasattr(self, '_tgvc_enabled') and self._tgvc_enabled:
        if hasattr(self, '_tgvc_remaining_tokens') and self._tgvc_remaining_tokens is not None:
            if hasattr(self, 'text_image_mask') and self.text_image_mask is not None:
                text_image_mask = self.text_image_mask[0] if self.text_image_mask.dim() > 1 else self.text_image_mask
                current_text_indices = torch.where(text_image_mask == True)[0]
                current_vision_indices = torch.where(text_image_mask == False)[0]

                if len(current_vision_indices) > 0 and len(current_text_indices) > 0:
                    # Extract selected vision tokens from current hidden_states
                    selected_vision_tokens = hidden_states[:, current_vision_indices, :]  # [B, k, D]

                    # Extract text context
                    text_context = hidden_states[:, current_text_indices, :]  # [B, N_text, D]

                    # Get remaining tokens from cache
                    remaining_tokens = self._tgvc_remaining_tokens
                    if not isinstance(remaining_tokens, torch.Tensor):
                        remaining_tokens = remaining_tokens[0]  # First batch

                    # BUG FIX: Ensure device consistency (like PruneSID)
                    remaining_tokens = remaining_tokens.to(selected_vision_tokens.device)

                    # Add batch dimension if needed
                    if remaining_tokens.dim() == 2:
                        remaining_tokens = remaining_tokens.unsqueeze(0)  # [1, N_remaining, D]

                    # Apply TGVC merging
                    enhanced_vision_tokens = self._visiontrim_tgvc.merge_tokens(
                        selected_vision_tokens,  # [B, k, D]
                        remaining_tokens,       # [B, N_remaining, D]
                        text_context            # [B, N_text, D]
                    )  # [B, k, D]

                    # Update hidden_states with enhanced vision tokens
                    hidden_states[:, current_vision_indices, :] = enhanced_vision_tokens

                    # Log occasionally (not every step to avoid spam)
                    if not hasattr(self, '_tgvc_step_count'):
                        self._tgvc_step_count = 0
                    self._tgvc_step_count += 1
                    if self._tgvc_step_count % 20 == 0:
                        logger.info(f"VisionTrim TGVC: Applied at step {self._tgvc_step_count}, merged {remaining_tokens.shape[1]} remaining tokens into {selected_vision_tokens.shape[1]} selected tokens")
    # ===== End TGVC decoding stage =====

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

    # Reset DVTS and TGVC flags for next forward pass
    if hasattr(self, '_visiontrim_applied'):
        delattr(self, '_visiontrim_applied')

    # Reset TGVC state at end of generation
    if not is_prefill_stage:
        # Check if generation is complete (heuristic: no more past_key_values or cache is full)
        # Reset for next sample
        if hasattr(self, '_tgvc_enabled'):
            delattr(self, '_tgvc_enabled')
        if hasattr(self, '_tgvc_remaining_tokens'):
            delattr(self, '_tgvc_remaining_tokens')
        if hasattr(self, '_tgvc_step_count'):
            delattr(self, '_tgvc_step_count')

    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
