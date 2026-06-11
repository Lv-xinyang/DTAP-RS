import os
from typing import Dict, List, Optional, Sequence

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_attn.flash_attn_interface import flash_attn_varlen_func
from torch.utils.data import DataLoader, Sampler
from transformers import Trainer
from transformers.cache_utils import Cache
# transformers.models.qwen2_5_vl.modeling_qwen2_5_vl
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
    Qwen2_5_VLModel,
)
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VisionTransformerPretrainedModel,
    Qwen2VLModel,
)
from transformers.trainer import (
    ALL_LAYERNORM_LAYERS,
    get_parameter_names,
    has_length,
    is_sagemaker_mp_enabled,
)
from transformers.trainer_utils import seed_worker


def _flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor,
    query_length: int,
    is_causal: bool,
    dropout: float = 0.0,
    position_ids: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    sliding_window: Optional[int] = None,
    use_top_left_mask: bool = False,
    softcap: Optional[float] = None,
    deterministic: bool = None,
    cu_seq_lens_q: Optional[torch.LongTensor] = None,
    cu_seq_lens_k: Optional[torch.LongTensor] = None,
    max_length_q: Optional[int] = None,
    max_length_k: Optional[int] = None,
    target_dtype: Optional[torch.dtype] = None,
    **kwargs,
):
    """
    Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
    first unpad the input, then computes the attention scores and pad the final attention scores.

    Args:
        query_states (`torch.Tensor`):
            Input query states to be passed to Flash Attention API
        key_states (`torch.Tensor`):
            Input key states to be passed to Flash Attention API
        value_states (`torch.Tensor`):
            Input value states to be passed to Flash Attention API
        attention_mask (`torch.Tensor`):
            The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
            position of padding tokens and 1 for the position of non-padding tokens.
        dropout (`float`):
            Attention dropout
        softmax_scale (`float`, *optional*):
            The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        use_top_left_mask (`bool`, defaults to `False`):
            flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference.
        softcap (`float`, *optional*):
            Softcap for the attention logits, used e.g. in gemma2.
        deterministic (`bool`, *optional*):
            Determines if the deterministic option introduced in flash_attn>=2.4.1 is enabled.
    """
    assert query_states.size(0) == key_states.size(0) == value_states.size(0) == 1
    query_states = query_states.squeeze(0)
    key_states = key_states.squeeze(0)
    value_states = value_states.squeeze(0)
    cu_seqlens = attention_mask

    with torch.no_grad():
        max_seqlen = max(
            [
                cu_seqlens[idx + 1] - cu_seqlens[idx]
                for idx in range(cu_seqlens.size(0) - 1)
            ]
        ).item()

    if not use_top_left_mask:
        causal = is_causal
    else:
        causal = is_causal and query_length != 1

    # Assuming 4D tensors, key_states.shape[1] is the key/value sequence length (source length).
    flash_kwargs = {}

    if softcap is not None:
        flash_kwargs["softcap"] = softcap

    attn_output = flash_attn_varlen_func(
        query_states,
        key_states,
        value_states,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        dropout_p=dropout,
        softmax_scale=softmax_scale,
        causal=causal,
        **flash_kwargs,
    )

    attn_output = attn_output.unsqueeze(0)
    query_states = query_states.unsqueeze(0)
    key_states = key_states.unsqueeze(0)
    value_states = value_states.unsqueeze(0)

    return attn_output


def _update_causal_mask(
    self,
    attention_mask: torch.Tensor,
    input_tensor: torch.Tensor,
    cache_position: torch.Tensor,
    past_key_values: Cache,
    output_attentions: bool,
):
    return attention_mask


def replace_qwen2_vl_attention_class():
    import transformers
    import transformers.modeling_flash_attention_utils

    transformers.models.qwen2_vl.modeling_qwen2_vl._flash_attention_forward = (
        _flash_attention_forward
    )
    transformers.models.qwen2_vl.modeling_qwen2_vl.Qwen2VLModel._update_causal_mask = (
        _update_causal_mask
    )
    transformers.models.qwen2_5_vl.modeling_qwen2_5_vl._flash_attention_forward = (
        _flash_attention_forward
    )
    transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLModel._update_causal_mask = (
        _update_causal_mask
    )


def print_trainable_parameters_visual(self) -> None:
    """
    Prints the trainable status of all vision components including attention blocks and merger module.
    Outputs the indices of trainable/non-trainable blocks and the merger module status.
    """
    trainable_blocks = []
    non_trainable_blocks = []

    # Check trainable status of vision attention blocks
    for block_idx, block in enumerate(self.blocks):
        is_trainable = all(param.requires_grad for param in block.parameters())
        if is_trainable:
            trainable_blocks.append(block_idx)
        else:
            non_trainable_blocks.append(block_idx)

    # Check trainable status of merger module
    is_merger_trainable = any(param.requires_grad for param in self.merger.parameters())

    # Print results
    print("Vision Module - Attention Blocks:")
    print(
        f"Trainable Block Indices: {trainable_blocks if trainable_blocks else 'None'}"
    )
    print(
        f"Non-Trainable Block Indices: {non_trainable_blocks if non_trainable_blocks else 'None'}"
    )
    print(f"Merger Module Trainable: {is_merger_trainable}")


def print_trainable_parameters(self) -> None:
    """
    Prints the trainable status of all LLM components including embeddings, layers, and normalization.
    Outputs the indices of trainable/non-trainable layers and other module statuses.
    """
    # Check embed_tokens
    is_embed_trainable = any(
        param.requires_grad for param in self.embed_tokens.parameters()
    )
    print(f"LLM Module - Embed Tokens Trainable: {is_embed_trainable}")

    # Check each decoder layer
    trainable_layers = []
    non_trainable_layers = []

    for layer_idx, layer in enumerate(self.layers):
        is_trainable = any(param.requires_grad for param in layer.parameters())
        if is_trainable:
            trainable_layers.append(layer_idx)
        else:
            non_trainable_layers.append(layer_idx)

    # Print layer status
    print(
        f"LLM Module - Trainable Layer Indices: {trainable_layers if trainable_layers else 'None'}"
    )
    print(
        f"LLM Module - Non-Trainable Layer Indices: {non_trainable_layers if non_trainable_layers else 'None'}"
    )


def create_optimizer(self):

    opt_model = self.model

    if self.optimizer is None:
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.args.mm_projector_lr is not None and self.args.mm_projector_lr != 0:
            projector_parameters = [
                name for name, _ in opt_model.named_parameters() if "merger" in name
            ]
            if self.args.vision_tower_lr is not None and self.args.vision_tower_lr != 0:
                vision_tower_parameters = [
                    name for name, _ in opt_model.named_parameters() if "visual" in name
                ]
                
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n in projector_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
        else:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
            

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
            self.args
        )
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

    return self.optimizer


# Apply monkey patches
Trainer.create_optimizer = create_optimizer

Qwen2VisionTransformerPretrainedModel.print_trainable_parameters = (
    print_trainable_parameters_visual
)
Qwen2VLModel.print_trainable_parameters = print_trainable_parameters
Qwen2_5_VisionTransformerPretrainedModel.print_trainable_parameters = (
    print_trainable_parameters_visual
)
Qwen2_5_VLModel.print_trainable_parameters = print_trainable_parameters


class DistillationTrainer(Trainer):
    """
    Custom Trainer for Semantic Consistency Self-Distillation.

    This trainer implements knowledge distillation where:
    - Teacher: Full visual tokens (force_full_visual=True)
    - Student: Pruned visual tokens (force_full_visual=False)

    The student learns to match both:
    1. Ground Truth labels (Cross Entropy) - ALWAYS PRIMARY
    2. Teacher's output distribution (KL Divergence) - auxiliary signal

    Loss = 1.0 * CE_Loss + beta * T^2 * KL_Divergence

    Using DECOUPLED weights (not mutually exclusive):
    - CE weight is FIXED at 1.0 (Ground Truth is always first priority)
    - KL weight is controlled by beta independently (prevents over-reliance on Teacher)
    """

    def __init__(
        self,
        *args,
        distill_weight: float = 0.2,
        distill_temp: float = 2.0,
        **kwargs
    ):
        """
        Args:
            distill_weight: Weight for KL distillation loss (default: 0.2)
                            Controls the strength of distillation signal independently
                            Actual KL contribution = distill_weight * T^2
                            Recommended: 0.1 (weak) to 0.3 (strong)
            distill_temp: Temperature for softening probability distributions (default: 2.0)
                          Higher values produce softer distributions
        """
        super().__init__(*args, **kwargs)
        self.distill_weight = distill_weight
        self.distill_temp = distill_temp

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute combined loss: CE loss + KL divergence with teacher.

        Args:
            model: The student model (with token pruning)
            inputs: Input batch containing images and text
            return_outputs: Whether to return model outputs

        Returns:
            Combined loss tensor (and optionally model outputs)
        """
        # Check if this batch contains images (only then we do distillation)
        has_images = (
            'pixel_values' in inputs and
            inputs['pixel_values'] is not None and
            any(pv is not None for pv in inputs['pixel_values'])
        )

        if not has_images:
            # Text-only batch: use standard loss
            outputs = model(**inputs, return_dict=True)
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        # ========== Teacher Forward Pass (Full Visual Tokens) ==========
        # Run teacher in no_grad mode to save memory and prevent gradient flow
        with torch.no_grad():
            teacher_outputs = model(
                **inputs,
                force_full_visual=True,  # Teacher sees all visual tokens
                return_dict=True
            )
            teacher_logits = teacher_outputs.logits

        # ========== Student Forward Pass (Pruned Visual Tokens) ==========
        student_outputs = model(
            **inputs,
            force_full_visual=False,  # Student uses token selection
            return_dict=True
        )
        student_logits = student_outputs.logits

        # ========== Compute Losses ==========

        # 1. Task Loss (Cross Entropy with Ground Truth)
        # Use the loss computed by the student model (includes CE + sparsity)
        ce_loss = student_outputs.loss

        # 2. Knowledge Distillation Loss (KL Divergence)
        # Align student's output distribution with teacher's distribution

        # Shift logits for next-token prediction (standard language modeling)
        # Logits shape: [Batch, Seq_Len, Vocab_Size]
        # We shift to align: predict token t+1 using context up to t
        shift_student_logits = student_logits[..., :-1, :].contiguous()
        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()

        # Get labels to create attention mask (ignore padding tokens)
        labels = inputs.get('labels', None)
        if labels is not None:
            # Shift labels similarly
            shift_labels = labels[..., 1:].contiguous()

            # Create mask: 1 for valid tokens, 0 for padding/ignored
            # Usually -100 is used as ignore_index in HuggingFace
            valid_mask = (shift_labels != -100).float()
        else:
            # If no labels, compute over all tokens
            valid_mask = torch.ones(
                shift_student_logits.shape[:2],
                device=shift_student_logits.device
            )

        # Compute KL Divergence with memory-efficient chunking
        # KL(P || Q) where P=teacher (soft target), Q=student (learned)

        # Process in chunks to reduce peak memory usage
        chunk_size = 1024  # Process 1024 tokens at a time
        seq_len = shift_student_logits.shape[1]

        kl_div_total = 0.0
        valid_tokens_total = 0.0

        for start_idx in range(0, seq_len, chunk_size):
            end_idx = min(start_idx + chunk_size, seq_len)

            # Extract chunk
            chunk_student_logits = shift_student_logits[:, start_idx:end_idx, :]  # [B, chunk, V]
            chunk_teacher_logits = shift_teacher_logits[:, start_idx:end_idx, :]
            chunk_valid_mask = valid_mask[:, start_idx:end_idx]  # [B, chunk]

            # Compute log_softmax and softmax for this chunk
            log_prob_student = F.log_softmax(
                chunk_student_logits / self.distill_temp,
                dim=-1
            )
            prob_teacher = F.softmax(
                chunk_teacher_logits / self.distill_temp,
                dim=-1
            )

            # Per-token KL divergence for this chunk
            kl_div = F.kl_div(
                log_prob_student,
                prob_teacher,
                reduction='none'  # Keep shape for masking
            )  # Shape: [Batch, Chunk, Vocab]

            # Sum over vocab dimension and apply valid mask for this chunk
            kl_div = kl_div.sum(dim=-1)  # [Batch, Chunk]
            kl_div_total += (kl_div * chunk_valid_mask).sum()
            valid_tokens_total += chunk_valid_mask.sum()

            # Free memory immediately after use
            del log_prob_student, prob_teacher, kl_div

        # Average over all valid tokens
        kl_div = kl_div_total / valid_tokens_total

        # Scale by temperature squared (standard distillation practice)
        # This accounts for the scaling of gradients when using temperature
        distill_loss = kl_div * (self.distill_temp ** 2)

        # 3. Combine Losses (DECOUPLED WEIGHTS)
        # Total = 1.0 * CE + beta * Distillation
        # CE weight is FIXED at 1.0 to ensure Ground Truth is always primary
        # KL weight is controlled by distill_weight independently
        total_loss = ce_loss + self.distill_weight * distill_loss

        return (total_loss, student_outputs) if return_outputs else total_loss
