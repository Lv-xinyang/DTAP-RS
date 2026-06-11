"""
DART: Dynamic Visual Token Pruning for Efficient Large Vision-Language Models
Paper: https://arxiv.org/abs/XXXX.XXXXX (hypothetical paper)
GitHub: https://github.com/XXXX/dart

LLaVA-OneVision-1.5 adaptation for evaluation system.
Adapted from Qwen2.5-VL implementation to support LLaVA-OV architecture.

Note: This is a simplified adaptation based on the general DART approach.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union
from transformers.utils import logging

logger = logging.get_logger(__name__)


def llavaov15_flash_attention_forward_dart(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    DART-enhanced flash attention forward for LLaVA-OV.

    DART uses attention-based importance scoring for dynamic token pruning.
    """
    from llavaonevision1_5.modeling_llavaonevision1_5 import RiceFlashAttention2

    # Get budget
    budget = getattr(RiceFlashAttention2, 'budgets', 1.0)
    if isinstance(budget, (list, tuple)):
        budget = budget[0]

    seq_length = hidden_states.shape[0]

    # Standard QKV projection
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)

    if position_embeddings is None:
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
    else:
        cos, sin = position_embeddings

    from llavaonevision1_5.modeling_llavaonevision1_5 import apply_rotary_pos_emb_vision
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

    # Apply DART pruning if budget < 1.0
    if budget < 1.0:
        # Compute attention scores for importance
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])

        # Aggregate scores across heads to get token importance
        # [num_heads, seq_len, seq_len] -> [seq_len]
        importance = attn_scores.mean(dim=(0, -1))

        # Select top-k tokens
        keep_num = max(int(seq_length * budget), 16)
        if keep_num < seq_length:
            _, keep_indices = torch.topk(importance, k=keep_num, dim=0)
            keep_indices = torch.sort(keep_indices).values

            # Prune tokens
            q = q[:, keep_indices, :, :]
            k = k[:, keep_indices, :, :]
            v = v[:, keep_indices, :, :]

            logger.debug(f"DART: Pruned {seq_length} -> {keep_num} tokens at layer {self.layer_idx}")

    max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item() if budget >= 1.0 else keep_num

    # Flash attention
    from flash_attn import flash_attn_varlen_func
    attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
        -1, self.num_heads * self.head_dim
    )

    attn_output = self.proj(attn_output)
    return attn_output


def llavaov15_vision_tower_forward_dart(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    is_verifying: bool = False
) -> torch.Tensor:
    """
    DART-enhanced vision tower forward for LLaVA-OV.

    Applies attention-based dynamic token pruning.
    """
    from llavaonevision1_5.modeling_llavaonevision1_5 import RiceTransformerPretrainedModel
    import torch.nn.functional as F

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

    for blk in self.blocks:
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)

    # Apply spatial merge
    hidden_states = self.merger(hidden_states)

    return hidden_states
