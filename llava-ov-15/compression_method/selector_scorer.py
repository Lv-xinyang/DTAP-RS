import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TransformerScorer(nn.Module):
    """
    Visual-only token importance scorer using self-attention.
    Initializes with near-zero weights to minimally interfere with original attention.
    """
    def __init__(self, in_features: int, hidden_dim: int = 1792, init_scale: float = 0.0001):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim

        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Visual tokens [B, N, D]
        Returns:
            Importance scores [B, N]
        """
        k = self.k_proj(x)
        q = self.q_proj(x)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        scores = attn_weights.mean(dim=-1)
        return scores


class TextAwareScorer(nn.Module):
    """
    Hybrid scorer combining visual self-attention with text-guided selection.

    Visual branch: Trainable self-attention (same as TransformerScorer)
    Text branch: Cross-attention with aggregated text features
    Fusion: Zero-initialized gated fusion for stable training

    Gate behavior:
        gate=0.0 → tanh(0)=0.0 → 0% text contribution (start)
        gate=1.0 → tanh(1.0)=0.76 → 76% text contribution
        gate=2.0 → tanh(2.0)=0.96 → 96% text contribution

    Note: LLaVA-OV uses both max and mean pooling for text aggregation.
    """
    def __init__(
        self,
        in_features: int,
        text_hidden_dim: int,
        hidden_dim: int = 1792,
        init_scale: float = 0.0001
    ):
        super().__init__()
        self.in_features = in_features
        self.text_hidden_dim = text_hidden_dim
        self.hidden_dim = hidden_dim

        # Visual branch projections
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        # Text projection
        self.text_proj = nn.Linear(text_hidden_dim, hidden_dim)

        # Zero-initialized gate for stable training
        self.text_gate = nn.Parameter(torch.tensor(0.0))

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

        nn.init.normal_(self.text_proj.weight, std=scale)
        nn.init.zeros_(self.text_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        text_embeds: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Visual tokens [B, N, D_v]
            text_embeds: Text embeddings [B, L, D_t] (optional)

        Returns:
            Importance scores [B, N]
        """
        # Visual score: self-attention
        k = self.k_proj(x)
        q = self.q_proj(x)
        visual_attn = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        visual_score = visual_attn.mean(dim=-1)

        if text_embeds is None:
            return visual_score

        # Text score: cross-attention with aggregated text
        t_proj = self.text_proj(text_embeds)

        # Combine max and mean pooling for robustness
        t_summary_max = t_proj.max(dim=1, keepdim=True).values
        t_summary_mean = t_proj.mean(dim=1, keepdim=True)
        t_summary = (t_summary_max + t_summary_mean) / 2.0

        text_relevance_attn = torch.matmul(q, t_summary.transpose(-2, -1))
        text_score = text_relevance_attn.squeeze(-1)

        # Gated fusion
        gate_value = torch.tanh(self.text_gate)
        final_score = visual_score + gate_value * text_score

        return final_score


if __name__ == '__main__':
    print("Testing TransformerScorer:")
    model = TransformerScorer(in_features=3584)
    x = torch.randn(1, 220, 3584)
    y = model(x)
    print(y.shape)
    print(y)

    print("\nTesting TextAwareScorer:")
    text_model = TextAwareScorer(in_features=3584, text_hidden_dim=5120)
    x = torch.randn(2, 220, 3584)
    text_embeds = torch.randn(2, 50, 5120)

    y_with_text = text_model(x, text_embeds)
    print("With text guidance:", y_with_text.shape, y_with_text)

    y_no_text = text_model(x, None)
    print("Without text guidance:", y_no_text.shape, y_no_text)

    print(f"Initial gate value: {text_model.text_gate.item():.6f}")
