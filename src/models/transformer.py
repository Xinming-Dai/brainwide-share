import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

ACT2FN = {
    "softsign": nn.Softsign(),
    "relu": nn.ReLU(),
    "gelu": nn.GELU(),
    "silu": nn.SiLU(),
    "tanh": nn.Tanh(),
}


class RotaryEmbedding(nn.Module):
    """Standard half-rotation RoPE (GPT-NeoX style).

    Precomputes ``inv_freq`` for a given ``head_dim`` and returns ``(cos, sin)``
    for an arbitrary 1-D position tensor — no per-position params, so length
    extrapolation is just a matter of feeding larger position indices.
    """

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires even head_dim"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``positions: (N,)`` -> ``(cos, sin)`` each ``(N, head_dim)``."""
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)   # (N, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)                                # (N, head_dim)
        return emb.cos(), emb.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate ``x: (B, H, N, D)`` using ``cos, sin: (N, D)``."""
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


def sinusoidal_time_pe(positions: Tensor, dim: int, base: float = 10000.0) -> Tensor:
    """Standard sinusoidal positional encoding (no params, no max-length cap).

    ``positions: (T,) -> (T, dim)``.  Frequencies log-spaced from 1 to 1/base,
    concatenated as ``[sin | cos]``.  Pairs with RoPE: RoPE gives attention a
    relative-distance signal, this adds an explicit absolute-time vector to the
    residual stream so consumers like the per-region detokenizer see time
    directly without having to derive it from attention.
    """
    half = dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(half, device=positions.device, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)         # (T, half)
    pe = torch.cat([angles.sin(), angles.cos()], dim=-1)                     # (T, 2*half)
    if dim % 2 == 1:
        pe = torch.cat([pe, torch.zeros(pe.size(0), 1, device=pe.device, dtype=pe.dtype)], dim=-1)
    return pe


class MLP(nn.Module):
    def __init__(self, hidden_size, inter_size, act, use_bias, dropout):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=use_bias)
        self.act = ACT2FN[act]
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=use_bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(self.act(self.up_proj(x))))


class Attention(nn.Module):
    def __init__(self, hidden_size, n_heads, use_bias, dropout):
        super().__init__()
        assert hidden_size % n_heads == 0, "Hidden dim must be a multiple of n_heads"
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.attn_dropout = dropout
        self.dropout = nn.Dropout(dropout)

        self.query = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.key = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.value = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=use_bias)

        torch.backends.cuda.enable_flash_sdp(True)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        B, T, _ = x.size()
        if mask is not None:
            mask = mask.bool()
        q = self.query(x).view(B, T, self.n_heads, self.head_size).transpose(1, 2)
        k = self.key(x).view(B, T, self.n_heads, self.head_size).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_heads, self.head_size).transpose(1, 2)
        if rope is not None:
            cos, sin = rope                                                     # each (T, head_size)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=(self.attn_dropout if self.training else 0.0),
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        return self.out_proj(self.dropout(out))


class TransformerBlock(nn.Module):
    """Pre-LN decoder block: self-attention + MLP, with optional fixup init."""

    def __init__(
        self,
        hidden_size: int,
        inter_size: int,
        n_layers: int,
        dropout: float,
        act: str,
        mlp_bias: bool,
        attention_bias: bool,
        n_heads: int,
        fixup_init: bool = True,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.attn = Attention(hidden_size, n_heads, attention_bias, dropout)
        self.mlp = MLP(hidden_size, inter_size, act, mlp_bias, dropout)
        if fixup_init:
            self._fixup_init(n_layers)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        x = x + self.attn(self.ln1(x), mask=mask, rope=rope)
        x = x + self.mlp(self.ln2(x))
        return x

    def _fixup_init(self, n_layers: int):
        scale = 0.67 * (n_layers ** -0.25)
        for name, p in self.named_parameters():
            if name.endswith("_proj.weight"):
                p.data.mul_(scale)
            elif name.endswith("value.weight"):
                p.data.mul_(scale * (2 ** 0.5))
