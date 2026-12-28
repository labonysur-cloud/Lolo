"""
Lolo Mini-Transformer — Modern Decoder-Only Architecture Written From Scratch.

Every building block is implemented cleanly in pure PyTorch with zero external
model libraries (no Hugging Face, no pretrained weights):

  1. RMSNorm (Root Mean Square Layer Normalization)
     - Simpler & faster than LayerNorm; used in Llama 2/3, Gemma, Mistral.
  2. RoPE (Rotary Positional Embeddings)
     - Rotates Query and Key vectors in 2D planes so attention naturally sees
       *relative* distance between tokens!
  3. Grouped-Query Causal Self-Attention (GQA)
     - Multiple query heads share fewer key/value heads, cutting memory & speeding
       up inference while keeping full expressive power.
     - Supports an optional KV-cache for blazing fast token-by-token chat.
  4. SwiGLU Feed-Forward Network
     - Gated linear unit (SiLU(x W_gate) * (x W_up)) W_down — noticeably stronger
       than classic ReLU/GELU MLPs at small parameter counts.
  5. Weight Tying
     - Token embedding table and final output projection share weights, saving
       millions of parameters in a mini LLM.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoloConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).type_as(x) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine & sine tables for Rotary Positional Embeddings (RoPE)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, freqs)  # (seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Rotate pairs of features in Q or K using precomputed RoPE cos/sin tables.
    x shape: (B, n_head, T, head_dim)
    cos/sin shape: (T, head_dim // 2)
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE and optional KV-cache."""

    def __init__(self, cfg: LoloConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_head // self.n_kv_head

        self.w_q = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=False)
        self.w_k = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.w_o = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Register causal mask buffer for clarity & compatibility
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        q = self.w_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Inject relative positional information via RoPE
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Append to KV-cache during autoregressive generation
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        # Repeat KV heads to match Q heads for GQA
        if self.n_rep > 1:
            k_rep = k.repeat_interleave(self.n_rep, dim=1)
            v_rep = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k, v

        # Use Flash/SDPA when available for fast Kaggle GPU training
        if kv_cache is None and hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
            if T > 1:
                total_len = k_rep.shape[2]
                mask = self.causal_mask[total_len - T : total_len, :total_len]
                scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).type_as(q)
            attn = self.attn_dropout(attn)
            y = torch.matmul(attn, v_rep)

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.resid_dropout(self.w_o(y)), new_cache


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: LoloConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.n_embd, cfg.ffn_hidden_dim, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, cfg.ffn_hidden_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden_dim, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Block: Attention + SwiGLU with residual connections."""

    def __init__(self, cfg: LoloConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class LoloTransformer(nn.Module):
    """Complete Decoder-Only Language Model built 100% from scratch."""

    def __init__(self, cfg: LoloConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.block_size * 2, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize weights carefully (GPT-2 / Llama scaled residual init)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("w_o.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        _, T = idx.shape
        end_pos = start_pos + T
        if end_pos > self.rope_cos.shape[0]:
            raise ValueError(
                f"Sequence length {end_pos} exceeds precomputed RoPE cache {self.rope_cos.shape[0]}"
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = self.emb_dropout(self.tok_emb(idx))
        new_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = block(x, cos, sin, kv_cache=layer_cache)
            new_caches.append(new_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross-entropy ignores targets == -100 (used for padding & user prompts in SFT!)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss, new_caches
