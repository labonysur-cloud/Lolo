"""
Model and training configuration presets for Lolo Mini-LLM.

Educational note:
  - n_embd (d_model): width of the residual stream (how rich each token vector is).
  - n_layer: number of Transformer blocks stacked vertically.
  - n_head: number of query attention heads (head_dim = n_embd // n_head).
  - n_kv_head: number of key/value heads (supports Grouped-Query Attention, GQA,
               which shrinks memory while keeping quality high).
  - block_size: maximum context window length in tokens.
  - vocab_size: number of tokens in our scratch-trained BPE tokenizer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict


# Special tokens reserved at the very beginning of our tokenizer vocabulary.
SPECIAL_TOKENS = [
    "<|pad|>",        # 0: padding token for batching
    "<|unk|>",        # 1: reserved unknown fallback (byte-level BPE rarely needs it)
    "<|bos|>",        # 2: beginning of sequence
    "<|eos|>",        # 3: end of sequence / stop generating
    "<|system|>",     # 4: start of system instructions
    "<|user|>",       # 5: start of user turn
    "<|assistant|>",  # 6: start of Lolo's reply
    "<|end|>",        # 7: end of a chat turn
]


@dataclass
class LoloConfig:
    """Hyperparameters for the decoder-only Lolo Transformer."""

    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2
    n_embd: int = 384
    ffn_hidden_dim: int = 0   # 0 => auto compute SwiGLU hidden dim (~8/3 * n_embd, multiple of 64)
    dropout: float = 0.1
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.ffn_hidden_dim == 0:
            # Standard LLaMA-style SwiGLU width: round (8/3 * n_embd) up to multiple of 64
            raw = int(self.n_embd * 8 / 3)
            self.ffn_hidden_dim = ((raw + 63) // 64) * 64

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def estimate_params(self) -> int:
        """Analytic parameter count (matches PyTorch model.count_parameters())."""
        emb = self.vocab_size * self.n_embd
        attn_per_layer = (
            self.n_embd * (self.n_head * self.head_dim)       # W_q
            + self.n_embd * (self.n_kv_head * self.head_dim)  # W_k
            + self.n_embd * (self.n_kv_head * self.head_dim)  # W_v
            + (self.n_head * self.head_dim) * self.n_embd     # W_o
        )
        ffn_per_layer = 3 * self.n_embd * self.ffn_hidden_dim  # gate, up, down
        norm_per_layer = 2 * self.n_embd
        final_norm = self.n_embd
        lm_head = 0 if self.tie_weights else self.vocab_size * self.n_embd
        return emb + self.n_layer * (attn_per_layer + ffn_per_layer + norm_per_layer) + final_norm + lm_head

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "LoloConfig":
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LoloConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# Presets tuned for free Kaggle GPUs (T4 16GB / P100 16GB) and local CPU learning
PRESETS: Dict[str, LoloConfig] = {
    # Ultra-fast CPU smoke test (~0.8M params) — verifies pipeline in seconds
    "toy": LoloConfig(
        vocab_size=1024,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=128,
        dropout=0.1,
    ),
    # Sweet spot for Kaggle T4 & optional browser inference (~10.7M params)
    "mini": LoloConfig(
        vocab_size=4096,
        block_size=512,
        n_layer=6,
        n_head=6,
        n_kv_head=2,
        n_embd=384,
        dropout=0.1,
    ),
    # Stronger chat model for Kaggle T4/P100 (~27M params)
    "small": LoloConfig(
        vocab_size=8192,
        block_size=512,
        n_layer=8,
        n_head=8,
        n_kv_head=4,
        n_embd=512,
        dropout=0.1,
    ),
}
