"""
Dataset utilities for both training stages:
  - Stage 1 (Pretraining): random contiguous chunks from a raw token stream (.bin).
  - Stage 2 (SFT / Chat): conversational JSONL examples where loss is ONLY computed
    on `<|assistant|> ... <|end|>` tokens (user prompts are masked with -100!).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import LoloTokenizer


class PretrainDataset(Dataset):
    """Memory-efficient random window dataset over a uint16 token array."""

    def __init__(self, tokens: np.ndarray, block_size: int) -> None:
        self.tokens = tokens
        self.block_size = block_size
        self.num_windows = max(0, len(tokens) - block_size - 1)

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[idx : idx + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class ChatSFTDataset(Dataset):
    """
    Supervised Fine-Tuning dataset for Lolo chat conversations.

    Each line in the JSONL file has the format:
      {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

    Key trick:
      We set `target = -100` for all system/user/padding tokens so cross-entropy loss
      trains Lolo ONLY to predict her own helpful replies!
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: LoloTokenizer,
        block_size: int,
    ) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.pad_id = tokenizer.pad_id
        self.block_size = block_size
        self.stats = {
            "total_lines": 0,
            "loaded": 0,
            "truncated_system": 0,
            "truncated_other": 0,
            "skipped": 0,
        }

        max_len = block_size + 1
        lines = Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            self.stats["total_lines"] += 1
            record = json.loads(line)
            messages: List[Dict[str, str]] = record["messages"]

            # Build per-role segments so we can preserve user+assistant turns
            # and trim the system/RAG context first if the total exceeds max_len!
            system_segs: List[Tuple[List[int], List[int]]] = []
            dialog_segs: List[Tuple[List[int], List[int]]] = []

            for msg in messages:
                role = msg["role"].strip().lower()
                content = msg["content"].strip()
                content_ids = tokenizer.encode(content, allow_special=False)

                if role == "system":
                    segment = [tokenizer.system_id] + content_ids + [tokenizer.end_id]
                    mask = [0] * len(segment)
                    system_segs.append((segment, mask))
                elif role == "user":
                    segment = [tokenizer.user_id] + content_ids + [tokenizer.end_id]
                    mask = [0] * len(segment)
                    dialog_segs.append((segment, mask))
                elif role == "assistant":
                    # Predict content + <|end|> token so Lolo learns WHEN to stop talking!
                    segment = [tokenizer.assistant_id] + content_ids + [tokenizer.end_id]
                    mask = [0] + [1] * (len(content_ids) + 1)
                    dialog_segs.append((segment, mask))

            dialog_ids = [tid for seg, _ in dialog_segs for tid in seg]
            dialog_mask = [m for _, msk in dialog_segs for m in msk]
            if sum(dialog_mask) == 0:
                self.stats["skipped"] += 1
                continue

            sys_ids = [tid for seg, _ in system_segs for tid in seg]
            sys_mask = [m for _, msk in system_segs for m in msk]

            # Reserve room for <|bos|> + dialog (user + assistant reply!)
            budget_for_sys = max_len - 1 - len(dialog_ids)
            if budget_for_sys < len(sys_ids):
                self.stats["truncated_system"] += 1
                if budget_for_sys >= 3:
                    # Keep <|system|> prefix and <|end|> suffix intact
                    inner_budget = budget_for_sys - 2
                    sys_ids = [tokenizer.system_id] + sys_ids[1 : 1 + inner_budget] + [tokenizer.end_id]
                    sys_mask = [0] * len(sys_ids)
                else:
                    sys_ids = []
                    sys_mask = []

            full_ids = [tokenizer.bos_id] + sys_ids + dialog_ids
            full_mask = [0] + sys_mask + dialog_mask

            # Only if dialog itself exceeds max_len, keep the assistant tail rather than dropping it!
            if len(full_ids) > max_len:
                self.stats["truncated_other"] += 1
                # Always keep <|bos|> at index 0 and the latest max_len - 1 tokens
                full_ids = [tokenizer.bos_id] + full_ids[-(max_len - 1) :]
                full_mask = [0] + full_mask[-(max_len - 1) :]

            input_ids = full_ids[:-1]
            target_ids = [
                tok if m == 1 else -100
                for tok, m in zip(full_ids[1:], full_mask[1:])
            ]

            if len(input_ids) < 2 or all(t == -100 for t in target_ids):
                self.stats["skipped"] += 1
                continue

            self.samples.append((input_ids, target_ids))
            self.stats["loaded"] += 1

        if (
            self.stats["truncated_system"]
            or self.stats["truncated_other"]
            or self.stats["skipped"]
        ):
            print(
                f"[ChatSFTDataset] loaded={self.stats['loaded']} | "
                f"truncated_system={self.stats['truncated_system']} | "
                f"truncated_dialog={self.stats['truncated_other']} | "
                f"skipped={self.stats['skipped']}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inp, tgt = self.samples[idx]
        pad_len = self.block_size - len(inp)
        if pad_len > 0:
            inp = inp + [self.pad_id] * pad_len
            tgt = tgt + [-100] * pad_len
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )
