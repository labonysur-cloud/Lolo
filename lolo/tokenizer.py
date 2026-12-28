"""
Byte-Level BPE (Byte Pair Encoding) Tokenizer — 100% From Scratch in Pure Python.

How it works (just like GPT-2 / Llama, simplified so you can read every line!):
  1. Reserve IDs 0..7 for special chat tokens (<|pad|>, <|user|>, <|assistant|>, etc.).
  2. Start the base vocabulary with all 256 possible raw UTF-8 bytes (IDs 8..263).
     Because it works on UTF-8 bytes, it can encode English, emojis, code, AND
     Bangla (বাংলা) with ZERO <unk> errors!
  3. Split training text into chunks (words, punctuation, whitespace) with a regex
     so merges never cross unrelated boundaries (e.g., never merge "cat." into one token
     if we want punctuation clean).
  4. Repeatedly count adjacent token pairs and merge the single most frequent pair
     into a brand new token ID until we reach `vocab_size`.
  5. Save the learned `merges` list as plain JSON. Encoding replays those merges
     in priority order; decoding simply concatenates the bytes and decodes UTF-8!
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from .config import SPECIAL_TOKENS


# Regex pre-tokenizer: splits contractions, words (including Unicode/Bangla letters),
# digits, punctuation, and whitespace cleanly.
PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


def _get_pair_stats(word_freqs: Dict[Tuple[int, ...], int]) -> Counter:
    """Count adjacent token pairs weighted by how often each chunk appears."""
    stats: Counter = Counter()
    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue
        for i in range(len(word) - 1):
            stats[(word[i], word[i + 1])] += freq
    return stats


def _merge_pair_in_word(word: Tuple[int, ...], pair: Tuple[int, int], new_id: int) -> Tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair` inside `word` with `new_id`."""
    p0, p1 = pair
    out: List[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == p0 and word[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class LoloTokenizer:
    """Pure-Python Byte-Level BPE Tokenizer with chat-template helpers."""

    def __init__(self, special_tokens: Optional[List[str]] = None) -> None:
        self.special_tokens: List[str] = list(special_tokens or SPECIAL_TOKENS)
        self.special_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special: Dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
        self.byte_offset: int = len(self.special_tokens)

        # Maps merged pair (a, b) -> new token id
        self.merges: Dict[Tuple[int, int], int] = {}
        self._cache: Dict[str, List[int]] = {}
        # Maps token id -> raw bytes (for decoding)
        self.vocab: Dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self._special_regex = re.compile(
            "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def system_id(self) -> int:
        return self.special_to_id["<|system|>"]

    @property
    def user_id(self) -> int:
        return self.special_to_id["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return self.special_to_id["<|assistant|>"]

    @property
    def end_id(self) -> int:
        return self.special_to_id["<|end|>"]

    def train(
        self,
        texts: List[str],
        vocab_size: int = 4096,
        min_pair_freq: int = 2,
        verbose: bool = True,
    ) -> None:
        """Train BPE merge rules from scratch on a list of raw strings."""
        min_vocab = self.byte_offset + 256
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be at least {min_vocab} (got {vocab_size})")

        num_merges = vocab_size - min_vocab
        if verbose:
            print(f"[Tokenizer] Pre-tokenizing {len(texts):,} texts...")

        # Count unique pre-tokenized chunks for fast training
        chunk_counts: Counter = Counter()
        for text in texts:
            if not text:
                continue
            for chunk in PRETOKEN_PATTERN.findall(text):
                chunk_counts[chunk] += 1

        word_freqs: Dict[Tuple[int, ...], int] = {
            tuple(b + self.byte_offset for b in chunk.encode("utf-8")): freq
            for chunk, freq in chunk_counts.items()
        }

        if verbose:
            print(f"[Tokenizer] {len(word_freqs):,} unique chunks. Learning up to {num_merges:,} merges...")

        self.merges = {}
        self._cache = {}
        self.vocab = {self.byte_offset + b: bytes([b]) for b in range(256)}

        for step in range(num_merges):
            stats = _get_pair_stats(word_freqs)
            if not stats:
                break
            best_pair, best_freq = stats.most_common(1)[0]
            if best_freq < min_pair_freq:
                if verbose:
                    print(f"[Tokenizer] Stopped early at step {step}: max pair freq {best_freq} < {min_pair_freq}")
                break

            new_id = min_vocab + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply the merge to all chunks containing best_pair
            p0, p1 = best_pair
            updated: Dict[Tuple[int, ...], int] = {}
            for word, freq in word_freqs.items():
                if p0 in word and p1 in word:
                    merged = _merge_pair_in_word(word, best_pair, new_id)
                else:
                    merged = word
                updated[merged] = updated.get(merged, 0) + freq
            word_freqs = updated

            if verbose and ((step + 1) % 250 == 0 or step == 0 or step + 1 == num_merges):
                preview = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"  merge {step + 1:>4}/{num_merges} | id={new_id:<4} | "
                    f"freq={best_freq:<6} | token={preview!r}"
                )

        if verbose:
            print(f"[Tokenizer] Done! Final vocab_size = {self.vocab_size:,}")

    def _encode_chunk(self, text: str) -> List[int]:
        if not text:
            return []
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        ids = [b + self.byte_offset for b in text.encode("utf-8")]
        if not self.merges:
            return ids

        while len(ids) >= 2:
            # Find the adjacent pair with the lowest merge rank (earliest learned)
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = list(_merge_pair_in_word(tuple(ids), best_pair, self.merges[best_pair]))
        if len(self._cache) < 500_000:
            self._cache[text] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        """Encode text into a list of integer token IDs."""
        if not text:
            return []

        if not allow_special:
            out: List[int] = []
            for chunk in PRETOKEN_PATTERN.findall(text):
                out.extend(self._encode_chunk(chunk))
            return out

        out = []
        for part in self._special_regex.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                out.append(self.special_to_id[part])
            else:
                for chunk in PRETOKEN_PATTERN.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        """Decode a list of integer token IDs back into UTF-8 text."""
        parts: List[bytes] = []
        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special:
                    parts.append(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.vocab:
                parts.append(self.vocab[tid])
        return b"".join(parts).decode("utf-8", errors="replace")

    def format_chat(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = False,
    ) -> str:
        """Format chat messages into Lolo's structured token template."""
        chunks: List[str] = ["<|bos|>"]
        for msg in messages:
            role = msg["role"].strip().lower()
            content = msg["content"].strip()
            if role == "system":
                chunks.append(f"<|system|>{content}<|end|>")
            elif role == "user":
                chunks.append(f"<|user|>{content}<|end|>")
            elif role == "assistant":
                chunks.append(f"<|assistant|>{content}<|end|>")
        if add_generation_prompt:
            chunks.append("<|assistant|>")
        return "".join(chunks)

    def save(self, path: str | Path) -> None:
        """Save tokenizer merges & metadata as human-readable JSON."""
        data = {
            "type": "lolo_byte_bpe_v1",
            "special_tokens": self.special_tokens,
            "byte_offset": self.byte_offset,
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LoloTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=data["special_tokens"])
        tok.byte_offset = data["byte_offset"]
        tok.merges = {}
        tok.vocab = {tok.byte_offset + b: bytes([b]) for b in range(256)}
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok
