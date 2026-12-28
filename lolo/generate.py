"""
Autoregressive text generation for Lolo with KV-cache, temperature, top-k,
top-p (nucleus sampling), and repetition penalty.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

import torch

from .model import LoloTransformer
from .tokenizer import LoloTokenizer


DEFAULT_SYSTEM_PROMPT = (
    "You are Lolo, Labony Sur's playful, loyal mini AI assistant built from scratch."
)


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.12,
) -> int:
    logits = logits.float().clone()
    # pad, unk, bos, eos, system, user, assistant are never valid reply tokens
    logits[:7] = float("-inf")

    # Repetition penalty: gently discourages looping phrases in small LLMs
    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        top_vals, _ = torch.topk(logits, k)
        logits[logits < top_vals[-1]] = float("-inf")

    probs = torch.softmax(logits, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum - sorted_probs > top_p
        sorted_probs[remove] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum()
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx[sampled].item())

    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_reply_stream(
    model: LoloTransformer,
    tokenizer: LoloTokenizer,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.12,
    device: Optional[torch.device] = None,
) -> Iterator[str]:
    """Yield reply text chunks as Lolo generates them token-by-token."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    prompt_text = tokenizer.format_chat(messages, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_text, allow_special=True)

    # Keep the tail if conversation exceeds context window
    max_prompt = max(16, model.cfg.block_size - max_new_tokens // 2)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _, kv_caches = model(idx, kv_caches=None, start_pos=0)
    next_logits = logits[0, -1, :]

    stop_ids = {tokenizer.eos_id, tokenizer.end_id}
    generated: List[int] = []
    pos = len(prompt_ids)
    prev_text = ""

    for _ in range(max_new_tokens):
        if pos >= model.cfg.block_size * 2:
            break
        next_id = _sample_next_token(
            next_logits,
            generated,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if next_id in stop_ids:
            break
        generated.append(next_id)

        # Decode full sequence so multi-byte UTF-8 (Bangla / emoji) never splits mid-character
        full_text = tokenizer.decode(generated, skip_special=True)
        delta = full_text[len(prev_text) :]
        if delta and "\ufffd" not in delta:
            yield delta
            prev_text = full_text

        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, _, kv_caches = model(next_tensor, kv_caches=kv_caches, start_pos=pos)
        next_logits = logits[0, -1, :]
        pos += 1


def generate_reply(
    model: LoloTransformer,
    tokenizer: LoloTokenizer,
    messages: List[Dict[str, str]],
    **kwargs,
) -> str:
    """Convenience wrapper returning the full generated reply string."""
    return "".join(generate_reply_stream(model, tokenizer, messages, **kwargs)).strip()
