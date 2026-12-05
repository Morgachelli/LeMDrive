"""Token sampling: greedy / temperature / top-k / top-p."""
from __future__ import annotations

import torch


def sample(logits: torch.Tensor, cfg) -> int:
    """logits: [vocab] (last position). Returns next token id."""
    if cfg.temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / cfg.temperature

    # top-k
    if cfg.top_k > 0:
        k = min(cfg.top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k)
        probs = torch.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, 1)
        return int(idx[choice].item())

    # top-p (nucleus)
    if cfg.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum - probs > cfg.top_p
        sorted_logits[mask] = -float("inf")
        probs = torch.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, 1)
        return int(sorted_idx[choice].item())

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())