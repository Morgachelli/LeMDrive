"""Tokenizer wrapper.

Prefers a real BPE tokenizer (HF `tokenizers`, from a local tokenizer.json or a
hub repo). Falls back to a byte-level tokenizer so the engine can boot for a
smoke test without downloads.
"""
from __future__ import annotations


class ByteTokenizer:
    """Trivial fallback: maps bytes -> ids (NOT a real model tokenizer)."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i & 0xFF for i in ids).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, tok):
        self.tok = tok

    @classmethod
    def from_pretrained(cls, repo: str) -> "HFTokenizer":
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_pretrained(repo))

    @classmethod
    def from_file(cls, path: str) -> "HFTokenizer":
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(path))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


def build_tokenizer(cfg):
    tok_path = getattr(cfg, "tokenizer_path", "") or ""
    tok_repo = getattr(cfg, "tokenizer_repo", "") or ""
    try:
        if tok_path:
            return HFTokenizer.from_file(tok_path)
        if tok_repo:
            return HFTokenizer.from_pretrained(tok_repo)
    except Exception:
        pass
    return ByteTokenizer()