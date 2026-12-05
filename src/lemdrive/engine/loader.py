"""Own GGUF loader (no llama.cpp) with LAZY, memory-mapped access.

Quantized tensors stay on disk (numpy memmap). A tensor is dequantized to f16
only on demand and kept in a bounded LRU cache. This lets a 14 GB MoE model run
on 16 GB RAM: hot experts are cached, cold experts are streamed from disk.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch


@dataclass
class ModelConfig:
    arch: str = "llama"
    n_layers: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    ffn_size: int = 0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    is_moe: bool = False
    n_expert: int = 0
    n_expert_used: int = 0
    moe_ffn_size: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def total_layers(self) -> int:
        return self.n_layers


def _gi(g, key, default=0):
    f = g.get(key)
    if f is None:
        return default
    try:
        c = f.contents()
        return int(c[0]) if isinstance(c, (list, tuple)) else int(c)
    except Exception:
        return default


def _gf(g, key, default=0.0):
    f = g.get(key)
    if f is None:
        return default
    try:
        c = f.contents()
        return float(c[0]) if isinstance(c, (list, tuple)) else float(c)
    except Exception:
        return default


def load_config(path: str) -> ModelConfig:
    import gguf

    reader = gguf.GGUFReader(path)
    md = reader.get_field("general.architecture")
    arch = md.contents() if md else "llama"
    g = reader.fields
    p = f"{arch}."
    cfg = ModelConfig(
        arch=arch,
        n_layers=_gi(g, p + "block_count", 0),
        n_heads=_gi(g, p + "attention.head_count", 0),
        n_kv_heads=_gi(g, p + "attention.head_count_kv", 0),
        head_dim=_gi(g, p + "attention.key_length", 0),
        hidden_size=_gi(g, p + "embedding_length", 0),
        vocab_size=_gi(g, p + "vocab_size", 0),
        ffn_size=_gi(g, p + "feed_forward_length", 0),
        rope_theta=_gf(g, p + "rope.freq_base", 10000.0),
        norm_eps=_gf(g, p + "attention.layer_norm_rms_epsilon", 1e-5),
        n_expert=_gi(g, p + "expert_count", 0),
        n_expert_used=_gi(g, p + "expert_used_count", 0),
        moe_ffn_size=_gi(g, p + "expert_feed_forward_length", 0),
    )
    cfg.is_moe = cfg.n_expert > 1
    if cfg.head_dim == 0 and cfg.n_heads:
        cfg.head_dim = cfg.hidden_size // cfg.n_heads
    if cfg.n_kv_heads == 0:
        cfg.n_kv_heads = cfg.n_heads
    return cfg


class LazyGGUFTensors:
    """Disk-backed tensors with bounded dequant LRU cache (f16)."""

    def __init__(self, path: str, cache_bytes: int = 2 * 1024 ** 3):
        import gguf

        self.reader = gguf.GGUFReader(path)
        self.gguf = gguf
        self._raw: dict[str, object] = {t.name: t for t in self.reader.tensors}
        self._cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        self._cache_bytes = 0
        self._max_bytes = cache_bytes

    def __contains__(self, name: str) -> bool:
        return name in self._raw

    def keys(self):
        return self._raw.keys()

    def __iter__(self):
        return iter(self._raw)

    def __getitem__(self, name: str) -> torch.Tensor:
        t = self._cache.get(name)
        if t is not None:
            self._cache.move_to_end(name)
            return t
        rt = self._raw[name]
        arr = rt.data
        try:
            if rt.tensor_type not in (self.gguf.GGMLQuantizationType.F16,
                                      self.gguf.GGMLQuantizationType.F32):
                arr = self.gguf.quants.dequantize(arr, rt.tensor_type)
        except Exception:
            arr = np.asarray(arr)
        t = torch.from_numpy(np.array(arr, dtype=np.float16, copy=True))
        self._cache[name] = t
        self._cache_bytes += t.numel() * t.element_size()
        self._evict()
        return t

    def _evict(self):
        while self._cache_bytes > self._max_bytes and len(self._cache) > 1:
            _, t = self._cache.popitem(last=False)
            self._cache_bytes -= t.numel() * t.element_size()

    def clear(self):
        self._cache.clear()
        self._cache_bytes = 0