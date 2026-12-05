"""Own GGUF loader (no llama.cpp).

Reads GGUF metadata into a ModelConfig and exposes dequantized tensors as
torch tensors. Placement (VRAM/RAM/disk) is decided later by the MemoryManager
and the PlacementPlanner — the loader only decodes weights.
"""
from __future__ import annotations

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
    # MoE
    is_moe: bool = False
    n_expert: int = 0
    n_expert_used: int = 0
    moe_ffn_size: int = 0
    # derived
    n_gpu_layers: int = -1
    metadata: dict = field(default_factory=dict)

    @property
    def total_layers(self) -> int:
        return self.n_layers


def _meta(meta, key, default=None):
    try:
        return meta[key]
    except Exception:
        return default


def load_config(path: str) -> ModelConfig:
    import gguf

    reader = gguf.GGUFReader(path)
    md = reader.get_field("general.architecture")
    arch = md.contents() if md else "llama"
    g = reader.fields  # dict of fields

    def gi(key, default=0):
        f = g.get(key)
        if f is None:
            return default
        try:
            c = f.contents()
            return int(c[0]) if isinstance(c, (list, tuple)) else int(c)
        except Exception:
            return default

    def gf(key, default=0.0):
        f = g.get(key)
        if f is None:
            return default
        try:
            c = f.contents()
            return float(c[0]) if isinstance(c, (list, tuple)) else float(c)
        except Exception:
            return default

    p = f"{arch}."
    cfg = ModelConfig(
        arch=arch,
        n_layers=gi(p + "block_count", 0),
        n_heads=gi(p + "attention.head_count", 0),
        n_kv_heads=gi(p + "attention.head_count_kv", 0),
        head_dim=gi(p + "attention.key_length", 0),
        hidden_size=gi(p + "embedding_length", 0),
        vocab_size=gi(p + "vocab_size", 0),
        ffn_size=gi(p + "feed_forward_length", 0),
        rope_theta=gf(p + "rope.freq_base", 10000.0),
        norm_eps=gf(p + "attention.layer_norm_rms_epsilon", 1e-5),
        n_expert=gi(p + "expert_count", 0),
        n_expert_used=gi(p + "expert_used_count", 0),
        moe_ffn_size=gi(p + "expert_feed_forward_length", 0),
    )
    cfg.is_moe = cfg.n_expert > 1
    if cfg.head_dim == 0 and cfg.n_heads:
        cfg.head_dim = cfg.hidden_size // cfg.n_heads
    if cfg.n_kv_heads == 0:
        cfg.n_kv_heads = cfg.n_heads
    return cfg


def iter_tensors(path: str) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (name, dequantized torch tensor) for every tensor in the GGUF."""
    import gguf

    reader = gguf.GGUFReader(path)
    for t in reader.tensors:
        arr = t.data  # numpy, possibly quantized (gguf>=0.19)
        try:
            if t.tensor_type not in (gguf.GGMLQuantizationType.F16,
                                     gguf.GGMLQuantizationType.F32):
                arr = gguf.quants.dequantize(arr, t.tensor_type)
        except Exception:
            arr = np.asarray(arr)
        yield t.name, torch.from_numpy(np.array(arr, copy=True))


def load_state_dict(path: str, max_vram_tensors: int = 0) -> dict[str, torch.Tensor]:
    """Load all tensors to CPU (MVP). For huge models use iter_tensors + mmap."""
    sd: dict[str, torch.Tensor] = {}
    for name, ten in iter_tensors(path):
        sd[name] = ten
    return sd