"""KV cache with optional quantization (f16 / int8-emulated q8).

MVP uses a contiguous per-layer cache that grows on demand. The placement
planner decides whether the cache lives in VRAM or pinned RAM.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerKV:
    k: torch.Tensor  # [1, n_kv_heads, seq, head_dim]
    v: torch.Tensor


class KVCache:
    def __init__(self, cfg, device: str, dtype: torch.dtype = torch.float16, kv_dtype: str = "f16"):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.n_layers = cfg.n_layers
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_dtype = kv_dtype
        self._store_dtype = torch.int8 if self.kv_dtype in ("q8_0", "q4_0") else dtype
        self.cache: list[LayerKV | None] = [None] * self.n_layers
        self.seq_len = 0

    def _scale(self, t: torch.Tensor):
        return t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

    def _quantize(self, t: torch.Tensor):
        s = self._scale(t)
        return (t / s).round().clamp(-127, 127).to(torch.int8), s

    def _dequantize(self, q: torch.Tensor, s: torch.Tensor):
        return q.to(self.dtype) * s

    def _ensure(self, layer_idx: int, seq: int):
        cur = self.cache[layer_idx]
        shape = (1, self.n_kv, seq, self.head_dim)
        if cur is None or cur.k.shape[2] < seq:
            new_seq = max(seq, 256)
            if self._store_dtype == torch.int8:
                k = torch.zeros((1, self.n_kv, new_seq, self.head_dim),
                                dtype=torch.int8, device=self.device)
                v = torch.zeros_like(k)
                ks = torch.ones((1, self.n_kv, new_seq, 1), device=self.device)
                vs = torch.ones_like(ks)
                if cur is not None:
                    n = cur.k.shape[2]
                    k[:, :, :n] = cur.k
                    v[:, :, :n] = cur.v
                self.cache[layer_idx] = LayerKV(k, v)
                self.cache[layer_idx].k_scale = ks  # type: ignore[attr-defined]
                self.cache[layer_idx].v_scale = vs  # type: ignore[attr-defined]
            else:
                k = torch.zeros(shape, dtype=self.dtype, device=self.device)
                v = torch.zeros_like(k)
                if cur is not None:
                    n = cur.k.shape[2]
                    k[:, :, :n] = cur.k
                    v[:, :, :n] = cur.v
                self.cache[layer_idx] = LayerKV(k, v)

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, pos: int):
        self._ensure(layer_idx, pos + 1)
        entry = self.cache[layer_idx]
        if self._store_dtype == torch.int8:
            qk, sk = self._quantize(k)
            qv, sv = self._quantize(v)
            entry.k[:, :, pos:pos + 1] = qk
            entry.v[:, :, pos:pos + 1] = qv
            entry.k_scale[:, :, pos:pos + 1] = sk  # type: ignore[attr-defined]
            entry.v_scale[:, :, pos:pos + 1] = sv  # type: ignore[attr-defined]
            k_out = self._dequantize(entry.k[:, :, :pos + 1], entry.k_scale[:, :, :pos + 1])  # type: ignore[attr-defined]
            v_out = self._dequantize(entry.v[:, :, :pos + 1], entry.v_scale[:, :, :pos + 1])  # type: ignore[attr-defined]
            return k_out, v_out
        entry.k[:, :, pos:pos + 1] = k
        entry.v[:, :, pos:pos + 1] = v
        self.seq_len = pos + 1
        return entry.k[:, :, :pos + 1], entry.v[:, :, :pos + 1]

    def reset(self):
        self.cache = [None] * self.n_layers
        self.seq_len = 0