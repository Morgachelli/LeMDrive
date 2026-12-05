"""Transformer layers: RMSNorm, GQA attention with RoPE, MoE FFN.

Tensor names are resolved flexibly from GGUF (llama.cpp naming:
blk.N.attn_q.weight, blk.N.ffn_gate_inp.weight, blk.N.ffn_gate.{e}.weight ...).
The MoE layer is the heart of LeMDrive: it keeps a configurable subset of
experts in VRAM and streams the rest from pinned RAM / disk per token.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from .config import EngineConfig
from .kv_cache import KVCache


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


def apply_rope(x: torch.Tensor, theta: float, pos: int) -> torch.Tensor:
    _, n_heads, hd = x.shape
    half = hd // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, device=x.device).float() / half))
    ang = torch.outer(torch.tensor([pos], device=x.device).float(), inv)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class NameResolver:
    """Resolves GGUF tensor names for a given layer into semantic roles."""

    _MAP = {
        "attn_norm": ["attn_norm"],
        "ffn_norm": ["ffn_norm"],
        "q": ["attn_q", "attn.query", "wq"],
        "k": ["attn_k", "attn.key", "wk"],
        "v": ["attn_v", "attn.value", "wv"],
        "o": ["attn_output", "attn.out", "wo"],
        "q_norm": ["attn_q_norm", "q_norm"],
        "k_norm": ["attn_k_norm", "k_norm"],
        "q_bias": ["attn_q.bias", "q_bias"],
        "k_bias": ["attn_k.bias", "k_bias"],
        "v_bias": ["attn_v.bias", "v_bias"],
        "router": ["ffn_gate_inp", "ffn.gate", "gate_inp", "gate"],
        "w1": ["ffn_gate", "w1", "gate_proj"],
        "w3": ["ffn_up", "w3", "up_proj"],
        "w2": ["ffn_down", "w2", "down_proj"],
    }

    def __init__(self, sd: dict[str, torch.Tensor]):
        self.sd = sd
        self.by_layer: dict[int, dict[str, str]] = {}
        for name in sd:
            m = re.match(r"blk\.(\d+)\.", name)
            if m:
                self.by_layer.setdefault(int(m.group(1)), {})[name] = name

    def _find(self, layer: int, role: str, expert: int | None = None) -> str | None:
        cands = self._MAP[role]
        prefix = f"blk.{layer}."
        # Prefer exact "<cand>.weight" (never .bias); fall back to "<cand>" (norms).
        for want in (".weight", ".bias", ""):
            for name in self.sd:
                if not name.startswith(prefix):
                    continue
                tail = name[len(prefix):]
                for c in cands:
                    if expert is None:
                        if tail == c + want or (want == "" and tail == c):
                            return name
                    else:
                        if tail == f"{c}.{expert}{want}":
                            return name
        return None

    def get(self, layer: int, role: str, expert: int | None = None) -> torch.Tensor:
        name = self._find(layer, role, expert)
        if name is None:
            raise KeyError(f"tensor not found: layer={layer} role={role} expert={expert}")
        return self.sd[name]

    def name(self, layer: int, role: str, expert: int | None = None) -> str:
        name = self._find(layer, role, expert)
        if name is None:
            raise KeyError(f"tensor not found: layer={layer} role={role} expert={expert}")
        return name

    def has(self, layer: int, role: str, expert: int | None = None) -> bool:
        return self._find(layer, role, expert) is not None


class Attention:
    def __init__(self, cfg, r: NameResolver, layer_idx: int, kv: KVCache, device: str):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.kv = kv
        self.device = device
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q = r.get(layer_idx, "q").to(device)
        self.k = r.get(layer_idx, "k").to(device)
        self.v = r.get(layer_idx, "v").to(device)
        self.o = r.get(layer_idx, "o").to(device)
        self.q_bias = r.get(layer_idx, "q_bias").to(device) if r.has(layer_idx, "q_bias") else None
        self.k_bias = r.get(layer_idx, "k_bias").to(device) if r.has(layer_idx, "k_bias") else None
        self.v_bias = r.get(layer_idx, "v_bias").to(device) if r.has(layer_idx, "v_bias") else None
        self.q_norm = r.get(layer_idx, "q_norm").to(device) if r.has(layer_idx, "q_norm") else None
        self.k_norm = r.get(layer_idx, "k_norm").to(device) if r.has(layer_idx, "k_norm") else None

    def __call__(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        seq = x.shape[0]
        q = (x @ self.q.t())
        k = (x @ self.k.t())
        v = (x @ self.v.t())
        if self.q_bias is not None:
            q = q + self.q_bias
        if self.k_bias is not None:
            k = k + self.k_bias
        if self.v_bias is not None:
            v = v + self.v_bias
        q = q.view(seq, self.n_heads, self.hd)
        k = k.view(seq, self.n_kv, self.hd)
        v = v.view(seq, self.n_kv, self.hd)
        if self.q_norm is not None:
            q = rms_norm(q, self.q_norm, self.cfg.norm_eps)
        if self.k_norm is not None:
            k = rms_norm(k, self.k_norm, self.cfg.norm_eps)
        q = apply_rope(q, self.cfg.rope_theta, pos).unsqueeze(0)          # [1,seq,nh,hd]
        k = apply_rope(k, self.cfg.rope_theta, pos).unsqueeze(0).transpose(1, 2)  # [1,nkv,seq,hd]
        v = v.unsqueeze(0).transpose(1, 2)                                # [1,nkv,seq,hd]
        k_all, v_all = self.kv.update(self.layer_idx, k, v, pos)
        rep = self.n_heads // self.n_kv
        k_all = k_all.repeat_interleave(rep, dim=1)   # [1,nh,seq,hd]
        v_all = v_all.repeat_interleave(rep, dim=1)
        q = q.transpose(1, 2)                          # [1,nh,seq,hd]
        scores = (q @ k_all.transpose(-1, -2)) / (self.hd ** 0.5)
        probs = torch.softmax(scores, dim=-1)
        out = (probs @ v_all).transpose(1, 2).reshape(seq, self.n_heads * self.hd)
        return out @ self.o.t()


class MoEFFN:
    def __init__(self, cfg, r: NameResolver, layer_idx: int, eng: EngineConfig, device: str):
        self.cfg = cfg
        self.r = r
        self.n_expert = cfg.n_expert
        self.top_k = cfg.n_expert_used
        self.device = device
        self.layer_idx = layer_idx
        self.experts_on_cpu = eng.experts_on_cpu(layer_idx)
        self.gate = r.get(layer_idx, "router").to(device)
        # store expert tensor NAMES (lazy): dequantized only when routed
        self.w1_names = [r.name(layer_idx, "w1", e) for e in range(self.n_expert)]
        self.w3_names = [r.name(layer_idx, "w3", e) for e in range(self.n_expert)]
        self.w2_names = [r.name(layer_idx, "w2", e) for e in range(self.n_expert)]

    def _expert_fwd(self, x: torch.Tensor, e: int) -> torch.Tensor:
        dev = self.device
        w1 = self.r.sd[self.w1_names[e]].to(dev)
        w3 = self.r.sd[self.w3_names[e]].to(dev)
        w2 = self.r.sd[self.w2_names[e]].to(dev)
        return (F.silu(x @ w1.t()) * (x @ w3.t())) @ w2.t()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = x @ self.gate.t()
        weights, idx = torch.topk(logits, self.top_k, dim=-1)
        weights = torch.softmax(weights, dim=-1)
        out = torch.zeros_like(x)
        for s in range(x.shape[0]):
            for j in range(self.top_k):
                e = int(idx[s, j].item())
                out[s] += weights[s, j] * self._expert_fwd(x[s:s + 1], e)
        return out


class DenseFFN:
    def __init__(self, cfg, r: NameResolver, layer_idx: int, device: str):
        self.w1 = r.get(layer_idx, "w1").to(device)
        self.w3 = r.get(layer_idx, "w3").to(device)
        self.w2 = r.get(layer_idx, "w2").to(device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (F.silu(x @ self.w1.t()) * (x @ self.w3.t())) @ self.w2.t()


class Block:
    def __init__(self, cfg, r: NameResolver, layer_idx: int, kv: KVCache,
                 eng: EngineConfig, device: str):
        self.eps = cfg.norm_eps
        self.attn_norm = r.get(layer_idx, "attn_norm").to(device)
        self.ffn_norm = r.get(layer_idx, "ffn_norm").to(device)
        self.attn = Attention(cfg, r, layer_idx, kv, device)
        self.ffn = MoEFFN(cfg, r, layer_idx, eng, device) if cfg.is_moe \
            else DenseFFN(cfg, r, layer_idx, device)

    def __call__(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        x = x + self.attn(rms_norm(x, self.attn_norm, self.eps), pos)
        x = x + self.ffn(rms_norm(x, self.ffn_norm, self.eps))
        return x