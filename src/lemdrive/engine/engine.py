"""LeMDrive Engine orchestrator: load model, place tensors, generate tokens."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .config import EngineConfig, HardwareInfo
from .loader import LazyGGUFTensors, load_config
from .memory import MemoryManager, detect_hardware
from .model import LeMDriveModel
from .sampler import sample
from .tokenizer import build_tokenizer


@dataclass
class GenResult:
    text: str
    tokens: int
    eval_ms: float
    prompt_eval_ms: float

    @property
    def tok_s(self) -> float:
        return self.tokens / (self.eval_ms / 1000.0) if self.eval_ms > 0 else 0.0


class LeMDriveEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        if not cfg.hw.has_cuda and cfg.hw.vram_bytes == 0 and cfg.hw.ram_bytes == 0:
            cfg.hw = detect_hardware()
        elif cfg.hw.ram_bytes == 0:
            cfg.hw = detect_hardware()
        if cfg.device == "cuda" and not cfg.hw.has_cuda:
            cfg.device = "cpu"
        self.mem = MemoryManager(cfg)
        self.tok = None
        self.model: LeMDriveModel | None = None
        self._loaded = False

    def load(self):
        t0 = time.time()
        mcfg = load_config(self.cfg.model_path)
        self.cfg.set_total_layers(mcfg.n_layers)
        sd = LazyGGUFTensors(self.cfg.model_path,
                             cache_bytes=2 * 1024 ** 3 if self.cfg.device == "cuda" else 4 * 1024 ** 3)
        dev = self.cfg.device
        self.model = LeMDriveModel(mcfg, sd, self.cfg, dev)
        self.tok = build_tokenizer(self.cfg)
        self._loaded = True
        print(f"[LeMDrive] loaded {mcfg.arch} "
              f"layers={mcfg.n_layers} moe={mcfg.is_moe} "
              f"experts={mcfg.n_expert} device={dev} in {time.time()-t0:.1f}s")
        return self

    def generate(self, prompt: str, max_tokens: int = 128) -> GenResult:
        if not self._loaded:
            raise RuntimeError("engine not loaded")
        ids = self.tok.encode(prompt)
        self.model.reset()
        # prefill
        t0 = time.time()
        logits = None
        pos = 0
        for i, tid in enumerate(ids):
            logits = self.model.forward([tid], i)
            pos = i + 1
        prompt_ms = (time.time() - t0) * 1000.0
        # decode
        out_ids: list[int] = []
        t1 = time.time()
        for _ in range(max_tokens):
            nxt = sample(logits, self.cfg)
            if nxt == getattr(self.tok, "eos_id", -1):
                break
            out_ids.append(nxt)
            logits = self.model.forward([nxt], pos)
            pos += 1
            if pos >= self.cfg.num_ctx:
                break
        eval_ms = (time.time() - t1) * 1000.0
        return GenResult(self.tok.decode(out_ids), len(out_ids), eval_ms, prompt_ms)