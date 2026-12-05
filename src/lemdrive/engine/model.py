"""Top-level LeMDrive model: embedding -> blocks -> norm -> lm_head."""
from __future__ import annotations

import torch

from .config import EngineConfig
from .kv_cache import KVCache
from .layers import Block, NameResolver, rms_norm


class LeMDriveModel:
    def __init__(self, cfg, sd: dict[str, torch.Tensor], eng: EngineConfig, device: str):
        self.cfg = cfg
        self.eng = eng
        self.device = device
        self.r = NameResolver(sd)
        self.embed = sd["token_embd.weight"].to(device)
        self.final_norm = sd["output_norm.weight"].to(device)
        if "output.weight" in sd and sd["output.weight"].shape == sd["token_embd.weight"].shape:
            self.lm_head = sd["output.weight"].to(device)
            self._tied = False
        else:
            self.lm_head = self.embed
            self._tied = True
        self.kv = KVCache(cfg, device, dtype=torch.float16, kv_dtype=eng.kv_dtype)
        self.blocks = [
            Block(cfg, self.r, i, self.kv, eng, eng.device_for_layer(i, cfg.n_layers))
            for i in range(cfg.n_layers)
        ]

    @torch.no_grad()
    def forward(self, tokens: list[int], pos: int) -> torch.Tensor:
        dev = self.device
        x = self.embed[torch.tensor(tokens, device=dev)]  # [seq, hidden]
        for blk in self.blocks:
            x = blk(x, pos)
        x = rms_norm(x, self.final_norm, self.cfg.norm_eps)
        logits = (x @ self.lm_head.t())[-1]  # last position
        return logits

    def reset(self):
        self.kv.reset()