"""Configuration for the LeMDrive Engine.

The engine is intentionally narrow: it targets a single MoE model family
(Llama/Qwen-style decoder with optional MoE FFN) and optimizes the placement
of experts across memory tiers (VRAM -> pinned RAM -> disk mmap).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HardwareInfo:
    vram_bytes: int = 0
    ram_bytes: int = 0
    has_cuda: bool = False
    device_name: str = "cpu"

    @property
    def vram_gib(self) -> float:
        return self.vram_bytes / (1024 ** 3)

    @property
    def ram_gib(self) -> float:
        return self.ram_bytes / (1024 ** 3)


@dataclass
class EngineConfig:
    # Model / placement
    model_path: str = ""
    n_gpu_layers: int = -1          # -1 = all that fit
    n_cpu_moe: int = 0              # how many MoE layers keep experts on CPU (0=all on GPU)
    use_mmap: bool = True           # disk-back weights, stream active experts
    pin_memory: bool = True         # pinned host memory for fast VRAM<->RAM copies

    # Context / KV
    num_ctx: int = 8192
    kv_dtype: str = "f16"           # f16 | q8_0 | q4_0 (q* emulated via int8/np)
    kv_pages: int = 0               # 0 = auto

    # Sampling
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    seed: int = 0

    # Runtime
    device: str = "cuda"            # cuda | cpu
    dtype: str = "f16"              # compute dtype for non-quantized tensors
    max_batch: int = 1

    # Tokenizer (HF `tokenizers`); fallback = byte-level
    tokenizer_repo: str = ""
    tokenizer_path: str = ""

    # Derived / runtime-filled
    hw: HardwareInfo = field(default_factory=HardwareInfo)

    def device_for_layer(self, layer_idx: int, total_layers: int) -> str:
        """Decide where a transformer layer lives (attention/shared part)."""
        if self.device == "cpu":
            return "cpu"
        if self.n_gpu_layers < 0:
            return "cuda"
        return "cuda" if layer_idx < self.n_gpu_layers else "cpu"

    def experts_on_cpu(self, layer_idx: int) -> bool:
        """True if this MoE layer's experts should be kept on CPU (streamed)."""
        if self.device == "cpu":
            return True
        if self.n_cpu_moe <= 0:
            return False
        return layer_idx >= (self._total_layers - self.n_cpu_moe)

    _total_layers: int = 0

    def set_total_layers(self, n: int) -> None:
        self._total_layers = n