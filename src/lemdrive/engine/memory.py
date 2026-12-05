"""Memory tier manager: VRAM -> pinned RAM -> disk (mmap).

The whole point of LeMDrive is *placement*: hot tensors (attention, shared
experts, embeddings) live in VRAM; cold MoE experts are streamed from pinned
RAM or a disk mmap. This module owns the allocators and the copy primitives.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

from .config import EngineConfig, HardwareInfo


def detect_hardware() -> HardwareInfo:
    hw = HardwareInfo()
    try:
        import psutil  # optional
        hw.ram_bytes = psutil.virtual_memory().total
    except Exception:
        # Fallback: read total physical memory via os on Windows
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            hw.ram_bytes = int(stat.ullTotalPhys)
        except Exception:
            hw.ram_bytes = 16 * 1024 ** 3

    if torch.cuda.is_available():
        hw.has_cuda = True
        hw.device_name = torch.cuda.get_device_name(0)
        hw.vram_bytes = torch.cuda.get_device_properties(0).total_memory
    return hw


@dataclass
class TierStats:
    vram_used: int = 0
    vram_total: int = 0
    ram_pinned_used: int = 0
    disk_mmap_used: int = 0


class MemoryManager:
    """Owns device placement and host<->device transfers."""

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.hw = cfg.hw or detect_hardware()
        self.stats = TierStats(vram_total=self.hw.vram_bytes)
        self._pinned_cache: dict[str, torch.Tensor] = {}
        self._stream = torch.cuda.Stream() if self.hw.has_cuda else None

    # ---- allocation helpers -------------------------------------------------
    def pin(self, tensor: torch.Tensor) -> torch.Tensor:
        """Copy to (pinned) host memory for fast async transfer to VRAM."""
        if not self.cfg.pin_memory or not self.hw.has_cuda:
            return tensor.contiguous()
        key = f"{tensor.shape}:{tensor.dtype}:{id(tensor)}"
        buf = self._pinned_cache.get(key)
        if buf is None:
            buf = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            self._pinned_cache[key] = buf
            self.stats.ram_pinned_used += buf.numel() * buf.element_size()
        buf.copy_(tensor)
        return buf

    def to_vram(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.hw.has_cuda:
            return tensor
        out = torch.empty(tensor.shape, dtype=tensor.dtype, device="cuda")
        out.copy_(tensor, non_blocking=True)
        self.stats.vram_used += tensor.numel() * tensor.element_size()
        return out

    def free_vram(self) -> None:
        if self.hw.has_cuda:
            torch.cuda.empty_cache()
            self.stats.vram_used = 0

    def vram_headroom(self) -> int:
        if self.hw.has_cuda:
            free, _total = torch.cuda.mem_get_info()
            return int(free)
        return 0

    def __repr__(self) -> str:
        return (
            f"MemoryManager(vram={self.stats.vram_used/1e9:.2f}GB/"
            f"{self.stats.vram_total/1e9:.2f}GB, pinned={self.stats.ram_pinned_used/1e9:.2f}GB)"
        )