from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    id: str
    name: str
    filename: str
    size_mb: float
    total_layers: int
    linear_state_mb: float
    kv_bytes_per_token_fp16: float
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutePreset:
    role: str
    model_id: str
    ctx: int
    ngl: int
    kv_type: str


@dataclass
class HardwareStats:
    vram_total_mb: float
    vram_free_mb: float
    gpu_temp: int
    ram_total_gb: float
    ram_free_gb: float


@dataclass
class MemoryPrediction:
    weights_vram_mb: float
    weights_ram_mb: float
    kv_cache_mb: float
    overhead_mb: float
    total_vram_needed_mb: float
    free_vram_after_mb: float
    max_safe_ctx: int
    recommended_ngl: int
    est_tps: float
    status: str


@dataclass
class GuardStatus:
    est_tokens: int
    max_ctx: int
    usage_ratio: float
    action: str