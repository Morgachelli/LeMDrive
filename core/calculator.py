from core.schemas import HardwareStats, MemoryPrediction, ModelProfile

KV_MULT = {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.28}
CUDA_BUFFER_MB = 380.0
SAFETY_MARGIN_MB = 180.0


def calculate_memory(
    profile: ModelProfile,
    stats: HardwareStats,
    target_ctx: int,
    ngl: int,
    kv_type: str = "q8_0",
    flash_attn: bool = True,
) -> MemoryPrediction:
    free_vram_mb = stats.vram_free_mb
    ngl = max(0, min(ngl, profile.total_layers))
    mb_per_layer = profile.size_mb / profile.total_layers
    weights_vram_mb = mb_per_layer * ngl

    kv_mult = KV_MULT.get(kv_type, 1.0)
    fa_mult = 0.85 if flash_attn else 1.0
    bytes_per_tok = profile.kv_bytes_per_token_fp16 * kv_mult * fa_mult
    kv_cache_mb = (target_ctx * bytes_per_tok) / (1024 * 1024)

    overhead_mb = profile.linear_state_mb + CUDA_BUFFER_MB
    total_needed = weights_vram_mb + kv_cache_mb + overhead_mb
    usable_vram = max(0.0, free_vram_mb - SAFETY_MARGIN_MB)
    free_after = usable_vram - total_needed

    budget_for_kv = usable_vram - weights_vram_mb - overhead_mb
    if budget_for_kv > 0:
        max_safe_ctx = int((budget_for_kv * 1024 * 1024) // bytes_per_tok)
        max_safe_ctx = (max_safe_ctx // 256) * 256
    else:
        max_safe_ctx = 0

    max_weights_budget = usable_vram - kv_cache_mb - overhead_mb
    rec_ngl = min(profile.total_layers, max(0, int(max_weights_budget // mb_per_layer)))

    gpu_ratio = ngl / profile.total_layers
    base_tps = 110.0 * (2048.0 / profile.size_mb)
    if gpu_ratio == 1.0:
        est_tps = base_tps
    else:
        cpu_penalty = 1.0 + (1.0 - gpu_ratio) * 6.5
        est_tps = base_tps / cpu_penalty

    weights_ram_mb = round(profile.size_mb - weights_vram_mb, 1)

    if free_after < 0:
        status = "OOM"
    elif free_after < 250:
        status = "TIGHT"
    else:
        status = "OK"

    if weights_ram_mb > (stats.ram_free_gb * 1024 - 1500):
        status = "OOM"

    return MemoryPrediction(
        weights_vram_mb=round(weights_vram_mb, 1),
        weights_ram_mb=weights_ram_mb,
        kv_cache_mb=round(kv_cache_mb, 1),
        overhead_mb=round(overhead_mb, 1),
        total_vram_needed_mb=round(total_needed, 1),
        free_vram_after_mb=round(free_after, 1),
        max_safe_ctx=max_safe_ctx,
        recommended_ngl=rec_ngl,
        est_tps=round(est_tps, 1),
        status=status,
    )