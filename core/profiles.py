from core.schemas import ModelProfile, RoutePreset

PROFILES = {
    "bonsai-2.5-27b": ModelProfile(
        id="bonsai-2.5-27b",
        name="Ternary-Bonsai-2.5-27B (PTQ1_0)",
        filename="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        size_mb=6134.0,
        total_layers=64,
        linear_state_mb=260.0,
        kv_bytes_per_token_fp16=65536.0,
        extra_args=("--min-p", "0"),
    ),
    "bonsai-2-9b": ModelProfile(
        id="bonsai-2-9b",
        name="Ternary-Bonsai-2-9B (PTQ1_0)",
        filename="Ternary-Bonsai-2-9B-PTQ1_0.gguf",
        size_mb=2048.0,
        total_layers=40,
        linear_state_mb=180.0,
        kv_bytes_per_token_fp16=32768.0,
        extra_args=("--min-p", "0"),
    ),
}

ROUTE_PRESETS = {
    "plan": RoutePreset("plan", "bonsai-2.5-27b", ctx=6144, ngl=45, kv_type="q8_0"),
    "code": RoutePreset("code", "bonsai-2-9b", ctx=49152, ngl=40, kv_type="q8_0"),
    "review": RoutePreset("review", "bonsai-2.5-27b", ctx=12288, ngl=44, kv_type="q4_0"),
}