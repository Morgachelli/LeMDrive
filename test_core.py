from dataclasses import fields

from core.calculator import calculate_memory
from core.hardware import HardwareStats
from core.profiles import PROFILES
from core.schemas import GuardStatus, HardwareStats as HS, MemoryPrediction, ModelProfile, RoutePreset
from core.session_guard import SessionGuard

# 1. Fields match SPEC.md
assert [f.name for f in fields(ModelProfile)] == ["id", "name", "filename", "size_mb", "total_layers", "linear_state_mb", "kv_bytes_per_token_fp16", "extra_args"]
assert [f.name for f in fields(RoutePreset)] == ["role", "model_id", "ctx", "ngl", "kv_type"]
assert [f.name for f in fields(HS)] == ["vram_total_mb", "vram_free_mb", "gpu_temp", "ram_total_gb", "ram_free_gb"]
assert [f.name for f in fields(MemoryPrediction)] == ["weights_vram_mb", "weights_ram_mb", "kv_cache_mb", "overhead_mb", "total_vram_needed_mb", "free_vram_after_mb", "max_safe_ctx", "recommended_ngl", "est_tps", "status"]
assert [f.name for f in fields(GuardStatus)] == ["est_tokens", "max_ctx", "usage_ratio", "action"]

# 2. 9B on 5450 VRAM, 49152 ctx
stats = HS(6144.0, 5450.0, 48, 16.0, 9.5)
p9 = PROFILES["bonsai-2-9b"]
r9 = calculate_memory(p9, stats, 49152, 40, "q8_0", True)
assert r9.status == "OK", r9.status
assert r9.weights_ram_mb == 0.0, r9.weights_ram_mb

# 3. 27B ngl=53 ctx=6144
p27 = PROFILES["bonsai-2.5-27b"]
r27 = calculate_memory(p27, stats, 6144, 45, "q8_0", True)
assert r27.status != "OOM", r27.status
assert r27.weights_ram_mb > 0, r27.weights_ram_mb

# 4. SessionGuard
guard = SessionGuard(log_path="logs/_test.jsonl", backend_url="http://127.0.0.1:8081")
msgs = [{"role": "user", "content": "x" * 100000}]
st = guard.record_and_check("plan", msgs, "", 1000, 5450.0)
assert st.action == "ERASE_SLOT", st.action
st2 = guard.record_and_check("plan", [{"role": "user", "content": "hi"}], "", 1000, 50.0)
assert st2.action == "HARD_RESTART", st2.action

print("OK")