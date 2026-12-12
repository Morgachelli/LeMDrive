from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    model_id: str
    ctx: int
    kv_type: str
    ngl: int
    flash_attn: bool = True


PRESETS = {
    "fast_worker": Preset(
        id="fast_worker",
        label="Быстрый воркер (9B / 64k)",
        model_id="bonsai-2-9b",
        ctx=65536,
        kv_type="q8_0",
        ngl=40,
        flash_attn=True,
    ),
    "architect": Preset(
        id="architect",
        label="Архитектор (27B / 6k)",
        model_id="bonsai-2.5-27b",
        ctx=6144,
        kv_type="q4_0",
        ngl=53,
        flash_attn=True,
    ),
}