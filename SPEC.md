# SPEC.md — Контракт проекта Bonsai GUI Launcher (RTX 2060 6GB)

## 1. Стек и жёсткие ограничения
- **Язык:** Python 3.11+
- **Зависимости:** ТОЛЬКО стандартная библиотека (`subprocess`, `threading`, `json`, `re`, `time`, `dataclasses`, `pathlib`), `customtkinter`, `psutil`.
- **Потокобезопасность:** Фоновые потоки (`threading.Thread`) НИКОГДА не обращаются к виджетам `CustomTkinter`. Они только обновляют атрибуты своих объектов. GUI читает их строго в главном потоке через `self.after(1000, ...)`.
- **Вёрстка:** Использовать ТОЛЬКО `.pack()`. Использование `.grid()` и `.place()` ЗАПРЕЩЕНО.
- **Объём:** Каждый файл не должен превышать 150 строк кода. Никаких заглушек вида `# TODO` или `# остальной код`.

---

## 2. Структура файлов
```text
bonsai-launcher/
├── SPEC.md
├── config.json
├── test_core.py
├── main.py
├── core/
│   ├── __init__.py
│   ├── schemas.py
│   ├── profiles.py
│   ├── hardware.py
│   ├── calculator.py
│   └── server_manager.py
└── ui/
    ├── __init__.py
    ├── top_monitor.py
    ├── calc_panel.py
    ├── controls_panel.py
    └── main_window.py
```

---

## 3. Контракты данных (`core/schemas.py`)
```python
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

@dataclass
class HardwareStats:
    vram_total_mb: float
    vram_free_mb: float
    gpu_temp: int
    ram_free_gb: float

@dataclass
class MemoryPrediction:
    weights_vram_mb: float
    weights_ram_mb: float
    kv_cache_mb: float
    overhead_mb: float
    total_needed_mb: float
    free_after_mb: float
    max_safe_ctx: int
    recommended_ngl: int
    est_tps: float
    status: str
```

---

## 4. Сигнатуры
### core/profiles.py
- `PROFILES: dict[str, ModelProfile]` — ключи `"bonsai-2.5-27b"` (6134.0 МБ, 64 слоя, state 260.0, kv 65536) и `"bonsai-2-9b"` (2048.0 МБ, 40 слоёв, state 180.0, kv 32768).

### core/hardware.py
- `HardwareMonitor(use_mock: bool = False, interval: float = 2.0)`
  - `start() -> None`
  - `stop() -> None`
  - `get_stats() -> HardwareStats` — в mock возвращает `HardwareStats(6144.0, 5450.0, 48, 9.5)`

### core/calculator.py
- `calculate_memory(profile, free_vram_mb, target_ctx, ngl, kv_type="q8_0", flash_attn=True) -> MemoryPrediction`
  - Константы: `CUDA_BUFFER_MB = 380.0`, `SAFETY_MARGIN_MB = 180.0`, `KV_MULT = {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.28}`.
  - Статусы: `"OOM"` если `free_after_mb < 0`, `"TIGHT"` если `0 <= free_after_mb < 250`, иначе `"OK"`.
  - `weights_ram_mb = round(profile.size_mb - weights_vram_mb, 1)`.

### core/server_manager.py
- `ServerManager(binary_path: str = "bin/llama-server.exe")`
  - `start(model_path, port, ctx, ngl, kv_type, flash_attn) -> bool`
  - `stop() -> None`
  - `is_running() -> bool`
  - `pop_logs() -> list[str]`
  - Добавляет флаг `--min-p 0` для bonsai-2.5.

---

## 5. Пайплайн
1. core/schemas.py + core/profiles.py
2. core/calculator.py
3. core/hardware.py + core/server_manager.py
4. test_core.py
5. ui/top_monitor.py + ui/calc_panel.py
6. ui/controls_panel.py + ui/main_window.py
7. main.py
