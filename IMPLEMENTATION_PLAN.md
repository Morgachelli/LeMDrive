# Implementation Plan: Bonsai 2/2.5 GUI Wrapper

## Overview
Python + CustomTkinter GUI for running Bonsai 2 / 2.5 models over llama-server on RTX 2060 Mobile (6 GB VRAM).
Goal: GUI consumes ~30 MB RAM, 0 MB VRAM, no interface freeze during GPU polling, no silent swap to system memory.

---

## 1. Структура файлов проекта

```
LeMDrive/
├── .kilo/              # Kilo agent config
├── .venv/              # Python virtual environment
├── bin/
│   └── llama-server.exe
├── core/
│   ├── __init__.py
│   ├── profiles.py     # Model profiles and constants
│   ├── calculator.py   # Memory calculator and context predictions
│   └── hardware.py     # Background hardware monitoring
├── ui/
│   ├── __init__.py
│   ├── main_window.py  # Main CustomTkinter window
│   ├── memory_bar.py   # VRAM composition bar
│   └── presets.py      # Quick mode presets
├── tests/
│   └── test_calculator.py
├── logs/
└── IMPLEMENTATION_PLAN.md
```

---

## 2. Критичные модули и узлы кода

### Модуль 1: core/profiles.py
Profile dataclasses for Bonsai 2 / 2.5 models with hybrid architecture (75% linear attention, 25% GQA).

### Модуль 2: core/calculator.py
Memory calculation and context prediction:
- Computes real VRAM consumption for given n_ctx, ngl, and KV quantization type (f16, q8_0, q4_0)
- Calculates maximum safe context window without silent swap to system memory
- Predicts tokens/sec based on RTX 2060 Mobile bandwidth
- Returns status: "OK", "WARNING_TIGHT", "OOM_SPILL"

### Модуль 3: core/hardware.py
Background hardware monitoring daemon:
- Polls nvidia-smi every 2 seconds in separate thread
- Updates VRAM total/free, GPU temperature
- Uses psutil for system RAM free
- `CREATE_NO_WINDOW` flag on Windows to avoid console flicker

### Модуль 4: core/server_manager.py
Llama-server process management:
- Stops/starts server with proper flags
- Parses real memory lines from stderr: "CUDA0 model buffer size X MiB", "CUDA0 KV buffer size X MiB"
- Ensures process termination on window close

### Модуль 5: ui/memory_bar.py
Composite bar visualization (tk.Canvas, 24px height):
- Blue (#3b82f6): Weights model in VRAM
- Green (#10b981): KV-cache under selected context
- Gray (#64748b): CUDA buffers + linear layer state
- Red (#ef4444): OVRAM warning zone

### Модуль 6: ui/main_window.py
Main window (780x560, dark theme):
- Model selector combobox
- Context slider (ngl slider)
- Memory bar from memory_bar.py
- Status labels
- "Fit to free VRAM" button
- Hardware monitor updates via root.after(2000, ...)
- Window close handler that terminates server

### Модуль 7: ui/presets.py
Quick mode presets:
- "Fast Worker (9B / 64k)": Bonsai-2-9B, ctx=65536, kv=q8_0, ngl=40
- "Architect (27B / 6k)": Bonsai-2.5-27B, ctx=6144, kv=q4_0, ngl=53

---

## 3. Пошаговый чеклист разработки

### Шаг 1: Подготовка окружения и бинарника (1–2 часа)
- [ ] Создать виртуальное окружение Python 3.11+ и установить:
    ```bash
    pip install customtkinter psutil huggingface_hub
    ```
- [ ] Скомпилировать или скачать `llama-server.exe` с поддержкой ядер PTQ1_0 и флагом `-DCMAKE_CUDA_ARCHITECTURES=75` (архитектура Turing для RTX 2060).
    - Положить его в папку `bin/`.
- [ ] Проверить, что бинарник запускается с флагами `-m`, `--port`, `-c`, `-ngl`, `--cache-type-k`, `--cache-type-v`.

### Шаг 2: Сборка ядра расчётов и тестов (2–3 часа)
- [ ] Реализовать `core/profiles.py`, `core/hardware.py` и `core/calculator.py`.
- [ ] Проверить на тестовых значениях:
    - При `free_vram = 5400 МБ` калькулятор должен выдавать для Bonsai-2-9B NGL = 40 (100% на GPU) и безопасный контекст ~48k–64k при q8_0.
    - Для Bonsai-2.5-27B — предлагать снижение NGL до 52–54 с контекстом 4096–6144 токенов.
- [ ] Написать базовые тесты в `tests/test_calculator.py`.

### Шаг 3: Верстка интерфейса ui/main_window.py (3–4 часа)
- [ ] Собрать окно размером 780x560 на CustomTkinter (тёмная тема, без тяжелых шрифтов и прозрачностей).
- [ ] Связать события ползунков Context Slider и NGL Slider с функцией `recalculate_ui()`:
    - При переключении модели автоматически выставлять её дефолтный NGL и безопасный Context.
    - Добавить кнопку «Подогнать под свободную VRAM», которая берет `prediction.recommended_ngl` и `prediction.max_safe_ctx` и сразу применяет их к ползункам.
- [ ] Настроить цикл обновления верхнего монитора железа через `root.after(2000, update_hw_labels)` (чтение полей из HardwareMonitor).

### Шаг 4: Интеграция запуска и быстрых пресетов для агентов (2 часа)
- [ ] Подключить `ServerManager` к кнопкам «Запустить» / «Стоп».
- [ ] Реализовать перехват закрытия окна (`self.protocol("WM_DELETE_WINDOW", self.on_close)`), чтобы при выходе из GUI процесс llama-server гарантированно завершался и освобождал видеопамять.
- [ ] Добавить 2 кнопки быстрого переключения в верхней панели:
    - Режим «Быстрый воркер (9B / 64k)» — выставляет Bonsai-2-9B, ctx=65536, kv=q8_0, ngl=40.
    - Режим «Архитектор (27B / 6k)» — выставляет Bonsai-2.5-27B, ctx=6144, kv=q4_0, ngl=53.

### Шаг 5: Финальная прошивка и валидация (1–2 часа)
- [ ] Провести полный цикл: выбрать режим, нажать "Запустить", проверить, что nvidia-smi показывает правильный расход, что интерфейс не дергается.
- [ ] Проверить极端ные случаи: ctx слишком большой, NGL слишком большая/маленькая.
- [ ] Убедиться, что при выходе из программы процесс убивается полностью.

---

## 4. Риски и допущения

- **NVIDIA driver bug**: На Windows драйвер WDDM может молча сбрасывать страницы в ОЗУ при переполнении VRAM. Формула в calculator.py учитывает это через `SAFETY_MARGIN_MB = 180`.
- **llama-server флаги**: Точные флаги `-fa` и `--cache-type-*` нужно проверить в официальной документации llama.cpp, под PTQ1_0 quantization.
- **RTX 2060 Mobile лимиты**: Максимум ~100W TGP,实际应用中 доступно ~300–350 GB/s памяти, расчёты в calculator.py опорены на это.

---