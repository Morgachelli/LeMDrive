# LeMDrive

Собственный движок инференса LLM (НЕ llama.cpp) с **раскладкой MoE-экспертов по
уровням памяти** (VRAM → pinned RAM → disk-mmap) и **OpenAI-совместимым
HTTP-сервером** (URL для агентов).

## Цель

- Быстрый локальный инференс на слабом железе за счёт MoE: «горячие» эксперты и
  attention — в VRAM, «холодные» эксперты стримятся из RAM/диска.
- Единая точка инференса по URL: `http://127.0.0.1:8080/v1` — подключайте агентов
  (Kilo, Cline, Aider, Continue) через `base_url`.
- Узкая специализация под одну модель erlaubt максимально эффективные ядра/раскладку.

## Железо (baseline)

RTX 2060 6 ГБ + 16 ГБ DDR4 + i5-9300H. Подробности и бенчмарки — в
[`БЕНЧМАРКИ_И_НАСТРОЙКИ.md`](БЕНЧМАРКИ_И_НАСТРОЙКИ.md). План бенчмаркинга (перебор
конфигураций × моделей × квантов) — в [`ПЛАН_РАЗРАБОТКИ.md`](ПЛАН_РАЗРАБОТКИ.md) §9.

## Модель

Основной таргет — **gpt-oss-20b abliterated** (MoE 3.6B активных, uncensored),
самый «умный» из влезающих в 16 ГБ RAM. Для быстрого smoke-теста — Qwen2.5-0.5B.

## Установка (локально, без засорения системы)

Всё ставится в `.venv` внутри папки (в git не попадает):

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv\Scripts\python.exe numpy gguf fastapi "uvicorn[standard]" requests tokenizers torchao
```

## Загрузка модели (в ./models)

```powershell
& .venv\Scripts\python.exe scripts\download_model.py --preset small     # smoke-тест
& .venv\Scripts\python.exe scripts\download_model.py --preset gptoss    # боевая MoE
```

## Запуск сервера (URL для агентов)

```powershell
& .venv\Scripts\python.exe -m lemdrive --model models\gpt-oss-20b-abliterated.Q4_K_M.gguf --n-cpu-moe 20 -c 16384 --port 8080
```

Проверка:

```powershell
curl.exe http://127.0.0.1:8080/v1/models
curl.exe -X POST http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":32}'
```

Подключение агента: `base_url = http://127.0.0.1:8080/v1`, `api_key = x`.

## Архитектура

```
agents ──► HTTP (OpenAI) ──► LeMDrive Engine
                              ├─ loader (свой GGUF, без llama.cpp)
                              ├─ memory (VRAM/pinned/mmap тиры)
                              ├─ placement planner (n_cpu_moe, n_gpu_layers)
                              ├─ MoE router + expert streaming
                              ├─ GQA attention + RoPE + paged/quant KV
                              └─ sampler
```

## Статус / честный вердикт

- 20 ток/с — достижимо на MoE при ctx ≤ 16–32k.
- 200k контекста + 20 ток/с — **недостижимо** на 6 ГБ VRAM + 16 ГБ RAM (KV 200k > RAM).
- Движок — MVP: корректность и API проверяются на small-модели; нативный CUDA-путь
  (свои ядра) добавляется, если замеры потребуют (нужны MSVC + CUDA Toolkit).

## Roadmap

1. Каркас (dense) — загрузка, forward, sampling, API. ← сейчас
2. MoE + placement planner (n_cpu_moe, streaming экспертов).
3. Квантование (torchao int4/int8), paged KV, prompt-cache.
4. Нативные CUDA-ядра (при необходимости) + батчинг.
5. Профиль железа + кэш бенчмарков + автоподбор.