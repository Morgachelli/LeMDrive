"""Benchmark runner that ALWAYS records the configuration in the report.

Usage:
  python scripts/benchmark.py --model models/x.gguf --device cuda -c 8192 \
      --n-cpu-moe 20 --tokenizer-repo Qwen/Qwen2.5-0.5B-Instruct --max-tokens 128 \
      --prompt "Write a 200 word essay about the ocean."

Prints a report block (config + results) and, with --out, appends it to a file.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import torch

from lemdrive.engine.config import EngineConfig
from lemdrive.engine.engine import LeMDriveEngine


def hw_summary() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["vram_gib"] = round(p.total_memory / 1024 ** 3, 2)
    return info


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("-c", "--num-ctx", type=int, default=8192)
    p.add_argument("--n-cpu-moe", type=int, default=0)
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--kv-dtype", default="f16", choices=["f16", "q8_0", "q4_0"])
    p.add_argument("--tokenizer-repo", default="")
    p.add_argument("--tokenizer-path", default="")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prompt", default="Write a 200 word essay about the ocean.")
    p.add_argument("--out", default="", help="append report to this file")
    args = p.parse_args(argv)

    cfg = EngineConfig(
        model_path=args.model, device=args.device, num_ctx=args.num_ctx,
        n_cpu_moe=args.n_cpu_moe, n_gpu_layers=args.n_gpu_layers, kv_dtype=args.kv_dtype,
        tokenizer_repo=args.tokenizer_repo, tokenizer_path=args.tokenizer_path,
    )
    t0 = time.time()
    eng = LeMDriveEngine(cfg).load()
    load_s = time.time() - t0
    r = eng.generate(args.prompt, max_tokens=args.max_tokens)

    report = {
        "config": {
            "model": os.path.basename(args.model), "device": cfg.device,
            "num_ctx": cfg.num_ctx, "n_cpu_moe": cfg.n_cpu_moe,
            "n_gpu_layers": cfg.n_gpu_layers, "kv_dtype": cfg.kv_dtype,
            "dtype": cfg.dtype, "max_tokens": args.max_tokens,
            "tokenizer_repo": cfg.tokenizer_repo, "pin_memory": cfg.pin_memory,
            "use_mmap": cfg.use_mmap,
        },
        "hardware": hw_summary(),
        "results": {
            "load_s": round(load_s, 2), "prompt_tokens_est": len(eng.tok.encode(args.prompt)),
            "gen_tokens": r.tokens, "eval_ms": round(r.eval_ms, 1),
            "prompt_eval_ms": round(r.prompt_eval_ms, 1),
            "tok_s": round(r.tok_s, 2),
            "text_preview": r.text[:120],
        },
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()