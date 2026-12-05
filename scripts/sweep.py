"""Sweep configs x models x quants, append config+results to docs/bench_results.md.

Each run goes through scripts/benchmark.py so every report line carries its
configuration. Re-running the same config is skipped via a config-hash cache.

Usage:
  python scripts/sweep.py --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
      --tokenizer-repo Qwen/Qwen2.5-0.5B-Instruct \
      --devices cuda,cpu --kv f16,q8_0 --ctx 2048,8192 --max-tokens 32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "bench_results.md")
CACHE = os.path.join(ROOT, "docs", ".bench_cache.json")


def key(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def load_cache() -> dict:
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(c: dict):
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(c, f)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer-repo", default="")
    p.add_argument("--devices", default="cuda")
    p.add_argument("--kv", default="f16")
    p.add_argument("--ctx", default="2048")
    p.add_argument("--n-cpu-moe", default="0")
    p.add_argument("--max-tokens", type=int, default=32)
    args = p.parse_args(argv)

    devices = args.devices.split(",")
    kvs = args.kv.split(",")
    ctxs = [int(x) for x in args.ctx.split(",")]
    cpu_moes = [int(x) for x in args.n_cpu_moe.split(",")]

    cache = load_cache()
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8")

    for dev in devices:
        for kv in kvs:
            for ctx in ctxs:
                for ncm in cpu_moes:
                    cfg = {"model": os.path.basename(args.model), "device": dev,
                           "kv": kv, "ctx": ctx, "n_cpu_moe": ncm,
                           "max_tokens": args.max_tokens}
                    h = key(cfg)
                    if h in cache:
                        print(f"[skip] {cfg}")
                        continue
                    print(f"[run ] {cfg}")
                    cmd = [py, os.path.join(HERE, "benchmark.py"),
                           "--model", args.model, "--device", dev,
                           "-c", str(ctx), "--kv-dtype", kv,
                           "--n-cpu-moe", str(ncm), "--max-tokens", str(args.max_tokens),
                           "--out", OUT]
                    if args.tokenizer_repo:
                        cmd += ["--tokenizer-repo", args.tokenizer_repo]
                    subprocess.run(cmd, env=env, check=False)
                    cache[h] = cfg
                    save_cache(cache)


if __name__ == "__main__":
    main()