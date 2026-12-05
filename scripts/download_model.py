"""Download a GGUF model from Hugging Face into ./models.

Examples:
  python scripts/download_model.py --repo wangzhang/gpt-oss-20b-abliterated-GGUF --file gpt-oss-20b-abliterated.Q4_K_M.gguf
  python scripts/download_model.py --preset small
"""
from __future__ import annotations

import argparse
import os
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "models")

PRESETS = {
    # Best uncensored MoE that fits 16 GB RAM (use a compact quant + mmap streaming)
    "gptoss": ("wangzhang/gpt-oss-20b-abliterated-GGUF", "gpt-oss-20b-abliterated.Q4_K_M.gguf"),
    # Small dense model for a fast smoke test of the engine
    "small": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
}


def download(repo: str, filename: str, dest_dir: str = MODELS) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"[skip] already exists: {dest}")
        return dest
    print(f"[get ] {url}\n       -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    print(f"\r       {done/1e9:.2f}/{total/1e9:.2f} GB ({pct}%)", end="")
        print()
    return dest


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo")
    p.add_argument("--file")
    p.add_argument("--preset", choices=list(PRESETS), help="use a built-in preset")
    args = p.parse_args(argv)
    if args.preset:
        repo, filename = PRESETS[args.preset]
    elif args.repo and args.file:
        repo, filename = args.repo, args.file
    else:
        print("specify --preset or --repo and --file", file=sys.stderr)
        sys.exit(2)
    path = download(repo, filename)
    print(f"[done] {path}")


if __name__ == "__main__":
    main()