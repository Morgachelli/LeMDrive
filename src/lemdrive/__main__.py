"""LeMDrive CLI: run the OpenAI-compatible server.

Usage:
  python -m lemdrive --model models/gpt-oss-20b-Q4_K_M.gguf --port 8080 --n-cpu-moe 20 -c 16384
"""
from __future__ import annotations

import argparse

import uvicorn

from .engine.config import EngineConfig
from .engine.engine import LeMDriveEngine
from .server.api import create_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lemdrive")
    p.add_argument("--model", required=True, help="path to GGUF model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("-c", "--num-ctx", type=int, default=8192)
    p.add_argument("--n-cpu-moe", type=int, default=0,
                   help="number of MoE layers whose experts stay on CPU")
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--kv-dtype", default="f16", choices=["f16", "q8_0", "q4_0"])
    p.add_argument("--tokenizer-repo", default="")
    p.add_argument("--tokenizer-path", default="")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = EngineConfig(
        model_path=args.model,
        device=args.device,
        num_ctx=args.num_ctx,
        n_cpu_moe=args.n_cpu_moe,
        n_gpu_layers=args.n_gpu_layers,
        kv_dtype=args.kv_dtype,
        tokenizer_repo=args.tokenizer_repo,
        tokenizer_path=args.tokenizer_path,
    )
    engine = LeMDriveEngine(cfg).load()
    app = create_app(engine)
    print(f"[LeMDrive] serving on http://{args.host}:{args.port}/v1")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()