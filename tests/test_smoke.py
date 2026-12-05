"""Smoke test: engine boots, generates, and the API responds.

Run:  .venv\Scripts\python.exe -m pytest tests\test_smoke.py -q
Requires a model at models/ (set LEMDRIVE_MODEL env or pass --model).
"""
import os

import pytest

from lemdrive.engine.config import EngineConfig
from lemdrive.engine.engine import LeMDriveEngine

MODEL = os.environ.get("LEMDRIVE_MODEL", "")


@pytest.mark.skipif(not MODEL or not os.path.exists(MODEL), reason="no model")
def test_generate():
    cfg = EngineConfig(model_path=MODEL, device="cuda", num_ctx=2048)
    eng = LeMDriveEngine(cfg).load()
    r = eng.generate("Hello", max_tokens=8)
    assert r.tokens > 0
    assert isinstance(r.text, str)


def test_config_defaults():
    cfg = EngineConfig()
    assert cfg.num_ctx == 8192
    assert cfg.device == "cuda"