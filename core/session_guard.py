import json
import time
import urllib.request
from pathlib import Path
from core.schemas import GuardStatus

CHARS_PER_TOKEN = 3.2
MAX_LOG_BYTES = 5 * 1024 * 1024


class SessionGuard:
    def __init__(self, log_path: str = "logs/session_history.jsonl",
                 backend_url: str = "http://127.0.0.1:8081"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.backend_url = backend_url.rstrip("/")

    def estimate_tokens(self, messages: list[dict], response_text: str = "") -> int:
        total_chars = len(response_text)
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        total_chars += len(str(part.get("text", "")))
        return int(total_chars / CHARS_PER_TOKEN)

    def record_and_check(
        self,
        role: str,
        messages: list[dict],
        response_text: str,
        max_ctx: int,
        vram_free_mb: float,
    ) -> GuardStatus:
        est_tokens = self.estimate_tokens(messages, response_text)
        self._write_log(role, est_tokens, response_text)

        ratio = round(est_tokens / max(1, max_ctx), 3)

        if vram_free_mb < 120.0:
            action = "HARD_RESTART"
        elif est_tokens >= int(max_ctx * 0.90):
            action = "ERASE_SLOT"
        else:
            action = "OK"

        return GuardStatus(
            est_tokens=est_tokens,
            max_ctx=max_ctx,
            usage_ratio=ratio,
            action=action,
        )

    def erase_slot(self) -> bool:
        req = urllib.request.Request(
            f"{self.backend_url}/slots/0?action=erase",
            data=b"",
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def compact_messages(self, messages: list[dict], max_ctx: int) -> list[dict]:
        if len(messages) <= 3:
            return messages

        target_chars = int(max_ctx * 0.65 * CHARS_PER_TOKEN)
        head = [messages[0]] if messages and messages[0].get("role") == "system" else []
        tail = list(messages[-2:])
        compacted = head + tail

        while len(compacted) > 1 and sum(len(str(m.get("content", ""))) for m in compacted) > target_chars:
            if len(compacted) > 2:
                compacted.pop(1)
            else:
                break

        return compacted

    def _write_log(self, role: str, est_tokens: int, response_text: str) -> None:
        try:
            if self.log_path.exists() and self.log_path.stat().st_size > MAX_LOG_BYTES:
                bak_path = self.log_path.with_suffix(".jsonl.bak")
                if bak_path.exists():
                    bak_path.unlink()
                self.log_path.rename(bak_path)

            entry = {
                "ts": round(time.time(), 2),
                "role": role,
                "est_tokens": est_tokens,
                "response": response_text,
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass