import json
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from core.profiles import PROFILES, ROUTE_PRESETS
from core.session_guard import SessionGuard


class RouterProxy:
    def __init__(self, server_manager, stats_provider, models_dir: str = "models",
                 proxy_port: int = 8080, backend_port: int = 8081):
        self.server = server_manager
        self.get_stats = stats_provider
        self.models_dir = Path(models_dir)
        self.proxy_port = proxy_port
        self.backend_url = f"http://127.0.0.1:{backend_port}"
        self.active_role: str | None = None
        self._swap_lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self.guard = SessionGuard(backend_url=self.backend_url)
        self._last_role: str | None = None
        self._last_messages: list = []
        self._last_ctx: int = 0

    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    data = {"object": "list", "data": [{"id": r, "object": "model"} for r in ROUTE_PRESETS]}
                    self._send_json(200, data)
                else:
                    self._proxy_raw("GET", None)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw_body = self.rfile.read(length) if length > 0 else b""
                if self.path == "/v1/chat/completions" and raw_body:
                    try:
                        payload = json.loads(raw_body.decode("utf-8"))
                        role = proxy._resolve_role(payload)
                        if not proxy.server.is_running():
                            proxy._ensure_model(role)
                        else:
                            proxy._wait_backend_ready()
                        proxy._last_role = role
                        proxy._last_messages = payload.get("messages", [])
                        proxy._last_ctx = ROUTE_PRESETS[role].ctx
                        raw_body = json.dumps(payload).encode("utf-8")
                    except Exception as exc:
                        self._send_json(503, {"error": {"message": f"Router swap error: {exc}"}})
                        return
                self._proxy_raw("POST", raw_body)

            def _send_json(self, code: int, obj: dict):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _proxy_raw(self, method: str, body: bytes | None):
                req = urllib.request.Request(f"{proxy.backend_url}{self.path}", data=body, method=method)
                if "Content-Type" in self.headers:
                    req.add_header("Content-Type", self.headers["Content-Type"])
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        self.send_response(resp.status)
                        for k, v in resp.headers.items():
                            if k.lower() not in ("transfer-encoding", "connection"):
                                self.send_header(k, v)
                        self.end_headers()
                        full_response_text = ""
                        while chunk := resp.read(4096):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            try:
                                text = chunk.decode("utf-8", errors="ignore")
                                for line in text.splitlines():
                                    line = line.strip()
                                    if line.startswith("data: ") and line != "data: [DONE]":
                                        try:
                                            obj = json.loads(line[6:])
                                            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                            if delta:
                                                full_response_text += delta
                                        except Exception:
                                            pass
                            except Exception:
                                pass
                        if body is not None and proxy._last_role:
                            try:
                                status = proxy.guard.record_and_check(
                                    proxy._last_role,
                                    proxy._last_messages,
                                    full_response_text,
                                    proxy._last_ctx,
                                    proxy.get_stats().vram_free_mb,
                                )
                                if status.action == "ERASE_SLOT":
                                    proxy.guard.erase_slot()
                                elif status.action == "HARD_RESTART":
                                    proxy.server.stop()
                                    proxy.active_role = None
                            except Exception:
                                pass
                except urllib.error.HTTPError as err:
                    self.send_response(err.code)
                    self.end_headers()
                    self.wfile.write(err.read())
                except Exception as exc:
                    self._send_json(502, {"error": {"message": f"Backend unreachable: {exc}"}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.proxy_port), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _resolve_role(self, payload: dict) -> str:
        requested = str(payload.get("model", "")).lower().strip()
        if requested in ROUTE_PRESETS:
            role = requested
        else:
            role = "code"
        approx_chars = sum(len(str(m.get("content", ""))) for m in payload.get("messages", []))
        if approx_chars > 42000:
            return "code"
        preset = ROUTE_PRESETS[role]
        est = self.guard.estimate_tokens(payload.get("messages", []))
        if est > int(preset.ctx * 0.85):
            payload["messages"] = self.guard.compact_messages(payload.get("messages", []), preset.ctx)
        return role

    def _ensure_model(self, role: str) -> None:
        with self._swap_lock:
            if self.active_role == role and self.server.is_running():
                return
            preset = ROUTE_PRESETS[role]
            profile = PROFILES[preset.model_id]
            model_path = str(self.models_dir / profile.filename)

            if self.server.is_running():
                self.server.stop()
                self._wait_memory_release()

            ok = self.server.start(
                model_path=model_path,
                port=int(self.backend_url.rsplit(":", 1)[1]),
                ctx=preset.ctx,
                ngl=preset.ngl,
                kv_type=preset.kv_type,
                flash_attn=True,
                extra_args=profile.extra_args,
            )
            if not ok:
                raise RuntimeError(f"Failed to start llama-server for role '{role}'")
            self._wait_backend_ready()
            self.active_role = role

    def _wait_memory_release(self, timeout: float = 8.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            stats = self.get_stats()
            if stats.vram_free_mb >= 4800.0 and stats.ram_free_gb >= 4.0:
                return
            time.sleep(0.3)

    def _wait_backend_ready(self, timeout: float = 90.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{self.backend_url}/health", timeout=1.0) as r:
                    if r.status == 200:
                        return
            except urllib.error.HTTPError as err:
                if err.code == 503:
                    time.sleep(0.4)
                    continue
            except Exception:
                time.sleep(0.4)
        raise TimeoutError("Backend /health check timed out")