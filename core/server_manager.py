import re
import subprocess
import threading


class ServerManager:
    def __init__(self, binary_path: str = "bin/llama-server.exe"):
        self.binary_path = binary_path
        self.process = None
        self._logs: list[str] = []
        self._lock = threading.Lock()

    def start(self, model_path: str, port: int, ctx: int, ngl: int, kv_type: str, flash_attn: bool, extra_args: tuple[str, ...] = ()) -> bool:
        if self.is_running():
            self.stop()

        cmd = [
            self.binary_path,
            "-m", model_path,
            "--port", str(port),
            "-c", str(ctx),
            "-ngl", str(ngl),
            "-np", "1",
            "--cache-type-k", kv_type,
            "--cache-type-v", kv_type,
            "--min-p", "0",
        ]
        if flash_attn:
            cmd.extend(["-fa", "on"])
        if extra_args:
            cmd.extend(list(extra_args))

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=creationflags,
            )
        except Exception:
            return False

        threading.Thread(target=self._read_logs, daemon=True).start()
        return True

    def _read_logs(self):
        re_model_buf = re.compile(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s*MiB")
        re_kv_buf = re.compile(r"CUDA0 KV buffer size\s*=\s*([\d.]+)\s*MiB")

        for line in iter(self.process.stdout.readline, ""):
            with self._lock:
                self._logs.append(line.rstrip())
            m_mod = re_model_buf.search(line)
            if m_mod:
                pass
            m_kv = re_kv_buf.search(line)
            if m_kv:
                pass

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        if self.is_running():
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def pop_logs(self) -> list[str]:
        with self._lock:
            logs = list(self._logs)
            self._logs.clear()
        return logs