import subprocess
import threading
import time

import psutil

from core.schemas import HardwareStats


class HardwareMonitor:
    def __init__(self, use_mock: bool = False, interval: float = 2.0):
        self.use_mock = use_mock
        self.interval = interval
        self.stats = HardwareStats(6144.0, 5450.0, 48, 16.0, 9.5)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if not self.use_mock:
            self._thread.start()

    def stop(self):
        self._stop_event.set()

    def get_stats(self) -> HardwareStats:
        if self.use_mock:
            return HardwareStats(6144.0, 5450.0, 48, 16.0, 9.5)
        return self.stats

    def _loop(self):
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        while not self._stop_event.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.total,memory.free,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    creationflags=creationflags,
                    text=True,
                    timeout=2.0,
                )
                total, free, temp = map(float, out.strip().split(","))
                ram = psutil.virtual_memory()
                ram_total = round(ram.total / (1024 ** 3), 1)
                ram_free = round(ram.available / (1024 ** 3), 1)
                self.stats = HardwareStats(total, free, int(temp), ram_total, ram_free)
            except Exception:
                pass
            time.sleep(self.interval)