import customtkinter as ctk

from core.hardware import HardwareMonitor
from core.router_proxy import RouterProxy
from core.server_manager import ServerManager
from ui.calc_panel import CalcPanel
from ui.controls_panel import ControlsPanel
from ui.top_monitor import TopMonitor


class MainWindow(ctk.CTk):
    def __init__(self, use_mock: bool = True):
        super().__init__()
        self.title("Bonsai Launcher")
        self.geometry("780x560")
        self.hw = HardwareMonitor(use_mock=use_mock)
        self.hw.start()
        self.server = ServerManager()
        self.router = RouterProxy(self.server, self.hw.get_stats)
        self.router.start()

        self.top = TopMonitor(self, self.hw, self.router)
        self.top.pack(fill="x")
        self.calc = CalcPanel(self, self.hw)
        self.calc.pack(fill="both", expand=True)
        self.controls = ControlsPanel(self, self.server, self.router, self.on_start, self.on_stop)
        self.controls.pack(fill="both", expand=True)

        self.top.update()
        self.controls._poll_logs()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_start(self, role):
        self.controls.append_log(f"request {role}")

    def on_stop(self):
        self.server.stop()
        self.router.active_role = None
        self.controls.append_log("stopped")

    def on_close(self):
        self.router.stop()
        self.server.stop()
        self.hw.stop()
        self.destroy()