import customtkinter as ctk

from core.hardware import HardwareMonitor


class TopMonitor(ctk.CTkFrame):
    def __init__(self, parent, hw: HardwareMonitor, router=None):
        super().__init__(parent)
        self.hw = hw
        self.router = router
        self.vram_label = ctk.CTkLabel(self, text="VRAM: 0 / 0 MB")
        self.vram_label.pack(side="left", padx=8)
        self.ram_label = ctk.CTkLabel(self, text="RAM: 0 / 0 GB")
        self.ram_label.pack(side="left", padx=8)
        self.phase_label = ctk.CTkLabel(self, text="Phase: idle")
        self.phase_label.pack(side="right", padx=8)

    def update(self):
        s = self.hw.get_stats()
        self.vram_label.configure(text=f"VRAM: {s.vram_free_mb:.0f} / {s.vram_total_mb:.0f} MB")
        self.ram_label.configure(text=f"RAM: {s.ram_free_gb:.1f} / {s.ram_total_gb:.1f} GB")
        if self.router is not None:
            phase = self.router.active_role or "idle"
        else:
            phase = "idle"
        self.phase_label.configure(text=f"Phase: {phase}")
        self.after(1000, self.update)