import customtkinter as ctk

from core.calculator import calculate_memory
from core.profiles import PROFILES
from core.schemas import HardwareStats


class CalcPanel(ctk.CTkFrame):
    def __init__(self, parent, hw):
        super().__init__(parent)
        self.hw = hw
        self.model_var = ctk.StringVar(value=list(PROFILES.keys())[0])
        ctk.CTkLabel(self, text="Model").pack()
        ctk.CTkOptionMenu(self, variable=self.model_var, values=list(PROFILES.keys())).pack()

        ctk.CTkLabel(self, text="Context").pack()
        self.ctx_slider = ctk.CTkSlider(self, from_=512, to=65536, number_of_steps=127)
        self.ctx_slider.pack(fill="x")
        self.ctx_slider.set(4096)

        ctk.CTkLabel(self, text="NGL").pack()
        self.ngl_slider = ctk.CTkSlider(self, from_=0, to=64, number_of_steps=64)
        self.ngl_slider.pack(fill="x")
        self.ngl_slider.set(40)

        self.weights_bar = ctk.CTkProgressBar(self)
        self.weights_bar.pack(fill="x", pady=2)
        self.kv_bar = ctk.CTkProgressBar(self)
        self.kv_bar.pack(fill="x", pady=2)
        self.total_bar = ctk.CTkProgressBar(self)
        self.total_bar.pack(fill="x", pady=2)

        self.status_label = ctk.CTkLabel(self, text="Status: -")
        self.status_label.pack()

        self.ctx_slider.configure(command=lambda v: self.recalc())
        self.ngl_slider.configure(command=lambda v: self.recalc())
        self.model_var.trace_add("write", lambda *a: self.recalc())
        self.recalc()

    def recalc(self):
        profile = PROFILES[self.model_var.get()]
        stats = self.hw.get_stats()
        ctx = int(self.ctx_slider.get())
        ngl = int(self.ngl_slider.get())
        pred = calculate_memory(profile, stats, ctx, ngl, "q8_0", True)
        total = stats.vram_total_mb or 1
        self.weights_bar.set(min(1.0, pred.weights_vram_mb / total))
        self.kv_bar.set(min(1.0, pred.kv_cache_mb / total))
        self.total_bar.set(min(1.0, pred.total_vram_needed_mb / total))
        self.status_label.configure(text=f"Status: {pred.status} | t/s ~{pred.est_tps}")