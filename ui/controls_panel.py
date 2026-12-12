import os
from pathlib import Path

import customtkinter as ctk

from core.profiles import PROFILES, ROUTE_PRESETS
from core.server_manager import ServerManager


class ControlsPanel(ctk.CTkFrame):
    def __init__(self, parent, server: ServerManager, router, on_start, on_stop):
        super().__init__(parent)
        self.server = server
        self.router = router
        self.on_start_cb = on_start
        self.on_stop_cb = on_stop
        for role in ("plan", "code", "review"):
            ctk.CTkButton(self, text=role, command=lambda r=role: self.start_role(r)).pack(side="left", padx=4)
        ctk.CTkButton(self, text="Stop", command=self.stop).pack(side="left", padx=4)
        self.log_box = ctk.CTkTextbox(self, height=80)
        self.log_box.pack(fill="both", expand=True, pady=4)

    def append_log(self, line: str):
        self.log_box.insert("end", line + "\n")
        self.log_box.see("end")

    def _poll_logs(self):
        for line in self.server.pop_logs():
            self.append_log(line)
        self.after(300, self._poll_logs)

    def start_role(self, role: str):
        preset = ROUTE_PRESETS[role]
        profile = PROFILES[preset.model_id]
        model_path = os.path.join("models", profile.filename)
        binary = "bin/llama-server.exe"
        if not Path(binary).exists():
            self.append_log(f"ERROR: {binary} not found")
            return
        if not Path(model_path).exists():
            self.append_log(f"ERROR: model not downloaded yet: {model_path}")
            return
        self.router.active_role = role
        ok = self.server.start(
            model_path=model_path,
            port=8081,
            ctx=preset.ctx,
            ngl=preset.ngl,
            kv_type=preset.kv_type,
            flash_attn=True,
            extra_args=profile.extra_args,
        )
        if ok:
            self.append_log(f"Started {role} ({profile.id})")
        else:
            self.append_log(f"Failed to start {role}")

    def stop(self):
        self.server.stop()
        self.append_log("stopped")