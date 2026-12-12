import tkinter as tk


class MemoryBar(tk.Canvas):
    def __init__(self, parent, **kwargs):
        kwargs.setdefault("height", 24)
        super().__init__(parent, **kwargs)
        self.configure(highlightthickness=0, bg="#1e1e2e")

    def draw(self, weights_mb: float, kv_mb: float, overhead_mb: float, free_mb: float, total_mb: float):
        self.delete("all")
        w = max(self.winfo_width(), 1)
        h = max(self.winfo_height(), 1)

        if total_mb <= 0:
            total_mb = 6144.0

        def px(mb: float) -> float:
            return (mb / total_mb) * w

        x = 0
        segments = [
            (weights_mb, "#3b82f6"),
            (kv_mb, "#10b981"),
            (overhead_mb, "#64748b"),
        ]

        for mb, color in segments:
            seg_w = px(mb)
            if seg_w > 0:
                x2 = min(x + seg_w, w)
                self.create_rectangle(x, 0, x2, h, fill=color, width=0)
                x = x2

        if x < w:
            remaining = total_mb - (weights_mb + kv_mb + overhead_mb)
            occupied = weights_mb + kv_mb + overhead_mb
            free_px = px(remaining) if remaining > 0 else 0
            self.create_rectangle(x, 0, min(x + free_px, w), h, fill="#334155", width=0)
            x += free_px

        if x < w:
            self.create_rectangle(x, 0, w, h, fill="#ef4444", width=0)

        self.create_rectangle(0, 0, w, h, outline="#475569", width=1)

    def clear(self):
        self.delete("all")
        w = max(self.winfo_width(), 1)
        h = max(self.winfo_height(), 1)
        self.create_rectangle(0, 0, w, h, fill="#334155", width=0)
        self.create_rectangle(0, 0, w, h, outline="#475569", width=1)