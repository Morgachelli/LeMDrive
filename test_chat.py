import json
import threading
import time
import urllib.request
import urllib.error
import customtkinter as ctk

API_URL = "http://127.0.0.1:8080/v1/chat/completions"

class TestChatApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Bonsai Router — Тестовый чат")
        self.geometry("760x580")
        ctk.set_appearance_mode("dark")

        self.messages: list[dict] = [
            {"role": "system", "content": "Ты полезный ассистент по программированию. Отвечай кратко и по делу."}
        ]
        self._build_ui()

    def _build_ui(self):
        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=10, pady=(10, 5))

        ctk.CTkLabel(top, text="Роль (model):").pack(side="left", padx=(10, 5), pady=8)
        self.role_var = ctk.StringVar(value="code")
        ctk.CTkSegmentedButton(top, values=["plan", "code", "review"], variable=self.role_var).pack(side="left", padx=5)

        ctk.CTkButton(top, text="Очистить чат", width=110, fg_color="#475569", command=self._clear_chat).pack(side="right", padx=10)

        self.stats_label = ctk.CTkLabel(self, text="Готов к тесту | Endpoint: http://127.0.0.1:8080/v1/chat/completions", text_color="#94a3b8")
        self.stats_label.pack(fill="x", padx=15, pady=(0, 5))

        self.chat_box = ctk.CTkTextbox(self, wrap="word", font=("Consolas", 13))
        self.chat_box.pack(fill="both", expand=True, padx=10, pady=5)
        self.chat_box.configure(state="disabled")

        bottom = ctk.CTkFrame(self)
        bottom.pack(fill="x", padx=10, pady=(5, 10))

        self.input_entry = ctk.CTkEntry(bottom, placeholder_text="Введите тестовый промпт (Enter — отправить)...")
        self.input_entry.pack(side="left", fill="x", expand=True, padx=(10, 5), pady=10)
        self.input_entry.bind("<Return>", lambda _e: self._on_send())

        self.send_btn = ctk.CTkButton(bottom, text="Отправить", width=100, command=self._on_send)
        self.send_btn.pack(side="right", padx=(5, 10), pady=10)

    def _append_text(self, text: str):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", text)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _clear_chat(self):
        self.messages = [self.messages[0]]
        self.chat_box.configure(state="normal")
        self.chat_box.delete("1.0", "end")
        self.chat_box.configure(state="disabled")
        self.stats_label.configure(text="История очищена")

    def _on_send(self):
        prompt = self.input_entry.get().strip()
        if not prompt or self.send_btn.cget("state") == "disabled":
            return

        role = self.role_var.get()
        self.input_entry.delete(0, "end")
        self.send_btn.configure(state="disabled")
        self.messages.append({"role": "user", "content": prompt})

        self._append_text(f"\n[Вы -> {role}]: {prompt}\n[{role}]: ")
        self.stats_label.configure(text=f"Ожидание ответа от '{role}' (идёт Hot-Swap или генерация)...")

        threading.Thread(target=self._stream_request, args=(role,), daemon=True).start()

    def _stream_request(self, role: str):
        payload = {
            "model": role,
            "messages": self.messages,
            "stream": True,
            "temperature": 0.6,
            "max_tokens": 2048,
        }
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        chunks_count = 0
        full_reply = []

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    delta_obj = chunk.get("choices", [{}])[0].get("delta", {})
                    delta = delta_obj.get("content") or delta_obj.get("reasoning_content") or ""
                    if delta:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks_count += 1
                        full_reply.append(delta)
                        self.after(0, self._append_text, delta)

            t_end = time.perf_counter()
            reply_text = "".join(full_reply)
            self.messages.append({"role": "assistant", "content": reply_text})

            ttft = (t_first - t_start) if t_first else (t_end - t_start)
            gen_time = max(0.01, t_end - (t_first or t_start))
            tps = chunks_count / gen_time
            summary = f"Роль: {role} | TTFT (включая swap): {ttft:.2f}с | Скорость: ~{tps:.1f} tok/s | Чанков: {chunks_count}"
            self.after(0, lambda: self.stats_label.configure(text=summary))
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                body = ""
            self.after(0, self._append_text, f"\n[HTTP {exc.code}]: {body}\n")
            self.after(0, lambda: self.stats_label.configure(text=f"HTTP {exc.code}"))
        except Exception as exc:
            self.after(0, self._append_text, f"\n[ОШИБКА]: {exc}\n")
            self.after(0, lambda: self.stats_label.configure(text="Ошибка запроса (проверьте, запущен ли лаунчер)"))
        finally:
            self.after(0, lambda: self.send_btn.configure(state="normal"))

if __name__ == "__main__":
    app = TestChatApp()
    app.mainloop()
