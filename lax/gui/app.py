"""Desktop Tkinter GUI for LAX: Animated Avatar, Voice Activity Level Meter, Live Streaming ASR Preview, Chat History, Mic Controls, Settings & Memory Inspector."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from lax.core.config import LaxConfig
from lax.core.ipc import EventType, IpcBus, IpcMessage
from lax.gui.avatar import AvatarCompositor
from lax.memory.db import MemoryDatabase


class LaxDesktopApp:
    """Main Tkinter desktop application running in the main process."""

    def __init__(self, config: LaxConfig, bus: IpcBus) -> None:
        self.config = config
        self.bus = bus
        self.memory_db = MemoryDatabase(config)
        self.owner_label: str = str(self.config.get("persona", "owner_label", "Owner"))

        self.root = tk.Tk()
        self.root.title(str(self.config.get("gui", "window_title", "LAX — Personal AI Companion")))
        w = int(self.config.get("gui", "width", 980))
        h = int(self.config.get("gui", "height", 680))
        self.root.geometry(f"{w}x{h}")
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.avatar = AvatarCompositor(config)
        self.mic_muted_var = tk.BooleanVar(value=False)
        self.headphone_var = tk.BooleanVar(value=bool(self.config.get("audio", "headphone_mode", False)))
        self.possessive_var = tk.BooleanVar(value=bool(self.config.get("persona", "mild_possessiveness", True)))
        self.state_text_var = tk.StringVar(value="STATE: IDLE")
        self.partial_asr_var = tk.StringVar(value="Voice Input: Waiting for 'Hey LAX'...")
        default_mood = str(self.config.get("persona", "default_mood", "playful")).title()
        self.emotion_text_var = tk.StringVar(value=f"Mood: {default_mood} | Signal: Neutral")
        self.ram_text_var = tk.StringVar(value="RAM: Monitoring...")

        self._build_layout()
        self._refresh_memory_list()

        fps = max(10, min(30, int(self.config.get("gui", "fps", 24))))
        self._frame_interval_ms = int(1000 / fps)
        self.root.after(self._frame_interval_ms, self._tick_avatar)
        self.root.after(40, self._poll_ipc_queue)

    def _build_layout(self) -> None:
        # Left Panel: Avatar Canvas + Voice Activity Indicator + Quick Controls
        left_frame = tk.Frame(self.root, bg="#1e293b", width=350, padx=14, pady=14)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        left_frame.pack_propagate(False)

        self.canvas = tk.Canvas(
            left_frame,
            width=320,
            height=360,
            bg="#0f172a",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.canvas.pack(pady=(0, 8))
        self._canvas_img_id = self.canvas.create_image(160, 180, anchor=tk.CENTER)
        self._canvas_notice_id = self.canvas.create_text(
            160,
            180,
            text=(
                "Place approved layered PNG art in:\n"
                "lax/gui/assets/\n\n"
                "body.png, eyes_open.png, eyes_closed.png,\n"
                "mouth_smile.png, mouth_open.png,\n"
                "mouth_neutral.png, blush_overlay.png"
            ),
            fill="#64748b",
            font=("Segoe UI", 9),
            justify=tk.CENTER,
            state=tk.HIDDEN if self.avatar.assets_available else tk.NORMAL,
        )

        # State Header + Graphical Voice Activity Level Meter
        self.vad_label = tk.Label(
            left_frame,
            textvariable=self.state_text_var,
            bg="#0f172a",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
            pady=4,
        )
        self.vad_label.pack(fill=tk.X, pady=(0, 4))

        vad_meter_frame = tk.Frame(left_frame, bg="#0f172a", padx=6, pady=4)
        vad_meter_frame.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            vad_meter_frame,
            text="MIC VAD",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Consolas", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.vad_meter_canvas = tk.Canvas(
            vad_meter_frame,
            width=235,
            height=12,
            bg="#1e293b",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.vad_meter_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._vad_bar_id = self.vad_meter_canvas.create_rectangle(0, 0, 0, 12, fill="#38bdf8", width=0)

        self.emotion_label = tk.Label(
            left_frame,
            textvariable=self.emotion_text_var,
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
        )
        self.emotion_label.pack(fill=tk.X, pady=(0, 4))

        # Enrollment Status Notice (Fail-Closed Visibility)
        emb_path = self.config.resolve_path(
            self.config.get("speaker", "embedding_path", "data/speaker/owner_embedding.npy")
        )
        spk_model = self.config.resolve_path(
            self.config.get("speaker", "model_path", "models/sherpa/wespeaker_en_voxceleb_CAM++.onnx")
        )
        spk_enabled = bool(self.config.get("speaker", "enabled", True))
        if spk_enabled and (not emb_path.is_file() or not spk_model.is_file()):
            init_spk_msg = "Voice not enrolled (Run: python -m lax.scripts.enroll_speaker)"
            init_spk_fg = "#fbbf24"
        else:
            init_spk_msg = "Owner Voiceprint: Enrolled & Active"
            init_spk_fg = "#34d399"

        self.speaker_status_var = tk.StringVar(value=init_spk_msg)
        self.speaker_status_label = tk.Label(
            left_frame,
            textvariable=self.speaker_status_var,
            bg="#0f172a",
            fg=init_spk_fg,
            font=("Segoe UI", 8, "bold"),
            wraplength=310,
            pady=4,
        )
        self.speaker_status_label.pack(fill=tk.X, pady=(0, 6))

        # Microphone & Settings Toggles
        ctrl_frame = tk.LabelFrame(
            left_frame,
            text="Audio & Persona Controls",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=6,
        )
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))

        tk.Checkbutton(
            ctrl_frame,
            text="Mute Microphone",
            variable=self.mic_muted_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        tk.Checkbutton(
            ctrl_frame,
            text="Headphone Mode (Fast Barge-In)",
            variable=self.headphone_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        tk.Checkbutton(
            ctrl_frame,
            text="Mild Playful Possessiveness",
            variable=self.possessive_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        self.ram_label = tk.Label(
            left_frame,
            textvariable=self.ram_text_var,
            bg="#1e293b",
            fg="#64748b",
            font=("Consolas", 9),
        )
        self.ram_label.pack(side=tk.BOTTOM, anchor=tk.W)

        # Right Panel: Notebook Tabs (Conversation History & Long-Term Memory Manager)
        right_frame = tk.Frame(self.root, bg="#0f172a", padx=14, pady=14)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(right_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Conversation History
        chat_tab = tk.Frame(notebook, bg="#0f172a")
        notebook.add(chat_tab, text="Conversation")

        self.chat_box = tk.Text(
            chat_tab,
            bg="#0f172a",
            fg="#f1f5f9",
            font=("Segoe UI", 10),
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=12,
            pady=12,
            relief=tk.FLAT,
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.chat_box.tag_config("owner", foreground="#38bdf8", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("lax", foreground="#f472b6", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("system", foreground="#94a3b8", font=("Segoe UI", 9, "italic"))

        # Live streaming ASR partial caption bar
        self.partial_asr_label = tk.Label(
            chat_tab,
            textvariable=self.partial_asr_var,
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 9, "italic"),
            anchor=tk.W,
            padx=10,
            pady=4,
        )
        self.partial_asr_label.pack(fill=tk.X, pady=(0, 8))

        input_row = tk.Frame(chat_tab, bg="#0f172a")
        input_row.pack(fill=tk.X)

        self.entry = tk.Entry(
            input_row,
            bg="#1e293b",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self._send_text_message())

        tk.Button(
            input_row,
            text="Send",
            command=self._send_text_message,
            bg="#ec4899",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            input_row,
            text="Interrupt (Barge-In)",
            command=self._trigger_manual_barge_in,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT)

        # Tab 2: Long-Term Memory Controls (Correct / Delete / Add)
        mem_tab = tk.Frame(notebook, bg="#0f172a", padx=10, pady=10)
        notebook.add(mem_tab, text="Long-Term Memories (SQLite FTS5)")

        self.mem_listbox = tk.Listbox(
            mem_tab,
            bg="#1e293b",
            fg="#f1f5f9",
            selectbackground="#3b82f6",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
        )
        self.mem_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self._displayed_memory_ids: list[int] = []

        mem_btn_row = tk.Frame(mem_tab, bg="#0f172a")
        mem_btn_row.pack(fill=tk.X)

        tk.Button(
            mem_btn_row,
            text="Add Memory",
            command=self._add_memory_dialog,
            bg="#2563eb",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Edit / Correct Selected",
            command=self._edit_selected_memory,
            bg="#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Forget Selected",
            command=self._delete_selected_memory,
            bg="#dc2626",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Refresh",
            command=self._refresh_memory_list,
            bg="#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.RIGHT)

    def _update_vad_meter(self, rms: float, speech_active: bool) -> None:
        """Render real-time microphone RMS bar and speech activity color in the Voice Activity Indicator."""
        scaled = min(1.0, max(0.0, rms * 8.0))
        bar_width = int(round(scaled * 235))
        bar_color = "#34d399" if speech_active else "#38bdf8"
        self.vad_meter_canvas.coords(self._vad_bar_id, 0, 0, bar_width, 12)
        self.vad_meter_canvas.itemconfig(self._vad_bar_id, fill=bar_color)

    def _append_chat(self, speaker: str, text: str, tag: str) -> None:
        self.chat_box.configure(state=tk.NORMAL)
        self.chat_box.insert(tk.END, f"{speaker}: ", tag)
        self.chat_box.insert(tk.END, f"{text}\n\n")
        self.chat_box.see(tk.END)
        self.chat_box.configure(state=tk.DISABLED)

    def _send_text_message(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self._append_chat(self.owner_label, text, "owner")
        self.bus.safe_put(
            self.bus.brain_queue,
            IpcMessage(
                event=EventType.USER_TEXT_INPUT,
                source="gui",
                payload={"text": text, "speaker_verified": True},
            ),
        )

    def _trigger_manual_barge_in(self) -> None:
        msg = IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="gui")
        self.bus.safe_put(self.bus.audio_queue, msg)
        self.bus.safe_put(self.bus.speech_queue, msg)
        self.bus.safe_put(self.bus.brain_queue, msg)

    def _on_settings_toggled(self) -> None:
        payload = {
            "mic_muted": bool(self.mic_muted_var.get()),
            "headphone_mode": bool(self.headphone_var.get()),
            "mild_possessiveness": bool(self.possessive_var.get()),
        }
        for q in (self.bus.audio_queue, self.bus.brain_queue):
            self.bus.safe_put(q, IpcMessage(event=EventType.SETTINGS_UPDATED, source="gui", payload=payload))

    def _refresh_memory_list(self) -> None:
        self.mem_listbox.delete(0, tk.END)
        self._displayed_memory_ids.clear()
        records = self.memory_db.list_all_memories(limit=100)
        for rec in records:
            self._displayed_memory_ids.append(rec.id)
            self.mem_listbox.insert(tk.END, f"#{rec.id} [{rec.category}] (imp={rec.importance:.2f}) — {rec.content}")

    def _add_memory_dialog(self) -> None:
        content = simpledialog.askstring("Add Memory", "Enter a fact or preference for LAX to remember:", parent=self.root)
        if content and content.strip():
            self.memory_db.add_memory(content.strip(), category="manual", importance=0.85)
            self._refresh_memory_list()

    def _edit_selected_memory(self) -> None:
        sel = self.mem_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        mem_id = self._displayed_memory_ids[idx]
        current_text = self.mem_listbox.get(idx).split(" — ", 1)[-1]
        updated = simpledialog.askstring("Correct Memory", "Edit memory content:", initialvalue=current_text, parent=self.root)
        if updated and updated.strip():
            self.memory_db.update_memory_content(mem_id, updated.strip())
            self._refresh_memory_list()

    def _delete_selected_memory(self) -> None:
        sel = self.mem_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        mem_id = self._displayed_memory_ids[idx]
        self.memory_db.delete_memory_by_id(mem_id)
        self._refresh_memory_list()

    def _tick_avatar(self) -> None:
        photo, y_offset = self.avatar.get_current_frame()
        if photo is not None:
            self.canvas.itemconfig(self._canvas_notice_id, state=tk.HIDDEN)
            self.canvas.itemconfig(self._canvas_img_id, image=photo)
            self.canvas.coords(self._canvas_img_id, 160, 180 + y_offset)
        else:
            self.canvas.itemconfig(self._canvas_notice_id, state=tk.NORMAL)
        self.root.after(self._frame_interval_ms, self._tick_avatar)

    def _poll_ipc_queue(self) -> None:
        while True:
            msg = self.bus.safe_get(self.bus.gui_queue, timeout=0.0)
            if msg is None:
                break

            if msg.event == EventType.STATE_CHANGE:
                st = str(msg.payload.get("state", "IDLE"))
                self.state_text_var.set(f"STATE: {st}")
                if st == "IDLE":
                    self.avatar.reset_expression()
                    self.partial_asr_var.set("Voice Input: Waiting for 'Hey LAX'...")
                elif st == "LISTENING":
                    self.partial_asr_var.set("Voice Input: Listening...")
            elif msg.event == EventType.MIC_LEVEL:
                rms = float(msg.payload.get("rms", 0.0))
                active = bool(msg.payload.get("speech_active", False))
                self._update_vad_meter(rms, active)
            elif msg.event == EventType.SPEAKER_REJECTED:
                reason = str(msg.payload.get("reason", "Voice not enrolled or below cosine threshold"))
                self.speaker_status_var.set(f"Voice Rejected: {reason}")
                self.speaker_status_label.configure(fg="#f87171")
            elif msg.event == EventType.ASR_PARTIAL_TEXT:
                partial = str(msg.payload.get("text", "")).strip()
                if partial:
                    self.partial_asr_var.set(f"Listening: {partial} ...")
            elif msg.event == EventType.ASR_FINAL_TEXT:
                final_txt = str(msg.payload.get("text", ""))
                self.partial_asr_var.set(f"Recognized: {final_txt}")
                self._append_chat(f"{self.owner_label} (Voice)", final_txt, "owner")
            elif msg.event == EventType.LLM_SENTENCE_READY:
                self._append_chat("LAX", str(msg.payload.get("sentence", "")), "lax")
            elif msg.event == EventType.AVATAR_EXPRESSION:
                expr = str(msg.payload.get("expression", "smiling"))
                mood = str(msg.payload.get("mood", "playful"))
                emo = str(msg.payload.get("emotion", "neutral"))
                self.avatar.expression = expr
                self.emotion_text_var.set(f"Mood: {mood.title()} | {self.owner_label} Signal: {emo.title()}")
            elif msg.event == EventType.PLAYBACK_LOUDNESS:
                self.avatar.audio_rms = float(msg.payload.get("rms", 0.0))
            elif msg.event == EventType.MEMORY_UPDATED:
                self._refresh_memory_list()
            elif msg.event == EventType.RAM_WARNING:
                rss = msg.payload.get("rss_mb", 0.0)
                avail = msg.payload.get("avail_mb", 0.0)
                is_crit = bool(msg.payload.get("is_critical", False))
                is_warn = bool(msg.payload.get("is_warning", False))
                if is_crit:
                    self.ram_text_var.set(f"CRITICAL RAM: {rss} MB used | {avail} MB free (Context pruned)")
                    self.ram_label.configure(fg="#ef4444")
                elif is_warn:
                    self.ram_text_var.set(f"LOW RAM WARNING: {rss} MB used | {avail} MB free")
                    self.ram_label.configure(fg="#fbbf24")
                else:
                    self.ram_text_var.set(f"RAM: {rss} MB used | {avail} MB free")
                    self.ram_label.configure(fg="#64748b")
            elif msg.event == EventType.AUTOMATION_CONFIRM_REQUEST:
                prompt_str = str(msg.payload.get("prompt", "Confirm risky action?"))
                approved = messagebox.askyesno("LAX Automation Confirmation", prompt_str, parent=self.root)
                reply_word = "yes confirm" if approved else "no cancel"
                self.bus.safe_put(
                    self.bus.brain_queue,
                    IpcMessage(
                        event=EventType.USER_TEXT_INPUT,
                        source="gui",
                        payload={"text": reply_word, "speaker_verified": True},
                    ),
                )

        if not self.bus.shutdown_event.is_set():
            self.root.after(40, self._poll_ipc_queue)
        else:
            self.root.quit()

    def _on_close(self) -> None:
        self.bus.shutdown_event.set()
        self.root.quit()

    def run(self) -> None:
        """Start Tkinter mainloop."""
        self.root.mainloop()
