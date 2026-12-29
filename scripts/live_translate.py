"""Live call translator.

Pipeline: system audio (WASAPI loopback via Phone Link) -> Deepgram streaming
STT (WebSocket) -> OpenAI translation EN->RU (Responses API) -> always-on-top
subtitle window with large Russian text.

Features:
- Modern dark always-on-top window with logo, status bar, audio level meter.
- Pause/Resume button: stops capture, closes the Deepgram connection and
  reconnects automatically on resume.
- Transcripts are saved to disk when the first phrase is recognized, with the
  conversation start date/time in the file name and header (project
  transcripts/ by default, configurable via TRANSCRIPT_DIR or --transcript-dir).
- Live capture records every active WASAPI loopback output endpoint and picks
  the loudest signal per 100 ms frame, so call audio is found even when Phone
  Link routes it away from the default speaker.
- Error handling: every failure (auth, quota/budget, deprecated model, network,
  WebSocket drops, missing audio) is mapped to a clear Russian message shown in
  the UI status bar and written to the log file with diagnostics.

Usage:
    python scripts/live_translate.py --check                 # preflight: validate keys and model
    python scripts/live_translate.py --list-devices         # show loopback audio devices
    python scripts/live_translate.py                        # live call via Phone Link
    python scripts/live_translate.py --device "C-Media"      # pick a specific output device
    python scripts/live_translate.py --test-file recordings\\call_test.wav   # replay a recording
    python scripts/live_translate.py --test-file recordings\\call_test.wav --headless  # console mode
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import httpx
import numpy as np
import soundcard as sc
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_GLOB = PROJECT_ROOT / "assets" / "logo.*"
DEFAULT_TRANSCRIPT_DIR = PROJECT_ROOT / "transcripts"

# Audio format expected by Deepgram: 16 kHz mono 16-bit PCM.
SRC_RATE = 48_000
OUT_RATE = 16_000
DOWN_RATIO = SRC_RATE // OUT_RATE  # 3
CHUNK_MS = 100
FRAMES_PER_CHUNK = SRC_RATE * CHUNK_MS // 1000  # 4800 frames at 48 kHz

DEEPGRAM_WS = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_PROJECTS_URL = "https://api.deepgram.com/v1/projects"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

SOUND_DB_THRESHOLD = -55.0  # above this level we consider the caller audible
SILENCE_WARN_AFTER_S = 20.0  # warn the user if the caller is silent this long
SILENCE_WARN_REPEAT_S = 60.0

SYSTEM_PROMPT = (
    "You are a live interpreter for a phone call. The caller speaks English; "
    "the user reads Russian. Translate each English segment into natural, "
    "conversational Russian. Output ONLY the Russian translation of the last "
    "segment - no comments, no quotes, do not transliterate English words. "
    "Preserve numbers, names, dates, currency amounts and addresses exactly. "
    "Segments are consecutive parts of one conversation and may be cut "
    "mid-sentence: use the previous context to translate coherently, but never "
    "re-translate or merge previous segments into your answer."
)

log = logging.getLogger("live_translate")


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a .env file (project .env by default)."""
    if env_path is None:
        env_path = PROJECT_ROOT / ".env"
    env: dict[str, str] = {}
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip()
    return env


def setup_logging(log_dir: Path | None = None) -> Path:
    """Configure logging: INFO+ to a log file, WARNING+ to the console.

    Under pythonw.exe stdout/stderr are None; the console handler is skipped
    then and the per-run log file remains the only sink.
    """
    if log_dir is None:
        log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    if sys.stdout is not None:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(fmt)
        root.addHandler(console_handler)
    return log_path


def db_of(mono: np.ndarray) -> float:
    """Return the dBFS level of a normalized float mono signal (-180 for digital silence)."""
    if len(mono) == 0:
        return -180.0
    rms = float(np.sqrt(np.mean(np.square(mono))))
    return 20 * math.log10(max(rms, 1e-9))


def open_folder(path: Path, ui: ConsoleUI | TkUI) -> None:
    """Create the folder if needed and open it in the system file manager."""
    folder = Path(path).expanduser()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        log.info("ui: opening folder %s", folder)
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except OSError as exc:
        log.exception("ui: failed to open folder %s", folder)
        ui.set_status("error", f"Не удалось открыть папку: {exc}")


@dataclass
class Settings:
    """Runtime settings loaded from .env, with CLI overrides applied later."""

    deepgram_key: str = ""
    openai_key: str = ""
    deepgram_model: str = "nova-3"
    openai_model: str = "gpt-6-luna"
    transcript_dir: str = ""

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        if env is None:
            env = load_env()
        return cls(
            deepgram_key=env.get("DEEPGRAM_API_KEY", ""),
            openai_key=env.get("OPENAI_API_KEY", ""),
            deepgram_model=env.get("DEEPGRAM_MODEL", "nova-3"),
            openai_model=env.get("OPENAI_MODEL", "gpt-6-luna"),
            transcript_dir=env.get("TRANSCRIPT_DIR", ""),
        )

    def describe_missing(self) -> list[str]:
        """Return a list of human-readable problems with the configuration."""
        problems: list[str] = []
        if not self.deepgram_key:
            problems.append("DEEPGRAM_API_KEY не найден в .env")
        if not self.openai_key:
            problems.append("OPENAI_API_KEY не найден в .env")
        return problems


# ---------------------------------------------------------------------------
# UI: two implementations with the same interface (Tk window and console).
# Methods are called from background threads; TkUI queues events internally.
# ---------------------------------------------------------------------------


class ConsoleUI:
    """Simple console output used with --headless."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()

    def _stamp(self) -> str:
        return f"[{time.monotonic() - self._t0:7.2f}s]"

    def set_status(self, kind: str, message: str) -> None:
        print(f"{self._stamp()} [{kind.upper():5s}] {message}")
        log.info("status/%s: %s", kind, message)

    def set_interim(self, text: str) -> None:
        print(f"{self._stamp()} interim: {text}")

    def add_final(self, en: str) -> None:
        print(f"{self._stamp()} EN: {en}")

    def set_last_ru(self, ru: str) -> None:
        print(f"{self._stamp()} RU: {ru}")

    def set_level(self, db: float) -> None:
        pass

    def run_mainloop(self, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                time.sleep(0.3)
        except KeyboardInterrupt:
            stop.set()

    def close(self) -> None:
        pass


class TkUI:
    """Modern dark always-on-top window: logo, status bar, level meter, controls."""

    BG = "#0b0d12"
    CARD = "#151a26"
    ACCENT = "#4f8cff"
    TEXT = "#e8eaf0"
    MUTED = "#8a92a6"
    MUTED2 = "#565b66"
    PEND = "#3a4152"
    KIND_COLORS: ClassVar[dict[str, str]] = {
        "info": "#8a8f98",
        "ok": "#22c55e",
        "warn": "#f59e0b",
        "error": "#f87171",
    }

    def __init__(
        self,
        pause_event: threading.Event,
        transcript_dir: Path | None = None,
        log_dir: Path | None = None,
    ) -> None:
        import tkinter as tk  # imported here so --headless works without a display

        self._enable_dpi_awareness()
        self.tk = tk
        self.pause_event = pause_event
        self.transcript_dir = (
            Path(transcript_dir)
            if transcript_dir is not None
            else DEFAULT_TRANSCRIPT_DIR
        )
        self.log_dir = Path(log_dir) if log_dir is not None else PROJECT_ROOT / "logs"
        self.root = tk.Tk()
        self._enable_dark_titlebar()
        self.root.title("Перевод звонка")
        self.root.attributes("-topmost", True)
        self.root.configure(bg=self.BG)
        self.root.geometry("860x580")
        self.root.minsize(720, 480)

        # --- header: logo, title, controls -------------------------------------
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=16, pady=(14, 0))
        self._load_logo(header)
        title_box = tk.Frame(header, bg=self.BG)
        title_box.pack(side="left", padx=(10, 8) if self._has_logo else 0)
        tk.Label(
            title_box,
            text="Перевод звонка",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Deepgram · OpenAI · EN → RU",
            bg=self.BG,
            fg=self.MUTED2,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.clear_btn = tk.Button(
            header,
            text="Очистить",
            command=self._on_clear,
            relief="flat",
            bg=self.CARD,
            fg=self.MUTED,
            activebackground="#1d2436",
            activeforeground=self.TEXT,
            bd=0,
            padx=14,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 10),
        )
        self.clear_btn.pack(side="right")
        self.pause_btn = tk.Button(
            header,
            text="⏸ Пауза",
            command=self._on_pause,
            relief="flat",
            bg=self.CARD,
            fg=self.TEXT,
            activebackground="#1d2436",
            activeforeground=self.TEXT,
            bd=0,
            padx=14,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        )
        self.pause_btn.pack(side="right", padx=(0, 8))

        # --- status bar: dot + message + level meter ---------------------------
        status_bar = tk.Frame(self.root, bg=self.CARD)
        status_bar.pack(fill="x", padx=16, pady=(12, 0))
        self.status_dot = tk.Canvas(
            status_bar, width=10, height=10, bg=self.CARD, highlightthickness=0
        )
        self.status_dot.pack(side="left", padx=(10, 8), pady=8)
        self.status_dot.create_oval(1, 1, 9, 9, fill="#8a8f98", outline="", tags="dot")
        self.status_var = tk.StringVar(value="Запуск...")
        tk.Label(
            status_bar,
            textvariable=self.status_var,
            anchor="w",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Segoe UI", 10),
        ).pack(side="left", fill="x", expand=True)
        self.level_bar = tk.Canvas(
            status_bar, width=90, height=8, bg=self.BG, highlightthickness=0
        )
        self.level_bar.pack(side="right", padx=(8, 0))

        # --- transcript area ----------------------------------------------------
        self.text = tk.Text(
            self.root,
            wrap="word",
            bg=self.BG,
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief="flat",
            padx=16,
            pady=10,
            font=("Segoe UI", 13),
            highlightthickness=0,
        )
        self.text.pack(fill="both", expand=True, padx=16, pady=(10, 4))
        self.text.tag_configure("en", foreground=self.MUTED, font=("Segoe UI", 11))
        self.text.tag_configure(
            "ru", foreground=self.TEXT, font=("Segoe UI", 20, "bold")
        )
        self.text.tag_configure(
            "pending", foreground=self.PEND, font=("Segoe UI", 20, "bold")
        )
        self.text.tag_configure("gap", font=("Segoe UI", 5))
        self.text.configure(state="disabled")

        self.interim_var = tk.StringVar(value="")
        tk.Label(
            self.root,
            textvariable=self.interim_var,
            anchor="w",
            bg=self.BG,
            fg=self.MUTED2,
            font=("Segoe UI", 12, "italic"),
        ).pack(fill="x", padx=20, pady=(0, 4))

        # --- footer: open transcript / log folders -----------------------------
        footer = tk.Frame(self.root, bg=self.BG)
        footer.pack(fill="x", padx=16, pady=(0, 12))
        self.transcripts_btn = tk.Button(
            footer,
            text="📂 Транскрипции",
            command=self._on_open_transcripts,
            relief="flat",
            bg=self.CARD,
            fg=self.MUTED,
            activebackground="#1d2436",
            activeforeground=self.TEXT,
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 10),
        )
        self.transcripts_btn.pack(side="left")
        self.logs_btn = tk.Button(
            footer,
            text="📄 Логи",
            command=self._on_open_logs,
            relief="flat",
            bg=self.CARD,
            fg=self.MUTED,
            activebackground="#1d2436",
            activeforeground=self.TEXT,
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 10),
        )
        self.logs_btn.pack(side="left", padx=(8, 0))

        self._events: queue.Queue = queue.Queue()
        self._blocks: deque[dict] = deque(
            maxlen=40
        )  # each: {"en": str, "ru": str | None}
        self._status: tuple[str, str] = ("info", "Запуск...")
        self._level_db = -180.0
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._closed = False

    # -- logo / window chrome -------------------------------------------------

    def _enable_dpi_awareness(self) -> None:
        """Ask Windows for per-monitor DPI awareness so fonts stay crisp."""
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            log.debug("DPI awareness unavailable", exc_info=True)

    def _enable_dark_titlebar(self) -> None:
        """Use the Windows 11 immersive dark title bar."""
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            value = ctypes.c_int(1)
            for attribute in (
                20,
                19,
            ):  # DWMWA_USE_IMMERSIVE_DARK_MODE on new/older builds
                if (
                    ctypes.windll.dwmapi.DwmSetWindowAttribute(
                        hwnd, attribute, ctypes.byref(value), 4
                    )
                    == 0
                ):
                    break
        except Exception:
            log.debug("dark titlebar unavailable", exc_info=True)

    def _load_logo(self, parent) -> None:
        """Show the app logo in the header and as the window icon, if present."""
        self._has_logo = False
        candidates = (
            sorted(PROJECT_ROOT.glob("assets/logo.*"))
            if LOGO_GLOB.parent.exists()
            else []
        )
        for candidate in candidates:
            try:
                photo = self.tk.PhotoImage(file=str(candidate))
            except Exception:
                log.debug(
                    "logo candidate %s not readable by Tk", candidate, exc_info=True
                )
                continue
            small = self._subsample_to(photo, 32)
            icon = self._subsample_to(photo, 128)
            self._logo_photo = small  # keep references alive
            self._icon_photo = icon
            tk_label = self.tk.Label(parent, image=small, bg=self.BG)
            tk_label.pack(side="left")
            self.root.iconphoto(True, icon)
            self._has_logo = True
            break

    @staticmethod
    def _subsample_to(photo, target: int):
        """Shrink a tk PhotoImage to roughly target pixels per side."""
        factor = 1
        while (
            photo.width() // (factor * 2) >= target
            and photo.height() // (factor * 2) >= target
        ):
            factor *= 2
        return photo.subsample(factor, factor) if factor > 1 else photo

    # -- thread-safe API used by pipeline threads ---------------------------

    def set_status(self, kind: str, message: str) -> None:
        self._events.put(("status", kind, message))
        log.info("status/%s: %s", kind, message)

    def set_interim(self, text: str) -> None:
        self._events.put(("interim", text))

    def add_final(self, en: str) -> None:
        self._events.put(("final", en))

    def set_last_ru(self, ru: str) -> None:
        self._events.put(("ru", ru))

    def set_level(self, db: float) -> None:
        self._events.put(("level", db))

    # -- tk main thread ------------------------------------------------------

    def _poll(self) -> None:
        try:
            while True:
                event = self._events.get_nowait()
                kind = event[0]
                if kind == "status":
                    self._status = (event[1], event[2])
                elif kind == "level":
                    self._level_db = event[1]
                elif kind == "interim":
                    self.interim_var.set(event[1])
                elif kind == "final":
                    self._blocks.append({"en": event[1], "ru": None})
                    self._render()
                elif kind == "ru":
                    if self._blocks:
                        self._blocks[-1]["ru"] = event[1]
                    self._render()
        except queue.Empty:
            pass
        self.status_var.set(self._status[1])
        self.status_dot.itemconfigure(
            "dot", fill=self.KIND_COLORS.get(self._status[0], "#8a8f98")
        )
        self._render_level()
        if not self._closed:
            self.root.after(100, self._poll)

    def _render_level(self) -> None:
        """Draw the input level as a small bar: -90 dB -> empty, 0 dB -> full."""
        self.level_bar.delete("fill")
        width = 90
        if self._level_db > -90:
            frac = min(1.0, max(0.0, (self._level_db + 90) / 90))
            color = "#22c55e" if self._level_db > SOUND_DB_THRESHOLD else self.MUTED2
            self.level_bar.create_rectangle(
                0, 0, int(width * frac), 8, fill=color, outline="", tags="fill"
            )

    def _render(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for index, block in enumerate(self._blocks):
            if index:
                self.text.insert("end", "\n", "gap")
            self.text.insert("end", f"EN: {block['en']}\n", "en")
            if block["ru"] is None:
                self.text.insert("end", "… перевод\n", "pending")
            else:
                self.text.insert("end", f"{block['ru']}\n", "ru")
        self.text.see("end")
        self.text.configure(state="disabled")

    def _on_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_btn.configure(text="⏸ Пауза")
            log.info("ui: resume clicked")
            self.set_status("info", "Продолжаю захват и соединение…")
        else:
            self.pause_event.set()
            self.pause_btn.configure(text="▶ Продолжить")
            self.interim_var.set("")
            log.info("ui: pause clicked")
            self.set_status("warn", "Пауза: захват остановлен, соединение закроется")

    def _on_clear(self) -> None:
        log.info("ui: clear clicked")
        self._blocks.clear()
        self.interim_var.set("")
        self._render()

    def _on_open_transcripts(self) -> None:
        open_folder(self.transcript_dir, self)

    def _on_open_logs(self) -> None:
        open_folder(self.log_dir, self)

    def _on_close(self) -> None:
        log.info("ui: window closed")
        self._closed = True
        self.root.destroy()

    def run_mainloop(self, stop: threading.Event) -> None:
        self.root.mainloop()

    def close(self) -> None:
        self._closed = True
        try:
            self.root.destroy()
        except Exception:
            log.debug("tk window already destroyed", exc_info=True)


# ---------------------------------------------------------------------------
# OpenAI error mapping and translation
# ---------------------------------------------------------------------------


def openai_explain(status: int, body: dict, model: str) -> tuple[str, bool]:
    """Map an OpenAI HTTP error to (Russian message, is_retryable).

    Covers the scenarios the user asked to be notified about: exhausted
    quota/budget, retired model, invalid key, permission problems, rate
    limits and server-side failures.
    """
    error = body.get("error", {}) if isinstance(body, dict) else {}
    code = str(error.get("code", "") or "")
    etype = str(error.get("type", "") or "")
    raw = str(error.get("message", "") or body)[:160].replace("\n", " ")

    if status == 401:
        return (
            "OpenAI: ключ неверен или отозван (401). Создайте новый ключ в .env",
            False,
        )
    if status == 403:
        return (
            (
                f"OpenAI: доступ запрещён (403). У ключа нет прав на Responses API или на модель {model}, "
                f"либо проблема биллинга. ({raw})"
            ),
            False,
        )
    if status == 404:
        return (
            f"OpenAI: модель {model} не найдена или снята с поддержки — обновите OPENAI_MODEL в .env. ({raw})",
            False,
        )
    if status == 429:
        if "insufficient_quota" in code or "insufficient" in raw.lower():
            return (
                (
                    "OpenAI: исчерпана квота или достигнут месячный лимит бюджета — "
                    "пополните баланс или поднимите лимит на platform.openai.com"
                ),
                False,
            )
        return "OpenAI: слишком частые запросы (rate limit) — повторяю с паузой", True
    if status >= 500:
        return f"OpenAI: сбой на стороне сервера ({status}) — повторяю", True
    return f"OpenAI: ошибка запроса (HTTP {status}). ({etype}/{code}: {raw})", False


def extract_output_text(data: dict) -> str:
    """Extract assistant text from a Responses API JSON body."""
    parts: list[str] = []
    for item in data.get("output", []) or []:
        if item.get("type") == "message":
            for piece in item.get("content", []) or []:
                if piece.get("type") == "output_text":
                    parts.append(str(piece.get("text", "")))
    return "".join(parts).strip()


def build_translation_prompt(history: list[tuple[str, str]], text: str) -> str:
    """Build the user prompt with a few previous segments as context."""
    lines = [f"[EN] {hen}\n[RU] {hru}" for hen, hru in history]
    context = "\n".join(lines)
    if context:
        return (
            "Context (previous segments, already translated - do not repeat them):\n"
            f"{context}\n\n"
            f"New segment to translate into Russian:\n[EN] {text}"
        )
    return f"Translate this segment into Russian:\n[EN] {text}"


class Translator:
    """Serial EN->RU translation via the Responses API with error notifications."""

    MAX_ATTEMPTS = 3

    def __init__(
        self, settings: Settings, ui: ConsoleUI | TkUI, client: httpx.AsyncClient
    ) -> None:
        self.settings = settings
        self.ui = ui
        self.client = client
        self.history: deque[tuple[str, str]] = deque(maxlen=3)
        self.fatal_error: str | None = None
        self._reasoning_supported: bool | None = None  # None = not probed yet

    async def _post_responses(
        self, prompt: str, max_output_tokens: int
    ) -> httpx.Response:
        """POST /v1/responses; auto-retries once without the reasoning parameter
        if the model rejects it (older/newer models may not support it)."""
        body: dict = {
            "model": self.settings.openai_model,
            "instructions": SYSTEM_PROMPT,
            "input": prompt,
            "max_output_tokens": max_output_tokens,
        }
        if self._reasoning_supported is not False:
            body["reasoning"] = {"effort": "low"}
        headers = {"Authorization": f"Bearer {self.settings.openai_key}"}
        response = await self.client.post(
            OPENAI_RESPONSES_URL, json=body, headers=headers
        )
        if response.status_code == 400 and self._reasoning_supported is None:
            try:
                raw = json.dumps(response.json())[:400]
            except ValueError:
                raw = response.text[:400]
            if "reasoning" in raw:
                self._reasoning_supported = False
                body.pop("reasoning", None)
                self.ui.set_status(
                    "warn",
                    "OpenAI: модель не приняла параметр reasoning — пробую без него",
                )
                response = await self.client.post(
                    OPENAI_RESPONSES_URL, json=body, headers=headers
                )
        else:
            self._reasoning_supported = True
        return response

    async def translate(self, text: str) -> str | None:
        """Translate one final segment; returns None on failure."""
        if self.fatal_error is not None:
            return None  # disabled after a fatal error; the user already saw it

        prompt = build_translation_prompt(list(self.history), text)
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                response = await self._post_responses(prompt, max_output_tokens=1024)
            except httpx.HTTPError as exc:
                if attempt < self.MAX_ATTEMPTS:
                    self.ui.set_status(
                        "warn",
                        f"OpenAI: нет связи ({exc.__class__.__name__}) — повтор {attempt} из {self.MAX_ATTEMPTS}",
                    )
                    await asyncio.sleep(1.5 * attempt)
                    continue
                self.ui.set_status(
                    "error",
                    f"OpenAI: сеть недоступна — перевод недоступен ({exc.__class__.__name__})",
                )
                return None

            if response.status_code == 200:
                data = response.json()
                ru = extract_output_text(data)
                if not ru:
                    self.ui.set_status(
                        "warn", "OpenAI: пустой ответ модели — сегмент пропущен"
                    )
                    return None
                self.history.append((text, ru))
                log.info("translated: %r -> %r", text[:80], ru[:80])
                return ru

            try:
                body = response.json()
            except ValueError:
                body = {}
            message, retryable = openai_explain(
                response.status_code, body, self.settings.openai_model
            )
            if retryable and attempt < self.MAX_ATTEMPTS:
                self.ui.set_status("warn", f"{message} ({attempt}/{self.MAX_ATTEMPTS})")
                await asyncio.sleep(1.5 * attempt)
                continue
            if not retryable:
                self.fatal_error = message
                self.ui.set_status(
                    "error", f"{message}. Перевод остановлен до перезапуска программы"
                )
            else:
                self.ui.set_status("error", f"{message} — сегмент пропущен")
            log.error("openai failure %s: %s", response.status_code, str(body)[:300])
            return None
        return None


# ---------------------------------------------------------------------------
# Transcript saving
# ---------------------------------------------------------------------------


class TranscriptWriter:
    """Saves each recognized segment with its translation into a Markdown file.

    The file is created lazily on the first recognized segment, so its name and
    header record the conversation start time rather than the app launch time.
    """

    def __init__(
        self, directory: Path, settings: Settings, ui: ConsoleUI | TkUI
    ) -> None:
        self.directory = Path(directory).expanduser()
        self.settings = settings
        self.ui = ui
        self.path: Path | None = None
        self.started_at: datetime | None = None
        self.failed = False
        self._prepared = False

    def prepare(self) -> None:
        """Create the transcript directory ahead of the first call segment."""
        if self.failed or self._prepared:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._prepared = True
            log.info("transcript: directory ready: %s", self.directory)
        except OSError as exc:
            self.failed = True
            log.error("transcript: cannot create %s: %r", self.directory, exc)
            self.ui.set_status(
                "warn",
                f"Транскрипция: не удалось создать папку ({exc.__class__.__name__})",
            )

    def ensure_started(self, started_at: datetime | None = None) -> None:
        """Create the per-call Markdown file on first use with its start time."""
        if self.failed or self.path is not None:
            return
        self.prepare()
        if self.failed:
            return
        self.started_at = started_at or datetime.now()
        try:
            self.path = self.directory / f"call_{self.started_at:%Y-%m-%d_%H%M%S}.md"
            header = (
                f"# Транскрипция звонка\n\n"
                f"- Начало разговора: {self.started_at:%d.%m.%Y %H:%M:%S}\n"
                f"- Распознавание: Deepgram {self.settings.deepgram_model}\n"
                f"- Перевод: OpenAI {self.settings.openai_model}\n\n"
            )
            self.path.write_text(header, encoding="utf-8")
            log.info("transcript: file created: %s", self.path)
            self.ui.set_status("info", f"Транскрипция сохраняется в: {self.path}")
        except OSError as exc:
            self.failed = True
            log.error("transcript: cannot create file: %r", exc)
            self.ui.set_status(
                "warn",
                f"Транскрипция: не удалось создать файл ({exc.__class__.__name__})",
            )

    def write_pair(self, en: str, ru: str) -> None:
        """Append one recognized segment with its translation."""
        self.ensure_started()
        if self.failed or self.path is None:
            return
        try:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(f"- **{datetime.now():%H:%M:%S}** {ru}\n  - EN: {en}\n")
            log.info(
                "transcript: saved segment (%d chars RU, %d chars EN)", len(ru), len(en)
            )
        except OSError as exc:
            self.failed = True
            log.error("transcript: write failed: %r", exc)
            self.ui.set_status(
                "warn", f"Транскрипция: запись прервана ({exc.__class__.__name__})"
            )


# ---------------------------------------------------------------------------
# Deepgram streaming over WebSocket with reconnect and pause support
# ---------------------------------------------------------------------------


class DeepgramStream:
    """Streams 16 kHz PCM to Deepgram and emits interim/final transcripts."""

    MAX_RECONNECTS = 5

    def __init__(self, settings: Settings, ui: ConsoleUI | TkUI, on_final) -> None:
        self.settings = settings
        self.ui = ui
        self.on_final = on_final  # callable(str) for each final non-empty transcript
        self._close_sent = False
        self._eof = False  # True after the audio source signalled end of stream
        self._fatal = False  # True after a non-recoverable Deepgram error

    def _params(self) -> str:
        return (
            f"model={self.settings.deepgram_model}&language=en&punctuate=true&smart_format=true"
            "&interim_results=true&endpointing=300&encoding=linear16&sample_rate=16000&channels=1"
        )

    async def run(
        self, audio_q: asyncio.Queue, stop: threading.Event, pause: threading.Event
    ) -> None:
        """Connect, stream audio, reconnect on failures until stopped."""
        attempt = 0
        while not stop.is_set():
            if pause.is_set():
                # Wait for resume, then reconnect with a fresh connection.
                self.ui.set_status("warn", "Пауза: соединение закрыто")
                while pause.is_set() and not stop.is_set():
                    await asyncio.sleep(0.25)
                if stop.is_set():
                    return
                self.ui.set_status("info", "Продолжаю: переподключаюсь к Deepgram…")
            try:
                log.info(
                    "deepgram: connecting (model=%s, attempt=%d)",
                    self.settings.deepgram_model,
                    attempt + 1,
                )
                async with websockets.connect(
                    DEEPGRAM_WS + "?" + self._params(),
                    additional_headers={
                        "Authorization": f"Token {self.settings.deepgram_key}"
                    },
                    max_size=2**22,
                ) as ws:
                    log.info("deepgram: connected")
                    self.ui.set_status("ok", "Deepgram: подключено, слушаю собеседника")
                    attempt = 0
                    self._close_sent = False
                    clean = await self._session(ws, audio_q, stop, pause)
                    log.info(
                        "deepgram: session ended (clean=%s eof=%s fatal=%s stop=%s)",
                        clean,
                        self._eof,
                        self._fatal,
                        stop.is_set(),
                    )
                    if self._eof or stop.is_set() or self._fatal:
                        return
                    if not clean and not stop.is_set():
                        self.ui.set_status(
                            "warn", "Deepgram: соединение потеряно, переподключаюсь…"
                        )
                    # clean && not eof -> session closed due to pause: loop back
            except websockets.InvalidStatus as exc:
                code = exc.response.status_code if exc.response else 0
                log.error("deepgram: connection rejected with HTTP %s", code)
                if code in (401, 403):
                    self.ui.set_status(
                        "error",
                        f"Deepgram: ключ неверен или нет доступа (HTTP {code}). Остановлено",
                    )
                    return
                if code == 402:
                    self.ui.set_status(
                        "error",
                        "Deepgram: кредит исчерпан — пополните баланс. Остановлено",
                    )
                    return
                self.ui.set_status(
                    "error", f"Deepgram: сервер отклонил подключение (HTTP {code})"
                )
            except OSError as exc:
                log.warning("deepgram: network error: %r", exc)
                self.ui.set_status(
                    "error",
                    f"Deepgram: нет соединения с сетью ({exc.__class__.__name__})",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ui.set_status("error", f"Deepgram: неожиданная ошибка: {exc!r}")
                log.exception("deepgram unexpected error")

            attempt += 1
            if attempt > self.MAX_RECONNECTS:
                self.ui.set_status(
                    "error",
                    "Deepgram: не удалось переподключиться после нескольких попыток. Остановлено",
                )
                return
            await asyncio.sleep(min(2**attempt, 8))

    async def _session(
        self, ws, audio_q: asyncio.Queue, stop: threading.Event, pause: threading.Event
    ) -> bool:
        """Run sender+receiver for one connection. Returns True on clean shutdown."""

        async def sender() -> None:
            sent_bytes = 0
            sent_chunks = 0
            last_sent_log = time.monotonic()
            while not stop.is_set():
                if pause.is_set():
                    # Pause: close the stream cleanly even if no audio is arriving.
                    self._close_sent = True
                    await ws.send(json.dumps({"type": "CloseStream"}))
                    return
                try:
                    item = await asyncio.wait_for(audio_q.get(), timeout=0.5)
                except TimeoutError:
                    continue
                if item is None:  # EOF sentinel from the audio thread
                    self._eof = True
                    self._close_sent = True
                    await ws.send(json.dumps({"type": "CloseStream"}))
                    return
                if pause.is_set():
                    # Pause: close the stream cleanly; audio chunk is dropped.
                    self._close_sent = True
                    await ws.send(json.dumps({"type": "CloseStream"}))
                    return
                try:
                    await ws.send(item)
                except websockets.ConnectionClosed:
                    return
                sent_bytes += len(item)
                sent_chunks += 1
                now = time.monotonic()
                if now - last_sent_log >= 5.0:
                    log.info(
                        "deepgram: sent %.1f s audio (%d chunks, queue=%d)",
                        sent_bytes / (OUT_RATE * 2),
                        sent_chunks,
                        audio_q.qsize(),
                    )
                    last_sent_log = now

        send_task = asyncio.create_task(sender())
        try:
            while not stop.is_set():
                try:
                    message = await asyncio.wait_for(ws.recv(), timeout=0.5)
                except TimeoutError:
                    if pause.is_set() and self._close_sent:
                        continue  # sender closed; wait for the server to close
                    continue
                except websockets.ConnectionClosed:
                    log.info(
                        "deepgram: socket closed by server (clean=%s)",
                        self._close_sent,
                    )
                    return (
                        self._close_sent
                    )  # server closed the socket: clean only if we asked
                try:
                    data = json.loads(message)
                except ValueError:
                    continue
                msg_type = data.get("type")
                if msg_type == "Results":
                    alternatives = data.get("channel", {}).get("alternatives", [])
                    transcript = (
                        alternatives[0].get("transcript", "") if alternatives else ""
                    ).strip()
                    if not transcript:
                        continue
                    if data.get("is_final"):
                        log.info("deepgram: final %r", transcript)
                        self.on_final(transcript)
                    else:
                        log.debug("deepgram: interim %r", transcript)
                        self.ui.set_interim(transcript)
                elif msg_type == "Error":
                    description = str(
                        data.get("description")
                        or data.get("message")
                        or data.get("code", "")
                    )
                    log.warning("deepgram: error message: %s", description[:300])
                    lowered = description.lower()
                    if (
                        "credit" in lowered
                        or "balance" in lowered
                        or str(data.get("code")) == "402"
                    ):
                        self.ui.set_status(
                            "error",
                            "Deepgram: кредит исчерпан — пополните баланс. Остановлено",
                        )
                        self._fatal = True
                        return True  # fatal, no reconnect
                    self.ui.set_status("warn", f"Deepgram: {description[:160]}")
                # Metadata and other message types are ignored
            return True  # stop requested: end the outer loop without reconnecting
        finally:
            send_task.cancel()
            try:
                await send_task
            except (asyncio.CancelledError, Exception):
                log.debug("sender task cleanup", exc_info=True)


# ---------------------------------------------------------------------------
# Audio sources: live loopback capture or replaying a WAV file
# ---------------------------------------------------------------------------


def list_loopback_devices() -> None:
    """Print available loopback capture devices."""
    print("Loopback devices (system audio capture):")
    default_speaker = sc.default_speaker()
    for mic in sc.all_microphones(include_loopback=True):
        if mic.isloopback:
            marker = " (default)" if mic.id == default_speaker.id else ""
            print(f"  - {mic.name!r}{marker}")
    print(f"\nDefault speaker: {default_speaker.name!r}")


def pick_loopback_microphones(device_substr: str | None) -> list:
    """Return active loopback microphones matching the optional device filter."""
    loopbacks = [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
    if not loopbacks:
        raise RuntimeError("В системе нет устройств loopback — проверьте вывод звука")
    if device_substr:
        matches = [m for m in loopbacks if device_substr.lower() in m.name.lower()]
        if not matches:
            names = ", ".join(repr(m.name) for m in loopbacks)
            raise RuntimeError(
                f"Loopback-устройство по фильтру {device_substr!r} не найдено. Доступны: {names}"
            )
        return matches
    return loopbacks


class LiveAudioCapture:
    """Captures every active WASAPI loopback endpoint and queues its chunks.

    Phone Link may render call audio to a different output endpoint than the
    default speaker (for example a Bluetooth hands-free endpoint that appears
    only during a call), so capturing all active loopback endpoints is more
    reliable than binding to one device at startup.
    """

    SCAN_INTERVAL_S = 2.0
    RETRY_DELAY_S = 5.0

    def __init__(
        self, device_substr: str | None, stop: threading.Event, pause: threading.Event
    ) -> None:
        self.device_substr = device_substr
        self.stop = stop
        self.pause = pause
        self.queue: queue.Queue = queue.Queue(maxsize=400)
        self._threads: dict[str, threading.Thread] = {}
        self._last_error: dict[str, float] = {}
        self._names: dict[str, str] = {}
        self._monitor = threading.Thread(
            target=self._monitor_loop, name="audio-monitor", daemon=True
        )

    def start(self) -> None:
        self._monitor.start()

    def _find_mics(self) -> list:
        loopbacks = [
            m for m in sc.all_microphones(include_loopback=True) if m.isloopback
        ]
        if self.device_substr:
            return [
                m for m in loopbacks if self.device_substr.lower() in m.name.lower()
            ]
        return loopbacks

    def _monitor_loop(self) -> None:
        while not self.stop.is_set():
            try:
                mics = self._find_mics()
            except Exception:
                log.exception("audio: cannot enumerate loopback devices")
                self.stop.wait(self.SCAN_INTERVAL_S)
                continue
            current_ids = {mic.id for mic in mics}
            for mic in mics:
                if mic.id not in self._names:
                    self._names[mic.id] = mic.name
                    log.info("audio: loopback device found: %r (%s)", mic.name, mic.id)
                thread = self._threads.get(mic.id)
                if thread is not None and thread.is_alive():
                    continue
                if (
                    thread is not None
                    and time.monotonic() - self._last_error.get(mic.id, 0.0)
                    < self.RETRY_DELAY_S
                ):
                    continue
                thread = threading.Thread(
                    target=self._capture_loop,
                    args=(mic,),
                    name=f"audio-capture-{mic.id[-8:]}",
                    daemon=True,
                )
                self._threads[mic.id] = thread
                thread.start()
            for dev_id in list(self._threads):
                if dev_id in current_ids:
                    continue
                thread = self._threads.get(dev_id)
                if thread is not None and thread.is_alive():
                    # Keep the live capture until it exits on its own: a device
                    # may transiently disappear from enumeration, and starting
                    # a duplicate recorder would double the chunks.
                    continue
                log.info(
                    "audio: loopback device gone: %r",
                    self._names.get(dev_id, dev_id),
                )
                self._threads.pop(dev_id, None)
                self._last_error.pop(dev_id, None)
                self._names.pop(dev_id, None)
            self.stop.wait(self.SCAN_INTERVAL_S)
        log.debug("audio: device monitor stopped")

    def active_names(self) -> list[str]:
        """Return names of loopback devices the monitor currently tracks."""
        return sorted(self._names.values())

    def _capture_loop(self, mic) -> None:
        name = mic.name
        try:
            with mic.recorder(samplerate=SRC_RATE, channels=2) as recorder:
                log.info("audio: capture opened: %r", name)
                while not self.stop.is_set():
                    data = recorder.record(numframes=FRAMES_PER_CHUNK)
                    if self.pause.is_set():
                        continue
                    mono = data.mean(axis=1).astype(np.float64)
                    try:
                        self.queue.put_nowait((name, mono, db_of(mono)))
                    except queue.Full:
                        pass  # consumer is slower than capture; drop the chunk
        except Exception as exc:
            self._last_error[mic.id] = time.monotonic()
            log.warning("audio: capture failed for %r: %r", name, exc)
            log.debug("audio: capture failure details", exc_info=True)
        else:
            log.info("audio: capture closed: %r", name)

    def drain(self) -> list[tuple[str, np.ndarray, float]]:
        """Return the latest queued chunk per device (stale chunks are dropped)."""
        latest: dict[str, tuple[str, np.ndarray, float]] = {}
        while True:
            try:
                chunk = self.queue.get_nowait()
            except queue.Empty:
                return list(latest.values())
            latest[chunk[0]] = chunk


class Downampler:
    """Converts 48 kHz mono float chunks in [-1, 1] to 16 kHz int16 bytes."""

    def __init__(self) -> None:
        self._carry = np.empty(0, dtype=np.float64)

    def process(self, mono_48k: np.ndarray) -> bytes:
        data = np.concatenate([self._carry, np.asarray(mono_48k, dtype=np.float64)])
        usable = (len(data) // DOWN_RATIO) * DOWN_RATIO
        self._carry = data[usable:].copy()
        if usable == 0:
            return b""
        down = data[:usable].reshape(-1, DOWN_RATIO).mean(axis=1)
        pcm = np.rint(np.clip(down, -1.0, 1.0) * 32767.0)
        return pcm.astype("<i2").tobytes()


def audio_thread_worker(
    mode: str,
    wav_path: Path | None,
    device_substr: str | None,
    loop: asyncio.AbstractEventLoop,
    audio_q: asyncio.Queue,
    ui: ConsoleUI | TkUI,
    stop: threading.Event,
    pause: threading.Event,
) -> None:
    """Produce 16 kHz PCM chunks into the asyncio queue; None on EOF (file mode).

    While `pause` is set audio is drained (not queued) and the silence warning
    is suppressed, so pausing looks like a clean stop to the rest of the
    pipeline.
    """
    downsampler = Downampler()
    last_sound_time = time.monotonic()
    last_warn_time = 0.0
    diag_start = time.monotonic()
    diag_count = 0
    diag_max_db = -180.0
    diag_sum_db = 0.0
    diag_peak = 0.0

    def push(chunk: bytes) -> None:
        def _put() -> None:
            try:
                audio_q.put_nowait(chunk)
            except asyncio.QueueFull:
                pass  # drop rather than block; reconnecting consumer will catch up

        loop.call_soon_threadsafe(_put)

    def handle_level(
        mono: np.ndarray,
        source_label: str,
        device_levels: dict[str, float] | None = None,
    ) -> None:
        nonlocal last_sound_time, last_warn_time
        nonlocal diag_start, diag_count, diag_max_db, diag_sum_db, diag_peak
        db = db_of(mono)
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        now = time.monotonic()
        ui.set_level(db)
        diag_count += 1
        diag_max_db = max(diag_max_db, db)
        diag_sum_db += db
        diag_peak = max(diag_peak, peak)
        if now - diag_start >= 5.0:
            levels = ""
            if device_levels:
                levels = "; devices: " + ", ".join(
                    f"{name}={level:.1f} dB"
                    for name, level in sorted(device_levels.items())
                )
            log.info(
                "audio: %.1fs chunks=%d avg=%.1f dB max=%.1f dB peak=%.3f source=%r%s",
                now - diag_start,
                diag_count,
                diag_sum_db / max(diag_count, 1),
                diag_max_db,
                diag_peak,
                source_label,
                levels,
            )
            diag_start = now
            diag_count = 0
            diag_max_db = -180.0
            diag_sum_db = 0.0
            diag_peak = 0.0
        if db > SOUND_DB_THRESHOLD:
            last_sound_time = now
        elif mode == "live":
            silent_for = now - last_sound_time
            if (
                silent_for > SILENCE_WARN_AFTER_S
                and now - last_warn_time > SILENCE_WARN_REPEAT_S
            ):
                last_warn_time = now
                listening = (
                    ", ".join(repr(name) for name in sorted(device_levels))
                    if device_levels
                    else "loopback"
                )
                log.warning(
                    "audio: no sound for %.0f s (listening to: %s)",
                    silent_for,
                    listening,
                )
                ui.set_status(
                    "warn",
                    f"Нет звука от собеседника уже {int(silent_for)} с — проверьте, "
                    "что звонок идёт через ПК; подробности в логах",
                )

    try:
        if mode == "file":
            with wave.open(str(wav_path), "rb") as wav_file:
                rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                if rate != SRC_RATE:
                    ui.set_status(
                        "error", f"WAV должен быть {SRC_RATE} Гц, а это {rate} Гц"
                    )
                    return
                while not stop.is_set():
                    while pause.is_set() and not stop.is_set():
                        time.sleep(0.05)  # paused during replay: hold position
                    if stop.is_set():
                        break
                    raw = wav_file.readframes(FRAMES_PER_CHUNK)
                    if not raw:
                        break
                    samples = (
                        np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
                    )
                    if channels == 2:
                        samples = samples.reshape(-1, 2).mean(axis=1)
                    handle_level(samples, "file")
                    chunk = downsampler.process(samples)
                    if chunk:
                        push(chunk)
                    # Real-time pacing so the test resembles a live call.
                    time.sleep(CHUNK_MS / 1000)
        else:
            initial = pick_loopback_microphones(device_substr)
            names = ", ".join(repr(mic.name) for mic in initial)
            log.info("audio: initial loopback endpoints: %s", names)
            ui.set_status("info", f"Захват звука: {names}")
            capture = LiveAudioCapture(device_substr, stop, pause)
            capture.start()
            last_source: str | None = None
            last_batch = time.monotonic()
            next_tick = time.monotonic()
            while not stop.is_set():
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(min(0.02, next_tick - now))
                    continue
                next_tick = max(next_tick + CHUNK_MS / 1000.0, now)
                if pause.is_set():
                    capture.drain()  # drop buffered chunks while paused
                    last_batch = time.monotonic()
                    continue
                batch = capture.drain()
                if not batch:
                    # No capture thread is delivering chunks (for example all
                    # recorders failed): keep diagnostics and the silence
                    # warning alive instead of silently waiting forever.
                    if now - last_batch >= 0.5:
                        silent = {name: -180.0 for name in capture.active_names()} or {
                            "loopback": -180.0
                        }
                        handle_level(np.zeros(FRAMES_PER_CHUNK), "no-capture", silent)
                    continue
                last_batch = now
                device_levels = {name: db for name, _mono, db in batch}
                source_name, mono, db = max(batch, key=lambda item: item[2])
                if db > SOUND_DB_THRESHOLD and source_name != last_source:
                    log.info("audio: sound from %r (%.1f dB)", source_name, db)
                    ui.set_status("ok", f"Звук идёт с: {source_name!r}")
                    last_source = source_name
                handle_level(mono, source_name, device_levels)
                chunk = downsampler.process(mono)
                if chunk:
                    push(chunk)
    except Exception as exc:
        ui.set_status("error", f"Звук: {exc}")
        log.exception("audio thread failed")
        stop.set()
    finally:
        if mode == "file":

            def _put_eof() -> None:
                try:
                    audio_q.put_nowait(None)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put_eof)
            except RuntimeError:
                log.debug("event loop closed before EOF sentinel", exc_info=True)


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------


async def run_pipeline(
    settings: Settings,
    ui: ConsoleUI | TkUI,
    args: argparse.Namespace,
    stop: threading.Event,
    pause: threading.Event,
    transcript_dir: Path,
) -> None:
    """Wire audio -> Deepgram -> translator -> UI and run until stopped."""
    writer = TranscriptWriter(transcript_dir, settings, ui)
    writer.prepare()
    if not writer.failed:
        ui.set_status(
            "info",
            f"Транскрипция: {transcript_dir} (файл появится при начале разговора)",
        )

    translation_q: asyncio.Queue = asyncio.Queue()
    client = httpx.AsyncClient(timeout=httpx.Timeout(25.0))
    translator = Translator(settings, ui, client)

    async def translation_worker() -> None:
        while True:
            en = await translation_q.get()
            try:
                ru = await translator.translate(en)
                if ru is not None:
                    ui.set_last_ru(ru)
                    writer.write_pair(en, ru)
                else:
                    ui.set_last_ru("⚠ перевод недоступен — см. статус")
                    if translator.fatal_error:
                        writer.write_pair(en, "⚠ перевод недоступен")
            finally:
                translation_q.task_done()

    def on_final(transcript: str) -> None:
        writer.ensure_started()
        ui.add_final(transcript)
        translation_q.put_nowait(transcript)

    deepgram = DeepgramStream(settings, ui, on_final)
    loop = asyncio.get_running_loop()
    worker_task = asyncio.create_task(translation_worker())
    audio_q = asyncio.Queue(maxsize=100)
    deepgram_task = asyncio.create_task(deepgram.run(audio_q, stop, pause))
    audio_thread = threading.Thread(
        target=audio_thread_worker,
        args=(
            "file" if args.test_file else "live",
            args.test_file,
            args.device,
            loop,
            audio_q,
            ui,
            stop,
            pause,
        ),
        daemon=True,
    )
    audio_thread.start()

    try:
        await deepgram_task
    finally:
        if not args.test_file:
            stop.set()  # live mode ends when Deepgram stops or window closes
        try:
            await asyncio.wait_for(translation_q.join(), timeout=15)
        except TimeoutError:
            pass
        worker_task.cancel()
        try:
            await worker_task
        except (asyncio.CancelledError, Exception):
            log.debug("translation worker cleanup", exc_info=True)
        await client.aclose()
        if isinstance(ui, ConsoleUI):
            stop.set()


# ---------------------------------------------------------------------------
# Preflight check (--check)
# ---------------------------------------------------------------------------


async def preflight(settings: Settings) -> int:
    """Validate keys, endpoints and the model; print a Russian report."""
    print("=== Проверка перед звонком ===")
    problems = 0
    for problem in settings.describe_missing():
        print(f"✗ {problem}")
        problems += 1

    async with httpx.AsyncClient(timeout=20.0) as client:
        if settings.deepgram_key:
            try:
                response = await client.get(
                    DEEPGRAM_PROJECTS_URL,
                    headers={"Authorization": f"Token {settings.deepgram_key}"},
                )
                if response.status_code == 200:
                    print("✓ Deepgram: ключ принят")
                elif response.status_code in (401, 403):
                    print(
                        "✗ Deepgram: ключ отклонён (401/403) — проверьте DEEPGRAM_API_KEY"
                    )
                    problems += 1
                elif response.status_code == 402:
                    print("✗ Deepgram: кредит исчерпан — пополните баланс")
                    problems += 1
                else:
                    print(f"? Deepgram: неожиданный ответ HTTP {response.status_code}")
                    problems += 1
            except httpx.HTTPError as exc:
                print(f"✗ Deepgram: нет сети ({exc.__class__.__name__})")
                problems += 1

        if settings.openai_key:
            started = time.perf_counter()
            body = {
                "model": settings.openai_model,
                "instructions": "Translate the user's text into Russian. Output only the translation.",
                "input": "The quick brown fox jumps over the lazy dog.",
                "max_output_tokens": 64,
                "reasoning": {"effort": "low"},
            }
            try:
                response = await client.post(
                    OPENAI_RESPONSES_URL,
                    headers={"Authorization": f"Bearer {settings.openai_key}"},
                    json=body,
                )
                if response.status_code == 400 and "reasoning" in response.text[:400]:
                    body.pop("reasoning")
                    response = await client.post(
                        OPENAI_RESPONSES_URL,
                        headers={"Authorization": f"Bearer {settings.openai_key}"},
                        json=body,
                    )
                if response.status_code == 200:
                    data = response.json()
                    text = extract_output_text(data)
                    elapsed = (time.perf_counter() - started) * 1000
                    print(
                        f"✓ OpenAI: модель {settings.openai_model} ответила за {elapsed:.0f} мс: «{text}»"
                    )
                else:
                    try:
                        error_body = response.json()
                    except ValueError:
                        error_body = {}
                    message, _ = openai_explain(
                        response.status_code, error_body, settings.openai_model
                    )
                    print(f"✗ OpenAI: {message}")
                    problems += 1
            except httpx.HTTPError as exc:
                print(f"✗ OpenAI: нет сети ({exc.__class__.__name__})")
                problems += 1

    if problems:
        print(f"\nИтог: проблем — {problems}. Сначала устраните их, потом звоните.")
        return 1
    print("\nИтог: всё в порядке — можно звонить.")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live call translator EN -> RU subtitles"
    )
    parser.add_argument(
        "--check", action="store_true", help="Проверить ключи и модель, затем выйти"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Показать loopback-устройства и выйти",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=None,
        help="Проиграть WAV-файл вместо живого звука",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Подстрока имени устройства вывода для захвата",
    )
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        default=None,
        help="Папка для сохранения транскрипций",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Вывод в консоль вместо окна"
    )
    parser.add_argument(
        "--openai-model", type=str, default=None, help="Переопределить модель OpenAI"
    )
    parser.add_argument(
        "--deepgram-model",
        type=str,
        default=None,
        help="Переопределить модель Deepgram",
    )
    return parser.parse_args(argv)


def resolve_transcript_dir(args: argparse.Namespace, settings: Settings) -> Path:
    """Resolve the transcript directory: CLI > .env > project transcripts/."""
    if args.transcript_dir is not None:
        directory = Path(args.transcript_dir)
    elif settings.transcript_dir:
        directory = Path(settings.transcript_dir)
    else:
        directory = DEFAULT_TRANSCRIPT_DIR
    directory = directory.expanduser()
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return directory


def main() -> int:
    args = parse_args()
    settings = Settings.from_env()
    if args.openai_model:
        settings.openai_model = args.openai_model
    if args.deepgram_model:
        settings.deepgram_model = args.deepgram_model

    if args.list_devices:
        list_loopback_devices()
        return 0

    if args.check:
        return asyncio.run(preflight(settings))

    log_path = setup_logging()
    log.info("start: args=%s", vars(args))
    log.info("project root=%s; python=%s", PROJECT_ROOT, sys.version.split()[0])
    log.info(
        "settings: deepgram_model=%s openai_model=%s keys: deepgram=%s openai=%s",
        settings.deepgram_model,
        settings.openai_model,
        bool(settings.deepgram_key),
        bool(settings.openai_key),
    )
    stop = threading.Event()
    pause = threading.Event()
    transcript_dir = resolve_transcript_dir(args, settings)
    log.info("transcript dir: %s; log file: %s", transcript_dir, log_path)

    ui: ConsoleUI | TkUI
    if args.headless:
        ui = ConsoleUI()
    else:
        ui = TkUI(pause, transcript_dir=transcript_dir, log_dir=log_path.parent)

    problems = settings.describe_missing()
    if problems:
        for problem in problems:
            log.error("configuration: %s", problem)
            ui.set_status("error", problem)
        if isinstance(ui, TkUI):
            ui.run_mainloop(stop)
            ui.close()
        return 1

    pipeline_done = threading.Event()

    def run_async() -> None:
        try:
            asyncio.run(run_pipeline(settings, ui, args, stop, pause, transcript_dir))
        except Exception as exc:
            ui.set_status("error", f"Критическая ошибка конвейера: {exc!r}")
            log.exception("pipeline crashed")
        finally:
            pipeline_done.set()
            if isinstance(ui, ConsoleUI):
                stop.set()

    asyncio_thread = threading.Thread(target=run_async, daemon=True)
    asyncio_thread.start()

    print(f"Лог: {log_path}")
    ui.run_mainloop(stop)
    stop.set()
    asyncio_thread.join(timeout=5)
    ui.close()
    log.info("exit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
