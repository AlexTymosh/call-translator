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
import ctypes
import json
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import soundcard as sc
import websockets

try:
    import av
except ImportError:  # pragma: no cover - av is a declared project dependency
    av = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_GLOB = PROJECT_ROOT / "assets" / "logo.*"
ENV_PATH = PROJECT_ROOT / ".env"
MODEL_CACHE_PATH = PROJECT_ROOT / ".model_cache.json"

# Audio format expected by Deepgram: 16 kHz mono 16-bit PCM.
SRC_RATE = 48_000
OUT_RATE = 16_000
DOWN_RATIO = SRC_RATE // OUT_RATE  # 3
CHUNK_MS = 100
FRAMES_PER_CHUNK = SRC_RATE * CHUNK_MS // 1000  # 4800 frames at 48 kHz

DEEPGRAM_WS = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_PROJECTS_URL = "https://api.deepgram.com/v1/projects"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
PROVIDER_LABELS = {"openai": "OpenAI", "openrouter": "OpenRouter"}
PROVIDER_MODELS = {
    "openai": ["gpt-6-luna", "gpt-6.1-terra"],
    "openrouter": [
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
        "anthropic/claude-3.5-haiku",
        "google/gemini-2.5-flash",
    ],
}
DIRECTION_LABELS = {
    "incoming": "входящий",
    "outgoing": "исходящий",
    "missed": "пропущенный",
}
DIRECTION_HEADER_LABELS = {
    "incoming": "Входящий",
    "outgoing": "Исходящий",
    "missed": "Пропущенный",
}

SOUND_DB_THRESHOLD = -55.0  # above this level we consider the caller audible
SILENCE_WARN_AFTER_S = 20.0  # warn the user if the caller is silent this long
SILENCE_WARN_REPEAT_S = 60.0

# Call session detection: local, free (no Deepgram cost while idle).
SPEECH_START_DB = -45.0  # peak dB of a chunk counted as possible speech start
SPEECH_START_CHUNKS = 3  # consecutive loud chunks (~300 ms) confirm a session
SPEECH_ACTIVE_DB = -60.0  # peak dB keeping an active session alive
PREROLL_SECONDS = 2.0  # loopback audio kept before the session starts
DEFAULT_IDLE_STOP_SECONDS = 120.0  # stop the session after this much silence
VAD_REARM_SECONDS = 3.0  # quiet time needed to re-arm VAD after a manual stop
RECORDING_SUFFIX = ".mp3"
RECORDING_BITRATE = 128_000
HISTORY_FRESH_SECONDS = 6 * 60 * 60  # older history entry is not used as contact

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


def peak_db_of(mono: np.ndarray) -> float:
    """Return the peak dBFS of a chunk (-180 for digital silence)."""
    if len(mono) == 0:
        return -180.0
    peak = float(np.max(np.abs(mono)))
    return 20 * math.log10(max(peak, 1e-9))


def documents_dir() -> Path:
    """Return the user's Documents folder (Known Folder API, OneDrive-aware)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", ctypes.c_ulong),
                    ("Data2", ctypes.c_ushort),
                    ("Data3", ctypes.c_ushort),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-3C2184633114}
            folder_id = _GUID(
                0xFDD39AD0,
                0x238F,
                0x46AF,
                (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x3C, 0x21, 0x84, 0x63, 0x31, 0x14),
            )
            pointer = ctypes.c_wchar_p()
            result = ctypes.windll.shell32.SHGetKnownFolderPath(
                ctypes.byref(folder_id), 0, None, ctypes.byref(pointer)
            )
            if result == 0 and pointer.value:
                path = Path(pointer.value)
                ctypes.windll.ole32.CoTaskMemFree(pointer)
                return path
            log.debug("documents: SHGetKnownFolderPath failed: %s", result)
        except Exception:
            log.debug("documents: known folder API unavailable", exc_info=True)
    return Path.home() / "Documents"


def default_data_dir() -> Path:
    """Return the default root folder for all call data (Documents\\call-translator)."""
    return documents_dir() / "call-translator"


def resolve_data_dir(settings: Settings) -> Path:
    """Resolve the call data root: .env DATA_DIR > Documents\\call-translator."""
    raw = getattr(settings, "data_dir", "") or ""
    if raw:
        directory = Path(raw).expanduser()
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        return directory
    return default_data_dir()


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


def update_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Update KEY=VALUE entries in .env, preserving comments and other lines."""
    lines = (
        env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    )
    pending = dict(updates)
    result: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.partition("=")[0].strip()
            if key in updates:
                result.append(f"{key}={pending.pop(key)}")
                continue
        result.append(line)
    for key, value in pending.items():
        result.append(f"{key}={value}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(result) + "\n", encoding="utf-8")


def apply_settings_changes(
    env_path: Path,
    settings: Settings,
    provider: str,
    openai_model: str,
    openrouter_model: str,
    openrouter_key: str,
    deepgram_model: str | None = None,
    mic_device: str | None = None,
) -> None:
    """Validate UI settings, write them to .env and update the live Settings."""
    provider = provider if provider in PROVIDER_MODELS else "openai"
    openai_model = openai_model.strip() or DEFAULT_OPENAI_MODEL
    openrouter_model = openrouter_model.strip() or DEFAULT_OPENROUTER_MODEL
    updates = {
        "TRANSLATION_PROVIDER": provider,
        "OPENAI_MODEL": openai_model,
        "OPENROUTER_MODEL": openrouter_model,
    }
    if openrouter_key:
        updates["OPENROUTER_API_KEY"] = openrouter_key
    if deepgram_model is not None and deepgram_model.strip():
        updates["DEEPGRAM_MODEL"] = deepgram_model.strip()
    if mic_device is not None:
        updates["MIC_DEVICE"] = mic_device.strip()
    update_env_file(env_path, updates)
    settings.provider = provider
    settings.openai_model = openai_model
    settings.openrouter_model = openrouter_model
    if openrouter_key:
        settings.openrouter_key = openrouter_key
    if deepgram_model is not None and deepgram_model.strip():
        settings.deepgram_model = deepgram_model.strip()
    if mic_device is not None:
        settings.mic_device = mic_device.strip()
    settings.touch()
    log.info(
        "settings: provider=%s openai_model=%s openrouter_model=%s deepgram_model=%s "
        "mic_device=%s openrouter_key=%s",
        settings.provider,
        settings.openai_model,
        settings.openrouter_model,
        settings.deepgram_model,
        settings.mic_device or "<default>",
        bool(settings.openrouter_key),
    )


@dataclass
class Settings:
    """Runtime settings loaded from .env, with CLI overrides applied later."""

    deepgram_key: str = ""
    openai_key: str = ""
    openrouter_key: str = ""
    provider: str = "openai"
    deepgram_model: str = "nova-3"
    openai_model: str = DEFAULT_OPENAI_MODEL
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    user_language: str = "multi"
    transcript_dir: str = ""
    recording_dir: str = ""
    data_dir: str = ""
    mic_device: str = ""
    idle_stop_seconds: float = DEFAULT_IDLE_STOP_SECONDS
    revision: int = field(default=0, compare=False)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        if env is None:
            env = load_env()
        provider = env.get("TRANSLATION_PROVIDER", "openai").strip().lower()
        if provider not in PROVIDER_MODELS:
            provider = "openai"
        try:
            idle_stop = float(env.get("IDLE_STOP_SECONDS", DEFAULT_IDLE_STOP_SECONDS))
        except ValueError:
            idle_stop = DEFAULT_IDLE_STOP_SECONDS
        return cls(
            deepgram_key=env.get("DEEPGRAM_API_KEY", ""),
            openai_key=env.get("OPENAI_API_KEY", ""),
            openrouter_key=env.get("OPENROUTER_API_KEY", ""),
            provider=provider,
            deepgram_model=env.get("DEEPGRAM_MODEL", "nova-3"),
            openai_model=env.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            openrouter_model=env.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            user_language=env.get("USER_STT_LANGUAGE", "multi"),
            transcript_dir=env.get("TRANSCRIPT_DIR", ""),
            recording_dir=env.get("RECORDING_DIR", ""),
            data_dir=env.get("DATA_DIR", ""),
            mic_device=env.get("MIC_DEVICE", ""),
            idle_stop_seconds=max(idle_stop, 10.0),
        )

    @property
    def provider_label(self) -> str:
        return PROVIDER_LABELS.get(self.provider, self.provider)

    @property
    def active_model(self) -> str:
        if self.provider == "openrouter":
            return self.openrouter_model
        return self.openai_model

    @property
    def active_api_key(self) -> str:
        if self.provider == "openrouter":
            return self.openrouter_key
        return self.openai_key

    def touch(self) -> None:
        """Mark settings as changed so workers pick up new values."""
        self.revision += 1

    def describe_missing(self) -> list[str]:
        """Return a list of human-readable problems with the configuration."""
        problems: list[str] = []
        if not self.deepgram_key:
            problems.append("DEEPGRAM_API_KEY не найден в .env")
        if self.provider == "openrouter":
            if not self.openrouter_key:
                problems.append("OPENROUTER_API_KEY не найден в .env")
            if not self.openrouter_model.strip():
                problems.append("OPENROUTER_MODEL не задан")
        elif not self.openai_key:
            problems.append("OPENAI_API_KEY не найден в .env")
        return problems

    def provider_summary(self) -> str:
        return f"{self.provider_label} ({self.active_model})"


@dataclass
class CallInfo:
    """Direction and contact name of an active Phone Link call."""

    direction: str | None = None  # "incoming" | "outgoing" | None
    contact: str | None = None


_FILENAME_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f\u200b-\u200f\u202a-\u202e\ufeff]+')
_FILENAME_SPACES = re.compile(r"\s+")


def sanitize_filename_part(text: str, max_len: int = 60) -> str:
    """Make arbitrary contact text safe as a Windows file name part."""
    cleaned = _FILENAME_BAD.sub("", text)
    cleaned = _FILENAME_SPACES.sub("_", cleaned).strip(" ._")
    return cleaned[:max_len].strip(" ._")


def build_call_stem(started_at: datetime, info: CallInfo | None = None) -> str:
    """Build the shared base name for a call transcript and recording."""
    parts = [f"call_{started_at:%Y-%m-%d_%H%M%S}"]
    if info is not None:
        if info.direction:
            label = DIRECTION_LABELS.get(info.direction, info.direction)
            safe_label = sanitize_filename_part(label, 20)
            if safe_label:
                parts.append(safe_label)
        if info.contact:
            safe_contact = sanitize_filename_part(info.contact)
            if safe_contact:
                parts.append(safe_contact)
    return "_".join(parts)


def unique_call_path(
    directory: Path, started_at: datetime, info: CallInfo | None, suffix: str
) -> Path:
    """Return a free path for a call file, adding a counter on collisions."""
    stem = build_call_stem(started_at, info)
    path = directory / f"{stem}{suffix}"
    counter = 2
    while path.exists():
        path = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return path


def merge_call_info(old: CallInfo | None, new: CallInfo | None) -> CallInfo | None:
    """Fill missing fields of a new call snapshot from an earlier one."""
    if new is None:
        return None
    if old is None:
        return new
    return CallInfo(
        direction=new.direction or old.direction,
        contact=new.contact or old.contact,
    )


_CALL_STEM_RE = re.compile(r"^call_(\d{4})-(\d{2})-(\d{2})_(\d{6})(?:_(.*))?$")
_DIRECTION_BY_LABEL = {label: code for code, label in DIRECTION_LABELS.items()}


def parse_call_filename(path: Path) -> tuple[datetime, CallInfo] | None:
    """Extract start time, direction and contact from a call file name.

    Inverse of build_call_stem(); returns None for unrelated files such as
    call_test.wav or files whose date part is not valid.
    """
    match = _CALL_STEM_RE.match(Path(path).stem)
    if match is None:
        return None
    try:
        started = datetime.strptime(
            f"{match.group(1)}-{match.group(2)}-{match.group(3)} {match.group(4)}",
            "%Y-%m-%d %H%M%S",
        )
    except ValueError:
        return None
    suffix = match.group(5) or ""
    direction: str | None = None
    contact: str | None = None
    if suffix:
        first, _, rest = suffix.partition("_")
        direction = _DIRECTION_BY_LABEL.get(first.lower())
        contact = (rest if direction is not None else suffix) or None
        if contact:
            contact = re.sub(r"_\d+$", "", contact).replace("_", " ") or None
    return started, CallInfo(direction=direction, contact=contact)


def resolve_directory(cli_value: Path | None, env_value: str, default: Path) -> Path:
    """Resolve a data directory: CLI > .env > project default."""
    if cli_value is not None:
        directory = Path(cli_value)
    elif env_value:
        directory = Path(env_value)
    else:
        directory = default
    directory = directory.expanduser()
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return directory


def resolve_recording_dir(args: argparse.Namespace, settings: Settings) -> Path:
    """Resolve the call recording directory: CLI > .env > <data>/recordings."""
    cli_value = getattr(args, "recording_dir", None)
    if cli_value is not None or settings.recording_dir:
        return resolve_directory(cli_value, settings.recording_dir, default_data_dir())
    return resolve_data_dir(settings) / "recordings"


def migrate_legacy_data(data_dir: Path) -> None:
    """Move recordings/transcripts/logs from the project folder to the data folder."""
    for sub in ("recordings", "transcripts", "logs"):
        source = PROJECT_ROOT / sub
        if not source.is_dir():
            continue
        try:
            entries = [p for p in source.iterdir() if p.is_file()]
        except OSError:
            log.debug("migrate: cannot list %s", source, exc_info=True)
            continue
        if not entries:
            continue
        target_dir = data_dir / sub
        moved = 0
        for entry in entries:
            target = target_dir / entry.name
            if target.exists():
                continue
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(entry), str(target))
                moved += 1
            except OSError:
                log.debug("migrate: cannot move %s", entry.name, exc_info=True)
        if moved:
            log.info(
                "migrate: moved %d file(s) from %s to %s", moved, source, target_dir
            )
        try:
            if not any(source.iterdir()):
                source.rmdir()
        except OSError:
            log.debug("migrate: cannot remove empty %s", source, exc_info=True)


# ---------------------------------------------------------------------------
# Model lists loaded from provider APIs (Settings dialog).
# ---------------------------------------------------------------------------

OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
DEEPGRAM_MODELS_URL = "https://api.deepgram.com/v1/models"
# OpenAI model ids that cannot translate chat text.
OPENAI_EXCLUDED_MODEL_MARKERS = (
    "whisper",
    "tts",
    "embed",
    "dall-e",
    "image",
    "audio",
    "realtime",
    "moderation",
    "transcribe",
    "sora",
    "veo",
    "video",
    "computer-use",
    "voice",
    "transcriber",
)


def load_model_cache() -> dict[str, list[str]]:
    """Load the last successfully fetched model lists (may be empty)."""
    try:
        if MODEL_CACHE_PATH.exists():
            data = json.loads(MODEL_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    key: [str(item) for item in value]
                    for key, value in data.items()
                    if isinstance(value, list)
                }
    except Exception:
        log.debug("models: cannot read cache", exc_info=True)
    return {}


def save_model_cache(cache: dict[str, list[str]]) -> None:
    """Persist fetched model lists so the dialog works offline next time."""
    try:
        MODEL_CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except OSError:
        log.debug("models: cannot write cache", exc_info=True)


def fetch_openai_model_list(client: httpx.Client, api_key: str) -> list[str]:
    """Fetch chat-capable OpenAI model ids from GET /v1/models."""
    response = client.get(
        OPENAI_MODELS_URL, headers={"Authorization": f"Bearer {api_key}"}
    )
    response.raise_for_status()
    data = response.json().get("data", [])
    models = []
    for item in data:
        model_id = str(item.get("id", "")).strip()
        if not model_id:
            continue
        lowered = model_id.lower()
        if any(marker in lowered for marker in OPENAI_EXCLUDED_MODEL_MARKERS):
            continue
        models.append(model_id)
    return sorted(set(models))


def fetch_openrouter_model_list(client: httpx.Client) -> list[str]:
    """Fetch chat/text model ids from OpenRouter GET /api/v1/models."""
    response = client.get(OPENROUTER_MODELS_URL)
    response.raise_for_status()
    models = []
    for item in response.json().get("data", []):
        model_id = str(item.get("id", "")).strip()
        if not model_id:
            continue
        architecture = item.get("architecture") or {}
        output = architecture.get("output_modalities") or []
        endpoints = item.get("endpoints") or []
        if "text" not in output:
            continue
        if endpoints and "/api/v1/chat/completions" not in endpoints:
            continue
        models.append(model_id)
    return sorted(set(models))


def fetch_deepgram_model_list(client: httpx.Client, api_key: str) -> list[str]:
    """Fetch streaming STT model names from Deepgram GET /v1/models."""
    response = client.get(
        DEEPGRAM_MODELS_URL, headers={"Authorization": f"Token {api_key}"}
    )
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict):
        data = data.get("models") or data.get("data") or []
    models = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if item.get("streaming") is not True:
            continue
        name = str(item.get("canonical_name") or item.get("name") or "").strip()
        if name:
            models.append(name)
    return sorted(set(models))


def fetch_model_lists(
    settings: Settings, client: httpx.Client
) -> tuple[dict[str, list[str]], list[str]]:
    """Fetch all model lists; return (updates, errors) so partial success works."""
    updates: dict[str, list[str]] = {}
    errors: list[str] = []
    if settings.openai_key:
        try:
            updates["openai"] = fetch_openai_model_list(client, settings.openai_key)
        except Exception as exc:
            errors.append(f"OpenAI: {exc.__class__.__name__}")
            log.debug("models: openai list failed", exc_info=True)
    if settings.deepgram_key:
        try:
            updates["deepgram"] = fetch_deepgram_model_list(
                client, settings.deepgram_key
            )
        except Exception as exc:
            errors.append(f"Deepgram: {exc.__class__.__name__}")
            log.debug("models: deepgram list failed", exc_info=True)
    try:
        updates["openrouter"] = fetch_openrouter_model_list(client)
    except Exception as exc:
        errors.append(f"OpenRouter: {exc.__class__.__name__}")
        log.debug("models: openrouter list failed", exc_info=True)
    return updates, errors


def refresh_model_lists(settings: Settings) -> tuple[dict[str, list[str]], list[str]]:
    """Fetch model lists with a short-lived client and merge them into the cache."""
    with httpx.Client(timeout=15.0) as client:
        updates, errors = fetch_model_lists(settings, client)
    if updates:
        cache = load_model_cache()
        cache.update(updates)
        save_model_cache(cache)
    log.info(
        "models: fetched openai=%d openrouter=%d deepgram=%d errors=%s",
        len(updates.get("openai", [])),
        len(updates.get("openrouter", [])),
        len(updates.get("deepgram", [])),
        errors,
    )
    return updates, errors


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

    def set_user_interim(self, text: str) -> None:
        print(f"{self._stamp()} user interim: {text}")

    def add_user_final(self, text: str) -> None:
        print(f"{self._stamp()} ВЫ: {text}")

    def set_recording(self, active: bool, path: Path | None = None) -> None:
        if active:
            print(f"{self._stamp()} REC: запись в {path}")
        else:
            print(f"{self._stamp()} REC: запись остановлена")

    def set_level(self, db: float) -> None:
        pass

    def set_mic_level(self, db: float) -> None:
        pass

    def run_mainloop(self, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                time.sleep(0.3)
        except KeyboardInterrupt:
            stop.set()

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Call history parsing and theme helpers for the WhatsApp-style UI
# ---------------------------------------------------------------------------

CALL_MATCH_WINDOW_SECONDS = 15 * 60

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0b141a",
        "sidebar": "#111b21",
        "header": "#202c33",
        "card": "#202c33",
        "bubble_out": "#005c4b",
        "text": "#e9edef",
        "muted": "#8696a0",
        "muted2": "#667781",
        "accent": "#00a884",
        "accent_text": "#ffffff",
        "border": "#2a3942",
        "hover": "#202c33",
        "selected": "#2a3942",
        "button": "#2a3942",
        "button_active": "#374248",
        "input": "#2a3942",
        "pending": "#8696a0",
        "info": "#8696a0",
        "ok": "#22c55e",
        "warn": "#f59e0b",
        "error": "#f87171",
        "scroll": "#374248",
    },
    "light": {
        "bg": "#efeae2",
        "sidebar": "#ffffff",
        "header": "#f0f2f5",
        "card": "#ffffff",
        "bubble_out": "#d9fdd3",
        "text": "#111b21",
        "muted": "#667781",
        "muted2": "#8696a0",
        "accent": "#00a884",
        "accent_text": "#ffffff",
        "border": "#e9edef",
        "hover": "#f5f6f6",
        "selected": "#e9edef",
        "button": "#f0f2f5",
        "button_active": "#e9edef",
        "input": "#ffffff",
        "pending": "#8696a0",
        "info": "#667781",
        "ok": "#16a34a",
        "warn": "#d97706",
        "error": "#dc2626",
        "scroll": "#c4cdd4",
    },
}


def theme_palette(name: str) -> dict[str, str]:
    """Return a copy of the palette for a theme name (dark by default)."""
    return dict(THEMES.get(name, THEMES["dark"]))


def toggle_theme(name: str) -> str:
    """Switch between the dark and light themes."""
    return "light" if name == "dark" else "dark"


@dataclass
class TranscriptMessage:
    """One message parsed from a saved Markdown call transcript."""

    role: str  # "caller" or "user"
    time: str
    text: str  # Russian translation for the caller, speech for the user
    original: str | None = None  # English original for caller lines


@dataclass
class ParsedTranscript:
    """Header fields and messages parsed from a transcript file."""

    started_at: datetime | None = None
    info: CallInfo = field(default_factory=CallInfo)
    messages: list[TranscriptMessage] = field(default_factory=list)


@dataclass
class CallSummary:
    """Sidebar entry representing one saved or recorded call."""

    started_at: datetime
    info: CallInfo = field(default_factory=CallInfo)
    transcript_path: Path | None = None
    recording_path: Path | None = None
    preview: str = ""
    message_count: int = 0
    messages: list[TranscriptMessage] = field(default_factory=list)

    @property
    def key(self) -> str:
        path = self.transcript_path or self.recording_path
        if path is not None:
            return path.stem
        return f"call_{self.started_at:%Y-%m-%d_%H%M%S}"

    @property
    def title(self) -> str:
        return self.info.contact or "Неизвестный контакт"


_TRANSCRIPT_HEADER_RE = re.compile(
    r"^- (Начало разговора|Направление|Контакт):\s*(.*?)\s*$"
)
_TRANSCRIPT_LINE_RE = re.compile(r"^- \*\*(\d{2}:\d{2}:\d{2})\*\*\s*(.*)$")
_TRANSCRIPT_EN_RE = re.compile(r"^\s+- EN:\s*(.*)$")
_HEADER_DIRECTION_CODES = {
    label.lower(): code for code, label in DIRECTION_HEADER_LABELS.items()
}


def parse_transcript_text(text: str) -> ParsedTranscript:
    """Parse the Markdown format written by TranscriptWriter."""
    parsed = ParsedTranscript()
    last_caller: TranscriptMessage | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        header = _TRANSCRIPT_HEADER_RE.match(line)
        if header:
            key, value = header.group(1), header.group(2)
            if key == "Начало разговора":
                try:
                    parsed.started_at = datetime.strptime(value, "%d.%m.%Y %H:%M:%S")
                except ValueError:
                    parsed.started_at = None
            elif key == "Направление":
                parsed.info.direction = _HEADER_DIRECTION_CODES.get(value.lower())
            elif key == "Контакт":
                parsed.info.contact = value or None
            continue
        en_line = _TRANSCRIPT_EN_RE.match(line)
        if en_line:
            if last_caller is not None:
                last_caller.original = en_line.group(1).strip()
            continue
        entry = _TRANSCRIPT_LINE_RE.match(line)
        if entry:
            stamp, message = entry.group(1), entry.group(2).strip()
            if message.startswith("Вы:"):
                user_text = message[len("Вы:") :].strip()
                parsed.messages.append(
                    TranscriptMessage(role="user", time=stamp, text=user_text)
                )
                last_caller = None
            else:
                last_caller = TranscriptMessage(role="caller", time=stamp, text=message)
                parsed.messages.append(last_caller)
            continue
    return parsed


def parse_transcript_file(path: Path) -> ParsedTranscript:
    """Read and parse a transcript Markdown file (empty result on error)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        log.debug("ui: cannot read transcript %s", path, exc_info=True)
        return ParsedTranscript()
    return parse_transcript_text(text)


def _contacts_compatible(first: str | None, second: str | None) -> bool:
    """Allow matching a short call-list name with a full contact name."""
    if not first or not second:
        return True
    a, b = first.casefold(), second.casefold()
    return a == b or a.startswith(b) or b.startswith(a)


def _summary_preview(messages: list[TranscriptMessage]) -> tuple[str, int]:
    """Build a short last-message preview for the sidebar and message count."""
    if not messages:
        return "", 0
    last = messages[-1]
    prefix = "Вы: " if last.role == "user" else ""
    text = " ".join((prefix + last.text).split())
    if len(text) > 80:
        text = text[:79].rstrip() + "…"
    return text, len(messages)


def list_call_summaries(
    transcript_dir: Path,
    recording_dir: Path | None = None,
    *,
    limit: int = 200,
) -> list[CallSummary]:
    """Build the call list for the sidebar from transcripts and recordings."""
    transcript_dir = Path(transcript_dir)
    recording_dir = (
        Path(recording_dir)
        if recording_dir is not None
        else transcript_dir.parent / "recordings"
    )
    transcripts: list[CallSummary] = []
    if transcript_dir.is_dir():
        for path in sorted(transcript_dir.glob("*.md")):
            parsed_name = parse_call_filename(path)
            if parsed_name is None:
                continue
            started, name_info = parsed_name
            parsed = parse_transcript_file(path)
            if parsed.started_at is not None:
                started = parsed.started_at
            info = merge_call_info(name_info, parsed.info) or CallInfo()
            preview, count = _summary_preview(parsed.messages)
            transcripts.append(
                CallSummary(
                    started_at=started,
                    info=info,
                    transcript_path=path,
                    preview=preview,
                    message_count=count,
                    messages=parsed.messages,
                )
            )
    recordings: list[tuple[Path, datetime, CallInfo, str]] = []
    if recording_dir.is_dir():
        paths = sorted(recording_dir.glob("*.mp3")) + sorted(
            recording_dir.glob("*.wav")
        )
        for path in paths:
            parsed_name = parse_call_filename(path)
            if parsed_name is None:
                continue
            started, info = parsed_name
            recordings.append((path, started, info, path.suffix.lower()))
    by_stem = {
        summary.transcript_path.stem: summary
        for summary in transcripts
        if summary.transcript_path is not None
    }
    unmatched: list[tuple[Path, datetime, CallInfo, str]] = []
    for rec_path, rec_started, rec_info, suffix in recordings:
        matched = by_stem.get(rec_path.stem)
        if matched is not None and matched.recording_path is None:
            matched.recording_path = rec_path
            # Transcript header metadata wins over the file-name shorthand.
            matched.info = merge_call_info(rec_info, matched.info) or matched.info
        else:
            unmatched.append((rec_path, rec_started, rec_info, suffix))
    for rec_path, rec_started, rec_info, suffix in unmatched:
        best: CallSummary | None = None
        best_delta = float("inf")
        for summary in transcripts:
            if summary.recording_path is not None:
                continue
            delta = abs((summary.started_at - rec_started).total_seconds())
            if delta > CALL_MATCH_WINDOW_SECONDS:
                continue
            if not _contacts_compatible(summary.info.contact, rec_info.contact):
                continue
            if (
                summary.info.direction
                and rec_info.direction
                and summary.info.direction != rec_info.direction
            ):
                continue
            if delta < best_delta:
                best, best_delta = summary, delta
        if best is not None:
            best.recording_path = rec_path
            best.info = merge_call_info(rec_info, best.info) or best.info
        else:
            kind = "MP3" if suffix == ".mp3" else "WAV"
            transcripts.append(
                CallSummary(
                    started_at=rec_started,
                    info=rec_info,
                    recording_path=rec_path,
                    preview=f"Аудиозапись ({kind})",
                )
            )
    transcripts.sort(key=lambda item: item.started_at, reverse=True)
    return transcripts[:limit]


class TkUI:
    """WhatsApp-style always-on-top window: call list, chat area, themes."""

    def __init__(
        self,
        pause_event: threading.Event,
        transcript_dir: Path | None = None,
        log_dir: Path | None = None,
        settings: Settings | None = None,
        env_path: Path | None = None,
        calls_dir: Path | None = None,
        recording_dir: Path | None = None,
    ) -> None:
        import tkinter as tk  # imported here so --headless works without a display
        from tkinter import ttk

        self._enable_dpi_awareness()
        self.tk = tk
        self.ttk = ttk
        self.pause_event = pause_event
        self.settings = settings if settings is not None else Settings()
        self.env_path = Path(env_path) if env_path is not None else ENV_PATH
        self.calls_dir = (
            Path(calls_dir)
            if calls_dir is not None
            else resolve_data_dir(self.settings)
        )
        self.transcript_dir = (
            Path(transcript_dir)
            if transcript_dir is not None
            else self.calls_dir / "transcripts"
        )
        if recording_dir is not None:
            self.recording_dir = Path(recording_dir)
        elif transcript_dir is not None and calls_dir is None:
            self.recording_dir = self.transcript_dir.parent / "recordings"
        else:
            self.recording_dir = resolve_directory(
                None, self.settings.recording_dir, self.calls_dir / "recordings"
            )
        self.log_dir = Path(log_dir) if log_dir is not None else self.calls_dir / "logs"
        self.record_toggle_callback = None
        self.theme_name = "dark"
        self.palette = theme_palette(self.theme_name)

        self._events: queue.Queue = queue.Queue()
        self._blocks: deque[dict] = deque(maxlen=500)
        self._status: tuple[str, str] = ("info", "Запуск...")
        self._level_db = -180.0
        self._mic_level_db = -180.0
        self._recording_active = False
        self._live_call_info: CallInfo | None = None
        self._viewing_call: CallSummary | None = None
        self._calls: list[CallSummary] = []
        self._interim_text = ""
        self._user_interim_text = ""
        self._closed = False
        self._has_logo = False

        self.root = tk.Tk()
        self.root.title("Перевод звонка")
        self.root.attributes("-topmost", True)
        self.root.geometry("1120x700")
        self.root.minsize(920, 560)
        self._reload_calls()
        self._build_ui()
        self._apply_recording_state()
        self._apply_pause_state()
        self._render()
        self._render_level()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ---------------------------------------------------------------

    def _build_ui(self) -> None:
        tk = self.tk
        palette = self.palette
        for child in self.root.winfo_children():
            child.destroy()
        self.root.configure(bg=palette["bg"])
        self._apply_titlebar_theme(self.theme_name == "dark")

        container = tk.Frame(self.root, bg=palette["bg"])
        container.pack(fill="both", expand=True)

        # --- sidebar: header, actions, call list, status, folder buttons ----
        sidebar = tk.Frame(container, bg=palette["sidebar"], width=330)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        self.sidebar = sidebar

        side_header = tk.Frame(sidebar, bg=palette["sidebar"])
        side_header.pack(fill="x", padx=12, pady=(12, 8))
        self._load_logo(side_header, size=32)
        titles = tk.Frame(side_header, bg=palette["sidebar"])
        titles.pack(
            side="left", padx=(8 if self._has_logo else 0, 0), fill="x", expand=True
        )
        tk.Label(
            titles,
            text="Перевод звонка",
            bg=palette["sidebar"],
            fg=palette["text"],
            font=("Segoe UI", 13, "bold"),
            anchor="w",
        ).pack(anchor="w")
        self.subtitle_var = tk.StringVar(value=self._subtitle_text())
        tk.Label(
            titles,
            textvariable=self.subtitle_var,
            bg=palette["sidebar"],
            fg=palette["muted"],
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(anchor="w")

        actions = tk.Frame(sidebar, bg=palette["sidebar"])
        actions.pack(fill="x", padx=12, pady=(0, 8))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.record_btn = self._make_button(
            actions, "Запись", self._on_record, primary=True
        )
        self.record_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
        self.pause_btn = self._make_button(actions, "Пауза", self._on_pause)
        self.pause_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 4))
        self.settings_btn = self._make_button(actions, "Настройки", self._on_settings)
        self.settings_btn.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        self.theme_btn = self._make_button(
            actions, self._theme_button_text(), self._on_toggle_theme
        )
        self.theme_btn.grid(row=1, column=1, sticky="ew", padx=(4, 0))

        calls_label_row = tk.Frame(sidebar, bg=palette["sidebar"])
        calls_label_row.pack(fill="x", padx=14, pady=(4, 2))
        tk.Label(
            calls_label_row,
            text="Звонки",
            bg=palette["sidebar"],
            fg=palette["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        self.refresh_btn = tk.Button(
            calls_label_row,
            text="Обновить",
            command=self._refresh_calls_ui,
            relief="flat",
            bg=palette["sidebar"],
            fg=palette["muted"],
            activebackground=palette["sidebar"],
            activeforeground=palette["text"],
            bd=0,
            padx=4,
            pady=0,
            cursor="hand2",
            font=("Segoe UI", 8),
            highlightthickness=0,
        )
        self.refresh_btn.pack(side="right")

        # Bottom items are packed before the expanding list so they keep height.
        status_panel = tk.Frame(sidebar, bg=palette["header"])
        status_panel.pack(side="bottom", fill="x", padx=12, pady=(0, 8))
        status_row = tk.Frame(status_panel, bg=palette["header"])
        status_row.pack(fill="x", padx=8, pady=(6, 2))
        self.status_dot = tk.Canvas(
            status_row, width=10, height=10, bg=palette["header"], highlightthickness=0
        )
        self.status_dot.pack(side="left", padx=(0, 6), anchor="n")
        self.status_dot.create_oval(
            1, 1, 9, 9, fill=palette["info"], outline="", tags="dot"
        )
        self.status_var = tk.StringVar(value=self._status[1])
        self.status_label = tk.Label(
            status_row,
            textvariable=self.status_var,
            bg=palette["header"],
            fg=palette["muted"],
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=268,
        )
        self.status_label.pack(side="left", fill="x", expand=True)
        level_row = tk.Frame(status_panel, bg=palette["header"])
        level_row.pack(fill="x", padx=8, pady=(0, 6))
        tk.Label(
            level_row,
            text="звук",
            bg=palette["header"],
            fg=palette["muted2"],
            font=("Segoe UI", 7),
        ).pack(side="left")
        self.level_bar = tk.Canvas(
            level_row, width=80, height=6, bg=palette["sidebar"], highlightthickness=0
        )
        self.level_bar.pack(side="left", padx=(4, 10))
        tk.Label(
            level_row,
            text="мик",
            bg=palette["header"],
            fg=palette["muted2"],
            font=("Segoe UI", 7),
        ).pack(side="left")
        self.mic_level_bar = tk.Canvas(
            level_row, width=60, height=6, bg=palette["sidebar"], highlightthickness=0
        )
        self.mic_level_bar.pack(side="left", padx=(4, 0))

        footer = tk.Frame(sidebar, bg=palette["sidebar"])
        footer.pack(side="bottom", fill="x", padx=12, pady=(0, 3))
        self.calls_btn = self._make_button(footer, "Папка звонков", self._on_open_calls)
        self.calls_btn.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.logs_btn = self._make_button(footer, "Логи", self._on_open_logs)
        self.logs_btn.pack(side="left", padx=(3, 0))

        list_frame = tk.Frame(sidebar, bg=palette["sidebar"])
        list_frame.pack(fill="both", expand=True)
        self.calls_canvas = tk.Canvas(
            list_frame, bg=palette["sidebar"], highlightthickness=0, bd=0
        )
        self.calls_scrollbar = tk.Scrollbar(
            list_frame,
            orient="vertical",
            command=self.calls_canvas.yview,
            bg=palette["sidebar"],
            troughcolor=palette["sidebar"],
            activebackground=palette["scroll"],
            bd=0,
            highlightthickness=0,
            relief="flat",
            width=8,
        )
        self.calls_canvas.configure(yscrollcommand=self.calls_scrollbar.set)
        self.calls_scrollbar.pack(side="right", fill="y")
        self.calls_canvas.pack(side="left", fill="both", expand=True)
        self.calls_inner = tk.Frame(self.calls_canvas, bg=palette["sidebar"])
        self.calls_window = self.calls_canvas.create_window(
            (0, 0), window=self.calls_inner, anchor="nw"
        )
        self.calls_inner.bind(
            "<Configure>",
            lambda _event: self.calls_canvas.configure(
                scrollregion=self.calls_canvas.bbox("all")
            ),
        )
        self.calls_canvas.bind(
            "<Configure>",
            lambda event: self.calls_canvas.itemconfigure(
                self.calls_window, width=event.width
            ),
        )
        self.calls_canvas.bind("<MouseWheel>", self._on_calls_mousewheel)

        # --- chat area: header, messages, interim line ----------------------
        chat = tk.Frame(container, bg=palette["bg"])
        chat.pack(side="left", fill="both", expand=True)
        self.chat_frame = chat

        header = tk.Frame(chat, bg=palette["header"], height=58)
        header.pack(fill="x")
        header.pack_propagate(False)
        title_box = tk.Frame(header, bg=palette["header"])
        title_box.pack(side="left", fill="x", expand=True, padx=16)
        self.chat_title_var = tk.StringVar(value=self._chat_title_text())
        tk.Label(
            title_box,
            textvariable=self.chat_title_var,
            bg=palette["header"],
            fg=palette["text"],
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        ).pack(anchor="w")
        self.chat_subtitle_var = tk.StringVar(value=self._chat_subtitle_text())
        tk.Label(
            title_box,
            textvariable=self.chat_subtitle_var,
            bg=palette["header"],
            fg=palette["muted"],
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(anchor="w")
        header_buttons = tk.Frame(header, bg=palette["header"])
        header_buttons.pack(side="right", padx=12)
        self.back_btn = self._make_button(header_buttons, "К текущему", self._on_back)
        self.open_file_btn = self._make_button(
            header_buttons, "Открыть текст", self._on_open_viewed_file
        )
        self.open_audio_btn = self._make_button(
            header_buttons, "Открыть запись", self._on_open_viewed_audio
        )
        self.clear_btn = self._make_button(header_buttons, "Очистить", self._on_clear)
        self._update_header_buttons()

        interim_bar = tk.Frame(chat, bg=palette["bg"])
        interim_bar.pack(side="bottom", fill="x", padx=20, pady=(0, 8))
        self.interim_var = tk.StringVar(value=self._interim_text)
        self.user_interim_var = tk.StringVar(value=self._user_interim_text)
        tk.Label(
            interim_bar,
            textvariable=self.interim_var,
            bg=palette["bg"],
            fg=palette["muted"],
            font=("Segoe UI", 10, "italic"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        tk.Label(
            interim_bar,
            textvariable=self.user_interim_var,
            bg=palette["bg"],
            fg=palette["accent"],
            font=("Segoe UI", 10, "italic"),
            anchor="e",
        ).pack(side="right")

        body = tk.Frame(chat, bg=palette["bg"])
        body.pack(fill="both", expand=True)
        self.text = tk.Text(
            body,
            wrap="word",
            bg=palette["bg"],
            fg=palette["text"],
            insertbackground=palette["text"],
            relief="flat",
            padx=18,
            pady=12,
            font=("Segoe UI", 13),
            highlightthickness=0,
            bd=0,
        )
        self.scrollbar = tk.Scrollbar(
            body,
            orient="vertical",
            command=self.text.yview,
            bg=palette["bg"],
            troughcolor=palette["bg"],
            activebackground=palette["scroll"],
            bd=0,
            highlightthickness=0,
            relief="flat",
            width=10,
        )
        self.text.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self._configure_text_tags()
        self.text.configure(state="disabled")
        self._render_calls()

    def _configure_text_tags(self) -> None:
        palette = self.palette
        bubble_in = {
            "background": palette["card"],
            "lmargin1": 14,
            "lmargin2": 14,
            "rmargin": 150,
        }
        bubble_out = {
            "background": palette["bubble_out"],
            "lmargin1": 170,
            "lmargin2": 170,
            "rmargin": 18,
            "justify": "right",
        }
        self.text.tag_configure(
            "bubble_in",
            foreground=palette["text"],
            font=("Segoe UI", 13, "bold"),
            spacing1=4,
            **bubble_in,
        )
        self.text.tag_configure(
            "bubble_in_en",
            foreground=palette["muted"],
            font=("Segoe UI", 10),
            **bubble_in,
        )
        self.text.tag_configure(
            "bubble_in_pending",
            foreground=palette["pending"],
            font=("Segoe UI", 10, "italic"),
            **bubble_in,
        )
        self.text.tag_configure(
            "bubble_in_meta",
            foreground=palette["muted2"],
            font=("Segoe UI", 8),
            spacing3=10,
            **bubble_in,
        )
        self.text.tag_configure(
            "bubble_out",
            foreground=palette["text"],
            font=("Segoe UI", 12),
            spacing1=6,
            **bubble_out,
        )
        self.text.tag_configure(
            "bubble_out_meta",
            foreground=palette["muted"],
            font=("Segoe UI", 8),
            spacing3=10,
            **bubble_out,
        )
        self.text.tag_configure(
            "empty",
            foreground=palette["muted"],
            font=("Segoe UI", 11),
            justify="center",
            spacing1=40,
        )
        self.text.tag_configure("gap", font=("Segoe UI", 5))

    def _make_button(self, parent, text: str, command, primary: bool = False):
        palette = self.palette
        if primary:
            bg = palette["accent"]
            fg = palette["accent_text"]
            active_bg = palette["accent"]
            active_fg = palette["accent_text"]
        else:
            bg = palette["button"]
            fg = palette["text"]
            active_bg = palette["button_active"]
            active_fg = palette["text"]
        return self.tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=active_fg,
            bd=0,
            padx=10,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if primary else "normal"),
            highlightthickness=0,
        )

    # -- logo / window chrome -------------------------------------------------

    def _enable_dpi_awareness(self) -> None:
        """Ask Windows for per-monitor DPI awareness so fonts stay crisp."""
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            log.debug("DPI awareness unavailable", exc_info=True)

    def _apply_titlebar_theme(self, dark: bool) -> None:
        """Match the Windows title bar to the active theme."""
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            value = ctypes.c_int(1 if dark else 0)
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
            log.debug("titlebar theme unavailable", exc_info=True)

    def _load_logo(self, parent, size: int = 32) -> None:
        """Show the app logo in the sidebar and as the window icon, if present."""
        self._has_logo = False
        assets = PROJECT_ROOT / "assets"
        candidates: list[Path] = []
        preferred = assets / "logo.png"
        if preferred.is_file():
            candidates.append(preferred)
        if assets.is_dir():
            for candidate in sorted(assets.glob("logo.*")):
                if candidate not in candidates:
                    candidates.append(candidate)
        for candidate in candidates:
            try:
                photo = self.tk.PhotoImage(file=str(candidate))
            except Exception:
                log.debug(
                    "logo candidate %s not readable by Tk", candidate, exc_info=True
                )
                continue
            small = self._subsample_to(photo, size)
            icon = self._subsample_to(photo, 128)
            self._logo_photo = small  # keep references alive
            self._icon_photo = icon
            self.tk.Label(parent, image=small, bg=parent.cget("bg"), bd=0).pack(
                side="left"
            )
            try:
                self.root.iconphoto(True, icon)
            except Exception:
                log.debug("cannot set window icon", exc_info=True)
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

    def set_user_interim(self, text: str) -> None:
        self._events.put(("user_interim", text))

    def add_user_final(self, text: str) -> None:
        self._events.put(("user_final", text))

    def set_recording(self, active: bool, path: Path | None = None) -> None:
        self._events.put(("recording", active, path))

    def set_level(self, db: float) -> None:
        self._events.put(("level", db))

    def set_mic_level(self, db: float) -> None:
        self._events.put(("mic_level", db))

    def set_call_info(self, info: CallInfo | None) -> None:
        self._events.put(("call_info", info))

    def refresh_calls(self) -> None:
        self._events.put(("refresh_calls",))

    # -- text helpers ---------------------------------------------------------

    def _subtitle_text(self) -> str:
        return f"Deepgram · {self.settings.provider_label} · EN → RU"

    def _theme_button_text(self) -> str:
        return "Светлая тема" if self.theme_name == "dark" else "Тёмная тема"

    def _chat_title_text(self) -> str:
        if self._viewing_call is not None:
            return self._viewing_call.title
        if self._live_call_info is not None and self._live_call_info.contact:
            return self._live_call_info.contact
        return "Текущий разговор"

    def _chat_subtitle_text(self) -> str:
        if self._viewing_call is not None:
            summary = self._viewing_call
            parts = [f"{summary.started_at:%d.%m.%Y %H:%M}"]
            if summary.info.direction:
                parts.append(DIRECTION_HEADER_LABELS.get(summary.info.direction, ""))
            parts.append("сохранённый звонок")
            return " · ".join(part for part in parts if part)
        parts = []
        if self._live_call_info is not None and self._live_call_info.direction:
            parts.append(
                DIRECTION_HEADER_LABELS.get(self._live_call_info.direction, "")
            )
        parts.append(self._subtitle_text())
        return " · ".join(part for part in parts if part)

    def _update_chat_header(self) -> None:
        if not hasattr(self, "chat_title_var"):
            return
        self.chat_title_var.set(self._chat_title_text())
        self.chat_subtitle_var.set(self._chat_subtitle_text())
        if self._viewing_call is not None:
            has_transcript = self._viewing_call.transcript_path is not None
            self.open_file_btn.configure(
                text="Открыть текст" if has_transcript else "Открыть файл"
            )
            self.open_audio_btn.configure(text="Открыть запись")
        else:
            self.open_file_btn.configure(text="Открыть текст")

    def _update_header_buttons(self) -> None:
        for button in (self.back_btn, self.open_file_btn, self.open_audio_btn):
            button.pack_forget()
        self.clear_btn.pack_forget()
        if self._viewing_call is not None:
            self.back_btn.pack(side="right", padx=(6, 0))
            has_transcript = self._viewing_call.transcript_path is not None
            has_audio = self._viewing_call.recording_path is not None
            if has_transcript or has_audio:
                self.open_file_btn.pack(side="right", padx=(6, 0))
            if has_transcript and has_audio:
                self.open_audio_btn.pack(side="right")
        else:
            self.clear_btn.pack(side="right")

    def _insert_caller_bubble(
        self, ru: str | None, en: str | None, time_text: str, pending: bool
    ) -> None:
        if pending:
            if en:
                self.text.insert("end", f"{en}\n", "bubble_in_en")
            self.text.insert("end", "… перевод\n", "bubble_in_pending")
        else:
            self.text.insert("end", f"{ru or en or ''}\n", "bubble_in")
            if en and ru:
                self.text.insert("end", f"{en}\n", "bubble_in_en")
        self.text.insert(
            "end", (f"{time_text}\n" if time_text else "\n"), "bubble_in_meta"
        )

    def _insert_user_bubble(self, content: str, time_text: str) -> None:
        self.text.insert("end", f"{content}\n", "bubble_out")
        self.text.insert(
            "end", (f"{time_text}\n" if time_text else "\n"), "bubble_out_meta"
        )

    def _render(self) -> None:
        if not hasattr(self, "text"):
            return
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        if self._viewing_call is not None:
            messages = self._viewing_call.messages
            if not messages:
                self.text.insert(
                    "end",
                    "В этом звонке нет текстовой расшифровки — "
                    "доступна только аудиозапись.",
                    "empty",
                )
            else:
                for index, message in enumerate(messages):
                    if index:
                        self.text.insert("end", "\n", "gap")
                    short_time = message.time[:5]
                    if message.role == "user":
                        self._insert_user_bubble(message.text, short_time)
                    else:
                        self._insert_caller_bubble(
                            message.text,
                            message.original,
                            short_time,
                            pending=False,
                        )
        elif not self._blocks:
            self.text.insert(
                "end",
                "Текущий разговор появится здесь. Начните звонок через Phone Link "
                "или нажмите «Запись».",
                "empty",
            )
        else:
            for index, block in enumerate(self._blocks):
                if index:
                    self.text.insert("end", "\n", "gap")
                if block["role"] == "user":
                    self._insert_user_bubble(block["text"], block.get("time", ""))
                else:
                    self._insert_caller_bubble(
                        block["ru"],
                        block["en"],
                        block.get("time", ""),
                        pending=block["ru"] is None,
                    )
        self.text.see("end")
        self.text.configure(state="disabled")

    def _render_level(self) -> None:
        """Draw the input level as a small bar: -90 dB -> empty, 0 dB -> full."""
        if not hasattr(self, "level_bar"):
            return
        palette = self.palette
        self.level_bar.delete("fill")
        if self._level_db > -90:
            frac = min(1.0, max(0.0, (self._level_db + 90) / 90))
            color = (
                palette["ok"]
                if self._level_db > SOUND_DB_THRESHOLD
                else palette["muted2"]
            )
            self.level_bar.create_rectangle(
                0, 0, int(80 * frac), 6, fill=color, outline="", tags="fill"
            )
        self.mic_level_bar.delete("fill")
        if self._mic_level_db > -90:
            frac = min(1.0, max(0.0, (self._mic_level_db + 90) / 90))
            self.mic_level_bar.create_rectangle(
                0, 0, int(60 * frac), 6, fill=palette["accent"], outline="", tags="fill"
            )

    # -- call list ------------------------------------------------------------

    def _reload_calls(self) -> None:
        try:
            self._calls = list_call_summaries(self.transcript_dir, self.recording_dir)
        except Exception:
            log.debug("ui: cannot list calls", exc_info=True)
            self._calls = []
        if self._viewing_call is not None:
            match = next(
                (
                    summary
                    for summary in self._calls
                    if summary.key == self._viewing_call.key
                ),
                None,
            )
            self._viewing_call = match
        if hasattr(self, "calls_inner") and self.calls_inner.winfo_exists():
            self._render_calls()
            self._update_chat_header()
            self._update_header_buttons()

    def _render_calls(self) -> None:
        if not hasattr(self, "calls_inner") or not self.calls_inner.winfo_exists():
            return
        tk = self.tk
        palette = self.palette
        for child in self.calls_inner.winfo_children():
            child.destroy()
        if not self._calls:
            tk.Label(
                self.calls_inner,
                text="Пока нет сохранённых звонков",
                bg=palette["sidebar"],
                fg=palette["muted2"],
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=250,
            ).pack(fill="x", padx=14, pady=12)
            return
        selected_key = (
            self._viewing_call.key if self._viewing_call is not None else None
        )
        for summary in self._calls:
            selected = summary.key == selected_key
            bg = palette["selected"] if selected else palette["sidebar"]
            row = tk.Frame(self.calls_inner, bg=bg, cursor="hand2")
            row.pack(fill="x")
            top = tk.Frame(row, bg=bg)
            top.pack(fill="x", padx=12, pady=(8, 0))
            tk.Label(
                top,
                text=summary.title,
                bg=bg,
                fg=palette["text"],
                font=("Segoe UI", 10, "bold"),
                anchor="w",
            ).pack(side="left", fill="x", expand=True)
            tk.Label(
                top,
                text=f"{summary.started_at:%d.%m %H:%M}",
                bg=bg,
                fg=palette["muted2"],
                font=("Segoe UI", 8),
                anchor="e",
            ).pack(side="right")
            meta_parts = []
            if summary.info.direction:
                meta_parts.append(
                    DIRECTION_HEADER_LABELS.get(summary.info.direction, "")
                )
            if summary.recording_path is not None:
                meta_parts.append("аудио")
            if summary.transcript_path is not None:
                meta_parts.append("текст")
            meta = " · ".join(part for part in meta_parts if part)
            if meta:
                tk.Label(
                    row,
                    text=meta,
                    bg=bg,
                    fg=palette["muted2"],
                    font=("Segoe UI", 8),
                    anchor="w",
                ).pack(fill="x", padx=12)
            tk.Label(
                row,
                text=summary.preview or "Нет текста",
                bg=bg,
                fg=palette["muted"],
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=280,
            ).pack(fill="x", padx=12, pady=(0, 8))
            tk.Frame(self.calls_inner, bg=palette["border"], height=1).pack(
                fill="x", padx=10
            )
            self._bind_call_events(row, summary)

    def _bind_call_events(self, widget, summary: CallSummary) -> None:
        widget.bind("<Button-1>", lambda _event, item=summary: self._select_call(item))
        widget.bind("<MouseWheel>", self._on_calls_mousewheel)
        for child in widget.winfo_children():
            self._bind_call_events(child, summary)

    def _on_calls_mousewheel(self, event):
        self.calls_canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def _select_call(self, summary: CallSummary) -> None:
        log.info("ui: open saved call %s", summary.key)
        self._viewing_call = summary
        self._update_chat_header()
        self._update_header_buttons()
        self._render_calls()
        self._render()

    def _on_back(self) -> None:
        log.info("ui: back to live conversation")
        self._viewing_call = None
        self._update_chat_header()
        self._update_header_buttons()
        self._render_calls()
        self._render()

    def _on_open_viewed_file(self) -> None:
        if self._viewing_call is None:
            return
        path = self._viewing_call.transcript_path or self._viewing_call.recording_path
        self._open_path(path)

    def _on_open_viewed_audio(self) -> None:
        if self._viewing_call is None:
            return
        self._open_path(self._viewing_call.recording_path)

    def _open_path(self, path: Path | None) -> None:
        if path is None:
            return
        try:
            os.startfile(str(path))
        except Exception as exc:
            log.exception("ui: cannot open call file")
            self.set_status("error", f"Не удалось открыть файл: {exc}")

    def _refresh_calls_ui(self) -> None:
        self._reload_calls()

    # -- events / state -------------------------------------------------------

    def _apply_recording_state(self) -> None:
        if not hasattr(self, "record_btn") or not self.record_btn.winfo_exists():
            return
        if self._recording_active:
            self.record_btn.configure(
                text="Стоп",
                bg="#b91c1c",
                fg="#ffffff",
                activebackground="#991b1b",
                activeforeground="#ffffff",
            )
        else:
            palette = self.palette
            self.record_btn.configure(
                text="Запись",
                bg=palette["accent"],
                fg=palette["accent_text"],
                activebackground=palette["accent"],
                activeforeground=palette["accent_text"],
            )

    def _apply_pause_state(self) -> None:
        if not hasattr(self, "pause_btn") or not self.pause_btn.winfo_exists():
            return
        self.pause_btn.configure(
            text="Продолжить" if self.pause_event.is_set() else "Пауза"
        )

    def _poll(self) -> None:
        try:
            while True:
                event = self._events.get_nowait()
                kind = event[0]
                if kind == "status":
                    self._status = (event[1], event[2])
                elif kind == "level":
                    self._level_db = event[1]
                elif kind == "mic_level":
                    self._mic_level_db = event[1]
                elif kind == "interim":
                    self._interim_text = event[1]
                    self.interim_var.set(event[1])
                elif kind == "user_interim":
                    self._user_interim_text = event[1]
                    self.user_interim_var.set(event[1])
                elif kind == "final":
                    self._interim_text = ""
                    self.interim_var.set("")
                    self._blocks.append(
                        {
                            "role": "caller",
                            "en": event[1],
                            "ru": None,
                            "time": datetime.now().strftime("%H:%M"),
                        }
                    )
                    if self._viewing_call is None:
                        self._render()
                elif kind == "user_final":
                    self._user_interim_text = ""
                    self.user_interim_var.set("")
                    self._blocks.append(
                        {
                            "role": "user",
                            "text": event[1],
                            "time": datetime.now().strftime("%H:%M"),
                        }
                    )
                    if self._viewing_call is None:
                        self._render()
                elif kind == "ru":
                    for block in self._blocks:
                        if block["role"] == "caller" and block["ru"] is None:
                            block["ru"] = event[1]
                            break
                    if self._viewing_call is None:
                        self._render()
                elif kind == "recording":
                    self._recording_active = bool(event[1])
                    self._apply_recording_state()
                    if event[1]:
                        if self._viewing_call is not None:
                            self._viewing_call = None
                            self._update_chat_header()
                            self._update_header_buttons()
                            self._render_calls()
                        self._render()
                    else:
                        self._reload_calls()
                        self._render()
                elif kind == "call_info":
                    info = event[1]
                    self._live_call_info = info
                    if info is not None and self._viewing_call is not None:
                        self._viewing_call = None
                        self._update_header_buttons()
                        self._render_calls()
                        self._render()
                    elif info is None:
                        self._reload_calls()
                    self._update_chat_header()
                elif kind == "refresh_calls":
                    self._reload_calls()
        except queue.Empty:
            pass
        if self._closed:
            return
        try:
            self.status_var.set(self._status[1])
            self.status_dot.itemconfigure(
                "dot", fill=self.palette.get(self._status[0], self.palette["info"])
            )
            self._render_level()
            self.root.after(100, self._poll)
        except self.tk.TclError:
            pass

    # -- actions --------------------------------------------------------------

    def _on_record(self) -> None:
        callback = self.record_toggle_callback
        if callable(callback):
            log.info("ui: record button clicked")
            callback()
        else:
            self.set_status("info", "Запись: подождите, конвейер запускается…")

    def _on_toggle_theme(self) -> None:
        self.theme_name = toggle_theme(self.theme_name)
        self.palette = theme_palette(self.theme_name)
        log.info("ui: theme switched to %s", self.theme_name)
        self._build_ui()
        self._apply_recording_state()
        self._apply_pause_state()
        self._update_chat_header()
        self._render()
        self._render_calls()
        self._render_level()

    def _on_settings(self) -> None:
        log.info("ui: settings opened")
        tk = self.tk
        ttk = self.ttk
        palette = self.palette
        dialog = tk.Toplevel(self.root)
        dialog.title("Настройки")
        dialog.configure(bg=palette["sidebar"])
        dialog.geometry("560x640")
        dialog.resizable(False, False)
        dialog.attributes("-topmost", True)
        dialog.transient(self.root)
        style = ttk.Style(dialog)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "App.TCombobox",
            fieldbackground=palette["input"],
            background=palette["input"],
            foreground=palette["text"],
            arrowcolor=palette["text"],
        )

        def label(text: str, muted: bool = True):
            return tk.Label(
                dialog,
                text=text,
                bg=palette["sidebar"],
                fg=palette["muted"] if muted else palette["text"],
                font=("Segoe UI", 10 if muted else 11),
                anchor="w",
                justify="left",
            )

        label("Провайдер перевода").pack(fill="x", padx=20, pady=(16, 4))
        provider_var = tk.StringVar(value=self.settings.provider)
        row = tk.Frame(dialog, bg=palette["sidebar"])
        row.pack(fill="x", padx=20)
        for code in ("openai", "openrouter"):
            tk.Radiobutton(
                row,
                text=PROVIDER_LABELS[code],
                variable=provider_var,
                value=code,
                bg=palette["sidebar"],
                fg=palette["text"],
                selectcolor=palette["input"],
                activebackground=palette["sidebar"],
                activeforeground=palette["text"],
                font=("Segoe UI", 10),
            ).pack(side="left", padx=(0, 16))

        cache = load_model_cache()
        openai_models = cache.get("openai") or list(PROVIDER_MODELS["openai"])
        openrouter_models = cache.get("openrouter") or list(
            PROVIDER_MODELS["openrouter"]
        )
        deepgram_models = cache.get("deepgram") or [
            self.settings.deepgram_model or "nova-3"
        ]

        label("Модель Deepgram (распознавание)").pack(fill="x", padx=20, pady=(12, 2))
        deepgram_var = tk.StringVar(value=self.settings.deepgram_model)
        deepgram_combo = ttk.Combobox(
            dialog,
            textvariable=deepgram_var,
            values=deepgram_models,
            style="App.TCombobox",
        )
        deepgram_combo.pack(fill="x", padx=20)

        label("Модель OpenAI").pack(fill="x", padx=20, pady=(12, 2))
        openai_var = tk.StringVar(value=self.settings.openai_model)
        openai_combo = ttk.Combobox(
            dialog,
            textvariable=openai_var,
            values=openai_models,
            style="App.TCombobox",
        )
        openai_combo.pack(fill="x", padx=20)

        label("Модель OpenRouter").pack(fill="x", padx=20, pady=(12, 2))
        openrouter_var = tk.StringVar(value=self.settings.openrouter_model)
        openrouter_combo = ttk.Combobox(
            dialog,
            textvariable=openrouter_var,
            values=openrouter_models,
            style="App.TCombobox",
        )
        openrouter_combo.pack(fill="x", padx=20)

        label("Ключ OpenRouter API").pack(fill="x", padx=20, pady=(12, 2))
        key_var = tk.StringVar(value=self.settings.openrouter_key)
        tk.Entry(
            dialog,
            textvariable=key_var,
            show="•",
            bg=palette["input"],
            fg=palette["text"],
            insertbackground=palette["text"],
            relief="flat",
            font=("Consolas", 10),
        ).pack(fill="x", padx=20, ipady=4)

        mic_default_label = "<системный по умолчанию>"
        label("Микрофон (ваш голос в записи)").pack(fill="x", padx=20, pady=(12, 2))
        mic_names = list_winmm_microphones()
        mic_var = tk.StringVar(
            value=self.settings.mic_device.strip() or mic_default_label
        )
        ttk.Combobox(
            dialog,
            textvariable=mic_var,
            values=[mic_default_label] + mic_names,
            style="App.TCombobox",
        ).pack(fill="x", padx=20)
        label("Ключи и настройки сохраняются только в локальном .env (не в git).").pack(
            fill="x", padx=20, pady=(6, 4)
        )

        models_status = tk.StringVar(
            value=(
                "Списки моделей: из кэша прошлого обновления"
                if cache
                else "Списки моделей: встроенные (нажмите «Обновить»)"
            )
        )
        tk.Label(
            dialog,
            textvariable=models_status,
            bg=palette["sidebar"],
            fg=palette["muted2"],
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x", padx=20, pady=(2, 4))

        refresh_result: queue.Queue = queue.Queue()

        def refresh_worker() -> None:
            try:
                updates, errors = refresh_model_lists(self.settings)
            except Exception as exc:  # reported to the UI via the queue
                log.exception("settings: model refresh failed")
                refresh_result.put(({}, [exc.__class__.__name__]))
                return
            refresh_result.put((updates, errors))

        def poll_refresh() -> None:
            try:
                updates, errors = refresh_result.get_nowait()
            except queue.Empty:
                try:
                    dialog.after(150, poll_refresh)
                except tk.TclError:
                    pass  # dialog closed while fetching
                return
            refresh_btn.configure(state="normal")
            if not updates and errors:
                models_status.set(
                    "Не удалось загрузить списки моделей: " + ", ".join(errors)
                )
                return
            if "deepgram" in updates:
                deepgram_combo["values"] = updates["deepgram"]
            if "openai" in updates:
                openai_combo["values"] = updates["openai"]
            if "openrouter" in updates:
                openrouter_combo["values"] = updates["openrouter"]
            parts = []
            if "deepgram" in updates:
                parts.append(f"Deepgram {len(updates['deepgram'])}")
            if "openai" in updates:
                parts.append(f"OpenAI {len(updates['openai'])}")
            if "openrouter" in updates:
                parts.append(f"OpenRouter {len(updates['openrouter'])}")
            text = "Списки моделей загружены: " + ", ".join(parts)
            if errors:
                text += " (не удалось: " + ", ".join(errors) + ")"
            models_status.set(text)

        def start_refresh() -> None:
            models_status.set("Загружаю списки моделей…")
            refresh_btn.configure(state="disabled")
            threading.Thread(target=refresh_worker, daemon=True).start()
            dialog.after(150, poll_refresh)

        refresh_btn = self._make_button(dialog, "Обновить модели", start_refresh)
        refresh_btn.pack(fill="x", padx=20, pady=(2, 6))
        if not cache:
            dialog.after(300, start_refresh)

        buttons = tk.Frame(dialog, bg=palette["sidebar"])
        buttons.pack(fill="x", padx=20, pady=(6, 16), side="bottom")

        def save() -> None:
            mic_value = "" if mic_var.get() == mic_default_label else mic_var.get()
            try:
                apply_settings_changes(
                    self.env_path,
                    self.settings,
                    provider_var.get(),
                    openai_var.get(),
                    openrouter_var.get(),
                    key_var.get().strip(),
                    deepgram_model=deepgram_var.get(),
                    mic_device=mic_value,
                )
            except OSError as exc:
                log.exception("settings: cannot write .env")
                self.set_status("error", f"Настройки: не удалось сохранить ({exc})")
                return
            self.subtitle_var.set(self._subtitle_text())
            self.set_status(
                "ok", f"Настройки сохранены: {self.settings.provider_summary()}"
            )
            dialog.destroy()

        tk.Button(
            buttons,
            text="Сохранить",
            command=save,
            relief="flat",
            bg=palette["accent"],
            fg=palette["accent_text"],
            activebackground=palette["accent"],
            activeforeground=palette["accent_text"],
            bd=0,
            padx=16,
            pady=6,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="right")
        tk.Button(
            buttons,
            text="Отмена",
            command=dialog.destroy,
            relief="flat",
            bg=palette["button"],
            fg=palette["text"],
            activebackground=palette["button_active"],
            activeforeground=palette["text"],
            bd=0,
            padx=16,
            pady=6,
            cursor="hand2",
            font=("Segoe UI", 10),
        ).pack(side="right", padx=(0, 8))
        dialog.focus_set()

    def _on_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self._apply_pause_state()
            log.info("ui: resume clicked")
            self.set_status("info", "Продолжаю захват и соединение…")
        else:
            self.pause_event.set()
            self._apply_pause_state()
            self._interim_text = ""
            self._user_interim_text = ""
            self.interim_var.set("")
            self.user_interim_var.set("")
            log.info("ui: pause clicked")
            self.set_status("warn", "Пауза: захват остановлен, соединение закроется")

    def _on_clear(self) -> None:
        log.info("ui: clear clicked")
        self._blocks.clear()
        self._interim_text = ""
        self._user_interim_text = ""
        self.interim_var.set("")
        self.user_interim_var.set("")
        self._render()

    def _on_open_calls(self) -> None:
        open_folder(self.calls_dir, self)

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


def openai_explain(
    status: int, body: dict, model: str, provider: str = "openai"
) -> tuple[str, bool]:
    """Map an OpenAI/OpenRouter HTTP error to (Russian message, is_retryable).

    Covers the scenarios the user asked to be notified about: exhausted
    quota/budget, retired model, invalid key, permission problems, rate
    limits and server-side failures.
    """
    label = PROVIDER_LABELS.get(provider, provider)
    env_var = "OPENROUTER_MODEL" if provider == "openrouter" else "OPENAI_MODEL"
    error = body.get("error", {}) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    code = str(error.get("code", "") or "")
    etype = str(error.get("type", "") or "")
    raw = str(error.get("message", "") or body)[:160].replace("\n", " ")

    if status == 401:
        return (
            f"{label}: ключ неверен или отозван (401). Проверьте ключ в .env",
            False,
        )
    if status == 403:
        return (
            (
                f"{label}: доступ запрещён (403). У ключа нет прав на модель {model}, "
                f"либо проблема биллинга. ({raw})"
            ),
            False,
        )
    if status == 404:
        return (
            f"{label}: модель {model} не найдена или снята с поддержки — обновите {env_var} в .env. ({raw})",
            False,
        )
    if status == 429:
        if "insufficient_quota" in code or "insufficient" in raw.lower():
            return (
                (
                    f"{label}: исчерпана квота или достигнут месячный лимит бюджета — "
                    "пополните баланс или поднимите лимит в личном кабинете провайдера"
                ),
                False,
            )
        return f"{label}: слишком частые запросы (rate limit) — повторяю с паузой", True
    if status >= 500:
        return f"{label}: сбой на стороне сервера ({status}) — повторяю", True
    return f"{label}: ошибка запроса (HTTP {status}). ({etype}/{code}: {raw})", False


def extract_output_text(data: dict) -> str:
    """Extract assistant text from a Responses API JSON body."""
    parts: list[str] = []
    for item in data.get("output", []) or []:
        if item.get("type") == "message":
            for piece in item.get("content", []) or []:
                if piece.get("type") == "output_text":
                    parts.append(str(piece.get("text", "")))
    return "".join(parts).strip()


def extract_chat_text(data: dict) -> str:
    """Extract assistant text from an OpenRouter/OpenAI chat-completions body."""
    choices = data.get("choices", []) or []
    if not choices:
        return ""
    message = choices[0].get("message", {}) or {}
    content = message.get("content", "")
    if isinstance(content, list):
        parts = []
        for piece in content:
            if isinstance(piece, dict):
                parts.append(str(piece.get("text", "")))
            else:
                parts.append(str(piece))
        content = "".join(parts)
    return str(content or "").strip()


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
    """Serial EN->RU translation via OpenAI or OpenRouter with error notifications."""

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
        self._revision = settings.revision

    def _sync_settings(self) -> None:
        """Reset provider-specific state when the user changes settings in the UI."""
        if self._revision == self.settings.revision:
            return
        self._revision = self.settings.revision
        self.fatal_error = None
        self._reasoning_supported = None

    async def _post_openai(self, prompt: str, max_output_tokens: int) -> httpx.Response:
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

    async def _post_openrouter(
        self, prompt: str, max_output_tokens: int
    ) -> httpx.Response:
        """POST OpenRouter chat-completions for the configured model."""
        body: dict = {
            "model": self.settings.openrouter_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_output_tokens,
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_key}",
            "HTTP-Referer": "https://github.com/AlexTymosh/call-translator",
            "X-Title": "call-translator",
        }
        return await self.client.post(OPENROUTER_CHAT_URL, json=body, headers=headers)

    async def _post_translation(
        self, prompt: str, max_output_tokens: int
    ) -> httpx.Response:
        if self.settings.provider == "openrouter":
            return await self._post_openrouter(prompt, max_output_tokens)
        return await self._post_openai(prompt, max_output_tokens)

    @staticmethod
    def _extract(provider: str, data: dict) -> str:
        if provider == "openrouter":
            return extract_chat_text(data)
        return extract_output_text(data)

    async def translate(self, text: str) -> str | None:
        """Translate one final segment; returns None on failure."""
        self._sync_settings()
        if self.fatal_error is not None:
            return None  # disabled after a fatal error; the user already saw it

        provider = self.settings.provider
        label = self.settings.provider_label
        model = self.settings.active_model
        prompt = build_translation_prompt(list(self.history), text)
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                response = await self._post_translation(prompt, max_output_tokens=1024)
            except httpx.HTTPError as exc:
                if attempt < self.MAX_ATTEMPTS:
                    self.ui.set_status(
                        "warn",
                        f"{label}: нет связи ({exc.__class__.__name__}) — повтор {attempt} из {self.MAX_ATTEMPTS}",
                    )
                    await asyncio.sleep(1.5 * attempt)
                    continue
                self.ui.set_status(
                    "error",
                    f"{label}: сеть недоступна — перевод недоступен ({exc.__class__.__name__})",
                )
                return None

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError:
                    data = {}
                ru = self._extract(provider, data)
                if not ru:
                    self.ui.set_status(
                        "warn", f"{label}: пустой ответ модели — сегмент пропущен"
                    )
                    return None
                self.history.append((text, ru))
                log.info(
                    "translated (%s/%s): %r -> %r", provider, model, text[:80], ru[:80]
                )
                return ru

            try:
                body = response.json()
            except ValueError:
                body = {}
            message, retryable = openai_explain(
                response.status_code, body, model, provider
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
            log.error(
                "%s failure %s: %s", provider, response.status_code, str(body)[:300]
            )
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
        self.call_info: CallInfo | None = None
        self.failed = False
        self._prepared = False
        self._renamed: dict[Path, Path] = {}

    def start_new_call(self, info: CallInfo | None = None) -> None:
        """Reset for a new call so the next segment creates a fresh file."""
        if self.path is not None:
            log.info("transcript: previous call file closed: %s", self.path)
        self.path = None
        self.started_at = None
        self.call_info = info

    @property
    def path_stem(self) -> str | None:
        return self.path.stem if self.path is not None else None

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
            self.path = unique_call_path(
                self.directory, self.started_at, self.call_info, ".md"
            )
            self.path.write_text(self._header_text(), encoding="utf-8")
            log.info("transcript: file created: %s", self.path)
            self.ui.set_status("info", f"Транскрипция сохраняется в: {self.path}")
        except OSError as exc:
            self.failed = True
            log.error("transcript: cannot create file: %r", exc)
            self.ui.set_status(
                "warn",
                f"Транскрипция: не удалось создать файл ({exc.__class__.__name__})",
            )

    def _header_text(self) -> str:
        """Build the Markdown header for the current call metadata."""
        assert self.started_at is not None
        info_lines = ""
        if self.call_info is not None:
            if self.call_info.direction:
                direction = DIRECTION_HEADER_LABELS.get(
                    self.call_info.direction, self.call_info.direction
                )
                info_lines += f"- Направление: {direction}\n"
            if self.call_info.contact:
                info_lines += f"- Контакт: {self.call_info.contact}\n"
        return (
            f"# Транскрипция звонка\n\n"
            f"- Начало разговора: {self.started_at:%d.%m.%Y %H:%M:%S}\n"
            f"{info_lines}"
            f"- Распознавание: Deepgram {self.settings.deepgram_model}\n"
            f"- Перевод: {self.settings.provider_summary()}\n\n"
        )

    def update_call_info(self, info: CallInfo | None) -> None:
        """Update call metadata, renaming/re-headering an existing transcript."""
        if info == self.call_info:
            return
        self.call_info = info
        if self.path is None or self.started_at is None or self.failed:
            return
        old_path = self.path
        target = self.directory / f"{build_call_stem(self.started_at, info)}.md"
        if target != old_path:
            target = unique_call_path(self.directory, self.started_at, info, ".md")
        try:
            content = old_path.read_text(encoding="utf-8") if old_path.exists() else ""
            marker = "\n- **"
            position = content.find(marker)
            body = content[position + 1 :] if position != -1 else ""
            target.write_text(self._header_text() + body, encoding="utf-8")
            if target != old_path and old_path.exists():
                old_path.unlink()
            if target != old_path:
                self._renamed[old_path] = target
            self.path = target
            log.info("transcript: call info updated, file: %s", self.path)
            self.ui.set_status("info", f"Транскрипция сохраняется в: {self.path}")
        except OSError as exc:
            log.error("transcript: cannot rename/update file: %r", exc)
            self.ui.set_status(
                "warn",
                f"Транскрипция: не удалось обновить имя файла "
                f"({exc.__class__.__name__})",
            )

    def _target_path(self, path: Path | None) -> Path | None:
        """Resolve the file for a segment, keeping late lines in their call."""
        if path is None:
            self.ensure_started()
            return self.path
        target = self._renamed.get(path, path)
        if target.exists() or self.path is None:
            return target
        return self.path

    def write_pair(self, en: str, ru: str, path: Path | None = None) -> None:
        """Append one recognized caller segment with its translation.

        `path` binds the line to the file that existed when the segment was
        recognized, so a translation finishing after the call ended still lands
        in that call's transcript instead of opening a stray file.
        """
        target = self._target_path(path)
        if self.failed or target is None:
            return
        try:
            with target.open("a", encoding="utf-8") as file:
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

    def write_user(self, text: str) -> None:
        """Append one recognized user (microphone) segment."""
        self.ensure_started()
        if self.failed or self.path is None:
            return
        try:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(f"- **{datetime.now():%H:%M:%S}** Вы: {text}\n")
            log.info("transcript: saved user segment (%d chars)", len(text))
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

    def __init__(
        self,
        settings: Settings,
        ui: ConsoleUI | TkUI,
        on_final,
        *,
        language: str = "en",
        side: str = "caller",
        on_interim=None,
    ) -> None:
        self.settings = settings
        self.ui = ui
        self.on_final = on_final  # callable(str) for each final non-empty transcript
        self.language = language
        self.side = side  # "caller" (loopback) or "user" (microphone)
        self.on_interim = on_interim
        self._target = "собеседника" if side == "caller" else "ваш микрофон"
        self._prefix = "Deepgram" if side == "caller" else "Deepgram (микрофон)"
        self._close_sent = False
        self._eof = False  # True after the audio source signalled end of stream
        self._fatal = False  # True after a non-recoverable Deepgram error
        self._pause_message = (
            "Пауза: соединение закрыто"
            if side == "caller"
            else "Пауза: соединение (микрофон) закрыто"
        )

    def _params(self) -> str:
        return (
            f"model={self.settings.deepgram_model}&language={self.language}&punctuate=true&smart_format=true"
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
                self.ui.set_status("warn", self._pause_message)
                while pause.is_set() and not stop.is_set():
                    await asyncio.sleep(0.25)
                if stop.is_set():
                    return
                self.ui.set_status(
                    "info", f"Продолжаю: переподключаюсь к {self._prefix}…"
                )
            try:
                log.info(
                    "deepgram: connecting (model=%s, language=%s, side=%s, attempt=%d)",
                    self.settings.deepgram_model,
                    self.language,
                    self.side,
                    attempt + 1,
                )
                async with websockets.connect(
                    DEEPGRAM_WS + "?" + self._params(),
                    additional_headers={
                        "Authorization": f"Token {self.settings.deepgram_key}"
                    },
                    max_size=2**22,
                ) as ws:
                    log.info("deepgram: connected (side=%s)", self.side)
                    self.ui.set_status(
                        "ok", f"{self._prefix}: подключено, слушаю {self._target}"
                    )
                    attempt = 0
                    self._close_sent = False
                    clean = await self._session(ws, audio_q, stop, pause)
                    log.info(
                        "deepgram: session ended (side=%s clean=%s eof=%s fatal=%s stop=%s)",
                        self.side,
                        clean,
                        self._eof,
                        self._fatal,
                        stop.is_set(),
                    )
                    if self._eof or stop.is_set() or self._fatal:
                        return
                    if not clean and not stop.is_set():
                        self.ui.set_status(
                            "warn",
                            f"{self._prefix}: соединение потеряно, переподключаюсь…",
                        )
                    # clean && not eof -> session closed due to pause: loop back
            except websockets.InvalidStatus as exc:
                code = exc.response.status_code if exc.response else 0
                log.error(
                    "deepgram: connection rejected with HTTP %s (side=%s)",
                    code,
                    self.side,
                )
                if code in (401, 403):
                    self.ui.set_status(
                        "error",
                        f"{self._prefix}: ключ неверен или нет доступа (HTTP {code}). Остановлено",
                    )
                    return
                if code == 402:
                    self.ui.set_status(
                        "error",
                        f"{self._prefix}: кредит исчерпан — пополните баланс. Остановлено",
                    )
                    return
                self.ui.set_status(
                    "error",
                    f"{self._prefix}: сервер отклонил подключение (HTTP {code})",
                )
            except OSError as exc:
                log.warning("deepgram: network error (side=%s): %r", self.side, exc)
                self.ui.set_status(
                    "error",
                    f"{self._prefix}: нет соединения с сетью ({exc.__class__.__name__})",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ui.set_status(
                    "error", f"{self._prefix}: неожиданная ошибка: {exc!r}"
                )
                log.exception("deepgram unexpected error (side=%s)", self.side)

            attempt += 1
            if attempt > self.MAX_RECONNECTS:
                self.ui.set_status(
                    "error",
                    f"{self._prefix}: не удалось переподключиться после нескольких попыток. Остановлено",
                )
                return
            await asyncio.sleep(min(2**attempt, 8))

    def _emit_interim(self, transcript: str) -> None:
        """Send an interim transcript to the side-specific UI sink."""
        sink = self.on_interim
        if sink is None:
            if self.side == "user":
                sink = getattr(self.ui, "set_user_interim", None)
            else:
                sink = self.ui.set_interim
        if sink is not None:
            sink(transcript)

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
                        log.info("deepgram: final (side=%s) %r", self.side, transcript)
                        self.on_final(transcript)
                    else:
                        log.debug(
                            "deepgram: interim (side=%s) %r", self.side, transcript
                        )
                        self._emit_interim(transcript)
                elif msg_type == "Error":
                    description = str(
                        data.get("description")
                        or data.get("message")
                        or data.get("code", "")
                    )
                    log.warning(
                        "deepgram: error message (side=%s): %s",
                        self.side,
                        description[:300],
                    )
                    lowered = description.lower()
                    if (
                        "credit" in lowered
                        or "balance" in lowered
                        or str(data.get("code")) == "402"
                    ):
                        self.ui.set_status(
                            "error",
                            f"{self._prefix}: кредит исчерпан — пополните баланс. Остановлено",
                        )
                        self._fatal = True
                        return True  # fatal, no reconnect
                    self.ui.set_status("warn", f"{self._prefix}: {description[:160]}")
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


def list_winmm_microphones() -> list[str]:
    """List waveIn capture device names in winmm order (index 0 = first device)."""
    names: list[str] = []
    if sys.platform != "win32":
        return names
    try:
        winmm = ctypes.WinDLL("winmm")

        class WAVEINCAPSW(ctypes.Structure):
            _fields_ = [
                ("wMid", ctypes.c_ushort),
                ("wPid", ctypes.c_ushort),
                ("vDriverVersion", ctypes.c_uint),
                ("szPname", ctypes.c_wchar * 32),
                ("dwFormats", ctypes.c_uint),
                ("wChannels", ctypes.c_ushort),
                ("wReserved1", ctypes.c_ushort),
            ]

        winmm.waveInGetDevCapsW.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(WAVEINCAPSW),
            ctypes.c_uint,
        ]
        winmm.waveInGetDevCapsW.restype = ctypes.c_uint
        count = int(winmm.waveInGetNumDevs())
        for index in range(count):
            caps = WAVEINCAPSW()
            if (
                winmm.waveInGetDevCapsW(index, ctypes.byref(caps), ctypes.sizeof(caps))
                == 0
            ):
                names.append(caps.szPname)
    except Exception:
        log.debug("mic: cannot enumerate winmm devices", exc_info=True)
    return names


def _winmm_device_id(device_name: str) -> int:
    """Resolve a device-name substring to a waveIn device id (WAVE_MAPPER if empty)."""
    if not device_name:
        return 0xFFFFFFFF  # WAVE_MAPPER = system default input
    names = list_winmm_microphones()
    needle = device_name.lower()
    for index, name in enumerate(names):
        if needle in name.lower():
            return index
    raise RuntimeError(
        f"Микрофон {device_name!r} не найден (доступны: {', '.join(names) or 'нет'})"
    )


class WinMMMicCapture:
    """Captures 48 kHz mono float32 chunks from a Windows microphone.

    Uses winmm (waveIn*) because soundcard cannot open the USB microphone on
    this machine (AssertionError in its WASAPI mix-format probe).
    """

    CHUNK_FRAMES = FRAMES_PER_CHUNK
    BUFFER_COUNT = 12

    def __init__(self, device_name: str | None = None) -> None:
        self.device_name = (device_name or "").strip() or None
        self._winmm = None
        self._handle = None
        self._buffers: list = []
        self._headers: list = []
        self._WAVEHDR = None
        self._open = False

    @staticmethod
    def _error_text(winmm, code: int) -> str:
        message = ctypes.create_unicode_buffer(256)
        try:
            winmm.waveInGetErrorTextW(code, message, 256)
            return f"winmm rc={code}: {message.value}"
        except Exception:
            log.debug("mic: waveInGetErrorTextW failed", exc_info=True)
            return f"winmm rc={code}"

    def open(self) -> None:
        if self._open:
            return
        from ctypes import wintypes

        winmm = ctypes.WinDLL("winmm")

        class WAVEFORMATEX(ctypes.Structure):
            _fields_ = [
                ("wFormatTag", wintypes.WORD),
                ("nChannels", wintypes.WORD),
                ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD),
                ("nBlockAlign", wintypes.WORD),
                ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD),
            ]

        class WAVEHDR(ctypes.Structure):
            _fields_ = [
                ("lpData", ctypes.c_void_p),
                ("dwBufferLength", wintypes.DWORD),
                ("dwBytesRecorded", wintypes.DWORD),
                ("dwUser", ctypes.c_void_p),
                ("dwFlags", wintypes.DWORD),
                ("dwLoops", wintypes.DWORD),
                ("lpNext", ctypes.c_void_p),
                ("reserved", ctypes.c_void_p),
            ]

        winmm.waveInOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.UINT,
            ctypes.POINTER(WAVEFORMATEX),
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.UINT,
        ]
        winmm.waveInOpen.restype = wintypes.UINT
        winmm.waveInPrepareHeader.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(WAVEHDR),
            wintypes.UINT,
        ]
        winmm.waveInPrepareHeader.restype = wintypes.UINT
        winmm.waveInAddBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(WAVEHDR),
            wintypes.UINT,
        ]
        winmm.waveInAddBuffer.restype = wintypes.UINT
        winmm.waveInStart.argtypes = [ctypes.c_void_p]
        winmm.waveInStart.restype = wintypes.UINT
        winmm.waveInStop.argtypes = [ctypes.c_void_p]
        winmm.waveInStop.restype = wintypes.UINT
        winmm.waveInReset.argtypes = [ctypes.c_void_p]
        winmm.waveInReset.restype = wintypes.UINT
        winmm.waveInUnprepareHeader.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(WAVEHDR),
            wintypes.UINT,
        ]
        winmm.waveInUnprepareHeader.restype = wintypes.UINT
        winmm.waveInClose.argtypes = [ctypes.c_void_p]
        winmm.waveInClose.restype = wintypes.UINT
        winmm.waveInGetErrorTextW.argtypes = [
            wintypes.UINT,
            wintypes.LPWSTR,
            wintypes.UINT,
        ]
        winmm.waveInGetErrorTextW.restype = wintypes.UINT

        handle = ctypes.c_void_p()
        fmt = WAVEFORMATEX(
            1,  # PCM
            1,  # mono
            SRC_RATE,
            SRC_RATE * 2,
            2,
            16,
            0,
        )
        rc = winmm.waveInOpen(
            ctypes.byref(handle),
            wintypes.UINT(_winmm_device_id(self.device_name or "")),
            ctypes.byref(fmt),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            0,  # CALLBACK_NULL
        )
        if rc != 0:
            raise RuntimeError(self._error_text(winmm, rc))
        self._winmm = winmm
        self._WAVEHDR = WAVEHDR
        self._handle = handle
        self._buffers = []
        self._headers = []
        size = self.CHUNK_FRAMES * 2
        for _ in range(self.BUFFER_COUNT):
            buffer = ctypes.create_string_buffer(size)
            header = WAVEHDR()
            header.lpData = ctypes.cast(buffer, ctypes.c_void_p)
            header.dwBufferLength = size
            rc = winmm.waveInPrepareHeader(
                self._handle, ctypes.byref(header), ctypes.sizeof(WAVEHDR)
            )
            if rc != 0:
                self._close_handles()
                raise RuntimeError(self._error_text(winmm, rc))
            rc = winmm.waveInAddBuffer(
                self._handle, ctypes.byref(header), ctypes.sizeof(WAVEHDR)
            )
            if rc != 0:
                self._close_handles()
                raise RuntimeError(self._error_text(winmm, rc))
            self._buffers.append(buffer)
            self._headers.append(header)
        rc = winmm.waveInStart(self._handle)
        if rc != 0:
            self._close_handles()
            raise RuntimeError(self._error_text(winmm, rc))
        self._open = True
        log.info(
            "mic: winmm capture opened (48 kHz mono, device=%r)",
            self.device_name or "<default>",
        )

    def read_chunk(self, timeout: float = 0.25) -> np.ndarray | None:
        """Wait for one completed buffer and return it as float32 mono."""
        if not self._open:
            return None
        deadline = time.monotonic() + timeout
        while not self._close_requested():
            for header in self._headers:
                if not (header.dwFlags & 0x0001):  # WHDR_DONE
                    continue
                recorded = int(header.dwBytesRecorded)
                if recorded > 0:
                    raw = ctypes.string_at(header.lpData, recorded)
                    samples = (
                        np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    )
                else:
                    samples = np.zeros(0, dtype=np.float32)
                header.dwFlags &= ~0x0001
                header.dwBytesRecorded = 0
                rc = self._winmm.waveInAddBuffer(
                    self._handle,
                    ctypes.byref(header),
                    ctypes.sizeof(self._WAVEHDR),
                )
                if rc != 0:
                    log.warning(
                        "mic: re-queue buffer failed: %s",
                        self._error_text(self._winmm, rc),
                    )
                    return None
                if len(samples):
                    return samples
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.003)
        return None

    def _close_requested(self) -> bool:
        return bool(getattr(self, "_closing", False))

    def close(self) -> None:
        if self._winmm is None and self._handle is None:
            return
        self._closing = True
        try:
            if self._handle is not None:
                self._winmm.waveInStop(self._handle)
                self._winmm.waveInReset(self._handle)
                for header in self._headers:
                    self._winmm.waveInUnprepareHeader(
                        self._handle,
                        ctypes.byref(header),
                        ctypes.sizeof(self._WAVEHDR),
                    )
                self._winmm.waveInClose(self._handle)
        except Exception:
            log.debug("mic: close error", exc_info=True)
        self._handle = None
        self._headers = []
        self._buffers = []
        self._open = False
        self._closing = False
        log.info("mic: winmm capture closed")

    def _close_handles(self) -> None:
        try:
            if self._handle is not None:
                self._winmm.waveInClose(self._handle)
        except Exception:
            log.debug("mic: cleanup close error", exc_info=True)
        self._handle = None
        self._headers = []
        self._buffers = []


class MicCaptureThread(threading.Thread):
    """Background thread that keeps feeding the latest microphone chunks."""

    def __init__(self, device_name: str | None = None) -> None:
        super().__init__(name="mic-capture", daemon=True)
        # NB: must not be named `_stop` — that would shadow threading.Thread's
        # internal `_stop` method and break Thread.join() with a TypeError.
        self._stop_event = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=16)
        self.device_name = (device_name or "").strip() or None
        self.error: str | None = None

    def run(self) -> None:
        capture = WinMMMicCapture(self.device_name)
        try:
            capture.open()
        except Exception as exc:
            self.error = str(exc)
            log.warning("mic: cannot open microphone %r: %r", self.device_name, exc)
            log.debug("mic: open failure details", exc_info=True)
            return
        try:
            while not self._stop_event.is_set():
                chunk = capture.read_chunk(timeout=0.1)
                if chunk is None:
                    continue
                try:
                    self._queue.put_nowait(chunk.astype(np.float32, copy=False))
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(chunk)
                    except queue.Full:
                        pass
        except Exception as exc:
            self.error = str(exc)
            log.warning("mic: capture loop failed: %r", exc)
            log.debug("mic: capture loop details", exc_info=True)
        finally:
            capture.close()

    def stop_capture(self) -> None:
        self._stop_event.set()

    def latest(self) -> np.ndarray | None:
        """Return the most recently captured chunk, dropping older ones."""
        latest: np.ndarray | None = None
        while True:
            try:
                latest = self._queue.get_nowait()
            except queue.Empty:
                return latest


class EchoSuppressor:
    """WebRTC AEC3 wrapper: suppresses far-end echo from near-end mic audio."""

    FRAME = 480  # 10 ms at 48 kHz

    def __init__(self, stream_delay_ms: int = 60) -> None:
        from pywebrtc_audio import AudioProcessor

        self._proc = AudioProcessor(
            sample_rate=SRC_RATE,
            echo_cancellation=True,
            noise_suppression=False,
            auto_gain_control=False,
            high_pass_filter=True,
            stream_delay_ms=stream_delay_ms,
        )

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        near32 = np.ascontiguousarray(near, dtype=np.float32)
        far32 = np.ascontiguousarray(far, dtype=np.float32)
        total = len(near32)
        if total == 0:
            return np.zeros(0, dtype=np.float32)
        if len(far32) < total:
            far32 = np.concatenate(
                [far32, np.zeros(total - len(far32), dtype=np.float32)]
            )
        elif len(far32) > total:
            far32 = far32[:total]
        padded = ((total + self.FRAME - 1) // self.FRAME) * self.FRAME
        if padded != total:
            tail = padded - total
            near32 = np.concatenate([near32, np.zeros(tail, dtype=np.float32)])
            far32 = np.concatenate([far32, np.zeros(tail, dtype=np.float32)])
        out = np.empty(padded, dtype=np.float32)
        for start in range(0, padded, self.FRAME):
            processed = self._proc.process(
                near32[start : start + self.FRAME],
                far32[start : start + self.FRAME],
            )
            out[start : start + self.FRAME] = np.asarray(
                processed, dtype=np.float32
            ).reshape(-1)[: self.FRAME]
        return np.ascontiguousarray(out[:total])


class PassthroughSuppressor:
    """Fallback used when pywebrtc_audio is unavailable."""

    def process(self, near: np.ndarray, _far: np.ndarray) -> np.ndarray:
        return np.asarray(near, dtype=np.float32)


def _open_mp3_writer(path: Path):
    """Open an MP3 container and stereo encoder for CallRecorder.

    The encoder is kept open for the whole call and flushed by
    CallRecorder.stop(), so it cannot use a `with` block here.
    """
    if av is None:
        raise RuntimeError("PyAV is not installed")
    container = av.open(str(path), mode="w", format="mp3")
    stream = container.add_stream("mp3", rate=SRC_RATE)
    stream.layout = "stereo"
    stream.bit_rate = RECORDING_BITRATE
    return container, stream


class CallRecorder:
    """Writes a stereo 48 kHz MP3: L = caller loopback, R = user mic after AEC."""

    def __init__(self, directory: Path, ui: ConsoleUI | TkUI) -> None:
        self.directory = Path(directory).expanduser()
        self.ui = ui
        self.path: Path | None = None
        self.started_at: datetime | None = None
        self.info: CallInfo | None = None
        self.failed = False
        self._container = None
        self._stream = None
        self._frames = 0

    @property
    def active(self) -> bool:
        return self._container is not None

    def start(
        self, info: CallInfo | None = None, started_at: datetime | None = None
    ) -> Path | None:
        if self._container is not None:
            return self.path
        self.failed = False
        self.started_at = started_at or datetime.now()
        self.info = info
        self._frames = 0
        path: Path | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = unique_call_path(
                self.directory, self.started_at, info, RECORDING_SUFFIX
            )
            # Reserve the file name now: PyAV may create the MP3 lazily on
            # the first write, so a second recorder started in the same
            # second would otherwise pick the same path.
            path.touch(exist_ok=True)
            container, stream = _open_mp3_writer(path)
            self._container = container
            self._stream = stream
            self.path = path
            log.info("record: started %s", path)
            return path
        except Exception as exc:
            self.failed = True
            self.path = None
            log.exception("record: cannot start recording")
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.debug("record: cannot remove partial file", exc_info=True)
            self.ui.set_status(
                "warn", f"Запись: не удалось создать файл ({exc.__class__.__name__})"
            )
            return None

    def update_info(self, info: CallInfo | None) -> None:
        """Attach call metadata learned after recording started (applied on stop)."""
        if info == self.info:
            return
        self.info = info
        if self._container is not None:
            log.info(
                "record: call info updated (direction=%s, contact=%s)",
                info.direction if info else None,
                info.contact if info else None,
            )

    def write(self, left: np.ndarray, right: np.ndarray) -> None:
        if self._container is None or self._stream is None or self.failed:
            return
        try:
            count = min(len(left), len(right))
            if count == 0:
                return
            left_i = np.rint(np.clip(left[:count], -1.0, 1.0) * 32767.0).astype("<i2")
            right_i = np.rint(np.clip(right[:count], -1.0, 1.0) * 32767.0).astype("<i2")
            stereo = np.empty((count, 2), dtype="<i2")
            stereo[:, 0] = left_i
            stereo[:, 1] = right_i
            frame = av.AudioFrame(format="s16", layout="stereo", samples=count)
            frame.rate = SRC_RATE
            frame.planes[0].update(stereo.tobytes())
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
            self._frames += count
        except Exception as exc:
            self.failed = True
            log.exception("record: write failed")
            self.ui.set_status(
                "warn", f"Запись: ошибка записи ({exc.__class__.__name__})"
            )
            self.stop()

    def _rename_with_info(self, path: Path | None) -> Path | None:
        """Rename the finished recording if call metadata arrived mid-call."""
        if path is None or self.started_at is None:
            return path
        if path.stem == build_call_stem(self.started_at, self.info):
            return path
        target = unique_call_path(
            self.directory, self.started_at, self.info, RECORDING_SUFFIX
        )
        try:
            path.rename(target)
        except OSError as exc:
            log.error("record: cannot rename %s: %r", path, exc)
            return path
        log.info("record: renamed %s -> %s", path.name, target.name)
        self.path = target
        return target

    def stop(self) -> Path | None:
        container = self._container
        stream = self._stream
        self._container = None
        self._stream = None
        path = self.path
        if container is not None:
            try:
                if stream is not None:
                    for packet in stream.encode(None):
                        container.mux(packet)
            except Exception:
                self.failed = True
                log.exception("record: cannot flush MP3 encoder")
            try:
                container.close()
            except Exception:
                log.debug("record: close failed", exc_info=True)
            path = self._rename_with_info(path)
            self.path = path
            duration = self._frames / SRC_RATE
            log.info(
                "record: stopped %s (%.1f s, %d frames)", path, duration, self._frames
            )
        return path


class RecordingController:
    """Coordinates call detection, manual toggle, mic, AEC and MP3 recording.

    A "session" runs while the caller is audible: recording plus both Deepgram
    streams. The session starts automatically when loopback speech is detected
    (VAD) or a Phone Link call is reported, and stops when the call ends or
    after `idle_stop_seconds` of silence. All start/stop requests are turned
    into real state changes on the next audio worker tick (100 ms), so state
    changes are serialized with chunks.
    """

    def __init__(
        self,
        recorder: CallRecorder,
        ui: ConsoleUI | TkUI,
        *,
        user_audio_callback=None,
        active_callback=None,
        suppressor_factory=None,
        mic_factory=None,
        mic_device: str | None = None,
        idle_stop_seconds: float = DEFAULT_IDLE_STOP_SECONDS,
    ) -> None:
        self.recorder = recorder
        self.ui = ui
        self.user_audio_callback = user_audio_callback
        self.active_callback = active_callback
        self._suppressor_factory = suppressor_factory
        self._mic_factory = mic_factory
        self.mic_device = (mic_device or "").strip() or None
        self.idle_stop_seconds = idle_stop_seconds
        self._lock = threading.RLock()
        self._auto_info: CallInfo | None = None
        self._manual = False
        self._auto_active = False
        self._auto_suppressed = False
        self._recording = False
        self._suppressor = None
        self._mic: MicCaptureThread | None = None
        self._downsampler = Downampler()
        self._last_mic_missing_log = 0.0
        self._closed = False
        # Session detection state (touched only from the audio worker thread).
        preroll_chunks = max(1, int(PREROLL_SECONDS * 1000 / CHUNK_MS))
        self._preroll: deque[np.ndarray] = deque(maxlen=preroll_chunks)
        self.pending_preroll: list[bytes] = []  # 16 kHz PCM handed to the streams
        self._vad_hits = 0
        self._vad_active = False
        self._vad_blocked = False
        self._quiet_since: float | None = None
        self._idle_stopped = False
        self._last_sound = 0.0
        self._idle_reported = 0
        ui.record_toggle_callback = self.toggle_manual

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def auto_call_active(self) -> bool:
        return self._auto_active

    def _desired_info(self) -> CallInfo | None:
        with self._lock:
            auto_info = self._auto_info if self._auto_active else None
            if self._manual:
                return auto_info or CallInfo()
            if self._auto_active and not self._auto_suppressed:
                if self._idle_stopped and not self._vad_active:
                    return None
                return auto_info or CallInfo()
            if self._vad_active and not self._vad_blocked:
                if self._auto_active and self._auto_suppressed:
                    return None
                return auto_info or CallInfo()
            return None

    def set_auto_call(self, info: CallInfo) -> None:
        with self._lock:
            if self._auto_active:
                merged = merge_call_info(self._auto_info, info) or info
                if merged == self._auto_info:
                    return
                self._auto_info = merged
                info = merged
                updated = True
            else:
                self._auto_active = True
                self._auto_info = info
                self._auto_suppressed = False
                self._idle_stopped = False
                self._vad_blocked = False
                self._quiet_since = None
                updated = False
            if self._recording:
                self.recorder.update_info(info)
        if updated:
            log.info(
                "record: call info updated (direction=%s, contact=%s)",
                info.direction,
                info.contact,
            )
        else:
            log.info(
                "record: call detected (direction=%s, contact=%s)",
                info.direction,
                info.contact,
            )

    def clear_auto_call(self) -> None:
        with self._lock:
            if not self._auto_active:
                return
            self._auto_active = False
            self._auto_info = None
            self._auto_suppressed = False
            self._idle_stopped = False
            self._vad_active = False
            self._vad_hits = 0
            self._vad_blocked = True
            self._quiet_since = None
        log.info("record: call ended")

    def toggle_manual(self) -> None:
        with self._lock:
            active = self._desired_info() is not None
            if active:
                self._manual = False
                if self._auto_active:
                    self._auto_suppressed = True
                self._vad_active = False
                self._idle_stopped = False
                self._vad_blocked = True
                self._quiet_since = None
            else:
                self._manual = True
            manual = self._manual
        log.info(
            "record: manual toggle -> requested=%s (manual=%s)",
            not active,
            manual,
        )
        if active:
            self.ui.set_status("info", "Запись: остановка…")

    def on_capture_paused(self) -> None:
        """Stop the current session while capture is paused (audio thread only).

        Pause freezes audio chunks, so without this the recorder and the idle
        auto-stop would stay active forever (seen in the 30.12 test call log).
        """
        with self._lock:
            self._vad_hits = 0
            if not self._recording:
                return
            self._manual = False
            self._vad_active = False
            self._idle_stopped = True
        self._stop_recording()

    def on_tick(self, left_mono: np.ndarray) -> None:
        """Called from the audio worker: detect the session and process one chunk."""
        closed = self._closed
        if closed:
            return
        now = time.monotonic()
        peak_db = peak_db_of(left_mono)
        with self._lock:
            recording = self._recording
            if not recording:
                # Idle: keep the pre-roll buffer and watch for speech start.
                self._preroll.append(np.asarray(left_mono))
                if peak_db > SPEECH_START_DB:
                    self._vad_hits += 1
                    self._quiet_since = None
                else:
                    self._vad_hits = 0
                    if self._quiet_since is None:
                        self._quiet_since = now
                    if (
                        self._vad_blocked
                        and now - self._quiet_since >= VAD_REARM_SECONDS
                    ):
                        self._vad_blocked = False
                suppressed = self._auto_active and self._auto_suppressed
                if (
                    self._vad_hits >= SPEECH_START_CHUNKS
                    and not self._vad_blocked
                    and not suppressed
                ):
                    self._vad_hits = 0
                    self._vad_active = True
                    self._idle_stopped = False
                    log.info(
                        "session: caller audio detected (%.1f dB peak) -> session start",
                        peak_db,
                    )
            elif peak_db > SPEECH_ACTIVE_DB:
                self._last_sound = now
                self._idle_reported = 0
            else:
                silent_for = now - self._last_sound
                if silent_for > self.idle_stop_seconds:
                    log.info("session: stopping after %.0f s of silence", silent_for)
                    self.ui.set_status(
                        "warn",
                        f"Автостоп: тишина {int(silent_for)} с — "
                        "запись остановлена, стримы закрыты",
                    )
                    self._manual = False
                    self._vad_active = False
                    self._vad_hits = 0
                    self._idle_stopped = True
                elif silent_for >= 15 and int(silent_for) // 15 > self._idle_reported:
                    self._idle_reported = int(silent_for) // 15
                    remaining = max(0, int(self.idle_stop_seconds - silent_for))
                    self.ui.set_status(
                        "info",
                        f"Тишина {int(silent_for)} с · автостоп через {remaining} с",
                    )
        desired = self._desired_info()
        if desired is not None and not recording:
            self._start_recording(desired)
            recording = self._recording
        elif desired is None and recording:
            self._stop_recording()
            recording = False
        if not recording:
            return
        with self._lock:
            recorder = self.recorder
            suppressor = self._suppressor
            mic = self._mic
        if recorder is None or suppressor is None:
            return
        mic_chunk = mic.latest() if mic is not None else None
        if mic_chunk is None:
            mic_error = getattr(mic, "error", None) if mic is not None else None
            if mic_error and now - self._last_mic_missing_log > 30:
                self._last_mic_missing_log = now
                log.warning("record: microphone unavailable: %s", mic_error)
                self.ui.set_status(
                    "warn",
                    "Микрофон недоступен — в записи будет только собеседник",
                )
            mic_chunk = np.zeros(len(left_mono), dtype=np.float32)
        else:
            if len(mic_chunk) != len(left_mono):
                # Align chunk lengths; take the most recent samples.
                if len(mic_chunk) > len(left_mono):
                    mic_chunk = mic_chunk[-len(left_mono) :]
                else:
                    mic_chunk = np.concatenate(
                        [
                            np.zeros(len(left_mono) - len(mic_chunk), np.float32),
                            mic_chunk,
                        ]
                    )
        try:
            self.ui.set_mic_level(peak_db_of(mic_chunk))
        except Exception:
            log.debug("record: mic level update failed", exc_info=True)
        try:
            aec = suppressor.process(mic_chunk, left_mono)
        except Exception:
            log.exception("record: AEC failed; falling back to raw mic")
            aec = np.asarray(mic_chunk, dtype=np.float32)
        recorder.write(left_mono, aec)
        down = self._downsampler.process(aec)
        if down and self.user_audio_callback is not None:
            try:
                self.user_audio_callback(down)
            except Exception:
                log.debug("record: user audio callback failed", exc_info=True)

    def _start_recording(self, info: CallInfo) -> None:
        suppressor = None
        if self._suppressor_factory is not None:
            try:
                suppressor = self._suppressor_factory()
            except Exception as exc:
                log.warning("record: AEC unavailable: %r", exc)
                log.debug("record: AEC init details", exc_info=True)
        else:
            try:
                suppressor = EchoSuppressor()
            except Exception as exc:
                log.warning("record: AEC unavailable: %r", exc)
                log.debug("record: AEC init details", exc_info=True)
                self.ui.set_status(
                    "warn", "Подавление эха недоступно — микрофон пишется как есть"
                )
        if suppressor is None:
            suppressor = PassthroughSuppressor()
        if self._mic_factory is not None:
            mic = self._mic_factory()
        else:
            mic = MicCaptureThread(self.mic_device)
        if hasattr(mic, "start"):
            mic.start()
        path = self.recorder.start(info)
        if path is None:
            if hasattr(mic, "stop_capture"):
                mic.stop_capture()
            return
        with self._lock:
            self._suppressor = suppressor
            self._mic = mic
            self._downsampler = Downampler()
            self._recording = True
            self._last_sound = time.monotonic()
            self._idle_reported = 0
            # Hand the pre-roll to the streams so the first phrase is kept.
            preroll = list(self._preroll)
            self._preroll.clear()
        preroll_downsampler = Downampler()
        self.pending_preroll = [
            chunk
            for chunk in (preroll_downsampler.process(part) for part in preroll)
            if chunk
        ]
        for part in preroll:
            self.recorder.write(part, np.zeros(len(part), dtype=np.float32))
        if preroll:
            log.info(
                "session: wrote %.1f s of pre-roll into the recording",
                len(preroll) * CHUNK_MS / 1000.0,
            )
        log.info(
            "record: recording started (direction=%s, contact=%s, path=%s)",
            info.direction,
            info.contact,
            path,
        )
        self.ui.set_recording(True, path)
        self.ui.set_status("ok", f"Запись разговора: {path.name}")
        if self.active_callback is not None:
            self.active_callback(True)

    def _stop_recording(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            mic = self._mic
            self._mic = None
            self._suppressor = None
            self._vad_active = False
            self._vad_hits = 0
            self._quiet_since = None
            self._preroll.clear()
            self.pending_preroll = []
        path = self.recorder.stop()
        if mic is not None:
            mic.stop_capture()
            if isinstance(mic, threading.Thread):
                mic.join(timeout=1.0)
        self.ui.set_recording(False, path)
        if path is not None:
            self.ui.set_status("info", f"Запись сохранена: {path.name}")
        log.info("record: recording stopped (%s)", path)
        if self.active_callback is not None:
            self.active_callback(False)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._manual = False
            self._auto_active = False
            self._auto_info = None
            self._auto_suppressed = False
            self._idle_stopped = False
            self._vad_active = False
            recording = self._recording
            mic = self._mic
            if recording:
                self._stop_recording()
                return
        if mic is not None and hasattr(mic, "stop_capture"):
            mic.stop_capture()


PHONE_LINK_WINDOW_NAMES = ("Связь с телефоном", "Phone Link")
HISTORY_DIRECTION_LABELS = {
    "входящий": "incoming",
    "исходящий": "outgoing",
    "пропущенный": "missed",
    "incoming": "incoming",
    "outgoing": "outgoing",
    "missed": "missed",
}
ACTIVE_CALL_TEXT_MARKERS = (
    "завершить вызов",
    "завершить звонок",
    "отключить звонок",
    "сбросить вызов",
    "end call",
    "hang up",
)
ACTIVE_CALL_ID_MARKERS = (
    "hangup",
    "endcall",
    "end_call",
    "calltimer",
    "callduration",
    "call_duration",
    "activespeaker",
    # XAML names from Phone Link (Microsoft.YourPhone resources.pri).
    "keypadendcall",
    "callingviewmaingrid",
    "activecallbanner",
    "minicallcontact",
    "callingscreen",
)
CONTACT_ID_KEYS = (
    "callername",
    "contactname",
    "contactdisplayname",
    "displayname",
    "calleedisplayname",
    "callingtextblock",
    "participantname",
)
CALL_WALK_MAX_DEPTH = 16
CALL_WALK_MAX_CONTROLS = 2500
_CUE_ID_KEYS = (
    "call",
    "caller",
    "contact",
    "name",
    "mute",
    "end",
    "hang",
    "duration",
    "timer",
    "speaker",
    "display",
    "participant",
)
_NOT_CONTACT_NAMES = {
    "вызов",
    "вызовы",
    "звонок",
    "calling",
    "call",
    "end call",
    "завершить вызов",
    "завершить звонок",
    "исходящий",
    "входящий",
    "пропущенный",
    "incoming",
    "outgoing",
    "missed",
}
_DURATION_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
_BIDI_STRIP = dict.fromkeys(
    map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"),
    None,
)
_HISTORY_DATE_RE = re.compile(r"(\d{1,2})\.(\d{1,2})\.(\d{4})\D+(\d{1,2}):(\d{2})")


def parse_history_item_name(name: str) -> CallInfo | None:
    """Parse a Phone Link call-history item name into direction and contact.

    Example: "Людмила Любимая, Исходящий, 29.12.2026 в 19:08".
    """
    if not name:
        return None
    parts = [part.strip() for part in name.split(",")]
    if len(parts) < 2:
        return None
    direction: str | None = None
    for part in parts[1:]:
        lowered = part.lower()
        for label, code in HISTORY_DIRECTION_LABELS.items():
            if label in lowered:
                direction = code
                break
        if direction:
            break
    if direction is None:
        return None
    contact = parts[0] or None
    return CallInfo(direction=direction, contact=contact)


def find_active_call_marker(entries: list[tuple[str, str]]) -> str | None:
    """Return the first active-call marker found in (automation_id, name) pairs."""
    for automation_id, name in entries:
        aid = (automation_id or "").lower()
        text = (name or "").lower()
        for marker in ACTIVE_CALL_ID_MARKERS:
            if marker in aid:
                return f"id:{marker}"
        for marker in ACTIVE_CALL_TEXT_MARKERS:
            if marker in text:
                return f"text:{marker}"
    return None


def has_active_call_marker(entries: list[tuple[str, str]]) -> bool:
    """Return True if any (automation_id, name) pair indicates an active call."""
    return find_active_call_marker(entries) is not None


def parse_history_datetime(name: str) -> datetime | None:
    """Extract the date/time from a Phone Link history item name, if present."""
    cleaned = (name or "").translate(_BIDI_STRIP)
    match = _HISTORY_DATE_RE.search(cleaned)
    if match is None:
        return None
    day, month, year, hour, minute = (int(group) for group in match.groups())
    try:
        return datetime(year, month, day, hour, minute)
    except ValueError:
        return None


def history_entry_is_fresh(
    name: str,
    now: datetime | None = None,
    max_age_seconds: float = HISTORY_FRESH_SECONDS,
) -> bool:
    """Return False when the history item is clearly older than max_age_seconds.

    Items without a parseable date are accepted (the UI format may vary). This
    avoids copying the contact of yesterday's call into today's file name when
    Phone Link has not added the active call to its history yet.
    """
    stamp = parse_history_datetime(name)
    if stamp is None:
        return True
    current = now or datetime.now()
    return abs((current - stamp).total_seconds()) <= max_age_seconds


def _uia_attr(control, attribute: str) -> str:
    """Read a UI Automation property, returning '' when the element is gone."""
    try:
        return str(getattr(control, attribute) or "")
    except Exception:
        log.debug("callwatch: cannot read %s", attribute, exc_info=True)
        return ""


def _uia_children(control) -> list:
    """Return the children of a UIA element ([] when it has gone)."""
    try:
        return list(control.GetChildren())
    except Exception:
        log.debug("callwatch: cannot get children", exc_info=True)
        return []


def _walk_uia_controls(
    root,
    max_depth: int = CALL_WALK_MAX_DEPTH,
    max_controls: int = CALL_WALK_MAX_CONTROLS,
):
    """Yield (automation_id, name) pairs for a UI Automation subtree.

    The real Phone Link tree has about 1000 controls and depth 12+, so the
    limits are deliberately above that (previously depth 10 / 600 controls
    cut off the active-call view and broke auto-detection).
    """
    stack = [(root, 0)]
    seen = 0
    while stack and seen < max_controls:
        control, depth = stack.pop()
        seen += 1
        yield _uia_attr(control, "AutomationId"), _uia_attr(control, "Name")
        if depth >= max_depth:
            continue
        for child in reversed(_uia_children(control)):
            stack.append((child, depth + 1))


def read_latest_history_entry(
    main_window, now: datetime | None = None
) -> CallInfo | None:
    """Read the newest fresh call-history item (contact + direction)."""
    try:
        history = main_window.ListControl(AutomationId="CallHistory")
        if not history.Exists(0):
            return None
        for group in _uia_children(history):
            for item in _uia_children(group):
                if _uia_attr(item, "ControlTypeName") != "ListItemControl":
                    continue
                name = _uia_attr(item, "Name")
                parsed = parse_history_item_name(name)
                if parsed is None:
                    continue
                if not history_entry_is_fresh(name, now):
                    log.debug("callwatch: skipping stale history item %r", name)
                    continue
                return parsed
    except Exception:
        log.debug("callwatch: cannot read call history", exc_info=True)
    return None


def _is_probable_contact(value: str) -> bool:
    """Filter out UI labels, timers and history-item text from contact cues."""
    text = (value or "").strip()
    if not text or text.lower() in _NOT_CONTACT_NAMES:
        return False
    if _DURATION_RE.match(text):
        return False
    return parse_history_item_name(text) is None


def _collect_call_cues(
    entries: list[tuple[str, str]], limit: int = 40
) -> list[tuple[str, str]]:
    """Pick UI Automation entries useful for diagnosing call detection."""
    cues: list[tuple[str, str]] = []
    for automation_id, name in entries:
        aid = (automation_id or "").lower()
        if not aid and not name:
            continue
        if any(key in aid for key in _CUE_ID_KEYS) or (
            name and any(key in name.lower() for key in ("вызов", "звонк", "call"))
        ):
            cue = (automation_id, name)
            if cue not in cues:
                cues.append(cue)
            if len(cues) >= limit:
                break
    return cues


def detect_active_phone_call(
    auto, diagnostics: dict | None = None, now: datetime | None = None
) -> CallInfo | None:
    """Detect an active Phone Link call using the UI Automation tree.

    Fills `diagnostics` (when provided) with window/marker details for logs.
    """
    diag = diagnostics if diagnostics is not None else {}
    diag.clear()
    diag.update(
        window_found=False, pid=None, windows=0, controls=0, marker=None, cues=[]
    )
    try:
        windows = auto.GetRootControl().GetChildren()
    except Exception:
        log.debug("callwatch: cannot list top-level windows", exc_info=True)
        return None
    main = None
    for window in windows:
        if _uia_attr(window, "Name") in PHONE_LINK_WINDOW_NAMES:
            main = window
            break
    if main is None:
        return None
    diag["window_found"] = True
    pid = _uia_attr(main, "ProcessId")
    if not pid:
        return None
    diag["pid"] = pid
    phone_windows = [w for w in windows if _uia_attr(w, "ProcessId") == pid]
    diag["windows"] = len(phone_windows)
    entries: list[tuple[str, str]] = []
    window_titles = [_uia_attr(w, "Name") for w in phone_windows]
    for window in phone_windows:
        entries.extend(_walk_uia_controls(window))
    diag["controls"] = len(entries)
    marker = find_active_call_marker(entries)
    if marker is None:
        return None
    diag["marker"] = marker
    diag["cues"] = _collect_call_cues(entries)
    fallback = read_latest_history_entry(main, now=now) or CallInfo()
    direction = fallback.direction
    contact = fallback.contact
    explicit_direction: str | None = None
    explicit_contact: str | None = None
    for automation_id, name in entries:
        if parse_history_item_name(name) is not None:
            continue  # call-history rows describe past calls, not the active one
        lowered = name.lower()
        if "входящ" in lowered or "incoming call" in lowered:
            explicit_direction = "incoming"
        elif "исходящ" in lowered or "outgoing call" in lowered:
            explicit_direction = "outgoing"
        aid = automation_id.lower()
        if (
            explicit_contact is None
            and name
            and "calllogsdisplayname" not in aid
            and any(key in aid for key in CONTACT_ID_KEYS)
            and _is_probable_contact(name)
        ):
            explicit_contact = name.strip()
    if explicit_direction is not None:
        direction = explicit_direction
    if explicit_contact:
        contact = explicit_contact
    if contact is None:
        for title in window_titles:
            if (
                title
                and title not in PHONE_LINK_WINDOW_NAMES
                and title.lower() not in ("вызов", "calling", "call", "звонок")
            ):
                contact = title
                break
    return CallInfo(direction=direction, contact=contact)


class PhoneLinkWatcher:
    """Background poller turning Phone Link active-call state into callbacks.

    Ending a call is debounced over `END_DEBOUNCE_POLLS` consecutive empty
    polls, so a single transient UIA read failure does not cut the recording.
    """

    POLL_INTERVAL_S = 2.0
    END_DEBOUNCE_POLLS = 2

    def __init__(self, on_change, stop: threading.Event) -> None:
        self.on_change = on_change
        self.stop = stop
        self._thread = threading.Thread(
            target=self._run, name="phone-link-watch", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout=timeout)

    def _emit(self, info: CallInfo | None) -> None:
        try:
            self.on_change(info)
        except Exception:
            log.exception("callwatch: callback failed")

    def _run(self) -> None:
        try:
            import uiautomation as auto
        except Exception as exc:
            log.info("callwatch: uiautomation unavailable: %r", exc)
            log.debug("callwatch: uiautomation import details", exc_info=True)
            return
        try:
            auto.Logger.SetLogFile("")
            auto.SetGlobalSearchTimeout(0.5)
        except Exception:
            log.debug("callwatch: cannot configure uiautomation", exc_info=True)
        log.info("callwatch: started (poll every %.1fs)", self.POLL_INTERVAL_S)
        last_active = False
        last_info: CallInfo | None = None
        empty_polls = 0
        failures = 0
        polls = 0
        while not self.stop.is_set():
            polls += 1
            diagnostics: dict = {}
            info: CallInfo | None = None
            try:
                info = detect_active_phone_call(auto, diagnostics=diagnostics)
                if failures:
                    log.info("callwatch: polling recovered after %d failures", failures)
                failures = 0
            except Exception:
                failures += 1
                if failures in (1, 10):
                    log.debug("callwatch: poll failed", exc_info=True)
                info = None
            if polls == 1:
                log.info(
                    "callwatch: first poll: window_found=%s pid=%s windows=%s "
                    "controls=%s marker=%s",
                    diagnostics.get("window_found"),
                    diagnostics.get("pid"),
                    diagnostics.get("windows"),
                    diagnostics.get("controls"),
                    diagnostics.get("marker"),
                )
            elif not last_active and polls % 30 == 0:
                log.debug(
                    "callwatch: idle poll: window_found=%s controls=%s marker=%s",
                    diagnostics.get("window_found"),
                    diagnostics.get("controls"),
                    diagnostics.get("marker"),
                )
            if info is not None:
                empty_polls = 0
                if not last_active:
                    last_active = True
                    last_info = info
                    log.info(
                        "callwatch: call active: direction=%s contact=%s "
                        "(windows=%s controls=%s marker=%s)",
                        info.direction,
                        info.contact,
                        diagnostics.get("windows"),
                        diagnostics.get("controls"),
                        diagnostics.get("marker"),
                    )
                    for cue_id, cue_name in diagnostics.get("cues", []):
                        log.info("callwatch: cue id=%r name=%r", cue_id, cue_name)
                    self._emit(info)
                elif last_info is not None:
                    merged = merge_call_info(last_info, info) or info
                    if merged != last_info:
                        last_info = merged
                        log.info(
                            "callwatch: call info updated: direction=%s contact=%s",
                            merged.direction,
                            merged.contact,
                        )
                        self._emit(merged)
            elif last_active:
                empty_polls += 1
                log.info(
                    "callwatch: no active-call markers (%d/%d): window_found=%s "
                    "controls=%s",
                    empty_polls,
                    self.END_DEBOUNCE_POLLS,
                    diagnostics.get("window_found"),
                    diagnostics.get("controls"),
                )
                if empty_polls >= self.END_DEBOUNCE_POLLS:
                    last_active = False
                    last_info = None
                    empty_polls = 0
                    log.info("callwatch: call ended")
                    self._emit(None)
            self.stop.wait(self.POLL_INTERVAL_S)


def audio_thread_worker(
    mode: str,
    wav_path: Path | None,
    device_substr: str | None,
    loop: asyncio.AbstractEventLoop,
    audio_q: asyncio.Queue,
    ui: ConsoleUI | TkUI,
    stop: threading.Event,
    pause: threading.Event,
    recording_controller: RecordingController | None = None,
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
                    if recording_controller is not None:
                        try:
                            recording_controller.on_capture_paused()
                        except Exception:
                            log.exception("record: pause handling failed")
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
                if recording_controller is not None:
                    try:
                        recording_controller.on_tick(mono)
                    except Exception:
                        log.exception("record: controller tick failed")
                chunk = downsampler.process(mono)
                if chunk:
                    push(chunk)
    except Exception as exc:
        ui.set_status("error", f"Звук: {exc}")
        log.exception("audio thread failed")
        stop.set()
    finally:
        if recording_controller is not None:
            try:
                recording_controller.shutdown()
            except Exception:
                log.exception("record: shutdown failed")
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


class StreamRunner:
    """Lazily starts/stops an asyncio stream task fed from its own queue.

    The task is created on demand (session start) and closed via an EOF
    sentinel (session stop), so nothing is sent to the API while idle.
    """

    def __init__(self, name: str, factory) -> None:
        self.name = name
        self._factory = factory  # () -> coroutine, called in the loop thread
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        """Drop stale chunks and start the stream task (loop thread only)."""
        if self.task is not None and not self.task.done():
            return
        while True:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.task = asyncio.create_task(self._factory(), name=self.name)

    def request_stop(self) -> None:
        """Ask the stream to close by queuing the EOF sentinel."""
        if self.task is None or self.task.done():
            return
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            log.warning("%s: queue full, cannot send EOF cleanly", self.name)

    async def wait(self, timeout: float) -> None:
        """Wait for the task to finish; cancel it if it does not."""
        if self.task is None:
            return
        try:
            await asyncio.wait_for(self.task, timeout=timeout)
        except asyncio.CancelledError:
            log.debug("%s: cancelled while waiting for shutdown", self.name)
        except Exception:
            log.debug("%s: did not stop cleanly", self.name, exc_info=True)
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                log.debug("%s: cancellation cleanup", self.name, exc_info=True)


async def _wait_for_stop(stop: threading.Event) -> None:
    """Wait for a threading.Event inside the asyncio loop."""
    while not stop.is_set():
        await asyncio.sleep(0.2)


async def run_pipeline(
    settings: Settings,
    ui: ConsoleUI | TkUI,
    args: argparse.Namespace,
    stop: threading.Event,
    pause: threading.Event,
    transcript_dir: Path,
) -> None:
    """Wire audio -> Deepgram -> translator -> UI and run until stopped."""
    loop = asyncio.get_running_loop()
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
            en, target_path = await translation_q.get()
            try:
                ru = await translator.translate(en)
                if ru is not None:
                    ui.set_last_ru(ru)
                    writer.write_pair(en, ru, path=target_path)
                else:
                    ui.set_last_ru("⚠ перевод недоступен — см. статус")
                    if translator.fatal_error:
                        writer.write_pair(en, "⚠ перевод недоступен", path=target_path)
            finally:
                translation_q.task_done()

    def on_final(transcript: str) -> None:
        writer.ensure_started()
        target_path = writer.path
        ui.add_final(transcript)
        translation_q.put_nowait((transcript, target_path))

    def on_user_final(text: str) -> None:
        writer.write_user(text)
        ui.add_user_final(text)

    is_live = args.test_file is None
    caller_runner = StreamRunner(
        "caller-stt",
        lambda: DeepgramStream(settings, ui, on_final).run(
            caller_runner.queue, stop, pause
        ),
    )
    user_runner = StreamRunner(
        "user-stt",
        lambda: DeepgramStream(
            settings,
            ui,
            on_user_final,
            language=settings.user_language,
            side="user",
        ).run(user_runner.queue, stop, pause),
    )
    worker_task = asyncio.create_task(translation_worker())

    recording_controller: RecordingController | None = None
    watcher: PhoneLinkWatcher | None = None
    deepgram_task: asyncio.Task | None = None
    call_active = False
    session_info: CallInfo | None = None
    # True once the writer's current file belongs to a session/call that has
    # already ended; the next session or call must start a fresh file.
    transcript_stale = False

    def on_user_audio(data: bytes) -> None:
        def _put() -> None:
            try:
                user_runner.queue.put_nowait(data)
            except asyncio.QueueFull:
                pass

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            log.debug("user-stt: loop closed, dropping chunk", exc_info=True)

    def _session_streams_on() -> None:
        """Start both Deepgram streams for a call session (loop thread only)."""
        nonlocal transcript_stale
        if not call_active and writer.path is not None:
            # Previous VAD session ended without a Phone Link call event:
            # its transcript is closed, start a fresh file for this session.
            writer.start_new_call(None)
        transcript_stale = False
        preroll: list[bytes] = []
        if recording_controller is not None:
            preroll = list(recording_controller.pending_preroll)
            recording_controller.pending_preroll = []
        caller_runner.start()
        for chunk in preroll:
            try:
                caller_runner.queue.put_nowait(chunk)
            except asyncio.QueueFull:
                break
        user_runner.start()
        log.info(
            "session: streams started (caller language=en, user language=%s, "
            "preroll=%d chunks)",
            settings.user_language,
            len(preroll),
        )

    def _session_streams_off() -> None:
        """Close both Deepgram streams (loop thread only)."""
        nonlocal transcript_stale
        if not call_active and writer.path is not None:
            transcript_stale = True
        caller_runner.request_stop()
        user_runner.request_stop()
        log.info("session: streams stop requested")

    def on_recording_active(active: bool) -> None:
        def _apply() -> None:
            if active:
                _session_streams_on()
            else:
                _session_streams_off()

        try:
            loop.call_soon_threadsafe(_apply)
        except RuntimeError:
            log.debug("session: loop closed, cannot switch streams", exc_info=True)

    if is_live:
        recording_dir = resolve_recording_dir(args, settings)
        log.info("recording dir: %s", recording_dir)
        recorder = CallRecorder(recording_dir, ui)
        recording_controller = RecordingController(
            recorder,
            ui,
            user_audio_callback=on_user_audio,
            active_callback=on_recording_active,
            mic_device=settings.mic_device,
            idle_stop_seconds=settings.idle_stop_seconds,
        )
        log.info(
            "session: idle mode (streams closed); auto start on caller speech, "
            "auto stop after %.0f s of silence",
            settings.idle_stop_seconds,
        )
        ui.set_status(
            "info",
            "Дежурный режим: слушаю без расходов — запись и перевод начнутся, "
            "когда зазвучит голос",
        )

        def on_call_change(info: CallInfo | None) -> None:
            nonlocal call_active, session_info, transcript_stale
            if info is not None:
                if call_active:
                    merged = merge_call_info(session_info, info) or info
                    if merged == session_info:
                        return
                    session_info = merged
                    log.info(
                        "call updated: direction=%s contact=%s",
                        merged.direction,
                        merged.contact,
                    )
                    writer.update_call_info(merged)
                    recording_controller.set_auto_call(merged)
                    if hasattr(ui, "set_call_info"):
                        ui.set_call_info(merged)
                    return
                call_active = True
                session_info = info
                log.info(
                    "call detected: direction=%s contact=%s",
                    info.direction,
                    info.contact,
                )
                if writer.path is not None and not transcript_stale:
                    # VAD started the session before Phone Link reported the
                    # call: update the existing transcript in place.
                    writer.update_call_info(info)
                else:
                    writer.start_new_call(info)
                transcript_stale = False
                recording_controller.set_auto_call(info)
                if hasattr(ui, "set_call_info"):
                    ui.set_call_info(info)
                name = info.contact or "контакт не определён"
                ui.set_status("info", f"Обнаружен звонок: {name}")
            else:
                if not call_active:
                    return
                log.info("call ended")
                call_active = False
                session_info = None
                if writer.path is not None:
                    transcript_stale = True
                recording_controller.clear_auto_call()
                if hasattr(ui, "set_call_info"):
                    ui.set_call_info(None)

        watcher = PhoneLinkWatcher(on_call_change, stop)
        watcher.start()
        audio_thread = threading.Thread(
            target=audio_thread_worker,
            args=(
                "live",
                None,
                args.device,
                loop,
                caller_runner.queue,
                ui,
                stop,
                pause,
                recording_controller,
            ),
            daemon=True,
        )
        audio_thread.start()
    else:
        # File replay: keep the old always-on behaviour so the demo and the
        # offline tests are unchanged.
        deepgram_task = asyncio.create_task(
            DeepgramStream(settings, ui, on_final).run(caller_runner.queue, stop, pause)
        )
        audio_thread = threading.Thread(
            target=audio_thread_worker,
            args=(
                "file",
                args.test_file,
                args.device,
                loop,
                caller_runner.queue,
                ui,
                stop,
                pause,
                None,
            ),
            daemon=True,
        )
        audio_thread.start()

    try:
        if deepgram_task is not None:
            await deepgram_task
        else:
            await _wait_for_stop(stop)
    finally:
        if not args.test_file:
            stop.set()  # live mode ends when the window closes
        if watcher is not None:
            watcher.join(timeout=2.0)
        if recording_controller is not None:
            try:
                recording_controller.shutdown()
            except Exception:
                log.exception("record: shutdown failed")
        _session_streams_off()
        await caller_runner.wait(timeout=5.0)
        await user_runner.wait(timeout=3.0)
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

        if settings.provider == "openrouter":
            if settings.openrouter_key:
                started = time.perf_counter()
                body = {
                    "model": settings.openrouter_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Translate the user's text into Russian. Output only the translation.",
                        },
                        {
                            "role": "user",
                            "content": "The quick brown fox jumps over the lazy dog.",
                        },
                    ],
                    "max_tokens": 64,
                    "temperature": 0.2,
                }
                try:
                    response = await client.post(
                        OPENROUTER_CHAT_URL,
                        headers={
                            "Authorization": f"Bearer {settings.openrouter_key}",
                            "HTTP-Referer": "https://github.com/AlexTymosh/call-translator",
                            "X-Title": "call-translator",
                        },
                        json=body,
                    )
                    if response.status_code == 200:
                        text = extract_chat_text(response.json())
                        elapsed = (time.perf_counter() - started) * 1000
                        print(
                            f"✓ OpenRouter: модель {settings.openrouter_model} ответила за {elapsed:.0f} мс: «{text}»"
                        )
                    else:
                        try:
                            error_body = response.json()
                        except ValueError:
                            error_body = {}
                        message, _ = openai_explain(
                            response.status_code,
                            error_body,
                            settings.openrouter_model,
                            "openrouter",
                        )
                        print(f"✗ OpenRouter: {message}")
                        problems += 1
                except httpx.HTTPError as exc:
                    print(f"✗ OpenRouter: нет сети ({exc.__class__.__name__})")
                    problems += 1
        elif settings.openai_key:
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
        "--recording-dir",
        type=Path,
        default=None,
        help="Папка для сохранения записей звонков",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Вывод в консоль вместо окна"
    )
    parser.add_argument(
        "--openai-model", type=str, default=None, help="Переопределить модель OpenAI"
    )
    parser.add_argument(
        "--openrouter-model",
        type=str,
        default=None,
        help="Переопределить модель OpenRouter",
    )
    parser.add_argument(
        "--deepgram-model",
        type=str,
        default=None,
        help="Переопределить модель Deepgram",
    )
    return parser.parse_args(argv)


def resolve_transcript_dir(args: argparse.Namespace, settings: Settings) -> Path:
    """Resolve the transcript directory: CLI > .env > <data>/transcripts."""
    cli_value = getattr(args, "transcript_dir", None)
    if cli_value is not None or settings.transcript_dir:
        return resolve_directory(cli_value, settings.transcript_dir, default_data_dir())
    return resolve_data_dir(settings) / "transcripts"


def main() -> int:
    args = parse_args()
    settings = Settings.from_env()
    if args.openai_model:
        settings.openai_model = args.openai_model
    if args.openrouter_model:
        settings.openrouter_model = args.openrouter_model
    if args.deepgram_model:
        settings.deepgram_model = args.deepgram_model

    if args.list_devices:
        list_loopback_devices()
        return 0

    if args.check:
        return asyncio.run(preflight(settings))

    data_dir = resolve_data_dir(settings)
    log_path = setup_logging(data_dir / "logs")
    log.info("start: args=%s", vars(args))
    log.info("project root=%s; python=%s", PROJECT_ROOT, sys.version.split()[0])
    log.info("call data dir: %s", data_dir)
    migrate_legacy_data(data_dir)
    log.info(
        "settings: provider=%s deepgram_model=%s openai_model=%s openrouter_model=%s "
        "user_language=%s keys: deepgram=%s openai=%s openrouter=%s",
        settings.provider,
        settings.deepgram_model,
        settings.openai_model,
        settings.openrouter_model,
        settings.user_language,
        bool(settings.deepgram_key),
        bool(settings.openai_key),
        bool(settings.openrouter_key),
    )
    stop = threading.Event()
    pause = threading.Event()
    transcript_dir = resolve_transcript_dir(args, settings)
    log.info("transcript dir: %s; log file: %s", transcript_dir, log_path)

    ui: ConsoleUI | TkUI
    if args.headless:
        ui = ConsoleUI()
    else:
        ui = TkUI(
            pause,
            transcript_dir=transcript_dir,
            log_dir=log_path.parent,
            settings=settings,
            calls_dir=data_dir,
        )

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
