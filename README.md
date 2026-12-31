# call-translator

Local application for translating phone calls in real time: the caller's English speech is recognized and shown on screen as large Russian text, your own Russian speech is shown as chat bubbles on the right, and the whole conversation can be recorded into a stereo MP3 file with both voices. It works on top of **Phone Link** (Windows ↔ Android) calls: the call's system audio is captured via WASAPI loopback from every active output device, transcribed with Deepgram streaming STT and translated with OpenAI (or OpenRouter — selectable in the Settings dialog; OpenAI is the default).

The application UI and console messages are in Russian (the tool is for a Russian-speaking user); code, comments and documentation are in English.

## How it works

```text
Phone ──Bluetooth──► PC (Phone Link)
                       │
       ┌───────────────┴──────────────────┐
       │ caller audio                     │ your microphone (winmm)
       │ (WASAPI loopback)                │ + WebRTC AEC3 (loopback as reference)
       ▼                                  ▼
  Deepgram Nova-3 (en)            Deepgram Nova-3 (multilingual)
       │ final segments                  │ final segments
       ▼                                  ▼
  OpenAI / OpenRouter             chat bubbles on the right
  (EN → RU translation)           + transcript lines "Вы: …"
       │
       ▼
  caller messages on the left, transcripts, stereo MP3 recording
```

Live translation uses only the loopback signal (the caller), so microphone noise and echo never affect it. While recording is active, your microphone is captured separately, cleaned from acoustic echo with WebRTC AEC3 (the loopback signal is the far-end reference), recognized as a second Deepgram stream and written to the right channel of the recording.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
Copy-Item .env.example .env   # and fill in your keys
```

Keys:
- `DEEPGRAM_API_KEY` — console.deepgram.com ($200 starting credit, no card required)
- `OPENAI_API_KEY` — platform.openai.com, restricted key: Responses API (Write) + models `gpt-6-luna` and `gpt-6.1-terra`
- `OPENROUTER_API_KEY` (optional) — openrouter.ai, only used when the provider is switched to OpenRouter; can also be entered in the app's Settings dialog (it is stored only in the local `.env`)

## Usage

All commands below are run from the project folder (where `pyproject.toml` and `.venv` live). To avoid depending on the current folder, use `start_translator.cmd`: it switches to the project folder automatically.

```powershell
.\start_translator.cmd                        # live call via Phone Link
.\start_translator.cmd --test-file "$env:USERPROFILE\Documents\call-translator\recordings\call_test.wav"   # demo on a recording
```

Or directly:

```powershell
# 0) Validate keys, model access and network (makes a tiny test request)
.\.venv\Scripts\python.exe scripts\live_translate.py --check

# 1) List available capture devices (if audio is not detected)
.\.venv\Scripts\python.exe scripts\live_translate.py --list-devices

# 2) Demo on a saved recording (subtitle window, no call)
.\.venv\Scripts\python.exe scripts\live_translate.py --test-file "$env:USERPROFILE\Documents\call-translator\recordings\call_test.wav"

# 3) Live call via Phone Link: start the app and make/receive a call
.\.venv\Scripts\python.exe scripts\live_translate.py

# Console mode without a window (for debugging): add --headless
# Different output device: --device "C-Media"
# Different translation model: --openai-model gpt-6.1-terra / --openrouter-model openai/gpt-4o
# Custom transcript folder: --transcript-dir D:\calls
# Custom recording folder: --recording-dir D:\call_recordings
```

The test recording now lives in the data folder: `Documents\call-translator\recordings\call_test.wav`.

## Automatic call sessions (no manual buttons needed)

On startup the app sits in a **free standby mode**: loopback audio is monitored locally, but no Deepgram connection is open, so nothing is billed while you wait.

- **Auto start**: a session (stereo recording + both Deepgram streams + translation) starts as soon as the caller's speech is detected in the loopback (3 loud chunks in a row ≈ 300 ms). Up to 2 seconds before the start is kept as pre-roll, so the first phrase is not lost. A detected Phone Link call starts the session even before speech.
- **Auto stop**: when the call ends, or after **120 seconds of silence** (`IDLE_STOP_SECONDS` in `.env`), the recording is finalized and both Deepgram streams are closed — the app returns to standby. The status bar shows a countdown while waiting.
- New speech after an auto-stop starts a new session and a new recording file.
- The **⏺ Запись** button and **Pause** still override everything manually. Stopping a session by hand starts a new recording after a short quiet pause (`VAD_REARM_SECONDS`), so the same audio is not captured twice; the recording also stops when you pause capture.

Note: any system sound played on the PC (music, videos) can trigger a session — start the app when you actually expect a call, or pause it otherwise.

The window is always on top and follows a WhatsApp-style layout (calls on the left, the conversation on the right) with light and dark themes:

- sidebar: logo and title, **Запись** (manual record), **Пауза** (pause/resume capture), **Настройки** and **Тема** (one-click light/dark switch) buttons; a scrollable call list built from `transcripts\` and `recordings\` (contact, direction, date/time, preview); **Папка звонков** and **Логи** buttons; the status indicator and caller/mic level meters;
- chat area: header with contact, direction, date/time and call actions (**Открыть запись**, **Открыть текст**, **К текущему**, **Очистить**); caller messages on the left (Russian translation in large text, English source in small gray text), **your messages as bubbles on the right**; live interim recognition is shown at the bottom — the caller's draft on the left, yours on the right;
- clicking a call in the sidebar shows its saved transcript (or recording) in the chat area; the active live call stays in place and can be returned to with **К текущему**.

**Пауза** stops audio capture and closes the Deepgram connection (no audio is sent or billed while paused); an active session is finalized before pausing. **Пауза** reconnects to Deepgram and continues translation. Closing the window exits the app.

**Настройки** opens a dialog to choose the translation provider (OpenAI — default, or OpenRouter), the Deepgram/OpenAI/OpenRouter models and the OpenRouter API key, plus the **microphone** used to record your voice. Model lists are **downloaded from the provider APIs** with the ↻ button (and cached in the local `.model_cache.json` for offline use) — no manual typing needed, though a manually entered value is still accepted. Changes are saved to the local `.env` (never committed) and applied to the running app immediately; a fatal translation error is cleared when settings change.

In live mode the app monitors every active WASAPI loopback endpoint every 2 seconds and uses the loudest chunk for each 100 ms frame. Phone Link can route call audio to a non-default endpoint (for example a Bluetooth hands-free device that only appears during a call); such endpoints are picked up automatically. If the filtered `--device` option is given, only matching endpoints are captured.

## Call data folder

All private call data lives outside the repository, in **`Documents\call-translator`** (the real Documents folder, OneDrive-aware):

- `recordings\` — stereo MP3 call recordings;
- `transcripts\` — Markdown transcripts;
- `logs\` — detailed logs per run (they also contain recognized phrases).

The folder is created automatically; on the first run the app **moves** any existing `recordings/`, `transcripts/`, `logs/` files from the project folder there. `DATA_DIR` in `.env` overrides the root; the **📂 Папка звонков** button opens it. Everything inside is gitignored and never committed.

## Call recording

When a call is recorded, a stereo MP3 file (48 kHz, 128 kbps, encoded with PyAV/libavcodec) is written:

- **L channel** — the caller (loopback signal, the same one used for translation);
- **R channel** — your microphone after acoustic echo cancellation (WebRTC AEC3 with the loopback as the far-end reference).

Recording starts automatically as part of a call session (see above): on detected caller speech or a detected Phone Link call, with ~2 s of pre-roll, and stops when the call ends or after the idle timeout. The **⏺ Запись** button toggles recording manually at any time. When a Phone Link call is detected, the call direction and contact name are taken from its call journal (UI Automation polling every 2 s) and end up in the file name and the transcript header.

Files are named `call_YYYY-MM-DD_HHMMSS_направление_контакт.mp3` (e.g. `call_2026-12-29_190800_исходящий_Людмила_Любимая.mp3`); if the call is not detected, the direction/contact parts are omitted and a counter avoids overwriting. If the contact or direction appears during the call, the file and its transcript are renamed when the recording moves to the finalized name. Ending a Phone Link call finalizes the recording immediately (a single empty UI Automation poll is debounced and does not end the call). While a session is active, your speech is also recognized (a second Deepgram stream, `language=multi` by default — configure with `USER_STT_LANGUAGE`) and shown as your bubbles on the right; the small mic level meter in the sidebar shows your microphone level.

The microphone is captured via `winmm` (`waveIn*`): the `soundcard` library cannot open the USB microphone on this machine. The device can be picked in the Settings dialog (`MIC_DEVICE` in `.env`); if the microphone is unavailable, the caller channel is still recorded and a warning is shown.

The folder is chosen in this order:

1. `--recording-dir <path>` command-line argument;
2. `RECORDING_DIR` variable in `.env` (absolute path or relative to the project folder);
3. default — `recordings\` in the call data folder.

Recordings contain call audio and never leave the machine.

## Transcript saving

A call transcript is saved to a Markdown file created when the first phrase is recognized, so its name and header contain the **conversation start date and time** (`- Начало разговора: DD.MM.YYYY HH:MM:SS`). When the call is detected, the name also includes the direction and contact (`call_..._исходящий_Людмила_Любимая.md`) and the header lists them too (`- Направление:`, `- Контакт:`), along with the STT model and the translation provider/model. If the call details arrive after the first line, the transcript is renamed and its header is updated without losing the body. The body is a chronological dialogue: caller lines as "time — RU translation / EN source", your lines as "time — Вы: …" (recognized while recording is active). A translation that arrives after the call ended is still appended to its original transcript.

When a new call is detected, the writer starts a fresh transcript file for it (a just-created transcript of the same call is reused and only its header is updated).

The folder is chosen in this order:

1. `--transcript-dir <path>` command-line argument;
2. `TRANSCRIPT_DIR` variable in `.env` (absolute path or relative to the project folder);
3. default — `transcripts\` in the call data folder.

Transcript files contain call text and never leave the machine.

## Logging and error notifications

Every run writes a detailed log file `logs/live_YYYYMMDD_HHMMSS.log`:

- startup settings (models, key presence, transcript folder and log path, no secrets);
- discovered loopback endpoints, capture open/close/failure events (including devices that appear or disappear during a call);
- audio diagnostics every 5 seconds: chunks, average/max dBFS, peak, active source and per-device levels;
- Deepgram connections, audio seconds sent, final transcripts and socket events;
- translation calls and transcript creation/write events.

All user-facing errors are shown in the window's status bar (and written to the log):

- **translation budget/quota exhausted** (429 insufficient_quota) — translation stops with an explanation (both providers);
- **model retired** (404) — hint to update `OPENAI_MODEL` / `OPENROUTER_MODEL` in `.env`;
- **invalid/revoked key** (OpenAI/OpenRouter 401; Deepgram 401/403);
- **key lacks permissions** for the model (OpenAI/OpenRouter 403);
- **Deepgram credit exhausted** (402 / balance messages);
- **connection drops** — Deepgram reconnects automatically (up to 5 attempts), the translation provider retries requests with a delay;
- **no network/DNS** — clear message, no tracebacks;
- **input silence for 20+ s** — hint: is the call going through the PC? the log lists the monitored output devices and their levels;
- **microphone unavailable** — the caller channel is still recorded, your voice is not;
- **AEC unavailable** — the microphone is recorded as-is (echo possible in the right channel);
- any unexpected exceptions — with the error text and a log entry.

After a fatal error, translation stops until the app is restarted or the settings are changed in the **Настройки** dialog (the new provider starts with a clean state), to avoid spamming. Use the **Логи** button in the window to open the log folder.

## Cost

- **Standby is free**: while waiting for a call no Deepgram connection is open, and sessions auto-stop after 120 s of silence, so the balance is spent only while someone is actually talking.
- Deepgram Nova-3 streaming: ~$0.0048/min (from the starting credit); during a session both voices are streamed (caller + microphone), so a session costs ~2×
- OpenAI gpt-6-luna: ~1–3 cents per hour of conversation; OpenRouter models are billed per the selected model's pricing (pay-as-you-go)
- Recommendation: set a monthly budget limit on platform.openai.com (e.g. $5)

## Privacy

- Call audio is recorded (both voices) during a session and saved locally to `Documents\call-translator\recordings`; call text is saved locally to `transcripts\`; logs (which include recognized phrases) are saved to `logs\` — all inside the data folder outside the repository. `.env` with keys, the data folders and `.model_cache.json` are gitignored, and a test guards that no recording/transcript/log file is ever tracked by git.
- During a session the caller's voice and your voice are sent to Deepgram (STT); recognized text is sent to OpenAI or OpenRouter (translation). Keep this in mind for sensitive calls — recording can be stopped with the **⏺ Запись** button.
- Local offline recognition option: `scripts/transcribe_file.py` (faster-whisper) — a fallback path without internet.

## Development and checks

```powershell
uv sync                  # install dependencies (including dev: pytest, ruff)
task ci                  # ruff check + ruff format --check + pytest
task lint                # ruff check only
task format              # ruff auto-format
task test                # pytest only
```

`task` is [Task](https://taskfile.dev/) (`winget install Task.Task`). Without it, run the same checks directly:

```powershell
uv run ruff check scripts tests
uv run ruff format --check scripts tests
uv run pytest -q
```

Tests (`tests/`) are offline: they need no network, keys or real audio. GitHub Actions (`.github/workflows/ci.yml`) runs the same checks on `windows-latest` for every PR and push to `main`; the `ci` status check can be made required in the `main` branch protection rules.

Commit and PR titles follow Conventional Commits with an emoji, e.g. `✨ feat(app): add pause and transcript saving`.

## Project structure

- `scripts/live_translate.py` — main pipeline: all-output loopback capture → Deepgram → OpenAI/OpenRouter translation → WhatsApp-style call window; plus microphone capture (`winmm`), WebRTC AEC3 echo suppression, stereo MP3 call recording, Phone Link call detection (UI Automation), settings dialog, transcripts, logging
- `start_translator.cmd` — launcher from any folder (switches to the project folder)
- `assets/logo.png`, `assets/logo.ico` — transparent window logo (PNG) and icon
- `tests/` — offline unit tests
- `Taskfile.yml` — tasks `lint`, `format`, `format:check`, `test`, `ci`
- `.github/workflows/ci.yml` — GitHub Actions CI
- `scripts/loopback_test.py` — system audio capture test
- `scripts/transcribe_file.py` — offline file recognition (faster-whisper)
- `scripts/deepgram_test.py` — Deepgram batch check on a WAV file
- `scripts/deepgram_stream_test.py` — Deepgram streaming check on a WAV file
- `record_call_test.cmd` — record 15 s of system audio during a call

## Environment limitations

- Windows 11 with Smart App Control enabled: `numpy` newer than 2.2.6 is blocked by policy; the version is pinned to `numpy==2.2.6`. The AEC dependency (`pywebrtc-audio`, a WebRTC AEC3 binding) ships prebuilt wheels and passes Smart App Control.
- `av` (PyAV) encodes the stereo MP3 recordings and is pinned to `av<19` because `faster-whisper==1.2.1` is incompatible with `av==19.x` (currently 18.1.1).
- The USB microphone cannot be opened through the `soundcard` library (WASAPI mix-format assertion), so the default microphone is captured via `winmm` (`waveIn*`).
- `uiautomation` (Phone Link call detection) requires COM in a specific threading mode, so it is imported inside the watcher's background thread (the `soundcard` import sets another mode in the main thread).
- Automatic call detection relies on the Phone Link window structure (localized names). If detection fails during a real call, the **⏺ Запись** button still records manually, and the log (`logs/`) shows what the watcher found.

## License

MIT — see [LICENSE](LICENSE).
