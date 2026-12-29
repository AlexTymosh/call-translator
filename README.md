# call-translator

Local application for translating phone calls in real time: the caller's English speech is recognized and shown on screen as large Russian text. It works on top of **Phone Link** (Windows ↔ Android) calls: the call's system audio is captured via WASAPI loopback from every active output device, transcribed with Deepgram streaming STT and translated with OpenAI.

The application UI and console messages are in Russian (the tool is for a Russian-speaking user); code, comments and documentation are in English.

## How it works

```text
Phone ──Bluetooth──► PC (Phone Link)
                        │  system call audio (WASAPI loopback)
                        ▼
                16 kHz mono PCM (100 ms chunks)
                        │  WebSocket
                        ▼
               Deepgram Nova-3 (streaming STT)
                        │  final segments
                        ▼
               OpenAI (Responses API, gpt-6-luna)
                        │  EN → RU translation
                        ▼
               Always-on-top subtitle window
```

My own voice is not captured: loopback records playback only (the caller).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
Copy-Item .env.example .env   # and fill in your keys
```

Keys:
- `DEEPGRAM_API_KEY` — console.deepgram.com ($200 starting credit, no card required)
- `OPENAI_API_KEY` — platform.openai.com, restricted key: Responses API (Write) + models `gpt-6-luna` and `gpt-6.1-terra`

## Usage

All commands below are run from the project folder (where `pyproject.toml` and `.venv` live). To avoid depending on the current folder, use `start_translator.cmd`: it switches to the project folder automatically.

```powershell
.\start_translator.cmd                        # live call via Phone Link
.\start_translator.cmd --test-file recordings\call_test.wav   # demo on a recording
```

Or directly:

```powershell
# 0) Validate keys, model access and network (makes a tiny test request)
.\.venv\Scripts\python.exe scripts\live_translate.py --check

# 1) List available capture devices (if audio is not detected)
.\.venv\Scripts\python.exe scripts\live_translate.py --list-devices

# 2) Demo on a saved recording (subtitle window, no call)
.\.venv\Scripts\python.exe scripts\live_translate.py --test-file recordings\call_test.wav

# 3) Live call via Phone Link: start the app and make/receive a call
.\.venv\Scripts\python.exe scripts\live_translate.py

# Console mode without a window (for debugging): add --headless
# Different output device: --device "C-Media"
# Different translation model: --openai-model gpt-6.1-terra
# Custom transcript folder: --transcript-dir D:\calls
```

The window is always on top and uses a dark theme:

- header: logo, title, **Pause / Resume** and **Clear** buttons;
- status bar: colored indicator (connection, errors), status text and input level meter;
- subtitle area: Russian translations in large text, English source in small gray text, live interim recognition at the bottom;
- footer: **Транскрипции** (opens the transcript folder) and **Логи** (opens the log folder) buttons.

**Pause** stops audio capture and closes the Deepgram connection (no audio is sent or billed while paused). **Resume** reconnects to Deepgram and continues translation. Closing the window exits the app.

In live mode the app monitors every active WASAPI loopback endpoint every 2 seconds and uses the loudest chunk for each 100 ms frame. Phone Link can route call audio to a non-default endpoint (for example a Bluetooth hands-free device that only appears during a call); such endpoints are picked up automatically. If the filtered `--device` option is given, only matching endpoints are captured.

## Transcript saving

A call transcript is saved to a Markdown file `call_YYYY-MM-DD_HHMMSS.md` created when the first phrase is recognized, so its name and header contain the **conversation start date and time** (`- Начало разговора: DD.MM.YYYY HH:MM:SS`). The header also lists the models, followed by pairs of "time — translation RU / source EN".

The folder is chosen in this order:

1. `--transcript-dir <path>` command-line argument;
2. `TRANSCRIPT_DIR` variable in `.env` (absolute path or relative to the project folder);
3. default — `transcripts/` in the project folder.

Transcript files contain call text and are listed in `.gitignore`.

## Logging and error notifications

Every run writes a detailed log file `logs/live_YYYYMMDD_HHMMSS.log`:

- startup settings (models, key presence, transcript folder and log path, no secrets);
- discovered loopback endpoints, capture open/close/failure events (including devices that appear or disappear during a call);
- audio diagnostics every 5 seconds: chunks, average/max dBFS, peak, active source and per-device levels;
- Deepgram connections, audio seconds sent, final transcripts and socket events;
- translation calls and transcript creation/write events.

All user-facing errors are shown in the window's status bar (and written to the log):

- **OpenAI budget/quota exhausted** (429 insufficient_quota) — translation stops with an explanation;
- **model retired** (404) — hint to update `OPENAI_MODEL` in `.env`;
- **invalid/revoked key** (OpenAI 401; Deepgram 401/403);
- **key lacks permissions** for Responses API or the model (OpenAI 403);
- **Deepgram credit exhausted** (402 / balance messages);
- **connection drops** — Deepgram reconnects automatically (up to 5 attempts), OpenAI retries requests with a delay;
- **no network/DNS** — clear message, no tracebacks;
- **input silence for 20+ s** — hint: is the call going through the PC? the log lists the monitored output devices and their levels;
- any unexpected exceptions — with the error text and a log entry.

After a fatal error, translation stops until the app is restarted, to avoid spamming. Use the **Логи** button in the window to open the log folder.

## Cost

- Deepgram Nova-3 streaming: ~$0.0048/min (from the starting credit)
- OpenAI gpt-6-luna: ~1–3 cents per hour of conversation
- Recommendation: set a monthly budget limit on platform.openai.com (e.g. $5)

## Privacy

- Call audio is not recorded; call text is saved locally to `transcripts/` (the folder is configurable). `.env` with keys, `recordings/`, `logs/` and `transcripts/` are in `.gitignore`.
- The caller's voice is sent to Deepgram (STT); text is sent to OpenAI (translation). Keep this in mind for sensitive calls.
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

- `scripts/live_translate.py` — main pipeline (all-output loopback capture → Deepgram → OpenAI → subtitles), window, pause, transcripts, logging
- `start_translator.cmd` — launcher from any folder (switches to the project folder)
- `assets/logo.png` — window logo
- `tests/` — offline unit tests
- `Taskfile.yml` — tasks `lint`, `format`, `format:check`, `test`, `ci`
- `.github/workflows/ci.yml` — GitHub Actions CI
- `scripts/loopback_test.py` — system audio capture test
- `scripts/transcribe_file.py` — offline file recognition (faster-whisper)
- `scripts/deepgram_test.py` — Deepgram batch check on a WAV file
- `scripts/deepgram_stream_test.py` — Deepgram streaming check on a WAV file
- `record_call_test.cmd` — record 15 s of system audio during a call

## Environment limitations

- Windows 11 with Smart App Control enabled: `numpy` newer than 2.2.6 is blocked by policy; the version is pinned to `numpy==2.2.6`.
- `faster-whisper==1.2.1` is incompatible with `av==19.x`; the version is pinned to `av<19` (currently 18.1.1).
- Capture is only possible from output devices Windows sees: calls must be handled through Phone Link on the PC (or the call audio must be played through a PC output device). The app monitors all active output endpoints; the `logs/` file records which devices were found and their levels during a call.

## License

MIT — see [LICENSE](LICENSE).
