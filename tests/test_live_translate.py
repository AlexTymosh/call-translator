"""Offline unit tests for live_translate: helpers, error mapping, audio math."""

import argparse
import asyncio
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import live_translate as lt
import numpy as np


class UIStub:
    """Minimal UI stub that records status messages."""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []
        self.interims: list[str] = []

    def set_status(self, kind: str, message: str) -> None:
        self.statuses.append((kind, message))

    def set_interim(self, text: str) -> None:
        self.interims.append(text)


# ---------------------------------------------------------------------------
# .env loading and settings
# ---------------------------------------------------------------------------


def test_load_env_parses_keys_values_and_comments(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nA=1\n  B = two words  \n\nBROKEN_LINE_NO_EQUALS\n", encoding="utf-8"
    )
    env = lt.load_env(env_file)
    assert env == {"A": "1", "B": "two words"}


def test_load_env_missing_file_returns_empty(tmp_path: Path) -> None:
    assert lt.load_env(tmp_path / "missing.env") == {}


def test_settings_from_env_overrides_models() -> None:
    env = {
        "DEEPGRAM_API_KEY": "k1",
        "OPENAI_API_KEY": "k2",
        "DEEPGRAM_MODEL": "nova-2",
        "OPENAI_MODEL": "gpt-6.1-terra",
    }
    settings = lt.Settings.from_env(env)
    assert settings.deepgram_model == "nova-2"
    assert settings.openai_model == "gpt-6.1-terra"
    assert settings.describe_missing() == []


def test_describe_missing_lists_absent_keys() -> None:
    problems = lt.Settings().describe_missing()
    assert len(problems) == 2
    assert any("DEEPGRAM_API_KEY" in p for p in problems)
    assert any("OPENAI_API_KEY" in p for p in problems)


# ---------------------------------------------------------------------------
# OpenAI error mapping (user-facing notifications)
# ---------------------------------------------------------------------------


def _error_body(code: str | None = None, message: str = "boom") -> dict:
    return {
        "error": {"code": code, "message": message, "type": "invalid_request_error"}
    }


def test_openai_explain_401_invalid_key_is_fatal() -> None:
    message, retryable = lt.openai_explain(401, _error_body(), "gpt-6-luna")
    assert not retryable
    assert "ключ" in message


def test_openai_explain_403_permissions_is_fatal() -> None:
    message, retryable = lt.openai_explain(
        403, _error_body(message="Forbidden"), "gpt-6-luna"
    )
    assert not retryable
    assert "доступ запрещён" in message


def test_openai_explain_404_model_retired_mentions_env_var() -> None:
    message, retryable = lt.openai_explain(
        404,
        _error_body(code="model_not_found", message="The model 'x' does not exist"),
        "gpt-6-luna",
    )
    assert not retryable
    assert "OPENAI_MODEL" in message


def test_openai_explain_429_quota_is_fatal_and_explains_budget() -> None:
    message, retryable = lt.openai_explain(
        429,
        _error_body(
            code="insufficient_quota", message="You exceeded your current quota"
        ),
        "gpt-6-luna",
    )
    assert not retryable
    assert "лимит" in message or "квота" in message


def test_openai_explain_429_rate_limit_is_retryable() -> None:
    message, retryable = lt.openai_explain(
        429, _error_body(code="rate_limit_exceeded"), "gpt-6-luna"
    )
    assert retryable
    assert "частые запросы" in message


def test_openai_explain_5xx_is_retryable() -> None:
    _, retryable = lt.openai_explain(503, {}, "gpt-6-luna")
    assert retryable


def test_openai_explain_400_generic_is_fatal() -> None:
    message, retryable = lt.openai_explain(
        400, _error_body(message="bad param"), "gpt-6-luna"
    )
    assert not retryable
    assert "400" in message


# ---------------------------------------------------------------------------
# Responses API parsing and prompt building
# ---------------------------------------------------------------------------


def _responses_body(texts: list[str], with_reasoning: bool = False) -> dict:
    output = []
    if with_reasoning:
        output.append({"type": "reasoning", "summary": []})
    output.append(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": t} for t in texts],
        }
    )
    return {"output": output}


def test_extract_output_text_joins_parts_and_skips_reasoning() -> None:
    data = _responses_body(["Привет. ", "Как дела?"], with_reasoning=True)
    assert lt.extract_output_text(data) == "Привет. Как дела?"


def test_extract_output_text_empty_output() -> None:
    assert lt.extract_output_text({"output": []}) == ""


def test_extract_output_text_missing_output() -> None:
    assert lt.extract_output_text({}) == ""


def test_build_translation_prompt_with_history_has_context() -> None:
    prompt = lt.build_translation_prompt([("Hello", "Привет")], "How are you?")
    assert "Hello" in prompt
    assert "Привет" in prompt
    assert "How are you?" in prompt
    assert "do not repeat" in prompt


def test_build_translation_prompt_without_history() -> None:
    prompt = lt.build_translation_prompt([], "Hello")
    assert prompt.startswith("Translate this segment into Russian:")
    assert "Context" not in prompt


# ---------------------------------------------------------------------------
# Audio math: dB level and downsampling
# ---------------------------------------------------------------------------


def test_db_of_digital_silence() -> None:
    assert lt.db_of(np.zeros(4800)) <= -90


def test_db_of_full_scale() -> None:
    assert abs(lt.db_of(np.ones(4800))) < 1e-6


def test_db_of_empty_array() -> None:
    assert lt.db_of(np.empty(0)) == -180.0


def test_downampler_output_length() -> None:
    downsampler = lt.Downampler()
    out = downsampler.process(np.zeros(4800))  # 4800/3 = 1600 samples -> 3200 bytes
    assert len(out) == 3200


def test_downampler_carries_remainder_between_chunks() -> None:
    downsampler = lt.Downampler()
    first = downsampler.process(np.zeros(7100))  # 7098 usable -> 2366 samples
    assert len(first) == 4732  # 2366 samples * 2 bytes
    # carry(2) + 2 = 4 -> 3 usable -> 1 sample, 1 sample left as carry
    second = downsampler.process(np.zeros(2))
    assert len(second) == 2
    # carry(1) + 2 = 3 -> 1 sample
    assert len(downsampler.process(np.zeros(2))) == 2


def test_downampler_keeps_short_chunks_from_first_call() -> None:
    downsampler = lt.Downampler()
    assert downsampler.process(np.ones(2)) == b""
    assert len(downsampler.process(np.ones(1))) == 2


def test_downampler_clips_to_int16() -> None:
    downsampler = lt.Downampler()
    out = downsampler.process(np.full(4800, 50000.0))
    samples = np.frombuffer(out, dtype="<i2")
    assert samples.max() == 32767


def test_downampler_keeps_normalized_live_audio_audible() -> None:
    """Live audio is a normalized float signal; int16 output must keep its level."""
    downsampler = lt.Downampler()
    t = np.arange(4800) / lt.SRC_RATE
    mono = 0.25 * np.sin(2 * np.pi * 440 * t)
    out = downsampler.process(mono)
    samples = np.frombuffer(out, dtype="<i2")
    assert samples.size == 1600
    assert int(np.max(np.abs(samples.astype(np.int32)))) > 5000


def test_downampler_converts_normalized_amplitude() -> None:
    downsampler = lt.Downampler()
    out = downsampler.process(np.full(4800, 0.5))
    samples = np.frombuffer(out, dtype="<i2")
    assert samples.size == 1600
    assert abs(int(samples[0]) - 16384) <= 1


# ---------------------------------------------------------------------------
# Transcript writer
# ---------------------------------------------------------------------------


def test_transcript_writer_is_lazy_until_first_prompt(tmp_path: Path) -> None:
    writer = lt.TranscriptWriter(tmp_path / "transcripts", lt.Settings(), UIStub())
    writer.prepare()
    assert writer.path is None
    assert (tmp_path / "transcripts").is_dir()


def test_transcript_writer_creates_file_with_conversation_start(tmp_path: Path) -> None:
    writer = lt.TranscriptWriter(tmp_path / "transcripts", lt.Settings(), UIStub())
    started = datetime(2026, 12, 29, 18, 36, 55)
    writer.ensure_started(started)
    assert writer.path is not None
    assert writer.path.name == "call_2026-12-29_183655.md"
    assert writer.path.exists()
    content = writer.path.read_text(encoding="utf-8")
    assert "Транскрипция звонка" in content
    assert "Начало разговора: 29.12.2026 18:36:55" in content
    assert "Deepgram" in content
    assert "OpenAI" in content


def test_transcript_writer_first_pair_sets_start_time(tmp_path: Path) -> None:
    ui = UIStub()
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), ui)
    writer.write_pair("Hello", "Привет")
    assert writer.path is not None
    started = writer.started_at
    assert started is not None
    assert writer.path.name == f"call_{started:%Y-%m-%d_%H%M%S}.md"
    assert f"Начало разговора: {started:%d.%m.%Y %H:%M:%S}" in writer.path.read_text(
        encoding="utf-8"
    )
    assert any("Транскрипция сохраняется в" in msg for _kind, msg in ui.statuses)


def test_transcript_writer_appends_pairs(tmp_path: Path) -> None:
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), UIStub())
    writer.ensure_started()
    writer.write_pair("Hello", "Привет")
    writer.write_pair("Bye", "Пока")
    content = writer.path.read_text(encoding="utf-8")
    assert "Привет" in content
    assert "Hello" in content
    assert "Пока" in content
    assert content.count("- **") == 2


def test_transcript_writer_reports_failure_once(tmp_path: Path) -> None:
    ui = UIStub()
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), ui)
    writer.failed = True  # simulate an earlier failure
    writer.ensure_started()
    writer.write_pair("Hello", "Привет")
    assert writer.path is None
    assert ui.statuses == []


def test_transcript_writer_write_error_warns_and_disables(tmp_path: Path) -> None:
    ui = UIStub()
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), ui)
    writer.ensure_started()
    writer.path = tmp_path / "no_such_dir" / "call.md"  # force an OSError
    writer.write_pair("Hello", "Привет")
    assert writer.failed
    assert any(kind == "warn" for kind, _ in ui.statuses)


# ---------------------------------------------------------------------------
# Folder buttons, logging and audio source helpers
# ---------------------------------------------------------------------------


def test_open_folder_creates_missing_dir_and_opens_it(tmp_path, monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(lt.sys, "platform", "win32")
    monkeypatch.setattr(lt.os, "startfile", opened.append, raising=False)
    ui = UIStub()
    folder = tmp_path / "transcripts"
    lt.open_folder(folder, ui)
    assert folder.is_dir()
    assert opened == [str(folder)]
    assert ui.statuses == []


def test_open_folder_reports_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lt.sys, "platform", "win32")

    def fail(_path: str) -> None:
        raise OSError("no shell")

    monkeypatch.setattr(lt.os, "startfile", fail, raising=False)
    ui = UIStub()
    lt.open_folder(tmp_path, ui)
    assert any(kind == "error" and "папку" in msg for kind, msg in ui.statuses)


def test_setup_logging_writes_details_to_file(tmp_path: Path) -> None:
    root = logging.getLogger()
    saved = list(root.handlers)
    for handler in saved:
        root.removeHandler(handler)
    try:
        log_path = lt.setup_logging(tmp_path)
        lt.log.info("diagnostic-marker")
        for handler in root.handlers:
            handler.flush()
        content = log_path.read_text(encoding="utf-8")
        assert "INFO live_translate: diagnostic-marker" in content
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()
        for handler in saved:
            root.addHandler(handler)


def test_setup_logging_skips_console_when_stdout_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    root = logging.getLogger()
    saved = list(root.handlers)
    for handler in saved:
        root.removeHandler(handler)
    try:
        monkeypatch.setattr(lt.sys, "stdout", None)
        log_path = lt.setup_logging(tmp_path)
        assert all(isinstance(h, logging.FileHandler) for h in root.handlers)
        lt.log.warning("hidden-window-warning")
        for handler in root.handlers:
            handler.flush()
        assert "hidden-window-warning" in log_path.read_text(encoding="utf-8")
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()
        for handler in saved:
            root.addHandler(handler)


def test_live_capture_drain_returns_queued_chunks() -> None:
    stop = threading.Event()
    capture = lt.LiveAudioCapture(None, stop, threading.Event())
    mono = np.zeros(4800)
    capture.queue.put(("Speakers", mono, -180.0))
    batch = capture.drain()
    assert len(batch) == 1
    assert batch[0][0] == "Speakers"
    assert capture.drain() == []


def test_live_capture_drain_keeps_latest_chunk_per_device() -> None:
    stop = threading.Event()
    capture = lt.LiveAudioCapture(None, stop, threading.Event())
    old = np.full(4800, 0.1)
    new = np.full(4800, 0.2)
    other = np.full(4800, 0.3)
    capture.queue.put(("Speakers A", old, -20.0))
    capture.queue.put(("Speakers B", other, -10.0))
    capture.queue.put(("Speakers A", new, -14.0))
    batch = capture.drain()
    assert len(batch) == 2
    by_name = {name: (mono, db) for name, mono, db in batch}
    assert np.array_equal(by_name["Speakers A"][0], new)
    assert by_name["Speakers A"][1] == -14.0
    assert np.array_equal(by_name["Speakers B"][0], other)


class FakeLoopbackMic:
    """Minimal loopback microphone double for capture monitor tests."""

    def __init__(self, mic_id: str, name: str) -> None:
        self.id = mic_id
        self.name = name


def test_live_capture_monitor_adds_devices_without_duplicates() -> None:
    mic_a = FakeLoopbackMic("id-a", "Speakers A")
    mic_b = FakeLoopbackMic("id-b", "Hands-Free B")
    stop = threading.Event()
    capture = lt.LiveAudioCapture(None, stop, threading.Event())
    capture.SCAN_INTERVAL_S = 0.01
    scans: list[int] = []
    lock = threading.Lock()
    b_started = threading.Event()
    started: dict[str, int] = {}

    def find_mics() -> list:
        with lock:
            scans.append(1)
            count = len(scans)
        if count == 1:
            return [mic_a]
        if count == 2:
            return [mic_a, mic_b]
        if count == 3:
            return []  # transient enumeration gap while recorders are alive
        return [mic_a, mic_b]

    def fake_capture_loop(mic) -> None:
        with lock:
            started[mic.id] = started.get(mic.id, 0) + 1
        if mic.id == mic_b.id:
            b_started.set()
        stop.wait()

    capture._find_mics = find_mics
    capture._capture_loop = fake_capture_loop
    monitor = threading.Thread(target=capture._monitor_loop, daemon=True)
    try:
        monitor.start()
        assert b_started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while len(scans) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        with lock:
            assert len(scans) >= 4
        assert capture.active_names() == ["Hands-Free B", "Speakers A"]
        assert set(capture._threads) == {mic_a.id, mic_b.id}
        assert started == {mic_a.id: 1, mic_b.id: 1}
    finally:
        stop.set()
        monitor.join(timeout=2)
        for thread in list(capture._threads.values()):
            thread.join(timeout=2)
    assert not monitor.is_alive()


# ---------------------------------------------------------------------------
# Transcript directory resolution
# ---------------------------------------------------------------------------


def test_resolve_transcript_dir_defaults_to_project() -> None:
    parser = lt.parse_args([])
    directory = lt.resolve_transcript_dir(parser, lt.Settings())
    assert directory == lt.PROJECT_ROOT / "transcripts"


def test_resolve_transcript_dir_cli_overrides_env(tmp_path: Path) -> None:
    import argparse

    args = argparse.Namespace(transcript_dir=tmp_path / "cli_dir")
    settings = lt.Settings(transcript_dir="env_dir")
    directory = lt.resolve_transcript_dir(args, settings)
    assert directory == (tmp_path / "cli_dir")


def test_resolve_transcript_dir_relative_goes_under_project(tmp_path: Path) -> None:
    args = argparse.Namespace(transcript_dir=None)
    settings = lt.Settings(transcript_dir="my_transcripts")
    directory = lt.resolve_transcript_dir(args, settings)
    assert directory == lt.PROJECT_ROOT / "my_transcripts"


# ---------------------------------------------------------------------------
# Deepgram session: transcripts, pause and fatal errors (fake WebSocket)
# ---------------------------------------------------------------------------


class FakeWS:
    """Minimal WebSocket double for DeepgramStream._session tests."""

    def __init__(self, messages: list[str] | None = None, on_drained=None) -> None:
        self.sent: list[bytes | str] = []
        self._messages = list(messages or [])
        self._on_drained = on_drained
        self.closing = False

    async def send(self, item: bytes | str) -> None:
        self.sent.append(item)
        if isinstance(item, str) and json.loads(item).get("type") == "CloseStream":
            self.closing = True

    async def recv(self) -> str:
        if self._messages:
            return self._messages.pop(0)
        if self.closing:
            raise lt.websockets.ConnectionClosed(None, None)
        if self._on_drained is not None:
            hook, self._on_drained = self._on_drained, None
            hook()
        await asyncio.sleep(10)  # idle; caller times out every 0.5 s
        raise AssertionError("unreachable")


def _results(transcript: str, is_final: bool) -> str:
    return json.dumps(
        {
            "type": "Results",
            "is_final": is_final,
            "channel": {"alternatives": [{"transcript": transcript}]},
        }
    )


def test_deepgram_session_emits_interim_and_final_only() -> None:
    async def run() -> list[str]:
        ui = UIStub()
        finals: list[str] = []
        stream = lt.DeepgramStream(lt.Settings(), ui, on_final=finals.append)
        ws = FakeWS(
            [_results("Hel", False), _results("Hello", True), _results("  ", True)]
        )

        async def feed_then_close() -> None:
            await asyncio.sleep(0.1)
            ws.closing = True  # server closes after the messages are consumed

        task = asyncio.create_task(
            stream._session(ws, asyncio.Queue(), threading.Event(), threading.Event())
        )
        await feed_then_close()
        await asyncio.wait_for(task, timeout=2)
        return finals

    assert asyncio.run(run()) == ["Hello"]


def test_deepgram_session_pause_closes_stream_without_audio() -> None:
    async def scenario() -> tuple[FakeWS, bool]:
        ws = FakeWS()
        stream = lt.DeepgramStream(lt.Settings(), UIStub(), on_final=lambda _t: None)
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        pause = threading.Event()
        pause.set()
        clean = await asyncio.wait_for(
            stream._session(ws, queue, stop, pause), timeout=2
        )
        return ws, clean

    ws, clean = asyncio.run(scenario())
    assert clean is True
    assert any(isinstance(s, str) and "CloseStream" in s for s in ws.sent)


def test_deepgram_session_credit_error_is_fatal() -> None:
    async def scenario() -> tuple[lt.DeepgramStream, UIStub, bool]:
        ui = UIStub()
        stream = lt.DeepgramStream(lt.Settings(), ui, on_final=lambda _t: None)
        error = json.dumps(
            {"type": "Error", "description": "Insufficient balance", "code": "402"}
        )
        ws = FakeWS([error])
        ws.closing = False

        async def close_later() -> None:
            await asyncio.sleep(0.1)
            ws.closing = True

        task = asyncio.create_task(
            stream._session(ws, asyncio.Queue(), threading.Event(), threading.Event())
        )
        await close_later()
        clean = await asyncio.wait_for(task, timeout=2)
        return stream, ui, clean

    stream, ui, clean = asyncio.run(scenario())
    assert stream._fatal is True
    assert clean is True
    assert any(kind == "error" and "кредит" in msg for kind, msg in ui.statuses)


def test_deepgram_run_reconnects_after_pause_and_stops_on_eof(monkeypatch) -> None:
    pause = threading.Event()
    ws_first = FakeWS([_results("One", True)], on_drained=pause.set)
    ws_second = FakeWS()
    sockets = iter([ws_first, ws_second])

    class FakeConnect:
        def __init__(self, ws: FakeWS) -> None:
            self.ws = ws

        async def __aenter__(self) -> FakeWS:
            return self.ws

        async def __aexit__(self, *exc_info) -> bool:
            return False

    monkeypatch.setattr(
        lt.websockets, "connect", lambda *a, **k: FakeConnect(next(sockets))
    )

    async def scenario() -> tuple[list[tuple[str, str]], list[str]]:
        ui = UIStub()
        finals: list[str] = []
        stream = lt.DeepgramStream(
            lt.Settings(deepgram_key="k"), ui, on_final=finals.append
        )
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        task = asyncio.create_task(stream.run(queue, stop, pause))

        async def resume_when_paused() -> None:
            for _ in range(100):
                if any("Пауза" in msg for _kind, msg in ui.statuses):
                    break
                await asyncio.sleep(0.05)
            assert ws_first.closing, "pause did not close the stream"
            pause.clear()
            await asyncio.sleep(0.2)
            queue.put_nowait(None)  # end of audio stream -> EOF sentinel

        await resume_when_paused()
        await asyncio.wait_for(task, timeout=5)
        return ui.statuses, finals

    statuses, finals = asyncio.run(scenario())
    assert finals == ["One"]
    messages = [msg for _kind, msg in statuses]
    assert any("Пауза" in m for m in messages)
    assert any("переподключаюсь" in m or "подключено" in m for m in messages)


# ---------------------------------------------------------------------------
# Translator: Responses API handling with a mock HTTP transport
# ---------------------------------------------------------------------------


def _mock_response_handler(
    responses: list[httpx.Response], calls: list[dict], bodies: list[dict]
):
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        calls.append({"auth": request.headers.get("authorization")})
        return responses.pop(0)

    return handler


def test_translator_success_sends_auth_and_updates_history(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    bodies: list[dict] = []
    handler = _mock_response_handler(
        [httpx.Response(200, json=_responses_body(["Привет"]))], calls, bodies
    )

    async def scenario() -> tuple[str | None, list[tuple[str, str]]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(
                lt.Settings(openai_key="secret-key"), UIStub(), client
            )
            ru = await translator.translate("Hello")
            return ru, list(translator.history)

    ru, history = asyncio.run(scenario())
    assert ru == "Привет"
    assert history == [("Hello", "Привет")]
    assert calls == [{"auth": "Bearer secret-key"}]
    assert bodies[0]["model"] == "gpt-6-luna"
    assert bodies[0]["input"].endswith("Hello")


def test_translator_fatal_error_stops_further_requests(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    bodies: list[dict] = []
    handler = _mock_response_handler(
        [httpx.Response(401, json=_error_body("invalid_api_key", "Incorrect API key"))],
        calls,
        bodies,
    )

    async def scenario() -> tuple[str | None, str | None, str | None]:
        ui = UIStub()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(lt.Settings(openai_key="k"), ui, client)
            first = await translator.translate("Hello")
            second = await translator.translate("Again")
            return first, second, translator.fatal_error

    first, second, fatal = asyncio.run(scenario())
    assert first is None
    assert second is None
    assert fatal is not None and "ключ" in fatal
    assert len(calls) == 1  # fatal error disables further API calls


def test_translator_retries_rate_limit_then_succeeds(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    bodies: list[dict] = []
    handler = _mock_response_handler(
        [
            httpx.Response(
                429, json=_error_body("rate_limit_exceeded", "Rate limit reached")
            ),
            httpx.Response(200, json=_responses_body(["Привет"])),
        ],
        calls,
        bodies,
    )

    async def scenario() -> tuple[str | None, list[tuple[str, str]]]:
        ui = UIStub()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(lt.Settings(openai_key="k"), ui, client)
            ru = await translator.translate("Hello")
            return ru, ui.statuses

    ru, statuses = asyncio.run(scenario())
    assert ru == "Привет"
    assert len(calls) == 2
    assert any(kind == "warn" and "частые запросы" in msg for kind, msg in statuses)


def test_translator_retries_without_reasoning_parameter(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    bodies: list[dict] = []
    handler = _mock_response_handler(
        [
            httpx.Response(
                400, json=_error_body("invalid_request", "Unknown parameter: reasoning")
            ),
            httpx.Response(200, json=_responses_body(["Привет"])),
        ],
        calls,
        bodies,
    )

    async def scenario() -> str | None:
        ui = UIStub()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(lt.Settings(openai_key="k"), ui, client)
            return await translator.translate("Hello")

    assert asyncio.run(scenario()) == "Привет"
    assert len(bodies) == 2
    assert "reasoning" in bodies[0]
    assert "reasoning" not in bodies[1]


def test_translator_network_error_retries_three_times(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("network down", request=request)

    async def scenario() -> tuple[str | None, list[tuple[str, str]]]:
        ui = UIStub()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(lt.Settings(openai_key="k"), ui, client)
            ru = await translator.translate("Hello")
            return ru, ui.statuses

    ru, statuses = asyncio.run(scenario())
    assert ru is None
    assert attempts == lt.Translator.MAX_ATTEMPTS
    assert any(kind == "error" and "сеть" in msg for kind, msg in statuses)


def test_translator_empty_model_answer_warns_and_skips() -> None:
    calls: list[dict] = []
    bodies: list[dict] = []
    handler = _mock_response_handler(
        [httpx.Response(200, json=_responses_body([]))], calls, bodies
    )

    async def scenario() -> tuple[str | None, list[tuple[str, str]]]:
        ui = UIStub()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(lt.Settings(openai_key="k"), ui, client)
            ru = await translator.translate("Hello")
            return ru, ui.statuses

    ru, statuses = asyncio.run(scenario())
    assert ru is None
    assert any(kind == "warn" and "пустой ответ" in msg for kind, msg in statuses)
