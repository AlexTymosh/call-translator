"""Offline unit tests for live_translate: helpers, error mapping, audio math."""

import argparse
import asyncio
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import av
import httpx
import live_translate as lt
import numpy as np
import pytest


class UIStub:
    """Minimal UI stub that records status messages and recording events."""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []
        self.interims: list[str] = []
        self.recordings: list[tuple[bool, object]] = []

    def set_status(self, kind: str, message: str) -> None:
        self.statuses.append((kind, message))

    def set_interim(self, text: str) -> None:
        self.interims.append(text)

    def set_recording(self, active: bool, path=None) -> None:
        self.recordings.append((active, path))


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


def test_resolve_transcript_dir_defaults_to_documents(tmp_path: Path) -> None:
    parser = lt.parse_args([])
    directory = lt.resolve_transcript_dir(parser, lt.Settings())
    assert directory == lt.default_data_dir() / "transcripts"
    assert directory.name == "transcripts"
    assert "call-translator" in str(directory)


def test_resolve_data_dir_env_override(tmp_path: Path) -> None:
    settings = lt.Settings(data_dir=str(tmp_path / "custom_data"))
    assert lt.resolve_data_dir(settings) == tmp_path / "custom_data"
    relative = lt.Settings(data_dir="rel_data")
    assert lt.resolve_data_dir(relative) == lt.PROJECT_ROOT / "rel_data"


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


# ---------------------------------------------------------------------------
# Translation providers: OpenRouter support and live settings changes
# ---------------------------------------------------------------------------


def test_settings_openrouter_provider_from_env() -> None:
    env = {
        "DEEPGRAM_API_KEY": "dg",
        "TRANSLATION_PROVIDER": "OpenRouter",
        "OPENROUTER_API_KEY": "rk",
        "OPENROUTER_MODEL": "openai/gpt-4o",
    }
    settings = lt.Settings.from_env(env)
    assert settings.provider == "openrouter"
    assert settings.provider_label == "OpenRouter"
    assert settings.active_model == "openai/gpt-4o"
    assert settings.active_api_key == "rk"
    assert settings.describe_missing() == []


def test_settings_unknown_provider_falls_back_to_openai() -> None:
    settings = lt.Settings.from_env({"TRANSLATION_PROVIDER": "unknown-llm"})
    assert settings.provider == "openai"
    assert settings.active_model == lt.DEFAULT_OPENAI_MODEL
    assert settings.provider_summary().startswith("OpenAI")


def test_describe_missing_reports_openrouter_gaps() -> None:
    no_key = lt.Settings(provider="openrouter")
    assert any("OPENROUTER_API_KEY" in p for p in no_key.describe_missing())
    no_model = lt.Settings(
        provider="openrouter", openrouter_key="k", openrouter_model="  "
    )
    assert any("OPENROUTER_MODEL" in p for p in no_model.describe_missing())


def test_update_env_file_updates_and_appends(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# comment\nTRANSLATION_PROVIDER=openai\nOPENAI_MODEL=old\n", encoding="utf-8"
    )
    lt.update_env_file(
        env_path,
        {"TRANSLATION_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "rk"},
    )
    content = env_path.read_text(encoding="utf-8")
    assert "# comment" in content
    assert "TRANSLATION_PROVIDER=openrouter" in content
    assert "OPENROUTER_API_KEY=rk" in content
    assert "OPENAI_MODEL=old" in content


def test_update_env_file_creates_missing_file(tmp_path: Path) -> None:
    env_path = tmp_path / "nested" / ".env"
    lt.update_env_file(env_path, {"A": "1"})
    assert env_path.read_text(encoding="utf-8") == "A=1\n"


def test_apply_settings_changes_updates_settings_and_env(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("TRANSLATION_PROVIDER=openai\n", encoding="utf-8")
    settings = lt.Settings()
    lt.apply_settings_changes(
        env_path,
        settings,
        "openrouter",
        "gpt-6.1-terra",
        "anthropic/claude-3.5-haiku",
        "rk",
    )
    assert settings.provider == "openrouter"
    assert settings.openai_model == "gpt-6.1-terra"
    assert settings.openrouter_model == "anthropic/claude-3.5-haiku"
    assert settings.openrouter_key == "rk"
    assert settings.revision == 1
    env = lt.load_env(env_path)
    assert env["TRANSLATION_PROVIDER"] == "openrouter"
    assert env["OPENROUTER_API_KEY"] == "rk"


def test_apply_settings_changes_empty_key_keeps_existing(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("OPENROUTER_API_KEY=existing\n", encoding="utf-8")
    settings = lt.Settings(openrouter_key="existing")
    lt.apply_settings_changes(
        env_path, settings, "openai", "gpt-6-luna", "openai/gpt-4o-mini", ""
    )
    assert settings.openrouter_key == "existing"
    assert lt.load_env(env_path)["OPENROUTER_API_KEY"] == "existing"


def test_extract_chat_text_variants() -> None:
    assert (
        lt.extract_chat_text({"choices": [{"message": {"content": "Привет"}}]})
        == "Привет"
    )
    assert lt.extract_chat_text({}) == ""
    assert lt.extract_chat_text({"choices": [{"message": {}}]}) == ""
    multi = lt.extract_chat_text(
        {"choices": [{"message": {"content": [{"text": "a"}, " b "]}}]}
    )
    assert multi == "a b"


def test_openai_explain_uses_provider_label() -> None:
    message, retryable = lt.openai_explain(
        401, _error_body(), "openai/gpt-4o", "openrouter"
    )
    assert not retryable
    assert message.startswith("OpenRouter:")


def test_translator_openrouter_posts_chat_completion(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            {"url": str(request.url), "auth": request.headers.get("authorization")}
        )
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Привет"}}]}
        )

    async def scenario() -> str | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = lt.Translator(
                lt.Settings(
                    provider="openrouter",
                    openrouter_key="rk",
                    openrouter_model="openai/gpt-4o-mini",
                ),
                UIStub(),
                client,
            )
            return await translator.translate("Hello")

    ru = asyncio.run(scenario())
    assert ru == "Привет"
    assert calls[0]["url"] == lt.OPENROUTER_CHAT_URL
    assert calls[0]["auth"] == "Bearer rk"
    assert bodies[0]["model"] == "openai/gpt-4o-mini"
    assert bodies[0]["messages"][0]["role"] == "system"


def test_translator_fatal_error_resets_after_settings_change(monkeypatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(lt.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if "openrouter" in str(request.url):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "Привет"}}]}
            )
        return httpx.Response(
            401, json=_error_body("invalid_api_key", "Incorrect API key")
        )

    async def scenario() -> str | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            settings = lt.Settings(openai_key="bad")
            translator = lt.Translator(settings, UIStub(), client)
            first = await translator.translate("Hello")
            assert first is None
            assert translator.fatal_error is not None
            settings.provider = "openrouter"
            settings.openrouter_key = "rk"
            settings.touch()
            return await translator.translate("Hello")

    assert asyncio.run(scenario()) == "Привет"


# ---------------------------------------------------------------------------
# Call file names and Phone Link call info
# ---------------------------------------------------------------------------


def test_sanitize_filename_part_strips_bad_characters() -> None:
    assert lt.sanitize_filename_part('Людмила <Любимая>:"/\\|?*') == "Людмила_Любимая"
    assert lt.sanitize_filename_part("Иван  Иванов ") == "Иван_Иванов"
    assert lt.sanitize_filename_part("...  ") == ""


def test_build_call_stem_with_direction_and_contact() -> None:
    started = datetime(2026, 12, 29, 19, 8, 0)
    info = lt.CallInfo(direction="outgoing", contact="Людмила Любимая")
    assert (
        lt.build_call_stem(started, info)
        == "call_2026-12-29_190800_исходящий_Людмила_Любимая"
    )


def test_build_call_stem_without_info() -> None:
    assert (
        lt.build_call_stem(datetime(2026, 12, 29, 19, 8, 0)) == "call_2026-12-29_190800"
    )


def test_parse_history_item_name_parses_contact_and_direction() -> None:
    info = lt.parse_history_item_name(
        "Людмила Любимая, Исходящий, \u200e29\u200e.\u200e12\u200e.\u200e2026 в \u200e19\u200e:\u200e08"
    )
    assert info == lt.CallInfo(direction="outgoing", contact="Людмила Любимая")
    assert lt.parse_history_item_name("Мама, Входящий, вчера") == lt.CallInfo(
        direction="incoming", contact="Мама"
    )


def test_parse_history_item_name_rejects_unparsable() -> None:
    assert lt.parse_history_item_name("") is None
    assert lt.parse_history_item_name("Просто текст без направления") is None


def test_has_active_call_marker_ids_and_texts() -> None:
    assert lt.has_active_call_marker([("HangUpButton", "")])
    assert lt.has_active_call_marker([("", "Завершить вызов")])
    assert not lt.has_active_call_marker([("CallHistory", "Недавние вызовы")])
    assert not lt.has_active_call_marker([("", "Вызовы (CTRL+4)")])


class _FakeControl:
    """Minimal UI Automation control double for call detection tests."""

    def __init__(
        self,
        name: str = "",
        automation_id: str = "",
        children: list | None = None,
        process_id: int | None = None,
        control_type: str = "TextControl",
        exists: bool = True,
    ) -> None:
        self.Name = name
        self.AutomationId = automation_id
        self.ProcessId = process_id
        self.ControlTypeName = control_type
        self._children = children or []
        self._exists = exists

    def GetChildren(self) -> list:
        return list(self._children)

    def Exists(self, timeout: float = 0) -> bool:
        return self._exists

    def ListControl(self, AutomationId: str | None = None, **_kwargs):
        for child in self._children:
            if child.AutomationId == AutomationId:
                return child
        return _FakeControl(exists=False)


class _FakeAuto:
    def __init__(self, windows: list) -> None:
        self._root = _FakeControl(children=windows)

    def GetRootControl(self) -> _FakeControl:
        return self._root


def test_detect_active_phone_call_returns_none_without_marker() -> None:
    history = _FakeControl(automation_id="CallHistory", name="Недавние вызовы")
    main = _FakeControl(name="Связь с телефоном", process_id=15524, children=[history])
    auto = _FakeAuto([main])
    assert lt.detect_active_phone_call(auto) is None


def test_detect_active_phone_call_uses_history_fallback() -> None:
    item = _FakeControl(
        name="Людмила Любимая, Исходящий, \u200e29\u200e.\u200e12\u200e.\u200e2026 в \u200e19\u200e:\u200e08",
        control_type="ListItemControl",
    )
    history = _FakeControl(
        automation_id="CallHistory",
        name="Недавние вызовы",
        children=[_FakeControl(children=[item])],
    )
    hangup = _FakeControl(name="Завершить вызов", automation_id="HangUpButton")
    main = _FakeControl(
        name="Связь с телефоном", process_id=15524, children=[history, hangup]
    )
    auto = _FakeAuto([main])
    info = lt.detect_active_phone_call(auto, now=datetime(2026, 12, 29, 19, 30))
    assert info == lt.CallInfo(direction="outgoing", contact="Людмила Любимая")


def _run_watcher_sequence(monkeypatch, sequence: list, expected: int) -> list:
    stop = threading.Event()
    events: list = []
    watcher = lt.PhoneLinkWatcher(events.append, stop)
    watcher.POLL_INTERVAL_S = 0.02
    iterator = iter(sequence)

    def fake_detect(_auto, **_kwargs):
        return next(iterator, None)

    monkeypatch.setattr(lt, "detect_active_phone_call", fake_detect)
    watcher.start()
    deadline = time.monotonic() + 8
    while len(events) < expected and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    watcher.join(timeout=2)
    assert not watcher._thread.is_alive()
    return events


def test_phone_link_watcher_emits_call_and_end(monkeypatch) -> None:
    # Note: uiautomation cannot be imported in the pytest main thread here
    # (soundcard initializes COM as MTA first); the watcher imports it in its
    # own background thread, where COM initialization succeeds.
    info = lt.CallInfo(direction="incoming", contact="Людмила")
    events = _run_watcher_sequence(monkeypatch, [info, info, None, None], 2)
    assert events == [info, None]


def test_phone_link_watcher_debounces_single_empty_poll(monkeypatch) -> None:
    info = lt.CallInfo(direction="outgoing", contact="Мама")
    # A single failed/empty UIA poll must not end the call; two do.
    events = _run_watcher_sequence(
        monkeypatch, [info, None, info, None, None], expected=2
    )
    assert events == [info, None]


def test_phone_link_watcher_merges_late_call_details(monkeypatch) -> None:
    first = lt.CallInfo(direction="outgoing", contact=None)
    detailed = lt.CallInfo(direction=None, contact="Людмила")
    merged = lt.CallInfo(direction="outgoing", contact="Людмила")
    events = _run_watcher_sequence(
        monkeypatch, [first, detailed, merged, None, None], expected=3
    )
    assert events == [first, merged, None]


def test_detect_active_phone_call_walks_deep_wide_tree() -> None:
    # Production Phone Link trees have ~1000 controls and depth 12+; the
    # previous depth 10 / 600 controls limits cut off the active-call view.
    leaf = _FakeControl(name="Завершить вызов", automation_id="EndCallButton")
    filler = [_FakeControl(name=f"filler {i}") for i in range(60)]
    node = _FakeControl(name="level 0", children=filler + [leaf])
    for level in range(1, 13):
        fillers = [_FakeControl(name=f"filler {level}-{i}") for i in range(60)]
        node = _FakeControl(name=f"level {level}", children=fillers + [node])
    main = _FakeControl(name="Связь с телефоном", process_id=15524, children=[node])
    assert lt.detect_active_phone_call(_FakeAuto([main])) is not None


def test_detect_active_phone_call_skips_stale_history_entry() -> None:
    item = _FakeControl(
        name="Людмила Любимая, Исходящий, "
        "\u200e29\u200e.\u200e12\u200e.\u200e2026 в \u200e19\u200e:\u200e08",
        control_type="ListItemControl",
    )
    history = _FakeControl(
        automation_id="CallHistory",
        name="Недавние вызовы",
        children=[_FakeControl(children=[item])],
    )
    marker = _FakeControl(name="", automation_id="CallingViewMainGrid")
    main = _FakeControl(
        name="Связь с телефоном",
        process_id=15524,
        children=[history, marker],
    )
    auto = _FakeAuto([main])
    fresh = lt.detect_active_phone_call(auto, now=datetime(2026, 12, 29, 19, 30))
    assert fresh == lt.CallInfo(direction="outgoing", contact="Людмила Любимая")
    stale = lt.detect_active_phone_call(auto, now=datetime(2026, 12, 30, 14, 0))
    assert stale == lt.CallInfo()


def test_detect_active_phone_call_prefers_explicit_contact_cue() -> None:
    contact = _FakeControl(name="Людмила", automation_id="CallerName")
    marker = _FakeControl(name="", automation_id="CallingViewMainGrid")
    title = _FakeControl(name="Вызов", automation_id="CallingScreen")
    main = _FakeControl(
        name="Связь с телефоном",
        process_id=15524,
        children=[contact, marker, title],
    )
    diagnostics: dict = {}
    info = lt.detect_active_phone_call(_FakeAuto([main]), diagnostics=diagnostics)
    assert info == lt.CallInfo(contact="Людмила")
    assert diagnostics["marker"] == "id:callingviewmaingrid"
    assert diagnostics["controls"] >= 4


def test_history_date_parsing_and_freshness() -> None:
    name = (
        "Людмила Любимая, Исходящий, "
        "\u200e29\u200e.\u200e12\u200e.\u200e2026 в \u200e19\u200e:\u200e08"
    )
    assert lt.parse_history_datetime(name) == datetime(2026, 12, 29, 19, 8)
    assert lt.parse_history_datetime("Мама, Входящий, вчера") is None
    assert lt.history_entry_is_fresh(name, datetime(2026, 12, 29, 19, 30))
    assert not lt.history_entry_is_fresh(name, datetime(2026, 12, 30, 14, 0))
    assert lt.history_entry_is_fresh("без даты", datetime(2026, 12, 30, 14, 0))


def test_parse_call_filename_roundtrip() -> None:
    started, info = lt.parse_call_filename(
        Path("call_2026-12-29_190800_исходящий_Людмила_Любимая.mp3")
    )
    assert started == datetime(2026, 12, 29, 19, 8)
    assert info == lt.CallInfo(direction="outgoing", contact="Людмила Любимая")
    started, info = lt.parse_call_filename(
        Path("call_2026-12-29_190800_входящий_Мама_2.md")
    )
    assert info == lt.CallInfo(direction="incoming", contact="Мама")
    started, info = lt.parse_call_filename(Path("call_2026-12-29_190800.mp3"))
    assert info == lt.CallInfo()
    assert lt.parse_call_filename(Path("call_test.wav")) is None
    assert lt.parse_call_filename(Path("call_2026-13-40_190800.mp3")) is None


def test_merge_call_info_fills_missing_fields() -> None:
    old = lt.CallInfo(direction="outgoing", contact=None)
    new = lt.CallInfo(direction=None, contact="Людмила")
    assert lt.merge_call_info(old, new) == lt.CallInfo(
        direction="outgoing", contact="Людмила"
    )
    assert lt.merge_call_info(old, None) is None
    assert lt.merge_call_info(None, new) == new


# ---------------------------------------------------------------------------
# Echo suppression and call recording
# ---------------------------------------------------------------------------


def test_passthrough_suppressor_returns_near_unchanged() -> None:
    near = np.ones(5, dtype=np.float32)
    out = lt.PassthroughSuppressor().process(near, np.zeros(5))
    assert np.array_equal(out, near)


def test_echo_suppressor_preserves_shape_dtype_and_length() -> None:
    suppressor = lt.EchoSuppressor()
    near = np.linspace(-0.5, 0.5, 4800).astype(np.float32)
    far = np.linspace(0.5, -0.5, 4800).astype(np.float32)
    out = suppressor.process(near, far)
    assert out.shape == near.shape
    assert out.dtype == np.float32
    out_short = suppressor.process(near, far[:2400])
    assert out_short.shape == near.shape
    out_odd = suppressor.process(near[:1000], far)
    assert out_odd.shape == (1000,)


def test_echo_suppressor_attenuates_synthetic_echo() -> None:
    suppressor = lt.EchoSuppressor()
    rng = np.random.default_rng(3)
    rate = lt.SRC_RATE
    n = rate * 4
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    near = np.zeros(n, dtype=np.float32)
    delay = 4800  # 100 ms
    near[delay:] = far[:-delay] * 0.5
    chunks = []
    for start in range(0, n, 4800):
        chunks.append(
            suppressor.process(near[start : start + 4800], far[start : start + 4800])
        )
    out = np.concatenate(chunks)
    before = lt.db_of(near[rate : rate * 2])
    after = lt.db_of(out[rate : rate * 2])
    assert after < before - 6


def _decode_mp3(path: Path) -> tuple[np.ndarray, int, int]:
    """Decode an MP3 file into a float32 [channels, samples] array."""
    chunks: list[np.ndarray] = []
    rate = 0
    channels = 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.rate
        channels = stream.channels
        for frame in container.decode(stream):
            chunks.append(frame.to_ndarray())
    assert chunks, f"no audio frames decoded from {path}"
    return np.concatenate(chunks, axis=1), rate, channels


def test_call_recorder_writes_stereo_mp3(tmp_path: Path) -> None:
    recorder = lt.CallRecorder(tmp_path, UIStub())
    path = recorder.start(
        lt.CallInfo(direction="incoming", contact="Людмила"),
        datetime(2026, 12, 29, 18, 0, 0),
    )
    assert path is not None
    assert path.suffix == ".mp3"
    assert recorder.active
    assert "входящий" in path.name
    assert "Людмила" in path.name
    recorder.write(np.full(4800, 0.25), np.full(4800, -0.25))
    stopped = recorder.stop()
    assert stopped == path
    assert not recorder.active
    data, rate, channels = _decode_mp3(path)
    assert channels == 2
    assert rate == lt.SRC_RATE
    assert abs(data.shape[1] - 4800) <= 64
    # Lossy MP3: check sign, channel separation and approximate level.
    mid = data[:, 200:3000]
    assert mid[0].mean() > 0.15
    assert mid[1].mean() < -0.15
    assert np.corrcoef(mid[0], mid[1])[0, 1] < -0.95


def test_call_recorder_renames_file_when_info_arrives_mid_call(tmp_path: Path) -> None:
    recorder = lt.CallRecorder(tmp_path, UIStub())
    started = datetime(2026, 12, 29, 18, 0, 0)
    path = recorder.start(None, started)
    assert path is not None
    assert path.name == "call_2026-12-29_180000.mp3"
    recorder.write(np.zeros(4800, dtype=np.float32), np.zeros(4800, dtype=np.float32))
    recorder.update_info(lt.CallInfo(direction="outgoing", contact="Мама"))
    stopped = recorder.stop()
    assert stopped is not None
    assert stopped != path
    assert not path.exists()
    assert stopped.name == "call_2026-12-29_180000_исходящий_Мама.mp3"
    assert stopped.exists()


def test_call_recorder_avoids_overwriting_existing_file(tmp_path: Path) -> None:
    started = datetime(2026, 12, 29, 18, 0, 0)
    first = lt.CallRecorder(tmp_path, UIStub()).start(None, started)
    second = lt.CallRecorder(tmp_path, UIStub()).start(None, started)
    assert first is not None and second is not None
    assert first != second
    assert first.suffix == second.suffix == ".mp3"
    assert first.exists()
    assert second.exists()


class _FakeMic:
    """Deterministic microphone double for RecordingController tests."""

    def __init__(self, chunk: np.ndarray | None = None, error: str | None = None):
        self.chunk = chunk
        self.error = error
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop_capture(self) -> None:
        self.stopped = True

    def latest(self) -> np.ndarray | None:
        return self.chunk


def _make_controller(
    tmp_path: Path,
    ui: UIStub,
    mic: _FakeMic,
    user_audio: list,
    active_changes: list,
) -> lt.RecordingController:
    recorder = lt.CallRecorder(tmp_path, ui)
    return lt.RecordingController(
        recorder,
        ui,
        user_audio_callback=user_audio.append,
        active_callback=active_changes.append,
        suppressor_factory=lt.PassthroughSuppressor,
        mic_factory=lambda: mic,
    )


def test_recording_controller_auto_call_starts_and_stops(tmp_path: Path) -> None:
    ui = UIStub()
    user_audio: list[bytes] = []
    active_changes: list[bool] = []
    mic = _FakeMic(chunk=np.full(4800, 0.2, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, user_audio, active_changes)

    controller.on_tick(np.zeros(4800))  # no call yet: nothing happens
    assert not controller.recording
    assert active_changes == []

    controller.set_auto_call(lt.CallInfo(direction="outgoing", contact="Людмила"))
    controller.on_tick(np.full(4800, 0.1))
    assert controller.recording
    assert mic.started
    assert active_changes == [True]
    assert controller.recorder.path is not None

    controller.on_tick(np.full(4800, 0.1))
    assert user_audio  # mic audio was downsampled and delivered for user STT

    controller.clear_auto_call()
    controller.on_tick(np.zeros(4800))
    assert not controller.recording
    assert mic.stopped
    assert active_changes == [True, False]


def test_recording_controller_manual_toggle(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])

    controller.toggle_manual()
    assert not controller.recording  # starts on the next audio tick
    controller.on_tick(np.zeros(4800))
    assert controller.recording

    controller.toggle_manual()
    controller.on_tick(np.zeros(4800))
    assert not controller.recording


def test_recording_controller_manual_stop_suppresses_auto_call(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])

    controller.set_auto_call(lt.CallInfo(direction="incoming"))
    controller.on_tick(np.zeros(4800))
    assert controller.recording

    controller.toggle_manual()  # user stops the auto-started recording
    controller.on_tick(np.zeros(4800))
    assert not controller.recording

    controller.toggle_manual()  # user starts it again manually
    controller.on_tick(np.zeros(4800))
    assert controller.recording


def test_recording_controller_records_without_microphone(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=None, error="no device")
    controller = _make_controller(tmp_path, ui, mic, [], [])

    controller.set_auto_call(lt.CallInfo())
    controller.on_tick(np.full(4800, 0.1))
    assert controller.recording  # caller channel is still recorded
    assert any(
        kind == "warn" and "Микрофон недоступен" in msg for kind, msg in ui.statuses
    )
    controller.shutdown()
    assert not controller.recording


def test_recording_controller_shutdown_stops_active_recording(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    controller.set_auto_call(lt.CallInfo())
    controller.on_tick(np.zeros(4800))
    assert controller.recording
    controller.shutdown()
    assert not controller.recording
    assert not controller.recorder.active
    assert any(active is False for active, _ in ui.recordings)


def test_recording_controller_manual_stop_ends_vad_session(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    controller.toggle_manual()  # user stops the VAD-started recording
    controller.on_tick(quiet)
    assert not controller.recording
    assert any(active is False for active, _ in ui.recordings)


def test_recording_controller_vad_rearms_after_quiet(
    tmp_path: Path, monkeypatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(lt.time, "monotonic", clock.monotonic)
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    controller.toggle_manual()
    controller.on_tick(quiet)
    assert not controller.recording

    # Loud audio right after stopping must not restart VAD.
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert not controller.recording

    controller.on_tick(quiet)  # starts the quiet window
    clock.now += lt.VAD_REARM_SECONDS - 0.5
    controller.on_tick(quiet)
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert not controller.recording  # still blocked; loud resets the quiet timer

    controller.on_tick(quiet)  # starts a new quiet window
    clock.now += lt.VAD_REARM_SECONDS + 0.5
    controller.on_tick(quiet)  # re-arms VAD
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    controller.shutdown()


def test_recording_controller_clear_auto_call_stops_vad_session(
    tmp_path: Path, monkeypatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(lt.time, "monotonic", clock.monotonic)
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    controller.set_auto_call(lt.CallInfo(direction="incoming", contact="Людмила"))
    controller.on_tick(loud)
    assert controller.recording
    controller.clear_auto_call()
    controller.on_tick(quiet)
    assert not controller.recording
    # The old call audio must not immediately start a new session.
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert not controller.recording
    controller.shutdown()


def test_recording_controller_pause_stops_session_and_resume_restarts(
    tmp_path: Path,
) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    first_path = controller.recorder.path
    controller.on_capture_paused()
    assert not controller.recording
    assert controller.recorder.path is not None
    assert controller.recorder.path.exists()
    assert any(active is False for active, _ in ui.recordings)

    # After resume (no audio yet) nothing is recording; new speech starts a
    # fresh session.
    assert not controller.recording
    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    assert controller.recorder.path != first_path
    controller.on_tick(quiet)
    controller.shutdown()


def test_recording_controller_set_auto_call_details_updates_recorder(
    tmp_path: Path,
) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    controller.set_auto_call(lt.CallInfo(direction="outgoing"))
    controller.on_tick(np.zeros(4800))
    assert controller.recording
    controller.set_auto_call(lt.CallInfo(contact="Людмила"))
    assert controller.recorder.info == lt.CallInfo(
        direction="outgoing", contact="Людмила"
    )
    controller.clear_auto_call()
    controller.on_tick(np.zeros(4800))
    assert not controller.recording
    path = controller.recorder.path
    assert path is not None
    assert "исходящий" in path.name
    assert "Людмила" in path.name
    assert path.exists()


# ---------------------------------------------------------------------------
# User speech in transcripts and user-side Deepgram stream
# ---------------------------------------------------------------------------


def test_transcript_writer_records_direction_contact_and_user(tmp_path: Path) -> None:
    ui = UIStub()
    settings = lt.Settings(
        provider="openrouter", openrouter_model="openai/gpt-4o", openrouter_key="rk"
    )
    writer = lt.TranscriptWriter(tmp_path, settings, ui)
    writer.start_new_call(lt.CallInfo(direction="incoming", contact="Людмила Любимая"))
    writer.write_pair("Hello", "Привет")
    writer.write_user("Привет, это я")
    content = writer.path.read_text(encoding="utf-8")
    assert "Направление: Входящий" in content
    assert "Контакт: Людмила Любимая" in content
    assert "OpenRouter (openai/gpt-4o)" in content
    assert "Вы: Привет, это я" in content


def test_transcript_writer_start_new_call_creates_fresh_file(tmp_path: Path) -> None:
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), UIStub())
    writer.write_pair("Hello", "Привет")
    first_path = writer.path
    writer.start_new_call(lt.CallInfo(direction="outgoing", contact="Мама"))
    assert writer.path is None
    writer.write_pair("Hi again", "Привет снова")
    assert writer.path is not None
    assert writer.path != first_path
    assert "исходящий" in writer.path.name
    assert "Мама" in writer.path.name


def test_transcript_writer_update_call_info_renames_and_keeps_body(
    tmp_path: Path,
) -> None:
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), UIStub())
    writer.write_pair("Hello", "Привет")
    old_path = writer.path
    assert old_path is not None
    writer.update_call_info(lt.CallInfo(direction="incoming", contact="Людмила"))
    new_path = writer.path
    assert new_path is not None
    assert new_path != old_path
    assert not old_path.exists()
    assert "входящий" in new_path.name
    assert "Людмила" in new_path.name
    content = new_path.read_text(encoding="utf-8")
    assert "- Направление: Входящий" in content
    assert "- Контакт: Людмила" in content
    assert "Привет" in content
    assert "EN: Hello" in content
    writer.write_pair("Bye", "Пока")
    assert "Пока" in new_path.read_text(encoding="utf-8")


def test_transcript_writer_late_translation_goes_to_original_call(
    tmp_path: Path,
) -> None:
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), UIStub())
    writer.write_pair("Hello", "Привет")
    first_path = writer.path
    assert first_path is not None
    # The call ends and a new call starts before a late translation arrives.
    writer.start_new_call(lt.CallInfo(direction="outgoing", contact="Мама"))
    assert writer.path is None
    writer.write_pair("Late line", "Поздняя строка", path=first_path)
    assert writer.path is None  # no stray transcript for the new call
    assert "Поздняя строка" in first_path.read_text(encoding="utf-8")


def test_transcript_writer_late_translation_follows_rename(tmp_path: Path) -> None:
    writer = lt.TranscriptWriter(tmp_path, lt.Settings(), UIStub())
    writer.write_pair("Hello", "Привет")
    old_path = writer.path
    assert old_path is not None
    writer.write_pair("Bye", "Пока")
    # Rename happens after the segment was queued with the old path.
    writer.update_call_info(lt.CallInfo(direction="incoming", contact="Людмила"))
    renamed = writer.path
    assert renamed is not None
    writer.write_pair("Thanks", "Спасибо", path=old_path)
    assert not old_path.exists()
    assert "Спасибо" in renamed.read_text(encoding="utf-8")


def test_deepgram_user_side_params_and_messages() -> None:
    stream = lt.DeepgramStream(
        lt.Settings(),
        UIStub(),
        on_final=lambda _t: None,
        language="multi",
        side="user",
    )
    assert "language=multi" in stream._params()
    assert stream._prefix == "Deepgram (микрофон)"
    assert "Пауза" in stream._pause_message
    assert "(микрофон)" in stream._pause_message


def test_deepgram_user_side_interim_routes_to_user_sink() -> None:
    ui = UIStub()
    user_interims: list[str] = []
    stream = lt.DeepgramStream(
        lt.Settings(),
        ui,
        on_final=lambda _t: None,
        side="user",
        on_interim=user_interims.append,
    )
    stream._emit_interim("тест")
    assert user_interims == ["тест"]
    assert ui.interims == []


def test_deepgram_caller_side_interim_goes_to_caller_sink() -> None:
    ui = UIStub()
    stream = lt.DeepgramStream(lt.Settings(), ui, on_final=lambda _t: None)
    stream._emit_interim("hello")
    assert ui.interims == ["hello"]


# ---------------------------------------------------------------------------
# Recording directory resolution
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Automatic call sessions: VAD start, pre-roll, idle auto-stop
# ---------------------------------------------------------------------------


class _FakeClock:
    """Deterministic time source for RecordingController tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now


def test_peak_db_of_silence_and_signal() -> None:
    assert lt.peak_db_of(np.zeros(4, dtype=np.float32)) == -180.0
    assert lt.peak_db_of(np.empty(0, dtype=np.float32)) == -180.0
    assert (
        abs(lt.peak_db_of(np.full(4, 0.5, dtype=np.float32)) - 20 * np.log10(0.5))
        < 1e-6
    )


def test_mic_capture_thread_join_works_after_stop() -> None:
    # Regression: MicCaptureThread used to shadow threading.Thread._stop with
    # an Event, so join() raised "TypeError: 'Event' object is not callable".
    thread = lt.MicCaptureThread()
    thread.start()
    thread.stop_capture()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_winmm_device_id_matches_substring(monkeypatch) -> None:
    monkeypatch.setattr(
        lt,
        "list_winmm_microphones",
        lambda: ["Microphone (2- USB 2.0 Camera)", "C-Media USB Audio Device"],
    )
    assert lt._winmm_device_id("") == 0xFFFFFFFF  # WAVE_MAPPER
    assert lt._winmm_device_id("USB 2.0 Camera") == 0
    assert lt._winmm_device_id("c-media") == 1
    with pytest.raises(RuntimeError):
        lt._winmm_device_id("Nonexistent Mic")


def test_session_starts_on_speech_and_keeps_preroll(tmp_path: Path) -> None:
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, [], [])
    quiet = np.zeros(4800, dtype=np.float32)
    loud = np.full(4800, 0.3, dtype=np.float32)  # ~ -10.5 dB peak

    controller.on_tick(quiet)
    controller.on_tick(quiet)
    assert not controller.recording  # silence does not start a session

    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording  # confirmed speech starts the session
    assert ui.recordings and ui.recordings[-1][0] is True

    controller.shutdown()
    path = controller.recorder.path
    assert path is not None
    assert path.suffix == ".mp3"
    data, _rate, _channels = _decode_mp3(path)
    # 2 quiet + SPEECH_START_CHUNKS loud chunks were buffered as pre-roll.
    expected = (2 + lt.SPEECH_START_CHUNKS) * 4800
    assert data.shape[1] >= expected - 128


def test_session_idle_mode_sends_no_audio_to_streams(tmp_path: Path) -> None:
    ui = UIStub()
    user_audio: list[bytes] = []
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = _make_controller(tmp_path, ui, mic, user_audio, [])
    controller.on_tick(np.zeros(4800, dtype=np.float32))
    assert user_audio == []  # idle: the mic is not opened at all
    assert not mic.started


def test_session_auto_stops_after_idle_timeout(tmp_path: Path, monkeypatch) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(lt.time, "monotonic", clock.monotonic)
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = lt.RecordingController(
        lt.CallRecorder(tmp_path, ui),
        ui,
        suppressor_factory=lt.PassthroughSuppressor,
        mic_factory=lambda: mic,
    )
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)

    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording

    clock.now += 30
    controller.on_tick(quiet)  # 30 s of silence: countdown, no stop yet
    assert controller.recording
    assert any("автостоп" in message for _, message in ui.statuses)

    clock.now += lt.DEFAULT_IDLE_STOP_SECONDS + 1
    controller.on_tick(quiet)  # over the limit: the session stops
    assert not controller.recording
    assert any("Автостоп" in message for _, message in ui.statuses)
    assert any(active is False for active, _ in ui.recordings)


def test_session_restarts_after_idle_stop_on_new_speech(
    tmp_path: Path, monkeypatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(lt.time, "monotonic", clock.monotonic)
    ui = UIStub()
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))
    controller = lt.RecordingController(
        lt.CallRecorder(tmp_path, ui),
        ui,
        suppressor_factory=lt.PassthroughSuppressor,
        mic_factory=lambda: mic,
    )
    loud = np.full(4800, 0.3, dtype=np.float32)
    quiet = np.zeros(4800, dtype=np.float32)

    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording
    first_path = controller.recorder.path

    clock.now += lt.DEFAULT_IDLE_STOP_SECONDS + 1
    controller.on_tick(quiet)
    assert not controller.recording  # idle stop

    for _ in range(lt.SPEECH_START_CHUNKS):
        controller.on_tick(loud)
    assert controller.recording  # new speech -> new session
    assert controller.recorder.path is not None
    assert controller.recorder.path != first_path
    controller.shutdown()


def test_recording_controller_passes_mic_device(tmp_path: Path) -> None:
    ui = UIStub()
    made: list[str | None] = []
    mic = _FakeMic(chunk=np.zeros(4800, dtype=np.float32))

    def factory() -> _FakeMic:
        made.append(controller.mic_device)
        return mic

    controller = lt.RecordingController(
        lt.CallRecorder(tmp_path, ui),
        ui,
        suppressor_factory=lt.PassthroughSuppressor,
        mic_factory=factory,
        mic_device="USB 2.0 Camera",
    )
    controller.toggle_manual()
    controller.on_tick(np.zeros(4800, dtype=np.float32))
    assert made == ["USB 2.0 Camera"]


# ---------------------------------------------------------------------------
# StreamRunner: lazy start/stop of Deepgram streams
# ---------------------------------------------------------------------------


def test_stream_runner_start_stop_and_restart() -> None:
    async def scenario() -> list[bool]:
        starts: list[bool] = []

        async def factory() -> None:
            starts.append(True)
            while True:
                item = await runner.queue.get()
                if item is None:  # EOF sentinel
                    return

        runner = lt.StreamRunner("test-stt", factory)
        runner.queue.put_nowait(b"stale chunk")
        runner.start()
        runner.start()  # second call while running: no new task
        await asyncio.sleep(0.05)
        assert len(starts) == 1

        runner.request_stop()
        await runner.wait(timeout=2.0)
        assert runner.task.done()
        assert runner.queue.empty()  # stale chunk was dropped on start

        runner.queue.put_nowait(b"stale 2")
        runner.start()  # restart after completion
        await asyncio.sleep(0.05)
        assert len(starts) == 2
        runner.request_stop()
        await runner.wait(timeout=2.0)
        return starts

    assert asyncio.run(scenario()) == [True, True]


def test_stream_runner_stop_without_start_is_noop() -> None:
    async def scenario() -> None:
        runner = lt.StreamRunner("idle-stt", lambda: None)
        runner.request_stop()  # no task yet: must not raise
        await runner.wait(timeout=0.1)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Model lists fetched from provider APIs
# ---------------------------------------------------------------------------


def _models_transport(
    openai_body: dict, openrouter_body: dict, deepgram_body: object
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == lt.OPENAI_MODELS_URL:
            return httpx.Response(200, json=openai_body)
        if url == lt.OPENROUTER_MODELS_URL:
            return httpx.Response(200, json=openrouter_body)
        if url == lt.DEEPGRAM_MODELS_URL:
            return httpx.Response(200, json=deepgram_body)
        raise AssertionError(f"unexpected url: {url}")

    return httpx.MockTransport(handler)


def test_fetch_openai_model_list_filters_non_chat_models() -> None:
    transport = _models_transport(
        {
            "data": [
                {"id": "gpt-6-luna"},
                {"id": "gpt-6.1-terra"},
                {"id": "whisper-1"},
                {"id": "text-embedding-3-large"},
                {"id": "gpt-4o-realtime"},
                {"id": "dall-e-3"},
            ]
        },
        {"data": []},
        [],
    )
    with httpx.Client(transport=transport) as client:
        models = lt.fetch_openai_model_list(client, "key")
    # sorted(): "-" (0x2D) sorts before "." (0x2E)
    assert models == ["gpt-6-luna", "gpt-6.1-terra"]


def test_fetch_openrouter_model_list_filters_chat_models() -> None:
    transport = _models_transport(
        {"data": []},
        {
            "data": [
                {
                    "id": "openai/gpt-4o",
                    "architecture": {"output_modalities": ["text"]},
                    "endpoints": ["/api/v1/chat/completions"],
                },
                {
                    "id": "openai/dall-e-3",
                    "architecture": {"output_modalities": ["image"]},
                    "endpoints": ["/api/v1/chat/completions"],
                },
                {
                    "id": "audio/voice-model",
                    "architecture": {"output_modalities": ["audio"]},
                    "endpoints": ["/api/v1/chat/completions"],
                },
            ]
        },
        [],
    )
    with httpx.Client(transport=transport) as client:
        models = lt.fetch_openrouter_model_list(client)
    assert models == ["openai/gpt-4o"]


def test_fetch_deepgram_model_list_keeps_streaming_stt() -> None:
    transport = _models_transport(
        {"data": []},
        {"data": []},
        [
            {"name": "nova-3", "canonical_name": "nova-3", "streaming": True},
            {"name": "batch-only", "canonical_name": "batch-only", "streaming": False},
        ],
    )
    with httpx.Client(transport=transport) as client:
        models = lt.fetch_deepgram_model_list(client, "dg-key")
    assert models == ["nova-3"]


def test_fetch_deepgram_model_list_sends_token_header() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == lt.DEEPGRAM_MODELS_URL:
            seen_headers.update({"auth": request.headers.get("authorization", "")})
            return httpx.Response(200, json=[])
        raise AssertionError("unexpected url")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        lt.fetch_deepgram_model_list(client, "secret-dg")
    assert seen_headers["auth"] == "Token secret-dg"


def test_fetch_model_lists_partial_success_reports_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == lt.OPENAI_MODELS_URL:
            return httpx.Response(401, json={"error": "bad key"})
        if url == lt.OPENROUTER_MODELS_URL:
            return httpx.Response(200, json={"data": []})
        raise AssertionError(f"unexpected url: {url}")

    settings = lt.Settings(openai_key="bad", deepgram_key="")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        updates, errors = lt.fetch_model_lists(settings, client)
    assert list(updates) == ["openrouter"]  # openai failed, deepgram skipped
    assert errors == ["OpenAI: HTTPStatusError"]


def test_model_cache_roundtrip(tmp_path: Path, monkeypatch) -> None:
    cache_path = tmp_path / ".model_cache.json"
    monkeypatch.setattr(lt, "MODEL_CACHE_PATH", cache_path)
    assert lt.load_model_cache() == {}
    lt.save_model_cache({"openai": ["gpt-6-luna"], "openrouter": ["openai/gpt-4o"]})
    assert lt.load_model_cache() == {
        "openai": ["gpt-6-luna"],
        "openrouter": ["openai/gpt-4o"],
    }


def test_refresh_model_lists_saves_cache(tmp_path: Path, monkeypatch) -> None:
    cache_path = tmp_path / ".model_cache.json"
    monkeypatch.setattr(lt, "MODEL_CACHE_PATH", cache_path)

    class _FakeClientCtx:
        def __enter__(self) -> object:
            return object()

        def __exit__(self, *exc: object) -> bool:
            return False

    monkeypatch.setattr(lt.httpx, "Client", lambda timeout=None: _FakeClientCtx())

    def fake_fetch(
        settings: lt.Settings, client: httpx.Client
    ) -> tuple[dict[str, list[str]], list[str]]:
        assert settings.openai_key == "k"
        return ({"openai": ["gpt-6-luna"]}, [])

    monkeypatch.setattr(lt, "fetch_model_lists", fake_fetch)
    updates, errors = lt.refresh_model_lists(lt.Settings(openai_key="k"))
    assert updates == {"openai": ["gpt-6-luna"]}
    assert errors == []
    assert lt.load_model_cache() == {"openai": ["gpt-6-luna"]}


# ---------------------------------------------------------------------------
# Guard: private call data must never be tracked by git
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# UI helpers: transcript parsing, call list, themes
# ---------------------------------------------------------------------------

_SAMPLE_TRANSCRIPT = """# Транскрипция звонка

- Начало разговора: 30.12.2026 14:11:25
- Направление: Входящий
- Контакт: Людмила Любимая
- Распознавание: Deepgram nova-3
- Перевод: OpenAI (gpt-6-luna)

- **14:12:01** Привет, как дела?
  - EN: Hello, how are you?
- **14:12:10** Здравствуйте, я вас слушаю
- **14:12:20** Вы: Добрый день, это Алекс
"""


def test_parse_transcript_text_reads_header_and_messages() -> None:
    parsed = lt.parse_transcript_text(_SAMPLE_TRANSCRIPT)
    assert parsed.started_at == datetime(2026, 12, 30, 14, 11, 25)
    assert parsed.info == lt.CallInfo(direction="incoming", contact="Людмила Любимая")
    assert [message.role for message in parsed.messages] == [
        "caller",
        "caller",
        "user",
    ]
    assert parsed.messages[0].text == "Привет, как дела?"
    assert parsed.messages[0].original == "Hello, how are you?"
    assert parsed.messages[0].time == "14:12:01"
    assert parsed.messages[1].text == "Здравствуйте, я вас слушаю"
    assert parsed.messages[1].original is None
    assert parsed.messages[2].text == "Добрый день, это Алекс"


def test_list_call_summaries_merges_transcripts_and_recordings(
    tmp_path: Path,
) -> None:
    transcripts = tmp_path / "transcripts"
    recordings = tmp_path / "recordings"
    transcripts.mkdir()
    recordings.mkdir()
    (transcripts / "call_2026-12-30_141125_входящий_Людмила.md").write_text(
        _SAMPLE_TRANSCRIPT, encoding="utf-8"
    )
    (recordings / "call_2026-12-30_141115_входящий_Людмила.mp3").write_bytes(b"fake")
    (recordings / "call_2026-12-29_180000.mp3").write_bytes(b"fake")
    (recordings / "call_test.wav").write_bytes(b"fake")
    calls = lt.list_call_summaries(transcripts, recordings)
    assert len(calls) == 2
    newest = calls[0]
    assert newest.title == "Людмила Любимая"
    assert newest.info == lt.CallInfo(direction="incoming", contact="Людмила Любимая")
    assert newest.started_at == datetime(2026, 12, 30, 14, 11, 25)
    assert newest.transcript_path is not None
    assert newest.recording_path is not None
    assert newest.recording_path.name == "call_2026-12-30_141115_входящий_Людмила.mp3"
    assert newest.message_count == 3
    assert newest.preview == "Вы: Добрый день, это Алекс"
    oldest = calls[1]
    assert oldest.transcript_path is None
    assert oldest.recording_path is not None
    assert oldest.recording_path.name == "call_2026-12-29_180000.mp3"
    assert oldest.preview == "Аудиозапись (MP3)"
    assert oldest.title == "Неизвестный контакт"


def test_theme_palettes_have_matching_keys_and_toggle() -> None:
    dark = lt.theme_palette("dark")
    light = lt.theme_palette("light")
    assert set(dark) == set(light)
    assert dark["bg"] != light["bg"]
    assert lt.toggle_theme("dark") == "light"
    assert lt.toggle_theme("light") == "dark"
    assert lt.theme_palette("unknown") == dark
    assert lt.theme_palette("dark") is not lt.theme_palette("dark")


def test_private_call_data_is_not_tracked_by_git() -> None:
    import subprocess as sp

    try:
        result = sp.run(
            ["git", "ls-files"],
            cwd=lt.PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, sp.SubprocessError):
        pytest.skip("git is not available in this environment")
    tracked = [line for line in result.stdout.splitlines() if line]
    forbidden = [
        path
        for path in tracked
        if path.startswith(("recordings/", "transcripts/", "logs/"))
        or path == ".env"
        or path.endswith((".wav", ".mp3"))
    ]
    assert not forbidden, f"private data tracked by git: {forbidden}"


def test_resolve_recording_dir_cli_env_and_default(tmp_path: Path) -> None:
    args = argparse.Namespace(recording_dir=None)
    assert (
        lt.resolve_recording_dir(args, lt.Settings())
        == lt.default_data_dir() / "recordings"
    )
    settings = lt.Settings(recording_dir="call_records")
    assert lt.resolve_recording_dir(args, settings) == lt.PROJECT_ROOT / "call_records"
    cli_args = argparse.Namespace(recording_dir=tmp_path / "cli_rec")
    assert lt.resolve_recording_dir(cli_args, lt.Settings()) == tmp_path / "cli_rec"


def test_migrate_legacy_data_moves_files(tmp_path: Path) -> None:
    old_root = tmp_path / "project"
    new_root = tmp_path / "documents" / "call-translator"
    for sub in ("recordings", "transcripts", "logs"):
        (old_root / sub).mkdir(parents=True)
        (old_root / sub / "call_2026-01-01_120000.wav").write_bytes(b"data")
    (old_root / "empty").mkdir()
    original_root = lt.PROJECT_ROOT
    lt.PROJECT_ROOT = old_root
    try:
        lt.migrate_legacy_data(new_root)
    finally:
        lt.PROJECT_ROOT = original_root
    assert (new_root / "recordings" / "call_2026-01-01_120000.wav").exists()
    assert (new_root / "transcripts" / "call_2026-01-01_120000.wav").exists()
    assert (new_root / "logs" / "call_2026-01-01_120000.wav").exists()
    assert not (old_root / "recordings" / "call_2026-01-01_120000.wav").exists()
    assert not (old_root / "recordings").exists()  # empty dir removed
    assert (old_root / "empty").exists()  # unknown dirs are not touched


def test_migrate_legacy_data_skips_existing(tmp_path: Path) -> None:
    old_root = tmp_path / "project"
    new_root = tmp_path / "documents" / "call-translator"
    (old_root / "recordings").mkdir(parents=True)
    (old_root / "recordings" / "call.wav").write_bytes(b"old")
    (new_root / "recordings").mkdir(parents=True)
    (new_root / "recordings" / "call.wav").write_bytes(b"new")
    original_root = lt.PROJECT_ROOT
    lt.PROJECT_ROOT = old_root
    try:
        lt.migrate_legacy_data(new_root)
    finally:
        lt.PROJECT_ROOT = original_root
    assert (new_root / "recordings" / "call.wav").read_bytes() == b"new"
    assert (old_root / "recordings" / "call.wav").exists()  # not overwritten
