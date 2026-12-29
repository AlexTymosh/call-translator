"""Test Deepgram streaming (WebSocket) by feeding a WAV file in real time.

Reads DEEPGRAM_API_KEY from .env, converts the 48 kHz stereo WAV to
16 kHz mono PCM, streams it to the Deepgram WebSocket at real-time pace
and prints interim/final transcripts with wall-clock timing, so the
end-to-end latency of the live pipeline can be estimated.

Usage:
    python scripts/deepgram_stream_test.py recordings/call_test.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEEPGRAM_WS = "wss://api.deepgram.com/v1/listen"

SRC_RATE = 48_000
OUT_RATE = 16_000
CHUNK_MS = 50  # audio chunk size sent per message


def load_env() -> dict[str, str]:
    """Load simple KEY=VALUE pairs from the project .env file."""
    env: dict[str, str] = {}
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip()
    return env


def wav_to_pcm16_mono_16k(path: Path) -> bytes:
    """Read a 48 kHz stereo 16-bit WAV and return 16 kHz mono PCM bytes."""
    with wave.open(str(path), "rb") as wav_file:
        rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        raw = wav_file.readframes(wav_file.getnframes())
    if rate != SRC_RATE:
        raise RuntimeError(f"Expected {SRC_RATE} Hz source, got {rate} Hz")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1)
    # Downsample 48000 -> 16000 by averaging groups of 3 samples.
    factor = SRC_RATE // OUT_RATE
    usable = (len(samples) // factor) * factor
    mono = samples[:usable].reshape(-1, factor).mean(axis=1)
    return np.clip(mono, -32768, 32767).astype("<i2").tobytes()


async def run(audio: Path, model: str) -> int:
    api_key = load_env().get("DEEPGRAM_API_KEY", "")
    if not api_key:
        print("ERROR: DEEPGRAM_API_KEY not found in .env", file=sys.stderr)
        return 1

    pcm = wav_to_pcm16_mono_16k(audio)
    bytes_per_chunk = OUT_RATE * CHUNK_MS // 1000 * 2  # 16-bit -> 2 bytes
    chunks = [pcm[i : i + bytes_per_chunk] for i in range(0, len(pcm), bytes_per_chunk)]
    print(
        f"Streaming {len(pcm) / 2 / OUT_RATE:.1f} s of audio as {len(chunks)} chunks ({CHUNK_MS} ms each)"
    )

    params = (
        f"?model={model}&language=en&punctuate=true&smart_format=true"
        f"&interim_results=true&endpointing=300&encoding=linear16"
        f"&sample_rate={OUT_RATE}&channels=1"
    )
    started = time.monotonic()
    async with websockets.connect(
        DEEPGRAM_WS + params,
        additional_headers={"Authorization": f"Token {api_key}"},
        max_size=2**22,
    ) as ws:
        # Receiver task: print every transcript message with elapsed time.
        async def receiver() -> None:
            try:
                async for message in ws:
                    data = json.loads(message)
                    msg_type = data.get("type")
                    elapsed = time.monotonic() - started
                    if msg_type == "Results":
                        alt = data["channel"]["alternatives"][0]
                        flag = "FINAL" if data.get("is_final") else "interim"
                        speech_end = data.get("from") or data.get(
                            "start", 0
                        ) + data.get("duration", 0)
                        latency = (
                            elapsed - float(speech_end)
                            if data.get("is_final")
                            else None
                        )
                        suffix = (
                            f"  (audio_end={speech_end:.2f}s, +{latency:.2f}s wall)"
                            if latency
                            else ""
                        )
                        print(
                            f"[{elapsed:6.2f}s] {flag:7s} {alt.get('transcript', '')!r}{suffix}"
                        )
                    elif msg_type == "Metadata":
                        print(
                            f"[{time.monotonic() - started:6.2f}s] metadata: model={data.get('model') or data.get('model_info', {}).get('name')}"
                        )
                    elif msg_type == "UtteranceEnd":
                        print(f"[{time.monotonic() - started:6.2f}s] UtteranceEnd")
                    elif msg_type == "Error":
                        print(f"[{time.monotonic() - started:6.2f}s] ERROR: {data}")
            except websockets.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receiver())

        # Sender: feed chunks at real-time pace.
        for chunk in chunks:
            await ws.send(chunk)
            await asyncio.sleep(CHUNK_MS / 1000)
        await ws.send(json.dumps({"type": "CloseStream"}))
        print(
            f"[{time.monotonic() - started:6.2f}s] CloseStream sent, waiting for remaining results..."
        )

        try:
            await asyncio.wait_for(recv_task, timeout=10)
        except TimeoutError:
            recv_task.cancel()
    print(
        f"Total wall time: {time.monotonic() - started:.2f} s (audio: {len(pcm) / 2 / OUT_RATE:.1f} s)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deepgram WebSocket streaming test")
    parser.add_argument("audio", type=Path, help="Path to 48 kHz WAV file")
    parser.add_argument("--model", default="nova-3", help="Deepgram model name")
    args = parser.parse_args()
    if not args.audio.exists():
        print(f"ERROR: audio file not found: {args.audio}", file=sys.stderr)
        return 1
    return asyncio.run(run(args.audio, args.model))


if __name__ == "__main__":
    raise SystemExit(main())
