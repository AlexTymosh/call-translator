"""Record system audio via WASAPI loopback and save it to a WAV file.

Usage examples:
    python scripts/loopback_test.py --list
    python scripts/loopback_test.py --seconds 15
    python scripts/loopback_test.py --seconds 15 --source "C-Media"
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundcard as sc

SAMPLE_RATE = 48_000
CHANNELS = 2
CHUNK_SECONDS = 1.0


def list_devices() -> None:
    """Print available speakers, loopback microphones and defaults."""
    default_speaker = sc.default_speaker()
    default_mic = sc.default_microphone()
    print(f"Default speaker: {default_speaker.name!r}")
    print(f"Default microphone: {default_mic.name!r}")
    print()
    print("Speakers:")
    for speaker in sc.all_speakers():
        marker = " (default)" if speaker.id == default_speaker.id else ""
        print(f"  - {speaker.name!r}{marker}")
    print()
    print("Loopback microphones (system audio capture):")
    for mic in sc.all_microphones(include_loopback=True):
        if mic.isloopback:
            print(f"  - {mic.name!r}")


def find_loopback_microphone(source: str | None) -> tuple[str, object]:
    """Return (device name, loopback microphone) for the requested source."""
    loopbacks = [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
    if not loopbacks:
        raise RuntimeError("No loopback microphones found")

    if source is None:
        speaker = sc.default_speaker()
        for mic in loopbacks:
            if mic.id == speaker.id:
                return mic.name, mic
        raise RuntimeError(
            f"Loopback microphone for default speaker {speaker.name!r} not found"
        )

    needle = source.lower()
    matches = [m for m in loopbacks if needle in m.name.lower()]
    if not matches:
        names = ", ".join(repr(m.name) for m in loopbacks)
        raise RuntimeError(f"No loopback device matches {source!r}. Available: {names}")
    return matches[0].name, matches[0]


def record(seconds: float, source: str | None, out_path: Path) -> None:
    """Record loopback audio for the given duration and write a WAV file."""
    name, mic = find_loopback_microphone(source)
    print(f"Recording {seconds:.0f} s from loopback device: {name!r}")
    print("Play some audio now (or take the call).")

    chunk_frames = int(SAMPLE_RATE * CHUNK_SECONDS)
    total_frames = int(SAMPLE_RATE * seconds)
    recorded = 0
    peak = 0.0
    sum_squares = 0.0
    sample_count = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)

        started = time.monotonic()
        with mic.recorder(samplerate=SAMPLE_RATE, channels=CHANNELS) as recorder:
            while recorded < total_frames:
                want = min(chunk_frames, total_frames - recorded)
                data = recorder.record(numframes=want)
                recorded += len(data)
                if len(data) == 0:
                    continue

                mono = data.mean(axis=1)
                peak = max(peak, float(np.max(np.abs(mono))))
                sum_squares += float(np.sum(np.square(mono, dtype=np.float64)))
                sample_count += len(mono)

                pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
                wav_file.writeframes(pcm16.tobytes())

                elapsed = time.monotonic() - started
                print(
                    f"  {min(recorded / SAMPLE_RATE, seconds):4.1f} / {seconds:.0f} s",
                    end="\r",
                )

    elapsed = time.monotonic() - started
    rms = math.sqrt(sum_squares / max(sample_count, 1))
    rms_db = 20 * math.log10(max(rms, 1e-9))
    peak_db = 20 * math.log10(max(peak, 1e-9))
    print()
    print(f"Saved: {out_path}")
    print(
        f"RMS level: {rms_db:.1f} dBFS, peak: {peak_db:.1f} dBFS, elapsed: {elapsed:.1f} s"
    )
    if rms_db < -60.0:
        print("Result: SILENCE (system audio was not captured)")
    else:
        print("Result: AUDIO CAPTURED")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WASAPI loopback recording test")
    parser.add_argument(
        "--list", action="store_true", help="List audio devices and exit"
    )
    parser.add_argument(
        "--seconds", type=float, default=15.0, help="Recording duration"
    )
    parser.add_argument(
        "--source", type=str, default=None, help="Substring of loopback device name"
    )
    parser.add_argument("--out", type=Path, default=None, help="Output WAV path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        list_devices()
        return 0

    out_path = args.out
    if out_path is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = (
            Path(__file__).resolve().parent.parent
            / "recordings"
            / f"loopback_{stamp}.wav"
        )
    try:
        record(args.seconds, args.source, out_path)
    except Exception as exc:  # noqa: BLE001 - CLI must show the real error to the user
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
