"""Transcribe an audio file with faster-whisper and print timestamped segments."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe audio with faster-whisper")
    parser.add_argument("audio", type=Path, help="Path to the audio file")
    parser.add_argument(
        "--model", default="small.en", help="Whisper model name or local path"
    )
    parser.add_argument(
        "--language", default="en", help="Language code (e.g. en) or 'auto'"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="ctranslate2 compute type, e.g. int8, float16",
    )
    parser.add_argument("--beam-size", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.audio.exists():
        print(f"ERROR: audio file not found: {args.audio}", file=sys.stderr)
        return 1

    from faster_whisper import WhisperModel

    started = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    loaded = time.perf_counter()
    print(
        f"Model loaded in {loaded - started:.1f} s: {args.model} ({args.device}, {args.compute_type})"
    )

    language = None if args.language == "auto" else args.language
    segments, info = model.transcribe(
        str(args.audio),
        language=language,
        beam_size=args.beam_size,
        vad_filter=True,
    )
    print(
        f"Detected language: {info.language} (p={info.language_probability:.2f}), "
        f"duration: {info.duration:.1f} s"
    )
    print("-" * 60)
    for segment in segments:
        print(f"[{segment.start:5.2f} -> {segment.end:5.2f}] {segment.text.strip()}")
    print("-" * 60)
    print(f"Done in {time.perf_counter() - loaded:.1f} s (transcription only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
