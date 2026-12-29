"""Test Deepgram pre-recorded (batch) API on a WAV file.

Reads DEEPGRAM_API_KEY from .env, sends the audio file to the Deepgram
batch endpoint and prints the transcript with confidence info.
The API key is never printed.

Usage:
    python scripts/deepgram_test.py recordings/call_test.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Deepgram batch transcription test")
    parser.add_argument("audio", type=Path, help="Path to the audio file (WAV)")
    parser.add_argument("--model", default="nova-3", help="Deepgram model name")
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"ERROR: audio file not found: {args.audio}", file=sys.stderr)
        return 1

    api_key = load_env().get("DEEPGRAM_API_KEY", "")
    if not api_key:
        print("ERROR: DEEPGRAM_API_KEY not found in .env", file=sys.stderr)
        return 1

    params = {
        "model": args.model,
        "language": "en",
        "punctuate": "true",
        "smart_format": "true",
    }
    audio_bytes = args.audio.read_bytes()

    started = time.perf_counter()
    try:
        response = httpx.post(
            DEEPGRAM_URL,
            params=params,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "audio/wav",
            },
            content=audio_bytes,
            timeout=60.0,
        )
    except httpx.HTTPError as exc:
        print(f"ERROR: request failed: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    if response.status_code != 200:
        print(f"ERROR: HTTP {response.status_code}", file=sys.stderr)
        try:
            body = response.json()
            print(json.dumps(body, indent=2, ensure_ascii=False), file=sys.stderr)
        except ValueError:
            print(response.text[:500], file=sys.stderr)
        return 1

    data = response.json()
    print(f"HTTP 200 in {elapsed:.2f} s, audio {len(audio_bytes) / 1_048_576:.1f} MB")
    try:
        metadata = data.get("metadata", {})
        print(
            f"request_id: {metadata.get('request_id')}, duration: {metadata.get('duration')} s"
        )
        results = data["results"]
        alternatives = results["channels"][0]["alternatives"]
        for alt in alternatives:
            print("-" * 60)
            print(f"transcript: {alt.get('transcript', '')!r}")
            print(f"confidence: {alt.get('confidence')}")
            paragraphs = alt.get("paragraphs")
            if paragraphs:
                print("paragraphs:")
                for para in paragraphs.get("paragraphs", []):
                    for sent in para.get("sentences", []):
                        print(
                            f"  [{sent.get('start'):.2f} -> {sent.get('end'):.2f}] {sent.get('transcript')!r}"
                        )
    except (KeyError, TypeError, IndexError) as exc:
        print(f"ERROR: unexpected response shape: {exc}", file=sys.stderr)
        print(json.dumps(data, indent=2, ensure_ascii=False)[:2000], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
