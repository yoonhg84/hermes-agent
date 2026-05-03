#!/usr/bin/env python3
"""Standalone MeloTTS synthesis helper.

Runs in a separate Python environment so Hermes can use a dedicated MeloTTS
venv without forcing the main Hermes venv to install MeloTTS and its deps.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="MeloTTS synthesis helper")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--language", default="KR")
    parser.add_argument("--speaker", default="KR")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    from melo.api import TTS

    model = TTS(language=args.language, device=args.device)
    speaker_ids = model.hps.data.spk2id
    speaker = args.speaker if args.speaker in speaker_ids else next(iter(speaker_ids))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.tts_to_file(args.text, speaker_ids[speaker], str(out_path), speed=args.speed, quiet=True)
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
