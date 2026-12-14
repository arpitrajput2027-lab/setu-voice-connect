#!/usr/bin/env python3
"""Command-line audio transcription utility for Indic-Transcribe ONNX models.

Usage:
    python transcribe.py --audio audio.wav --lang hi [--mode native|mixed|romanised]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import soundfile as sf

from pipeline_onnx import IndicTranscribeONNX, LANGUAGES, MODES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("transcribe")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe speech audio using Indic-Transcribe ONNX."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to input audio file (WAV, FLAC, OGG)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="hi",
        choices=LANGUAGES,
        help="Target Indic language ISO code (default: hi)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="native",
        choices=list(MODES.keys()),
        help="Transcription mode: native script, mixed/ITN, or romanised (default: native)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to directory containing ONNX model files (default: current directory)",
    )
    args = parser.parse_args()

    if not args.audio.exists():
        logger.error("Audio file not found: %s", args.audio)
        sys.exit(1)

    info = sf.info(str(args.audio))
    duration_s = info.duration

    logger.info("Initializing ONNX Runtime engine from %s...", args.model_dir)
    pipeline = IndicTranscribeONNX(
    args.model_dir,
    use_int8=True,
    providers=["CPUExecutionProvider"]
)

    logger.info(
        "Transcribing '%s' [lang=%s, mode=%s, duration=%.2fs]...",
        args.audio.name,
        args.lang,
        args.mode,
        duration_s,
    )
    start_time = time.perf_counter()
    transcript = pipeline.transcribe(args.audio, lang=args.lang, mode=args.mode)
    elapsed = time.perf_counter() - start_time

    rtf = elapsed / duration_s if duration_s > 0 else 0.0

    print("")
    print("=" * 60)
    print(f"Language:        {args.lang}")
    print(f"Mode:            {args.mode}")
    print(f"Audio Duration:  {duration_s:.2f}s")
    print(f"Elapsed Time:    {elapsed:.2f}s (RTF: {rtf:.3f})")
    print("-" * 60)
    print(f"Transcription:   {transcript}")
    print("=" * 60)
    print("")


if __name__ == "__main__":
    main()
