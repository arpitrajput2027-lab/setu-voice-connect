from pathlib import Path
from time import perf_counter

import soundfile as sf

from services.stt.registry import get_provider


ROOT = Path(__file__).resolve().parents[1]

audio, sr = sf.read(
    ROOT / "speech_1.wav",
    dtype="float32"
)

assert sr == 16000, "Expected 16 kHz audio"

if audio.ndim == 2:
    audio = audio.mean(axis=1)

duration = len(audio) / sr

# Model initialization benchmark
start = perf_counter()

model = get_provider("indic_transcribe")

print(
    f"Model loading: {perf_counter() - start:.3f}s"
)

# Repeated inference benchmark
for i in range(3):

    start = perf_counter()

    text, language = model.transcribe(
        audio,
        "hi"
    )

    elapsed = perf_counter() - start

    print(f"\nTest {i + 1}")
    print(f"Language: {language}")
    print(f"Audio duration: {duration:.3f}s")
    print(f"Transcription: {text}")
    print(f"Latency: {elapsed:.3f}s")
    print(f"RTF: {elapsed / duration:.3f}")