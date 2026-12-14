from pathlib import Path
import numpy as np
import soundfile as sf

from pipeline_onnx import IndicTranscribeONNX

model = IndicTranscribeONNX(
    Path(__file__).resolve().parent,
    use_int8=True
)

audio, sr = sf.read(
    r"D:\ai-voice-connect\speech_1.wav",
    dtype="float32"
)

peak = np.max(np.abs(audio))

print("Original peak:", peak)

normalized = audio * (0.9 / max(peak, 1e-8))

sf.write(
    "normalized.wav",
    normalized,
    sr,
    subtype="FLOAT"
)

print("Normalized peak:", np.max(np.abs(normalized)))

print("Transcription:", model.transcribe(
    "normalized.wav",
    lang="hi"
))