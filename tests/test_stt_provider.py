import time
import soundfile as sf

from services.stt.registry import get_provider


audio, sr = sf.read(
    "speech_1.wav",
    dtype="float32"
)

assert sr == 16000
assert audio.ndim == 1

provider = get_provider("whisper")

start = time.perf_counter()

text, language = provider.transcribe(audio, "hi")

elapsed = time.perf_counter() - start

print("Provider: Whisper")
print("Text:", text)
print("Language:", language)
print(f"Latency: {elapsed:.3f}s")
print(f"RTF: {elapsed / (len(audio) / sr):.3f}")