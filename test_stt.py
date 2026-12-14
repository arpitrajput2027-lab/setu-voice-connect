import sounddevice as sd
import time
from backend.stt import transcribe

SAMPLE_RATE = 16000
DURATION = 5

print("Speak now...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

print("Processing...")

start = time.perf_counter()

text, language = transcribe(audio.flatten())


latency = time.perf_counter() - start
rtf = latency / DURATION

print("Text:", text)
print("Language:", language)
print("Latency:", round(latency, 3), "sec")
print("RTF:", round(rtf, 3))