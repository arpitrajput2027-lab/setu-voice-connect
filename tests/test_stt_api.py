import requests
import soundfile as sf

audio, sr = sf.read(
    "speech_1.wav",
    dtype="float32"
)

assert sr == 16000
assert audio.ndim == 1

response = requests.post(
    "http://127.0.0.1:8002/transcribe",
    params={
        "language": "hi",
        "provider": "whisper"
    },
    data=audio.astype("<f4").tobytes(),
    headers={
        "Content-Type": "application/octet-stream"
    },
    timeout=120
)

response.raise_for_status()
print(response.json())