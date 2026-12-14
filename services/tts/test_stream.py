
import httpx
import sounddevice as sd
from dotenv import dotenv_values
from time import perf_counter

config = dotenv_values(".env")

payload = {
    "text": "नमस्ते, आप कैसे हैं? आज मौसम बहुत अच्छा है। हम एक नया प्रोजेक्ट बना रहे हैं।",
    "language": "hi",
    "voice": "satvik"
}

start = perf_counter()
first_audio = True
total_bytes = 0

with httpx.stream(
    "POST",
    "http://127.0.0.1:8004/voice/stream",
    headers={"X-API-Key": config["API_KEY"]},
    json=payload,
    timeout=120.0
) as response:

    response.raise_for_status()

    sample_rate = int(response.headers["X-Sample-Rate"])

    with sd.RawOutputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    ) as player:

        pending = b""

        for chunk in response.iter_bytes():

            pending += chunk
            size = len(pending) - len(pending) % 2

            if not size:
                continue

            if first_audio:
                print(f"TTFA: {perf_counter() - start:.3f}s")
                first_audio = False

            player.write(pending[:size])
            total_bytes += size
            pending = pending[size:]

print(f"Total elapsed: {perf_counter() - start:.3f}s")
print(f"Audio duration: {total_bytes / (sample_rate * 2):.3f}s")
