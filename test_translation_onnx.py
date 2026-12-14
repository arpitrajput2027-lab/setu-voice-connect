import sys
import time
from pathlib import Path

MODEL_DIR = Path("models/indictrans2/hi-en").resolve()

sys.path.insert(0, str(MODEL_DIR))

from translate import IndicTransONNX

# Load model once
start = time.perf_counter()

model = IndicTransONNX(str(MODEL_DIR))

print(f"Model loaded in {time.perf_counter() - start:.3f}s")

# Interactive translation testing
while True:
    text = input("\nHindi text: ")

    if text.lower() == "exit":
        break

    if not text.strip():
        continue

    start = time.perf_counter()
    text = text.replace("\\n", " ").replace("\n", " ").strip()

    result = model.translate(
        text,
        src_lang="hin_Deva",
        tgt_lang="eng_Latn"
    )

    latency = time.perf_counter() - start

    print("Translation:", result)
    print(f"Latency: {latency:.3f}s")