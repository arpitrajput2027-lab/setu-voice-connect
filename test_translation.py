import time
from backend.translator import translate, load_model, DEVICE

print("Device:", DEVICE)

while True:
    language = input("\nSource language (hi/en): ").strip()

    if language not in ["hi", "en"]:
        break

    print("Loading model...")
    load_model(language)

    text = input("Enter text: ")

    start = time.perf_counter()
    result = translate(text, language)

    print("Translation:", result)
    print("Latency:", round(time.perf_counter() - start, 3), "sec")