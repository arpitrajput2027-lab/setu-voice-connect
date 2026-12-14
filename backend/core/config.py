import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

TRANSLATION_URL = os.getenv(
    "TRANSLATION_URL",
    "http://127.0.0.1:8003"
)

TTS_URL = os.getenv(
    "TTS_URL",
    "http://127.0.0.1:8004"
)

TTS_API_KEY = os.getenv("TTS_API_KEY")

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000


STT_URL = os.getenv(
    "STT_URL", "http://127.0.0.1:8002"
)

STT_PROVIDER = os.getenv(
    "STT_PROVIDER", "whisper"
)