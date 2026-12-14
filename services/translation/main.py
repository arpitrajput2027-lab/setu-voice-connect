
import sys
import time
from pathlib import Path
from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "models" / "indictrans2"

sys.path.insert(0, str(MODEL_ROOT / "hi-en"))

from translate import IndicTransONNX

app = FastAPI(title="AI Voice Connect - Translation")

print("Loading translation models...")

models = {
    "hi-en": IndicTransONNX(str(MODEL_ROOT / "hi-en")),
    "en-hi": IndicTransONNX(str(MODEL_ROOT / "en-hi"))
}

locks = {key: Lock() for key in models}

print("Both models ready!")

LANGUAGES = {
    "hi": "hin_Deva",
    "en": "eng_Latn"
}


class TranslationRequest(BaseModel):
    text: str
    source: Literal["hi", "en"]
    target: Literal["hi", "en"]


@app.get("/health")
def health():
    return {
        "status": "ready",
        "models": list(models.keys())
    }


@app.post("/translate")
def translate(request: TranslationRequest):

    start = time.perf_counter()

    text = request.text.replace("\\n", " ")
    text = text.replace("\n", " ").strip()

    if request.source == request.target or not text:
        result = text

    else:
        direction = f"{request.source}-{request.target}"

        with locks[direction]:
            result = models[direction].translate(
                text,
                src_lang=LANGUAGES[request.source],
                tgt_lang=LANGUAGES[request.target]
            )

    return {
        "original": request.text,
        "translation": result,
        "source": request.source,
        "target": request.target,
        "latency_ms": round(
            (time.perf_counter() - start) * 1000, 2
        )
    }
