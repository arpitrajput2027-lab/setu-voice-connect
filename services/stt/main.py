import time
import numpy as np

from fastapi import FastAPI, Request, HTTPException
from starlette.concurrency import run_in_threadpool

from services.stt.registry import get_provider

app = FastAPI(title="AI Voice Connect - STT")


@app.get("/health")
def health():
    return {
        "status": "running",
        "providers": [
            "whisper",
            "indic_transcribe"
        ]
    }

@app.post("/transcribe")
async def transcribe_audio(
    request: Request,
    language: str = "hi",
    provider: str = "whisper"
):
    raw_audio = await request.body()

    if not raw_audio or len(raw_audio) % 4 != 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid Float32 audio"
        )

    audio = np.frombuffer(
        raw_audio,
        dtype="<f4"
    ).copy()

    if not np.isfinite(audio).all():
        raise HTTPException(
            status_code=400,
            detail="Invalid audio samples"
        )

    try:
        model = await run_in_threadpool(
    get_provider,
    provider
)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    start = time.perf_counter()

    text, detected_language = await run_in_threadpool(
        model.transcribe,
        audio,
        language
    )

    elapsed = time.perf_counter() - start

    return {
        "text": text,
        "language": detected_language,
        "provider": provider,
        "latency_ms": round(elapsed * 1000, 2),
        "rtf": round(elapsed / (len(audio) / 16000), 3)
    }