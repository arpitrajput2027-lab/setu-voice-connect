from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.core.config import settings
from app.routes.voice import router as voice_router
from app.services.tts_service import TTSService
import logging


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    ),
    datefmt="%H:%M:%S",
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing TTS service...")

    service = TTSService(
        model_dir=settings.tts_model_dir,
        device=settings.tts_device
    )

    service.load_model()

    app.state.tts_service = service

    print(f"TTS model loaded on: {service.device}")

    try:
        yield
    finally:
        app.state.tts_service = None
        print("TTS service shutting down...")


app = FastAPI(
    title="Voice and Caption Service",
    description="AI-powered voice generation and caption generation API",
    version="0.1.0",
    lifespan=lifespan
)

app.include_router(voice_router)



@app.get("/health")
def health_check():

    return {"status": "ok"}
