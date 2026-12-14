from fastapi import Request, HTTPException
from app.services.tts_service import TTSService


def get_tts_service(request: Request) -> TTSService:

    service = getattr(
        request.app.state,
        "tts_service",
        None
    )

    if service is None or not service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="TTS service is not available"
        )

    return service
