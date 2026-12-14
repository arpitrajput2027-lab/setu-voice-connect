from fastapi import APIRouter, Depends, Response

from app.schemas.voice import VoiceRequest
from app.services.tts_service import TTSService
from app.services.audio_service import concatenate_audio_chunks
from app.core.dependencies import get_tts_service
from app.core.voice_registry import VOICE_METADATA
import logging
from fastapi import APIRouter, Depends, Response, HTTPException
from app.core.security import verify_api_key

from fastapi.responses import StreamingResponse
from app.services.audio_service import waveform_to_pcm

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/voice",
    tags=["Voice"]
)


@router.get("/languages")
def get_languages():
    return {
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "hi", "name": "Hindi"}
        ]
    }





@router.post(
    "",
    dependencies=[Depends(verify_api_key)],
    response_class=Response,
    responses={
        200: {
            "description": "Generated MP3 audio",
            "content": {
                "audio/mpeg": {
                    "schema": {
                        "type": "string",
                        "format": "binary",
                    }
                }
            },
        }
    },
)


def generate_voice(
    payload: VoiceRequest,
    service: TTSService = Depends(get_tts_service),
):
    try:
        chunks = service.synthesize_chunks(
            text=payload.text,
            language=payload.language,
            voice=payload.voice.value,
        )

        mp3_bytes = concatenate_audio_chunks(
            chunks=chunks,
            sample_rate=service.sample_rate,
            pause_ms=250,
        )

    except Exception as error:

        logger.exception(
            "Voice generation failed | Error type: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Voice generation failed",
        ) from error

    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition":
                'attachment; filename="voice.mp3"'
        },
    )




@router.get("/voices")
def get_voices():
    return {
        "voices": [
            {
                "id": voice.value,
                "name": metadata["name"],
                "gender": metadata["gender"],
            }
            for voice, metadata in VOICE_METADATA.items()
        ]
    }



@router.post(
    "/stream",
    dependencies=[Depends(verify_api_key)]
)
def stream_voice(
    payload: VoiceRequest,
    service: TTSService = Depends(get_tts_service),
):

    def audio_generator():

        chunks = service.synthesize_chunks(
            text=payload.text,
            language=payload.language,
            voice=payload.voice.value
        )

        for audio in chunks:

            pcm_bytes = waveform_to_pcm(audio)

            yield pcm_bytes

    return StreamingResponse(
        audio_generator(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(service.sample_rate),
            "X-Audio-Format": "pcm_s16le",
            "X-Channels": "1",
            "Cache-Control": "no-cache"
        }
    )
