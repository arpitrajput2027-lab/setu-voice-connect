import httpx

from backend.core.config import (
    TTS_URL,
    TTS_API_KEY
)


async def stream_speech(text, language, voice="satvik"):

    async with httpx.AsyncClient(timeout=120) as client:

        async with client.stream(
            "POST",
            f"{TTS_URL}/voice/stream",
            headers={
                "X-API-Key": TTS_API_KEY
            },
            json={
                "text": text,
                "language": language,
                "voice": voice
            }
        ) as response:

            response.raise_for_status()

            pending = b""

            async for chunk in response.aiter_bytes():

                pending += chunk

                size = len(pending) - len(pending) % 2

                if size:
                    yield pending[:size]
                    pending = pending[size:]

            if pending:
                raise ValueError("Incomplete PCM sample")