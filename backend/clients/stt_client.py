import httpx
import numpy as np

from backend.core.config import (
    STT_URL,
    STT_PROVIDER
)


async def transcribe_audio(
    audio: np.ndarray,
    language: str,
    provider: str = STT_PROVIDER
) -> tuple[str, str]:

    async with httpx.AsyncClient(
        timeout=120.0
    ) as client:

        response = await client.post(
            f"{STT_URL}/transcribe",
            params={
                "language": language,
                "provider": provider
            },
            content=audio.astype("<f4").tobytes(),
            headers={
                "Content-Type": "application/octet-stream"
            }
        )

        response.raise_for_status()

        result = response.json()

        return result["text"], result["language"]