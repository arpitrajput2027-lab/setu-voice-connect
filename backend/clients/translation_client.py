import httpx
from backend.core.config import TRANSLATION_URL


async def translate_text(text, source, target):

    if source == target:
        return text

    async with httpx.AsyncClient(timeout=30) as client:

        response = await client.post(
            f"{TRANSLATION_URL}/translate",
            json={
                "text": text,
                "source": source,
                "target": target
            }
        )

        response.raise_for_status()

        return response.json()["translation"]