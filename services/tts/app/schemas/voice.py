
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.voice_registry import VoiceName


MAX_TEXT_LENGTH = 50000


class VoiceRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="Text to convert into speech",
    )

    language: Literal["en", "hi"]

    voice: VoiceName

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Text must not be empty")

        return value
