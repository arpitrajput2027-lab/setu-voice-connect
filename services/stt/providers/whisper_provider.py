from services.stt.providers.base import STTProvider
from backend.services.stt_service import transcribe


class WhisperProvider(STTProvider):

    def transcribe(self, audio, language):
        return transcribe(audio, language)