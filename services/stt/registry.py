from functools import lru_cache
from threading import Lock


provider_lock = Lock()


@lru_cache(maxsize=1)
def _load_provider(name):

    if name == "whisper":

        from services.stt.providers.whisper_provider import (
            WhisperProvider
        )

        return WhisperProvider()

    if name == "indic_transcribe":

        from services.stt.providers.indic_transcribe_provider import (
            IndicTranscribeProvider
        )

        return IndicTranscribeProvider()

    raise ValueError(f"Unknown STT provider: {name}")


def get_provider(name="whisper"):

    with provider_lock:
        return _load_provider(name)