from time import perf_counter

from backend.clients.stt_client import transcribe_audio
from backend.clients.translation_client import translate_text
from backend.clients.tts_client import stream_speech


async def process_speech(
    audio,
    source_language,
    target_language,
    speaker_gender="male",
):

    start = perf_counter()
    voices = {"male": "satvik", "female": "charvi"}
    if target_language not in {"hi", "en"} or speaker_gender not in voices:
        raise ValueError("Unsupported TTS language or voice gender")

    # Stage 1: Speech to text
    text, language = await transcribe_audio(
    audio,
    source_language
)

    if not text:
        return

    print(f"STT: {text}")
    print(f"STT latency: {perf_counter() - start:.3f}s")

    # Stage 2: Translation
    mt_start = perf_counter()

    translated = await translate_text(
        text,
        source_language,
        target_language
    )

    print(f"Translation: {translated}")
    print(f"MT latency: {perf_counter() - mt_start:.3f}s")

    if not translated.strip():
        return

    # Stage 3: Streaming TTS
    first_audio = True

    async for chunk in stream_speech(
        translated,
        target_language,
        voice=voices[speaker_gender],
    ):

        if first_audio:

            print(
                f"Pipeline TTFA: "
                f"{perf_counter() - start:.3f}s"
            )

            first_audio = False

        yield chunk
