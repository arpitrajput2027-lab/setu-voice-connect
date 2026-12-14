
import asyncio
import soundfile as sf
import sounddevice as sd

from backend.services.pipeline_service import process_speech


async def main():

    audio, sample_rate = sf.read(
        "speech_1.wav",
        dtype="float32"
    )

    assert sample_rate == 16000
    assert audio.ndim == 1

    source = input("Source language (hi/en): ").strip()

    if source not in ("hi", "en"):
        raise ValueError("Unsupported language")

    target = "en" if source == "hi" else "hi"

    with sd.RawOutputStream(
        samplerate=24000,
        channels=1,
        dtype="int16"
    ) as player:

        async for chunk in process_speech(
            audio,
            source,
            target
        ):

            await asyncio.to_thread(
                player.write,
                chunk
            )


if __name__ == "__main__":
    asyncio.run(main())
