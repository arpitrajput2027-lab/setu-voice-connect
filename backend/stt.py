from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)


def transcribe(audio, language=None):
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        vad_filter=True
    )

    text = " ".join(segment.text for segment in segments)

    return text.strip(), info.language