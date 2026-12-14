from faster_whisper import WhisperModel
from threading import Lock

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

inference_lock = Lock()


def transcribe(audio, language=None):

    with inference_lock:

        # segments, info = model.transcribe(
        #     audio,
        #     language=language,
        #     beam_size=1,
        #     vad_filter=False
        # )
        segments, info = model.transcribe(
    audio,
    language=language,
    beam_size=3,
    vad_filter=False,
    condition_on_previous_text=False,
    initial_prompt=(
        "नमस्ते। Artificial Intelligence, AI, ML, "
        "Machine Learning, Python, project, technology."
        if language == "hi" else None
    )
)

        text = " ".join(
            segment.text for segment in segments
        )

    return text.strip(), info.language