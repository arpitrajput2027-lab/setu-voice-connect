import importlib.util
import tempfile
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf

from services.stt.providers.base import STTProvider


BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    BASE_DIR / "models" / "stt" / "indic-transcribe-int8"
)


class IndicTranscribeProvider(STTProvider):

    def __init__(self):

        # Load existing corrected inference engine
        spec = importlib.util.spec_from_file_location(
            "indic_transcribe_pipeline",
            MODEL_DIR / "pipeline_onnx.py"
        )

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Initialize model once
        self.model = module.IndicTranscribeONNX(
            MODEL_DIR,
            use_int8=True,
            providers=["CPUExecutionProvider"]
        )

        self.lock = Lock()

        print("[STT] Indic-Transcribe INT8 loaded")

    def transcribe(
        self,
        audio: np.ndarray,
        language: str
    ) -> tuple[str, str]:

        # Convert incoming audio to Float32
        audio = np.asarray(audio, dtype=np.float32)

        if audio.size == 0:
            return "", language

        # Existing model accepts audio file paths
        with tempfile.TemporaryDirectory() as temp_dir:

            audio_path = Path(temp_dir) / "speech.wav"

            sf.write(
                str(audio_path),
                audio,
                16000,
                subtype="FLOAT"
            )

            # Prevent concurrent inference on shared model
            with self.lock:

                text = self.model.transcribe(
                    audio_path,
                    lang=language,
                    mode="native"
                )

        return text.strip(), language