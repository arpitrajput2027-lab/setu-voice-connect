import sys
from pathlib import Path
import numpy as np
from app.core.device import resolve_device
from threading import Lock

from collections.abc import Iterator
from app.services.text_service import split_sentences
import logging
from time import perf_counter
from uuid import uuid4

from app.services.audio_service import validate_waveform

logger = logging.getLogger(__name__)


class TTSService:

    def __init__(self, model_dir: Path, device: str):

        self.model_dir = model_dir.resolve()
        self.device = resolve_device(device)

        self.model = None
        self.sample_rate = 24000
        
        self._inference_lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_model(self) -> None:

        if self.is_loaded:
            return

        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_dir}"
            )

        sys.path.insert(0, str(self.model_dir))

        from run import Mithi

        self.model = Mithi(
            model_dir=str(self.model_dir),
            device=self.device
        )

    def synthesize(
        self,
        text: str,
        language: str,
        voice: str
    ) -> np.ndarray:

        if not self.is_loaded:
            raise RuntimeError("TTS model is not loaded.")

        with self._inference_lock:
            audio = self.model.synthesize(
                text=text,
                lang=language,
                voice=voice
            )
        return audio

    
    def synthesize_chunks(
        self,
        text: str,
        language: str,
        voice: str,
    ) -> Iterator[np.ndarray]:

        generation_id = uuid4().hex[:8]
        total_start = perf_counter()

        sentences = split_sentences(text)

        if not sentences:
            raise ValueError("No valid sentences found")

        total_chunks = len(sentences)

        logger.info(
            "[%s] Starting generation | Chunks: %d | "
            "Language: %s | Voice: %s",
            generation_id,
            total_chunks,
            language,
            voice,
        )

        for index, sentence in enumerate(sentences, start=1):

            logger.info(
                "[%s] Processing chunk %d/%d",
                generation_id,
                index,
                total_chunks,
            )

            chunk_start = perf_counter()

            try:
                audio = self.synthesize(
                    text=sentence,
                    language=language,
                    voice=voice,
                )

                validate_waveform(audio)

            except Exception as error:

                logger.exception(
                    "[%s] Chunk %d/%d failed",
                    generation_id,
                    index,
                    total_chunks,
                )

                raise RuntimeError(
                    f"Audio generation failed at chunk "
                    f"{index}/{total_chunks}"
                ) from error

            elapsed = perf_counter() - chunk_start
            progress = index / total_chunks * 100

            logger.info(
                "[%s] Completed %d/%d | %.2f%% | %.2fs",
                generation_id,
                index,
                total_chunks,
                progress,
                elapsed,
            )

            yield audio

        logger.info(
            "[%s] Generation completed | %.2fs",
            generation_id,
            perf_counter() - total_start,
        )


    
    