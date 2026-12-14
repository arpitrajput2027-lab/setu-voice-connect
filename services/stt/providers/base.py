from abc import ABC, abstractmethod
import numpy as np


class STTProvider(ABC):

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        language: str
    ) -> tuple[str, str]:
        pass