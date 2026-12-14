
from collections import deque

import numpy as np
import torch
from silero_vad import load_silero_vad


class VADService:

    def __init__(self):

        self.model = load_silero_vad()
        self.sample_rate = 16000
        self.frame_size = 512

        self.threshold = 0.5
        self.silence_limit = 16
        self.min_speech_frames = 8
        self.max_frames = 250

        self.pending = np.empty(0, dtype=np.float32)

        self.pre_roll = deque(maxlen=5)
        self.speech_buffer = []

        self.speaking = False
        self.silence_frames = 0
        self.speech_frames = 0

    def process(self, audio: np.ndarray):

        self.pending = np.concatenate(
            [self.pending, audio]
        )

        segments = []

        while len(self.pending) >= self.frame_size:

            frame = self.pending[:self.frame_size].copy()

            self.pending = self.pending[self.frame_size:]

            segment = self._process_frame(frame)

            if segment is not None:
                segments.append(segment)

        return segments

    @torch.inference_mode()
    def _process_frame(self, frame):

        probability = self.model(
            torch.from_numpy(frame),
            self.sample_rate
        ).item()

        is_speech = probability >= self.threshold

        if not self.speaking:

            if is_speech:

                self.speaking = True

                self.speech_buffer = list(self.pre_roll)
                self.pre_roll.clear()

                self.speech_buffer.append(frame)
                self.speech_frames = 1

                print("Speech started")

            else:
                self.pre_roll.append(frame)

            return None

        self.speech_buffer.append(frame)

        if is_speech:
            self.speech_frames += 1
            self.silence_frames = 0
        else:
            self.silence_frames += 1

        if (
            self.silence_frames >= self.silence_limit
            or len(self.speech_buffer) >= self.max_frames
        ):

            segment = None

            if self.speech_frames >= self.min_speech_frames:

                segment = np.concatenate(
                    self.speech_buffer
                )

                print(
                    f"Speech completed: "
                    f"{len(segment) / self.sample_rate:.2f}s"
                )

            self.speech_buffer = []
            self.speaking = False
            self.silence_frames = 0
            self.speech_frames = 0

            return segment

        return None
