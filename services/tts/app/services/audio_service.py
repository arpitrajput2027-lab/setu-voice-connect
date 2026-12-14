import subprocess
from io import BytesIO

import numpy as np
import soundfile as sf

from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

def waveform_to_wav(
    audio: np.ndarray,
    sample_rate: int
) -> bytes:

    with BytesIO() as buffer:

        sf.write(
            buffer,
            audio,
            sample_rate,
            format="WAV",
            subtype="PCM_16"
        )

        return buffer.getvalue()


def waveform_to_mp3(
    audio: np.ndarray,
    sample_rate: int,
    bitrate: str = "64k"
) -> bytes:

    wav_bytes = waveform_to_wav(
        audio=audio,
        sample_rate=sample_rate
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "wav",
        "-i", "pipe:0",
        "-c:a", "libmp3lame",
        "-b:a", bitrate,
        "-f", "mp3",
        "pipe:1"
    ]

    try:

        result = subprocess.run(
            command,
            input=wav_bytes,
            capture_output=True,
            check=True,
            timeout=30
        )

    except FileNotFoundError as error:

        raise RuntimeError(
            "FFmpeg executable not found"
        ) from error

    except subprocess.CalledProcessError as error:

        raise RuntimeError(
            "MP3 encoding failed"
        ) from error

    except subprocess.TimeoutExpired as error:

        raise RuntimeError(
            "MP3 encoding timed out"
        ) from error

    if not result.stdout:
        raise RuntimeError(
            "FFmpeg returned empty audio"
        )

    return result.stdout


def validate_waveform(audio: np.ndarray) -> None:

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array")

    if audio.size == 0:
        raise ValueError("Audio waveform is empty")

    if audio.ndim != 1:
        raise ValueError("Audio waveform must be mono")

    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError("Audio must contain floating-point samples")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values")



    
def concatenate_audio_chunks(
    chunks: Iterable[np.ndarray],
    sample_rate: int,
    pause_ms: int = 250,
    bitrate: str = "64k",
) -> bytes:

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate")

    if pause_ms < 0:
        raise ValueError("Pause duration cannot be negative")

    with TemporaryDirectory(prefix="tts_") as temp_dir:

        directory = Path(temp_dir)
        concat_entries = []

        pause_samples = int(sample_rate * pause_ms / 1000)

        if pause_samples > 0:
            silence = np.zeros(
                pause_samples,
                dtype=np.float32,
            )

            sf.write(
                directory / "pause.wav",
                silence,
                sample_rate,
                subtype="PCM_16",
            )

        chunk_count = 0

        for index, audio in enumerate(chunks, start=1):

            validate_waveform(audio)

            filename = f"chunk_{index:06d}.wav"

            sf.write(
                directory / filename,
                audio,
                sample_rate,
                subtype="PCM_16",
            )

            if index > 1 and pause_samples > 0:
                concat_entries.append("file 'pause.wav'")

            concat_entries.append(f"file '{filename}'")

            chunk_count += 1

        if chunk_count == 0:
            raise ValueError("No audio chunks provided")

        concat_path = directory / "concat.txt"

        concat_path.write_text(
            "\n".join(concat_entries) + "\n",
            encoding="utf-8",
        )

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "concat",
            "-safe", "1",
            "-i", str(concat_path),
            "-c:a", "libmp3lame",
            "-b:a", bitrate,
            "-f", "mp3",
            "pipe:1",
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                check=True,
                timeout=300,
            )

        except FileNotFoundError as error:
            raise RuntimeError(
                "FFmpeg executable not found"
            ) from error

        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "Audio concatenation failed"
            ) from error

        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "Audio concatenation timed out"
            ) from error

        if not result.stdout:
            raise RuntimeError("FFmpeg returned empty audio")

        return result.stdout
def waveform_to_pcm(audio: np.ndarray) -> bytes:

    validate_waveform(audio)

    audio = np.clip(audio, -1.0, 1.0)

    pcm = (audio * 32767).astype("<i2")

    return pcm.tobytes()