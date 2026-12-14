
import sounddevice as sd
import soundfile as sf

from queue import Queue
from backend.services.vad_service import VADService


vad = VADService()
audio_queue = Queue()

counter = 0


def callback(indata, frames, time, status):

    audio_queue.put(indata[:, 0].copy())


print("Listening... Speak and then pause.")
print("Press Ctrl+C to stop.")

try:

    with sd.InputStream(
        samplerate=16000,
        channels=1,
        dtype="float32",
        blocksize=320,
        callback=callback
    ):

        while True:

            audio = audio_queue.get()

            segments = vad.process(audio)

            for segment in segments:

                counter += 1

                filename = f"speech_{counter}.wav"

                sf.write(filename, segment, 16000)

                print(f"Saved: {filename}")

except KeyboardInterrupt:

    print("Test completed.")
