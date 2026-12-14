from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline_onnx import IndicTranscribeONNX


model = IndicTranscribeONNX(
    Path(__file__).resolve().parent,
    use_int8=True,
    providers=["CPUExecutionProvider"]
)

root = Path(__file__).resolve().parents[3]

for filename in ["speech_1.wav", "speech_2.wav"]:

    path = root / filename

    print("\nTesting:", filename)

    audio, sr = sf.read(path, dtype="float32")

    print("Sample rate:", sr)
    print("Audio shape:", audio.shape)
    print("Audio RMS:", np.sqrt(np.mean(audio**2)))

    feats, lengths = model.extract_features(path)

    print("Feature shape:", feats.shape)
    print("Feature min:", feats.min())
    print("Feature max:", feats.max())
    print("Feature std:", feats.std())
    print("Feature finite:", np.isfinite(feats).all())

    enc, mask = model.encoder_session.run(
        ["encoder_embeddings", "encoder_mask"],
        {
            "audio_signal": feats,
            "length": lengths
        }
    )

    print("Encoder shape:", enc.shape)
    print("Encoder min:", enc.min())
    print("Encoder max:", enc.max())
    print("Encoder std:", enc.std())
    print("Encoder finite:", np.isfinite(enc).all())

    print("Prompt IDs:", model.encode_prompt("hi"))

    print("Output:", model.transcribe(path, lang="hi"))