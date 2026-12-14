from pathlib import Path

import numpy as np

from pipeline_onnx import IndicTranscribeONNX

model = IndicTranscribeONNX(
    Path(__file__).resolve().parent,
    use_int8=True
)

feats, lengths = model.extract_features(
    r"D:\ai-voice-connect\speech_1.wav"
)

enc, mask = model.encoder_session.run(
    ["encoder_embeddings", "encoder_mask"],
    {
        "audio_signal": feats,
        "length": lengths
    }
)

print("Encoder shape:", enc.shape)
print("Mask shape:", mask.shape)
print("Mask dtype:", mask.dtype)
print("Mask values:", np.unique(mask, return_counts=True))

prompt = np.array(
    [model.encode_prompt("hi")],
    dtype=np.int64
)

rng = np.random.default_rng(42)

variants = {
    "REAL AUDIO": enc,
    "ZERO AUDIO": np.zeros_like(enc),
    "RANDOM AUDIO": rng.normal(
        0, enc.std(), enc.shape
    ).astype(enc.dtype)
}

results = {}

for name, embeddings in variants.items():

    mems = np.empty(
        (model.num_decoder_layers, 1, 0, model.d_model),
        dtype=np.float32
    )

    logits, _ = model.decoder_session.run(
        ["logits", "decoder_hidden_states"],
        {
            "input_ids": prompt,
            "encoder_embeddings": embeddings,
            "encoder_mask": mask,
            "decoder_mems": mems
        }
    )

    scores = logits[0, -1]
    results[name] = scores.copy()

    top_ids = np.argsort(scores)[-5:][::-1]

    print("\n", name)

    for i in top_ids:
        print(
            int(i),
            repr(model.vocab.get(int(i), "")),
            round(float(scores[i]), 5)
        )

for name in ["ZERO AUDIO", "RANDOM AUDIO"]:
    diff = np.abs(results["REAL AUDIO"] - results[name])
    print("\nREAL vs", name)
    print("Mean logit difference:", diff.mean())
    print("Max logit difference:", diff.max())