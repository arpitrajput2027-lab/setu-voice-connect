from pathlib import Path
import numpy as np
import time

from pipeline_onnx import IndicTranscribeONNX

model = IndicTranscribeONNX(
    Path(__file__).resolve().parent,
    use_int8=True
)

audio_path = r"D:\ai-voice-connect\speech_1.wav"

feats, lengths = model.extract_features(audio_path)

enc, mask = model.encoder_session.run(
    ["encoder_embeddings", "encoder_mask"],
    {
        "audio_signal": feats,
        "length": lengths
    }
)

prompt = model.encode_prompt("hi")


def empty_cache():
    return np.empty(
        (model.num_decoder_layers, 1, 0, model.d_model),
        dtype=np.float32
    )


def decode(use_cache):
    generated = []
    mems = empty_cache()

    start = time.perf_counter()

    for step in range(60):

        if use_cache and step > 0:
            tokens = [generated[-1]]
        else:
            tokens = prompt + generated

        if not use_cache:
            mems = empty_cache()

        logits, mems = model.decoder_session.run(
            ["logits", "decoder_hidden_states"],
            {
                "input_ids": np.array(
                    [tokens], dtype=np.int64
                ),
                "encoder_embeddings": enc,
                "encoder_mask": mask,
                "decoder_mems": mems
            }
        )

        next_token = int(
            np.argmax(logits[0, -1])
        )

        if step < 10:
            print(
                "Step:", step,
                "Token:", repr(model.vocab.get(next_token)),
                "Cache:", mems.shape
            )

        if next_token == model.eos_id:
            break

        generated.append(next_token)

    print("Output:", model.decode_tokens(generated))
    print("Latency:", time.perf_counter() - start)


print("\n===== WITH CACHE =====")
decode(True)

print("\n===== WITHOUT CACHE =====")
decode(False)