from pathlib import Path

import onnx_asr

model = onnx_asr.load_model(
    "nemo-canary-1b-v2",
    path=Path(__file__).resolve().parent,
    quantization="int8",
    providers=["CPUExecutionProvider"]
)

result = model.recognize(
    r"D:\ai-voice-connect\speech_1.wav",
    language="hi"
)

print(result)