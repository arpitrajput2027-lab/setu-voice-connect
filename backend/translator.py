
import torch
from transformers import MarianMTModel, MarianTokenizer
from functools import lru_cache

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "hi": "Helsinki-NLP/opus-mt-hi-en",
    "en": "Helsinki-NLP/opus-mt-en-hi"
}


@lru_cache(maxsize=2)
def load_model(language):

    model_name = MODELS[language]

    print(f"Loading {model_name} on {DEVICE}...")

    tokenizer = MarianTokenizer.from_pretrained(
    model_name,
    local_files_only=True
)

    model = MarianMTModel.from_pretrained(
    model_name,
    local_files_only=True,
    use_safetensors=False
)

    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


def translate(text, language):

    # Validate source language
    if language not in MODELS:
        raise ValueError("Unsupported language")

    # Clean input text
    text = text.replace("\\n", " ")
    text = " ".join(text.split())

    if not text:
        return ""

    # Load cached model
    tokenizer, model = load_model(language)

    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(DEVICE)

    # Generate translation
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True
        )

    # Decode translated text
    translated_text = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return translated_text.strip()
