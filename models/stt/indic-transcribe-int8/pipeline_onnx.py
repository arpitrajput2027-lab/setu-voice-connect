#!/usr/bin/env python3
"""End-to-end ONNX Runtime speech recognition pipeline for indic-transcribe-core.

Usage:
    uv run python pipeline_onnx.py --audio audio.wav --lang hi [--int8] [--mode native|mixed|romanised]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pipeline_onnx")

MODES: dict[str, tuple[bool, bool]] = {
    "native": (False, False),
    "mixed": (True, False),
    "romanised": (False, True),
    "romanized": (False, True),
}

LANGUAGES = (
    "as",
    "bgc",
    "bhb",
    "bho",
    "bn",
    "brx",
    "doi",
    "en",
    "gu",
    "hi",
    "hne",
    "kn",
    "kok",
    "ks",
    "mai",
    "ml",
    "mni",
    "mr",
    "ne",
    "or",
    "pa",
    "sa",
    "sat",
    "sd",
    "ta",
    "te",
    "ur",
)


class IndicTranscribeONNX:
    """Pure ONNX Runtime inference engine for Indic-Transcribe-Core."""

    def __init__(
        self,
        onnx_dir: Path,
        use_int8: bool = False,
        decoder_int8_only: bool = False,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.providers = providers or ["CPUExecutionProvider"]

        # Load vocab.txt
        vocab_path = self.onnx_dir / "vocab.txt"
        if not vocab_path.exists():
            raise FileNotFoundError(f"vocab.txt not found in {onnx_dir}")

        self.vocab: dict[int, str] = {}
        with vocab_path.open("rt", encoding="utf-8") as f:
            for line in f:
                parts = line.strip("\n").split(" ")
                if len(parts) == 2:
                    self.vocab[int(parts[1])] = parts[0].replace("\u2581", " ")
        self.token_to_id: dict[str, int] = {v: k for k, v in self.vocab.items()}
        self.vocab_size: int = len(self.vocab)

        self.eos_id: int = self.token_to_id.get("<|endoftext|>", 3)
        self.bos_id: int = self.token_to_id.get("<|startoftranscript|>", 4)
        self.boc_id: int = self.token_to_id.get("<|startofcontext|>", 7)
        self.emo_id: int = self.token_to_id.get("<|emo:undefined|>", 18)
        self.pnc_id: int = self.token_to_id.get("<|pnc|>", 5)
        self.noitn_id: int = self.token_to_id.get("<|noitn|>", 9)
        self.itn_id: int = self.token_to_id.get("<|itn|>", 8)
        self.norom_id: int = self.token_to_id.get("<|noromanized|>", 11)
        self.rom_id: int = self.token_to_id.get("<|romanized|>", 10)
        self.nots_id: int = self.token_to_id.get("<|notimestamp|>", 13)
        self.nodia_id: int = self.token_to_id.get("<|nodiarize|>", 15)

        # Select ONNX models
        if decoder_int8_only:
            enc_path = self.onnx_dir / "encoder-model.onnx"
            dec_path = self.onnx_dir / "decoder-model.int8.onnx"
        elif use_int8:
            enc_path = self.onnx_dir / "encoder-model.int8.onnx"
            dec_path = self.onnx_dir / "decoder-model.int8.onnx"
        else:
            enc_path = self.onnx_dir / "encoder-model.onnx"
            dec_path = self.onnx_dir / "decoder-model.onnx"

        if not enc_path.exists():
            enc_path = self.onnx_dir / "encoder-model.onnx"
        if not dec_path.exists():
            dec_path = self.onnx_dir / "decoder-model.onnx"

        logger.info("Loading encoder from %s...", enc_path.name)

        int8_options = ort.SessionOptions()
        if self.providers[0] == "CPUExecutionProvider":
            # Avoid saturating U8S8 matrix products on x64 CPUs without VNNI.
            int8_options.add_session_config_entry("session.x64quantprecision", "1")

        self.encoder_session = ort.InferenceSession(
            str(enc_path),
            sess_options=int8_options if use_int8 and not decoder_int8_only else None,
            providers=self.providers
        )

        logger.info("Loading decoder from %s...", dec_path.name)

        self.decoder_session = ort.InferenceSession(
            str(dec_path),
            sess_options=int8_options if use_int8 or decoder_int8_only else None,
            providers=self.providers
        )

        # Inspect decoder mems shape
        dec_inputs = {inp.name: inp.shape for inp in self.decoder_session.get_inputs()}
        mems_shape = dec_inputs.get("decoder_mems", [24, None, None, 1024])
        self.num_decoder_layers: int = (
            mems_shape[0] if isinstance(mems_shape[0], int) else 24
        )
        self.d_model: int = mems_shape[3] if isinstance(mems_shape[3], int) else 1024

        # Load feature extractor from self.onnx_dir or model_bundle
        fe_candidates = [
            self.onnx_dir / "feature_extractor.safetensors",
            self.onnx_dir.parent / "model_bundle" / "feature_extractor.safetensors",
            self.onnx_dir / "model_bundle" / "feature_extractor.safetensors",
        ]
        bundle_dir: Path | None = None
        for cand in fe_candidates:
            if cand.exists():
                bundle_dir = cand.parent
                break

        if bundle_dir is not None:
            sys_path_added = False
            if str(bundle_dir) not in sys.path:
                sys.path.insert(0, str(bundle_dir))
                sys_path_added = True
            from feature_extraction_indic_canary import IndicCanaryFeatureExtractor

            self.fe = IndicCanaryFeatureExtractor.from_pretrained(str(bundle_dir))
            if sys_path_added:
                sys.path.remove(str(bundle_dir))
        else:
            self.fe = None

    def encode_prompt(
        self, lang: str, itn: bool = False, romanized: bool = False
    ) -> list[int]:
        """Construct the 10-token Canary-2 prompt layout."""
        lang_token = f"<|{lang}|>"
        lang_id = self.token_to_id.get(lang_token)
        if lang_id is None:
            raise ValueError(
                f"Unsupported language: {lang!r} (token {lang_token} not in vocab)"
            )

        itn_token_id = self.itn_id if itn else self.noitn_id
        rom_token_id = self.rom_id if romanized else self.norom_id

        return [
            self.boc_id,
            self.bos_id,
            self.emo_id,
            lang_id,
            lang_id,
            self.pnc_id,
            itn_token_id,
            rom_token_id,
            self.nots_id,
            self.nodia_id,
        ]

    def extract_features(self, audio_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Load audio and extract 128 log-mel filterbanks."""
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono_wav = wav.mean(axis=1)  # downmix to mono

        if self.fe is not None:
            tensor_wav = torch.from_numpy(mono_wav)
            if sr != self.fe.sample_rate:
                tensor_wav = self.fe.resample(tensor_wav, sr)

            min_len = self.fe.sample_rate
            n = tensor_wav.shape[0]
            if n < min_len:
                batch = torch.zeros(1, min_len)
                off = round((min_len - n) / 2)
                batch[0, off : off + n] = tensor_wav
                lens = torch.tensor([min_len])
            else:
                batch, lens = tensor_wav.unsqueeze(0), torch.tensor([n])

            with torch.inference_mode():
                feats, feat_lens = self.fe(batch, lens)
            return feats.numpy(), feat_lens.numpy()
        else:
            raise RuntimeError(
                "Feature extractor not initialized. Please ensure feature_extractor.safetensors is in model_bundle."
            )

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        """Convert token IDs to text."""
        pieces: list[str] = []
        for tid in token_ids:
            if tid == self.eos_id:
                break
            tok_str = self.vocab.get(tid, "")
            if not tok_str.startswith("<|"):
                pieces.append(tok_str)
        return "".join(pieces).replace(" ", " ").strip()

    def transcribe(
        self,
        audio_path: str | Path,
        lang: str = "hi",
        mode: str = "native",
        max_new_tokens: int = 256,
    ) -> str:
        """Transcribe audio file to text using pure ONNX Runtime."""
        if mode not in MODES:
            raise ValueError(
                f"Invalid mode {mode!r}, must be one of {list(MODES.keys())}"
            )
        if lang not in LANGUAGES:
            logger.warning("Language %r not in standard 27 trained languages.", lang)

        itn, romanized = MODES[mode]
        prompt = self.encode_prompt(lang, itn=itn, romanized=romanized)

        # 1. Extract audio features
        feats, feat_lens = self.extract_features(audio_path)

        # 2. Run FastConformer Encoder
        enc_out, enc_mask = self.encoder_session.run(
            ["encoder_embeddings", "encoder_mask"],
            {"audio_signal": feats, "length": feat_lens},
        )

        # 3. Autoregressive greedy decoding
        batch_size = feats.shape[0]
        curr_tokens = list(prompt)
        input_ids = np.array([curr_tokens], dtype=np.int64)

        # Initialize empty decoder mems: (num_layers, batch, 0, d_model)
        decoder_mems = np.empty(
            (self.num_decoder_layers, batch_size, 0, self.d_model), dtype=np.float32
        )

        generated_ids: list[int] = []
        for step in range(max_new_tokens):
            logits, decoder_mems = self.decoder_session.run(
                ["logits", "decoder_hidden_states"],
                {
                    "input_ids": input_ids,
                    "encoder_embeddings": enc_out,
                    "encoder_mask": enc_mask,
                    "decoder_mems": decoder_mems,
                },
            )

            # Greedy next token prediction
            next_token = int(np.argmax(logits[:, -1], axis=-1)[0])
            if next_token == self.eos_id:
                break

            generated_ids.append(next_token)
            # Subsequent steps feed only the single new token
            input_ids = np.array([[next_token]], dtype=np.int64)

        return self.decode_tokens(generated_ids)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with indic-transcribe-core ONNX."
    )
    parser.add_argument(
        "--audio", type=Path, required=True, help="Path to audio file (.wav)"
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path(__file__).parent / "onnx_output",
        help="Directory with ONNX models (default: ./onnx_output)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="hi",
        help="Language code (e.g., hi, ta, te, en) (default: hi)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="native",
        choices=["native", "mixed", "romanised"],
        help="Transcription mode (default: native)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Use full INT8 quantized models (encoder + decoder)",
    )
    parser.add_argument(
        "--decoder-int8",
        action="store_true",
        help="Use FP32 encoder + dynamic INT8 decoder (recommended for best accuracy and speed)",
    )
    args = parser.parse_args()

    pipeline = IndicTranscribeONNX(
        args.onnx_dir,
        use_int8=args.int8,
        decoder_int8_only=args.decoder_int8,
    )
    text = pipeline.transcribe(args.audio, lang=args.lang, mode=args.mode)
    logger.info("Transcription (%s, %s): %s", args.lang, args.mode, text)


if __name__ == "__main__":
    main()
