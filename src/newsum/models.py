"""Model loading. Each model is loaded once and reused."""

from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from . import config


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=None)
def seq2seq(name: str):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device()).eval()
    return tokenizer, model


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL, device=device())


def embed(texts: list[str]) -> np.ndarray:
    return _embedder().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )


def translate_to_english(text: str) -> str:
    tokenizer, model = seq2seq(config.TRANSLATION_MODEL)
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()
