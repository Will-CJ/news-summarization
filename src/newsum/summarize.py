"""Map step: one BART summary per article."""

import re

import torch

from . import config, models


def summarize(texts: list[str]) -> list[str]:
    tokenizer, model = models.seq2seq(config.BART_MODEL)
    summaries: list[str] = []
    for start in range(0, len(texts), config.BART_BATCH):
        inputs = tokenizer(
            texts[start : start + config.BART_BATCH],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.BART_MAX_INPUT,
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                num_beams=4,
                min_length=config.BART_MIN_TOKENS,
                max_length=config.BART_MAX_TOKENS,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        summaries += tokenizer.batch_decode(output, skip_special_tokens=True)
    # BART sometimes stutters on the first letter: "N Nvidia".
    return [re.sub(r"^(\w) (?=\1)", "", " ".join(s.split())) for s in summaries]
