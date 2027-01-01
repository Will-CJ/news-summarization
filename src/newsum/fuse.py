"""Reduce step: group the summaries by subtopic, then fuse each group."""

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering

from . import config, models

DOC_SEPARATOR = "<doc-sep>"


def cluster(vectors: np.ndarray, relevance: np.ndarray) -> list[list[int]]:
    if len(vectors) < 2:
        return [[i] for i in range(len(vectors))]
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=config.CLUSTER_DISTANCE,
    ).fit_predict(vectors)
    groups = [np.flatnonzero(labels == label).tolist() for label in np.unique(labels)]
    return sorted(groups, key=lambda g: (-len(g), -relevance[g].mean()))


def fuse(documents: list[str]) -> str:
    if len(documents) == 1:
        return documents[0]

    tokenizer, model = models.seq2seq(config.FUSION_MODEL)
    separator = tokenizer.convert_tokens_to_ids(DOC_SEPARATOR)

    # Same input layout as in PRIMERA's training: <s> doc <doc-sep> doc <doc-sep> </s>
    budget = (config.FUSION_MAX_INPUT - 2) // len(documents) - 1
    ids = [tokenizer.bos_token_id]
    for document in documents:
        ids += tokenizer.encode(
            document, add_special_tokens=False, truncation=True, max_length=budget
        )
        ids.append(separator)
    ids.append(tokenizer.eos_token_id)

    input_ids = torch.tensor([ids], device=model.device)
    # Separators attend to everything: this is how documents share information.
    global_attention = (input_ids == separator).long()
    global_attention[:, 0] = 1

    # Tie the length to the input, so the model is not forced to make things up.
    longest = min(config.FUSION_MAX_TOKENS, int(len(ids) * config.FUSION_MAX_RATIO))
    shortest = min(longest // 2, int(len(ids) * config.FUSION_MIN_RATIO))
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            global_attention_mask=global_attention,
            num_beams=5,
            min_length=shortest,
            max_length=longest,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Multi-News summaries open with a dash.
    return " ".join(text.split()).lstrip("–—- ")
