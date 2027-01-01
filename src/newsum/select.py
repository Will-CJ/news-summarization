"""Pick the articles worth summarizing."""

import numpy as np

from . import config


def pick(topic_vector: np.ndarray, vectors: np.ndarray) -> list[int]:
    relevance = vectors @ topic_vector
    chosen: list[int] = []
    for i in np.argsort(-relevance):
        if relevance[i] < config.MIN_RELEVANCE or len(chosen) == config.ARTICLES:
            break
        if all(vectors[i] @ vectors[j] < config.DUPLICATE_ARTICLE for j in chosen):
            chosen.append(int(i))
    return chosen
