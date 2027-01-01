"""Drop repeated or unsupported sentences and cite the rest."""

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import config

ABBREVIATIONS = (
    "Mr|Mrs|Ms|Dr|Prof|Sen|Rep|Gov|Gen|Lt|Sgt|St|Jr|Sr|Inc|Corp|Co|Ltd|vs|No|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
NOT_AN_END = re.compile(rf"(?:\b(?:{ABBREVIATIONS})|\b[A-WYZ])\.$")  # not X, the website

COMPLETE = re.compile(r"[.!?][\"”’')]*$")

NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), 1
    )
} | {"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100"}

COMMON_CAPITALS = {"I", "CEO", "CFO", "US", "U", "S", "UK", "EU", "AI"}

WORD = r"[A-Z][\w&]*(?:\.[\w&]+)*"
NAME = rf"(?P<name>{WORD}(?: {WORD}){{0,3}})"
REPORTS = r"(?:reports|reported|notes|says|writes)"
ATTRIBUTIONS = [
    re.compile(rf",? (?:the )?{NAME} {REPORTS}(?=[.,;]|$)"),
    re.compile(rf",? (?:{REPORTS}|per|via|according to) (?:the )?{NAME}(?=[.,;]|$)"),
    re.compile(rf"^(?:The )?{NAME} {REPORTS} (?:that )?"),
]


@dataclass
class Sentence:
    text: str
    sources: list[int]  # article indices, best match first


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"”’'])\s+", text.strip()):
        if sentences and NOT_AN_END.search(sentences[-1]):
            sentences[-1] += " " + part
        elif part:
            sentences.append(part)
    return sentences


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text)))


def words(text: str) -> list[str]:
    found = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text)
    return [re.sub(r"['’]s$", "", w) for w in found]


def names(text: str) -> set[str]:
    # The first word is capitalized anyway, so it says nothing.
    return {w for w in words(text)[1:] if w[0].isupper()} - COMMON_CAPITALS


def source_facts(text: str) -> set[str]:
    lowered = {w.lower() for w in words(text)}
    return lowered | numbers(text) | {NUMBER_WORDS[w] for w in lowered & NUMBER_WORDS.keys()}


def quotes_are_real(sentence: str, sources: str) -> bool:
    # Every second piece is inside quotation marks, also when one is missing.
    quoted = re.split(r"[\"“”]", sentence)[1::2]
    spoken = " ".join(words(sources)).lower()
    return all(" ".join(words(q)).lower() in spoken for q in quoted)


def remove_invented_outlets(sentence: str, sources: str) -> str:
    # PRIMERA learned from Multi-News to write "..., CNBC reports" even when no
    # source mentions CNBC. Attributions to names in the sources are kept.
    def strip(match: re.Match) -> str:
        return match[0] if match["name"] in sources else ""

    for pattern in ATTRIBUTIONS:
        sentence = pattern.sub(strip, sentence)
    return sentence[:1].upper() + sentence[1:]


def fix_names(sentence: str, known: set[str], known_names: set[str]) -> str:
    spelling = {n.lower(): n for n in known_names}
    for word in words(sentence):
        if word[1:] != word[1:].lower() and word not in known_names:
            right = spelling.get(word.lower())  # EisenkOT -> Eisenkot
            if right:
                sentence = re.sub(rf"\b{re.escape(word)}\b", right, sentence)
        elif word[0].isupper() and word.lower() not in known:
            match = difflib.get_close_matches(word, known_names, n=1, cutoff=0.8)
            if match:
                sentence = re.sub(rf"\b{re.escape(word)}\b", match[0], sentence)
    return sentence


def cite(
    paragraphs: list[str],
    articles: list[str],
    embed: Callable[[list[str]], np.ndarray],
) -> list[list[Sentence]]:
    source_sentences = [split_sentences(a) for a in articles]
    owner = np.array([i for i, s in enumerate(source_sentences) for _ in s])
    source_vectors = embed([s for group in source_sentences for s in group])
    all_text = "\n".join(articles)
    facts = [source_facts(a) for a in articles]
    known = set().union(*facts)
    known_names = set().union(*(names(s) for group in source_sentences for s in group))

    kept_vectors: list[np.ndarray] = []
    result: list[list[Sentence]] = []
    for paragraph in paragraphs:
        kept: list[Sentence] = []
        sentences = [
            remove_invented_outlets(fix_names(s, known, known_names), all_text)
            for s in split_sentences(paragraph)
            # The length limit can cut off the last sentence.
            if COMPLETE.search(s) and quotes_are_real(s, all_text)
        ]
        for text, vector in zip(sentences, embed(sentences) if sentences else []):
            if any(vector @ k >= config.REPEATED_SENTENCE for k in kept_vectors):
                continue
            similarity = source_vectors @ vector
            best = np.array([similarity[owner == i].max() for i in range(len(articles))])
            supporting = [int(i) for i in np.argsort(-best) if best[i] >= config.MIN_SUPPORT]
            # Embeddings barely notice a wrong number or name, so check those exactly.
            needed = numbers(text) | {n.lower() for n in names(text)}
            complete = [i for i in supporting if needed <= facts[i]]
            if complete:
                sources = complete[: config.MAX_CITATIONS]
            else:
                # The sentence may combine facts from several articles.
                sources = supporting[: config.MAX_CITATIONS]
                if not sources or not needed <= set().union(*(facts[i] for i in sources)):
                    continue
            kept.append(Sentence(text, sources))
            kept_vectors.append(vector)
        if kept:
            result.append(kept)
    return result
