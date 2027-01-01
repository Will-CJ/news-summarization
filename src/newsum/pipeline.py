"""The whole flow: topic -> articles -> summaries -> one cited summary."""

from collections.abc import Callable
from dataclasses import dataclass

from . import config, models, news, select
from .cite import Sentence, cite
from .fuse import cluster, fuse
from .summarize import summarize


@dataclass
class Result:
    topic: str  # in English, as it was searched
    paragraphs: list[list[Sentence]]
    articles: list[news.Article]
    summaries: list[str]  # one per article, same order


def combine(topic: str, articles: list[news.Article], progress=lambda _: None) -> Result:
    texts = [a.text for a in articles]
    progress(f"Summarizing {len(articles)} articles with BART…")
    summaries = summarize(texts)

    progress("Grouping the summaries by subtopic…")
    vectors = models.embed(summaries)
    groups = cluster(vectors, vectors @ models.embed([topic])[0])

    progress(f"Combining them into {len(groups)} paragraph(s)…")
    paragraphs = []
    for group in groups:
        use_full_text = config.FUSION_INPUT == "articles" and len(group) > 1
        paragraphs.append(fuse([(texts if use_full_text else summaries)[i] for i in group]))

    progress("Checking sentences against the sources…")
    sources = [f"{a.title}. {a.text}" for a in articles]
    return Result(topic, cite(paragraphs, sources, models.embed), articles, summaries)


def run(
    topic: str,
    api_key: str,
    indonesian: bool = False,
    progress: Callable[[str], None] = lambda _: None,
) -> Result:
    topic = topic.strip()
    if indonesian and topic:
        progress("Translating the topic…")
        topic = models.translate_to_english(topic)

    progress(f"Searching news about “{topic}”…")
    found = news.search(topic, api_key)
    if not found:
        raise news.NewsError("No news found for this topic. Try other or fewer words.")

    progress(f"Reading {len(found)} articles…")
    readable = news.with_text(found)
    if not readable:
        raise news.NewsError("Articles were found, but none of the pages could be read.")

    vectors = models.embed([f"{a.title}. {a.description} {a.text[:500]}" for a in readable])
    articles = [readable[i] for i in select.pick(models.embed([topic])[0], vectors)]
    if not articles:
        raise news.NewsError("The articles found are not really about this topic.")

    return combine(topic, articles, progress)
