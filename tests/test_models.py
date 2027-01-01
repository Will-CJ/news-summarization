"""Slow test with the real models. Run with: uv run pytest -m models"""

import json
from pathlib import Path

import pytest

from newsum import news, pipeline

FIXTURE = Path(__file__).parent / "fixtures" / "articles.json"


@pytest.mark.models
def test_real_models_combine_articles():
    articles = [
        news.Article(a["title"], "https://example.com", "Example", "2026-12-01", "", a["text"])
        for a in json.loads(FIXTURE.read_text())
    ]
    result = pipeline.combine("Halden Robotics", articles)
    assert len(result.summaries) == len(articles)
    sentences = [s for p in result.paragraphs for s in p]
    cited = {i for s in sentences for i in s.sources}
    assert len(sentences) >= 5
    assert all(s.sources for s in sentences)
    assert len(cited) >= 4  # the summary really draws on several articles
