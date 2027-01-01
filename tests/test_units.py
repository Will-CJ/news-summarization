"""Fast tests: no network, no large models."""

import numpy as np
import pytest

from newsum import cite, config, fuse, news, select


def unit(*rows):
    m = np.array(rows, dtype=float)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# --- news -----------------------------------------------------------------


@pytest.mark.parametrize(
    "topic, expected",
    [
        ("nvidia stock", ["nvidia", "stock"]),
        ("What is happening with Nvidia's stock?", ["Nvidia", "stock"]),
        ("US tariffs on IT", ["US", "tariffs", "IT"]),
        ("the who", ["the", "who"]),
        ("?!", []),
    ],
)
def test_keywords(topic, expected):
    assert news.keywords(topic) == expected


class Response:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


def item(title="T", url="https://a.example/1"):
    return {"title": title, "url": url, "source": {"name": "A"},
            "publishedAt": "2026-12-01T10:00:00Z", "description": None}


def test_search_widens_until_it_has_enough(monkeypatch):
    queries = []

    def get(url, params, headers, timeout):
        queries.append((params["q"], params["searchIn"]))
        assert "apiKey" not in params and headers == {"X-Api-Key": "k"}
        return Response({"status": "ok", "articles": [item()] if " OR " in params["q"] else []})

    monkeypatch.setattr(news.requests, "get", get)
    articles = news.search("nvidia stock", "k")
    assert queries == [
        ('"nvidia" AND "stock"', "title,description"),
        ('"nvidia" AND "stock"', "title,description,content"),
        ('"nvidia" OR "stock"', "title,description"),
    ]
    assert len(articles) == 1
    assert articles[0].published_at == "2026-12-01" and articles[0].description == ""


def test_search_skips_removed_and_unsafe_items(monkeypatch):
    items = [item("[Removed]"), item(url="javascript:alert(1)"), item("Good")]
    monkeypatch.setattr(
        news.requests, "get", lambda *a, **k: Response({"status": "ok", "articles": items})
    )
    assert [a.title for a in news.search("x1", "k")] == ["Good"]


def test_search_errors(monkeypatch):
    with pytest.raises(news.NewsError, match="missing"):
        news.search("nvidia", "")
    with pytest.raises(news.NewsError, match="Type a topic"):
        news.search("  ", "k")
    monkeypatch.setattr(
        news.requests, "get",
        lambda *a, **k: Response({"status": "error", "code": "rateLimited"}),
    )
    with pytest.raises(news.NewsError, match="limit"):
        news.search("nvidia", "k")


def test_unreadable_articles_are_dropped(monkeypatch):
    articles = [news.Article("t", u, "s", "d", "") for u in ("a", "b", "c")]
    monkeypatch.setattr(news, "fetch_text", lambda url: "" if url == "b" else f"text {url}")
    assert [a.text for a in news.with_text(articles)] == ["text a", "text c"]


# --- select ---------------------------------------------------------------


def test_pick_orders_and_removes_duplicates_and_irrelevant():
    topic = unit([1, 0, 0])[0]
    vectors = unit([1, 1, 0], [0, 0, 1], [1, 0.1, 0], [1, 0.11, 0])
    assert select.pick(topic, vectors) == [2, 0]


def test_pick_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr(config, "ARTICLES", 1)
    assert select.pick(unit([1, 0])[0], unit([1, 1], [1, 0])) == [1]


# --- fuse -----------------------------------------------------------------


def test_cluster_groups_similar_and_sorts():
    vectors = unit([0, 1, 0], [1, 0, 0], [1, 0.1, 0], [0, 0, 1])
    assert fuse.cluster(vectors, np.array([0.2, 0.5, 0.5, 0.9])) == [[1, 2], [3], [0]]


def test_cluster_of_one_article():
    assert fuse.cluster(unit([1, 0]), np.array([1.0])) == [[0]]


def test_single_document_needs_no_model():
    assert fuse.fuse(["Only one."]) == "Only one."


# --- cite -----------------------------------------------------------------


def test_split_sentences():
    text = 'Mr. Lee of Acme Inc. rose 3.5% in the U.S. market. "It is good." He left.'
    assert cite.split_sentences(text) == [
        "Mr. Lee of Acme Inc. rose 3.5% in the U.S. market.",
        '"It is good."',
        "He left.",
    ]


def test_numbers_ignore_thousands_separators():
    assert numbers_equal("1,200 jobs and $2.1 billion", {"1200", "2.1"})


def numbers_equal(text, expected):
    return cite.numbers(text) == expected


def bag_of_words(texts):
    vocabulary = ["profit", "strike", "robot", "weather"]
    rows = [[float(w in t.lower()) for w in vocabulary] + [1e-6] for t in texts]
    return unit(*rows)


def test_cite_keeps_supported_sentences_only():
    articles = ["Profit was 310 million.", "A strike begins.", "Profit grew again."]
    result = cite.cite(
        ["Profit hit 310 million. The weather is nice.", "Profit up. A strike of 99 days."],
        articles,
        bag_of_words,
    )
    # Unsupported, repeated and wrong-number sentences are gone, and so is the
    # second paragraph, which had nothing else.
    assert [[(s.text, s.sources) for s in p] for p in result] == [
        [("Profit hit 310 million.", [0])]
    ]


def test_cite_combines_numbers_from_several_articles():
    result = cite.cite(
        ["Profit was 10 then 20."], ["Profit was 10.", "Profit was 20."], bag_of_words
    )
    assert sorted(result[0][0].sources) == [0, 1]


SOURCE = "Halden chief Marta Lindqvist spoke to Corwen Securities on Wall Street for ten years"
KNOWN = cite.source_facts(SOURCE)
KNOWN_NAMES = {"Halden", "Marta", "Lindqvist", "Corwen", "Securities", "Eisenkot"}


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("Shares rose 9%, CNBC reports.", "Shares rose 9%."),
        ("Shares rose, reports the Financial Times.", "Shares rose."),
        ("Shares rose, according to the Wall Street Journal, and fell.", "Shares rose, and fell."),
        ("The Journal reports the company is growing.", "The company is growing."),
        ("Demand is good, according to Corwen Securities.",
         "Demand is good, according to Corwen Securities."),
        ("Lindqvist says demand is good.", "Lindqvist says demand is good."),
    ],
)
def test_invented_outlets_are_removed(sentence, expected):
    assert cite.remove_invented_outlets(sentence, SOURCE) == expected


def test_misspelled_names_are_fixed():
    fixed = cite.fix_names("Haldan chief Lindqvists left.", KNOWN, {"Halden", "Lindqvist"})
    assert fixed == "Halden chief Lindqvist left."
    assert cite.fix_names("Analysts say EisenkOT won.", KNOWN, KNOWN_NAMES) == (
        "Analysts say Eisenkot won."
    )


def test_number_words_support_digits():
    assert "10" in KNOWN


def test_cite_checks_names_and_cut_off_sentences():
    result = cite.cite(
        ["A strike in Gothenburg. A robot in Paris. The profit in"],
        ["The strike hits Oslo.", "A strike near Gothenburg.", "One robot in Rome."],
        bag_of_words,
    )
    assert [[(s.text, s.sources) for s in p] for p in result] == [
        [("A strike in Gothenburg.", [1])]
    ]


@pytest.mark.parametrize(
    "sentence, real",
    [
        ("No quotes here.", True),
        ('It is "very good," she said.', True),
        ("It is “very good” now.", True),
        ('It is "very bad," she said.', False),
        ('It is "very bad.', False),
    ],
)
def test_invented_quotes_are_detected(sentence, real):
    assert cite.quotes_are_real(sentence, "She called it very good.") == real
