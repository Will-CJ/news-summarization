"""Find articles with NewsAPI and extract their full text."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests
import trafilatura
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from . import config

ENDPOINT = "https://newsapi.org/v2/everything"
USER_AGENT = "Mozilla/5.0 (compatible; newsum/0.1)"
# Words people use to ask for news, which would only narrow the search.
FILLER = {"news", "latest", "today", "happening", "happened", "tell", "does", "did"}

ERRORS = {
    "apiKeyMissing": "The NewsAPI key is missing. Set NEWSAPI_KEY in .env.",
    "apiKeyInvalid": "The NewsAPI key is not valid. Check NEWSAPI_KEY in .env.",
    "apiKeyDisabled": "The NewsAPI key has been disabled.",
    "apiKeyExhausted": "The NewsAPI key has no requests left.",
    "rateLimited": "The NewsAPI request limit is reached. Try again later.",
}


class NewsError(Exception):
    pass


@dataclass
class Article:
    title: str
    url: str
    source: str
    published_at: str
    description: str
    text: str = ""


def keywords(topic: str) -> list[str]:
    words = re.findall(r"[^\W_](?:[\w&.'’-]*\w)?", topic)
    words = [re.sub(r"['’]s$", "", w) for w in words]
    ignored = ENGLISH_STOP_WORDS | FILLER
    # Keep short uppercase words: "US" and "IT" are not "us" and "it".
    kept = [w for w in words if w.lower() not in ignored or (len(w) > 1 and w.isupper())]
    return kept or words


def _request(query: str, search_in: str, api_key: str) -> list[Article]:
    try:
        response = requests.get(
            ENDPOINT,
            params={
                "q": query[:500],
                "searchIn": search_in,
                "language": "en",
                "sortBy": "relevancy",
                "pageSize": config.CANDIDATES,
            },
            headers={"X-Api-Key": api_key},
            timeout=config.FETCH_TIMEOUT,
        )
        data = response.json()
    except requests.RequestException as error:
        raise NewsError("NewsAPI could not be reached. Check your connection.") from error

    if data.get("status") != "ok":
        message = data.get("message", "unknown error")
        raise NewsError(ERRORS.get(data.get("code"), f"NewsAPI error: {message}"))

    return [
        Article(
            title=item["title"],
            url=item["url"],
            source=(item.get("source") or {}).get("name") or "Unknown",
            published_at=(item.get("publishedAt") or "")[:10],
            description=item.get("description") or "",
        )
        for item in data.get("articles", [])
        if item.get("title")
        and item["title"] != "[Removed]"
        and (item.get("url") or "").startswith(("http://", "https://"))
    ]


def search(topic: str, api_key: str) -> list[Article]:
    if not api_key:
        raise NewsError(ERRORS["apiKeyMissing"])
    words = [f'"{w}"' for w in keywords(topic)]
    if not words:
        raise NewsError("Type a topic or a question first.")
    # Strictest search first: a word somewhere in the body says little about the topic.
    searches = [
        (" AND ".join(words), "title,description"),
        (" AND ".join(words), "title,description,content"),
    ]
    if len(words) > 1:
        searches.append((" OR ".join(words), "title,description"))
    found: dict[str, Article] = {}
    for query, search_in in searches:
        for article in _request(query, search_in, api_key):
            found.setdefault(article.url, article)
        if len(found) >= config.ENOUGH_CANDIDATES:
            break
    return list(found.values())[: config.CANDIDATES]


def fetch_text(url: str) -> str:
    try:
        response = requests.get(
            url, headers={"User-Agent": USER_AGENT}, timeout=config.FETCH_TIMEOUT
        )
        response.raise_for_status()
    except requests.RequestException:
        return ""
    text = trafilatura.extract(
        response.content, include_comments=False, include_tables=False
    )
    text = " ".join((text or "").split())
    return text if len(text.split()) >= config.MIN_ARTICLE_WORDS else ""


def with_text(articles: list[Article]) -> list[Article]:
    with ThreadPoolExecutor(max_workers=10) as pool:
        for article, text in zip(articles, pool.map(fetch_text, [a.url for a in articles])):
            article.text = text
    return [a for a in articles if a.text]
