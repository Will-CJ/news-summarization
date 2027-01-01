"""Streamlit interface. Run with: uv run streamlit run app.py"""

import os
import re
from collections import Counter

import streamlit as st
from dotenv import load_dotenv

from newsum import config
from newsum.news import NewsError
from newsum.pipeline import Result, run

load_dotenv(override=True)


def plain(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>()#+!|$~:])", r"\\\1", text)


@st.cache_resource(ttl=3600)
def cached_results() -> dict[tuple[str, bool], Result]:
    return {}


def show(result: Result) -> None:
    st.subheader(plain(result.topic))
    if len(result.articles) < config.ARTICLES:
        st.caption(f"Only {len(result.articles)} readable, relevant articles were found.")
    if not result.paragraphs:
        st.warning("No sentence could be matched to a source. See the summaries below.")
    for paragraph in result.paragraphs:
        # A paragraph is named after the article it cites most.
        main = Counter(s.sources[0] for s in paragraph).most_common(1)[0][0]
        st.markdown(f"#### {plain(result.articles[main].title)}")
        st.markdown(
            " ".join(
                plain(s.text)
                + " "
                + "".join(f"[\\[{i + 1}\\]](<{result.articles[i].url}>)" for i in s.sources)
                for s in paragraph
            )
        )

    st.subheader("Sources")
    for number, article in enumerate(result.articles, 1):
        st.markdown(
            f"**{number}.** [{plain(article.title)}](<{article.url}>)  \n"
            f"{plain(article.source)} · {article.published_at}"
        )

    with st.expander("Summary of each article"):
        for number, summary in enumerate(result.summaries, 1):
            st.markdown(f"**{number}.** {plain(summary)}")


st.set_page_config(page_title="News Summarizer", page_icon="📰")
st.title("News Summarizer")

with st.form("search"):
    topic = st.text_input("Topic or question", placeholder="nvidia stock")
    indonesian = st.checkbox("Topic is in Indonesian")
    submitted = st.form_submit_button("Summarize", type="primary")

if submitted:
    st.session_state.pop("result", None)
    key = (topic.strip().lower(), indonesian)
    cache = cached_results()
    try:
        if key not in cache:
            with st.status("Starting…") as status:
                cache[key] = run(
                    topic,
                    os.getenv("NEWSAPI_KEY", ""),
                    indonesian,
                    progress=lambda message: status.update(label=message),
                )
                status.update(label="Done", state="complete")
        st.session_state["result"] = cache[key]
    except NewsError as error:
        st.error(str(error))

if "result" in st.session_state:
    show(st.session_state["result"])
