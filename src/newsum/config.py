"""Every tunable value of the pipeline."""

# Models (all downloaded from Hugging Face on first use)
BART_MODEL = "facebook/bart-large-cnn"  # one article -> one summary
FUSION_MODEL = "allenai/PRIMERA-multinews"  # many summaries -> one paragraph
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-id-en"

# Fetching. More candidates than needed, because some pages block us.
CANDIDATES = 30
ENOUGH_CANDIDATES = 20  # below this the search is widened (one more request)
ARTICLES = 10
MIN_ARTICLE_WORDS = 80
FETCH_TIMEOUT = 10

# Selection (cosine similarities)
MIN_RELEVANCE = 0.45  # article vs. topic
DUPLICATE_ARTICLE = 0.92  # article vs. article

# BART
BART_MAX_INPUT = 1024
BART_BATCH = 5
BART_MIN_TOKENS = 90
BART_MAX_TOKENS = 200

# Fusion
# "summaries" merges the sources; with "articles" (full text) PRIMERA mostly copies one.
FUSION_INPUT = "summaries"
CLUSTER_DISTANCE = 0.4  # cosine distance; higher = fewer, broader paragraphs
FUSION_MAX_INPUT = 4096
FUSION_MIN_RATIO = 0.35  # output length relative to the input length
FUSION_MAX_RATIO = 0.8
FUSION_MAX_TOKENS = 400

# Clean-up and citations (cosine similarities between sentences)
REPEATED_SENTENCE = 0.85
MIN_SUPPORT = 0.55  # below this a sentence has no source and is dropped
MAX_CITATIONS = 3
