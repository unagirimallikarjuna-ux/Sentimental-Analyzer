"""
Text preprocessing module refactored directly from Sentiment_Analysis.ipynb (Section 2 / Cell 5).

Preserves the exact regex normalization, negation contraction expansion, negation-retaining
stop-word filtering, NLTK word tokenization, WordNet lemmatization, and Porter stemming.
"""

from __future__ import annotations

import html
import re
from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

NEGATIONS: Set[str] = {"not", "no", "nor", "never", "n't"}


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora are downloaded locally."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path_key, pkg in resources:
        try:
            nltk.data.find(path_key)
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_resources()

_raw_stops = set(stopwords.words("english")) - NEGATIONS
# Drop stop-list contractions ending in n't (e.g. "didn't") — expanded to "not" first
STOP_WORDS: Set[str] = {w for w in _raw_stops if not w.endswith("n't")}

_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()


def normalise(text: object) -> str:
    """Normalise raw text exactly as implemented in Sentiment_Analysis.ipynb."""
    s = html.unescape(str(text)).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)   # URLs
    s = re.sub(r"@\w+", " ", s)                      # @mentions
    s = re.sub(r"#(\w+)", r" \1 ", s)                # hashtags: keep the word
    s = re.sub(r"\bcan't\b|\bcannot\b", "can not", s)
    s = re.sub(r"\bwon't\b", "will not", s)
    s = re.sub(r"n['’]t\b", " not", s)               # didn't -> did not
    s = re.sub(r"\d+", " ", s)                       # numbers
    s = re.sub(r"[^a-z\s]", " ", s)                  # punctuation, emojis, symbols
    return re.sub(r"\s+", " ", s).strip()


def tokens_clean(text: object) -> List[str]:
    """Tokenize and remove non-negation stop words and single-character tokens."""
    toks = word_tokenize(normalise(text))
    return [t for t in toks if t not in STOP_WORDS and len(t) > 1 or t in NEGATIONS]


def preprocess(text: object) -> str:
    """Lemmatized preprocessing pipeline used for modelling in the notebook."""
    return " ".join(_lemmatizer.lemmatize(t) for t in tokens_clean(text))


def preprocess_stem(text: object) -> str:
    """Porter-stemmed preprocessing variant for side-by-side comparison."""
    return " ".join(_stemmer.stem(t) for t in tokens_clean(text))
