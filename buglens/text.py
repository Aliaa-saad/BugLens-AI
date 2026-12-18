"""Section-style NLTK preprocessing, adapted to English technical reports."""
import html
import re
import unicodedata
from functools import lru_cache
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Preserve negation and technical numbers. Mask emails, URLs and bug references
# to reduce disclosure and direct label shortcuts. Redaction is best-effort.
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
HOME = re.compile(r"(?:[a-z]:\\users\\|/home/|/users/)[^\s;]+", re.I)
DUPLICATE_LINE = re.compile(r"\*{2,}\s*(?:this bug|this issue).*?duplicate.*?\*{2,}", re.I)
DUPLICATE_ID = re.compile(r"\b(?:duplicate\s+of\s+)?(?:bug|issue|ticket)\s*#?\s*\d{3,}\b", re.I)
LEMMA = WordNetLemmatizer()

@lru_cache(maxsize=1)
def stop_words():
    # The sentiment-analysis section uses nltk.corpus.stopwords.
    # Keep words that change the meaning of an observed bug.
    return set(stopwords.words("english")) - {"no", "not", "nor", "never", "without", "cannot", "can", "could", "should", "must"}

def sanitize(value):
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(value))
    text = DUPLICATE_LINE.sub(" ", text)
    text = EMAIL.sub(" [email] ", text)
    text = URL.sub(" [url] ", text)
    text = HOME.sub(" [path] ", text)
    text = DUPLICATE_ID.sub(" [issueref] ", text)
    text = re.sub(r"<[^>]{1,150}>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokens(value):
    text = sanitize(value).lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n['’]t\b", " not", text)
    # Like the section, replace punctuation with spaces, but retain numbers
    # because error codes/version numbers can distinguish technical reports.
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = word_tokenize(text, preserve_line=True)
    return [w for w in words if w not in {"email", "url", "path", "issueref"}]

@lru_cache(maxsize=100000)
def lemmatize(word):
    return LEMMA.lemmatize(word)

def lexical_words(words):
    return [lemmatize(w) for w in words if w not in stop_words()]

def text_fields(title, description):
    return tokens(title), tokens(description)

def sequence_words(title_words, desc_words, max_length, title_limit):
    # Preserve word order, including useful function words, for the sequence models.
    return (title_words[:title_limit] + desc_words)[:max_length]
