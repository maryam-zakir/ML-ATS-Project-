import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# ── Auto-download NLTK data ────────────────────────────────────
def ensure_nltk_data():
    for resource, path in [
        ("punkt",     "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


ensure_nltk_data()
STOP_WORDS = set(stopwords.words("english"))


# ── Clean resume text ──────────────────────────────────────────
def clean_resume_text(text: str) -> str:
    """Normalize resume text for ML vectorization."""
    text = re.sub(r'http\S+|www\.\S+', '', text)          # remove URLs
    text = re.sub(r'\S+@\S+', '', text)                    # remove emails
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)              # keep only letters
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()

    try:
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
        return ' '.join(tokens)
    except Exception:
        # Fallback: simple split
        return ' '.join([w for w in text.split() if w not in STOP_WORDS and len(w) > 2])


# ── Extract top keywords ───────────────────────────────────────
def extract_keywords(text: str) -> list:
    """Return unique meaningful keywords from text."""
    cleaned = clean_resume_text(text)
    seen, keywords = set(), []
    for w in cleaned.split():
        if w not in seen and len(w) > 3:
            seen.add(w)
            keywords.append(w)
    return keywords[:60]


# ── Keyword overlap between resume and JD ─────────────────────
def compute_keyword_overlap(resume_text: str, jd_text: str) -> dict:
    """Find matching and missing keywords between resume and job description."""
    resume_kw = set(extract_keywords(resume_text))
    jd_kw     = set(extract_keywords(jd_text))

    matched = resume_kw & jd_kw
    missing = jd_kw - resume_kw

    match_pct = round((len(matched) / max(len(jd_kw), 1)) * 100, 1)

    return {
        "matched_keywords": sorted(list(matched))[:20],
        "missing_keywords": sorted(list(missing))[:20],
        "keyword_match_score": match_pct
    }