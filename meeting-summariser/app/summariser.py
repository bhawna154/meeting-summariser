"""
Summarisation module — produces short, meaningful bullet-point style output.
Uses TextRank for sentence ranking, then condenses into concise key points.
"""

import re
import nltk
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

for _resource in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_resource, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

STOP_WORDS = set(stopwords.words("english"))

# Patterns that signal an important/actionable sentence
IMPORTANT_PATTERNS = re.compile(
    r"\b(install|configure|setup|set up|create|build|run|execute|deploy|"
    r"download|upload|update|upgrade|restart|start|stop|enable|disable|"
    r"add|remove|delete|edit|modify|change|check|verify|test|connect|"
    r"open|close|save|export|import|login|register|access|use|apply|"
    r"need to|must|should|required|important|note|warning|step|first|"
    r"then|next|finally|make sure|ensure|follow|proceed|complete)\b",
    re.IGNORECASE,
)


def _clean(sentence: str) -> str:
    sentence = sentence.lower()
    sentence = re.sub(r"[^a-z\s]", "", sentence)
    tokens = [w for w in sentence.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


def _is_meaningful(s: str) -> bool:
    """Filter out noise — keep only sentences with real content."""
    s = s.strip()
    if len(s) < 25:
        return False
    words = s.split()
    if len(words) < 5:
        return False
    content = [w for w in words if w.lower() not in STOP_WORDS and w.isalpha()]
    if len(content) < 3:
        return False
    return True


def _shorten(sentence: str, max_words: int = 25) -> str:
    """
    Shorten a sentence to max_words while keeping it meaningful.
    Cuts at natural boundaries (comma, semicolon, colon).
    """
    # Try cutting at punctuation first
    for sep in [". ", "; ", ", ", ": "]:
        parts = sentence.split(sep)
        if len(parts) > 1 and len(parts[0].split()) >= 5:
            candidate = parts[0].strip()
            if len(candidate.split()) <= max_words:
                return candidate

    # Otherwise just truncate at word boundary
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    return " ".join(words[:max_words]) + "..."


def _deduplicate(sentences: list, threshold: float = 0.6) -> list:
    """Remove near-duplicate sentences using Jaccard similarity."""
    selected = []
    selected_sets = []
    for s in sentences:
        tokens = set(w.lower() for w in s.split() if w.lower() not in STOP_WORDS and w.isalpha())
        is_dup = False
        for existing in selected_sets:
            if tokens and existing:
                overlap = len(tokens & existing) / len(tokens | existing)
                if overlap >= threshold:
                    is_dup = True
                    break
        if not is_dup:
            selected.append(s)
            selected_sets.append(tokens)
    return selected


def _build_similarity_matrix(sentences: list) -> np.ndarray:
    cleaned = [_clean(s) for s in sentences]
    non_empty = [s for s in cleaned if s.strip()]
    if len(non_empty) < 2:
        return np.zeros((len(sentences), len(sentences)))
    try:
        vec = TfidfVectorizer(min_df=1, ngram_range=(1, 2))
        mat = vec.fit_transform(cleaned)
        sim = cosine_similarity(mat)
        np.fill_diagonal(sim, 0)
        return sim
    except Exception:
        return np.zeros((len(sentences), len(sentences)))


def textrank_summarise(transcript: str, ratio: float = 0.20) -> dict:
    """
    Produce a short, meaningful summary and key points from any text.

    Output style:
    - Summary: 3-6 concise sentences covering the main points
    - Key points: 5 short, distinct, actionable bullet points
    """
    all_sentences = sent_tokenize(transcript)
    all_sentences = [s.strip() for s in all_sentences if s.strip()]

    # Filter to meaningful sentences
    sentences = [s for s in all_sentences if _is_meaningful(s)]
    if len(sentences) < 3:
        sentences = [s for s in all_sentences if len(s.strip()) > 20]

    if not sentences:
        return {
            "summary": "Not enough content to summarise.",
            "key_points": [],
            "num_sentences_original": len(all_sentences),
            "num_sentences_summary": 0,
            "compression_ratio": 0.0,
            "summary_length_ratio": 0.0,
        }

    if len(sentences) == 1:
        short = _shorten(sentences[0])
        return {
            "summary": short,
            "key_points": [short],
            "num_sentences_original": 1,
            "num_sentences_summary": 1,
            "compression_ratio": 1.0,
            "summary_length_ratio": 1.0,
        }

    # Build similarity matrix and PageRank
    sim_matrix = _build_similarity_matrix(sentences)
    graph = nx.from_numpy_array(sim_matrix)
    try:
        scores = nx.pagerank(graph, max_iter=500, alpha=0.85)
    except nx.PowerIterationFailedConvergence:
        scores = {i: 1.0 / len(sentences) for i in range(len(sentences))}

    # Boost score for sentences with important/actionable keywords
    for i, s in enumerate(sentences):
        if IMPORTANT_PATTERNS.search(s):
            scores[i] = scores.get(i, 0) * 1.5

    ranked = sorted(scores, key=scores.get, reverse=True)

    # ── Summary: top sentences, deduplicated, in original order ──────────────
    n_summary = max(3, min(6, round(len(sentences) * ratio)))
    summary_candidates = _deduplicate([sentences[i] for i in ranked], threshold=0.55)
    summary_indices = sorted(
        [sentences.index(s) for s in summary_candidates[:n_summary] if s in sentences]
    )
    summary_sentences = [_shorten(sentences[i], max_words=30) for i in summary_indices]
    summary_text = " ".join(summary_sentences)

    # ── Key points: top 5, short, distinct, actionable ───────────────────────
    # Prefer sentences with action keywords
    action_ranked = sorted(
        range(len(sentences)),
        key=lambda i: (
            scores.get(i, 0) * (2.0 if IMPORTANT_PATTERNS.search(sentences[i]) else 1.0)
        ),
        reverse=True,
    )
    kp_candidates = _deduplicate([sentences[i] for i in action_ranked[:20]], threshold=0.45)
    key_points = [_shorten(s, max_words=20) for s in kp_candidates[:5]]

    # Metrics
    original_words = len(transcript.split())
    summary_words  = len(summary_text.split())
    compression_ratio    = round(summary_words / original_words, 4) if original_words > 0 else 0.0
    summary_length_ratio = round(len(summary_sentences) / max(len(all_sentences), 1), 4)

    return {
        "summary": summary_text,
        "key_points": key_points,
        "num_sentences_original": len(all_sentences),
        "num_sentences_summary": len(summary_sentences),
        "compression_ratio": compression_ratio,
        "summary_length_ratio": summary_length_ratio,
    }
