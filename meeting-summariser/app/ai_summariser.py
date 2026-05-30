"""
AI-powered summarisation using Facebook BART-large-CNN.
Produces abstractive summaries — rewrites content in its own words,
not just copy-pasting sentences like TextRank.
Falls back to improved TextRank if model unavailable.
"""

import re
import nltk
from nltk.tokenize import sent_tokenize

for _r in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_r, quiet=True)

_bart_pipeline = None
_bart_available = False


def _load_bart():
    global _bart_pipeline, _bart_available
    if _bart_pipeline is not None:
        return _bart_available
    try:
        from transformers import pipeline
        print("[AI Summariser] Loading BART model (first run may take a minute)...")
        _bart_pipeline = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=-1,  # CPU
        )
        _bart_available = True
        print("[AI Summariser] BART model loaded.")
    except Exception as e:
        print(f"[AI Summariser] BART unavailable ({e}), using TextRank fallback.")
        _bart_available = False
    return _bart_available


def _chunk_text(text: str, max_words: int = 900) -> list:
    """Split text into chunks that fit BART's token limit."""
    sentences = sent_tokenize(text)
    chunks, current, count = [], [], 0
    for s in sentences:
        wc = len(s.split())
        if count + wc > max_words and current:
            chunks.append(" ".join(current))
            current, count = [s], wc
        else:
            current.append(s)
            count += wc
    if current:
        chunks.append(" ".join(current))
    return chunks


def bart_summarise(text: str, ratio: float = 0.20) -> str:
    """
    Summarise text using BART. Returns a clean paragraph summary.
    """
    if not _load_bart():
        return None

    words = text.split()
    if len(words) < 50:
        return text

    chunks = _chunk_text(text, max_words=900)
    summaries = []

    for chunk in chunks:
        chunk_words = len(chunk.split())
        max_len = max(60, min(200, int(chunk_words * 0.35)))
        min_len = max(30, int(max_len * 0.4))
        try:
            result = _bart_pipeline(
                chunk,
                max_length=max_len,
                min_length=min_len,
                do_sample=False,
                truncation=True,
            )
            summaries.append(result[0]["summary_text"])
        except Exception:
            pass

    if not summaries:
        return None

    # If multiple chunks, summarise the summaries
    combined = " ".join(summaries)
    if len(chunks) > 1 and len(combined.split()) > 200:
        try:
            final = _bart_pipeline(
                combined,
                max_length=200,
                min_length=60,
                do_sample=False,
                truncation=True,
            )
            return final[0]["summary_text"]
        except Exception:
            pass

    return combined


def extract_key_points_ai(text: str, n: int = 5) -> list:
    """
    Extract key points using BART — summarise each section separately
    to get distinct, meaningful points.
    """
    if not _load_bart():
        return []

    sentences = sent_tokenize(text)
    if len(sentences) < 5:
        return [s.strip() for s in sentences[:n]]

    # Divide into n sections and summarise each
    chunk_size = max(1, len(sentences) // n)
    key_points = []

    for i in range(0, len(sentences), chunk_size):
        section = " ".join(sentences[i:i + chunk_size])
        if len(section.split()) < 20:
            continue
        try:
            result = _bart_pipeline(
                section,
                max_length=40,
                min_length=10,
                do_sample=False,
                truncation=True,
            )
            point = result[0]["summary_text"].strip()
            if point and len(point) > 10:
                key_points.append(point)
        except Exception:
            pass

        if len(key_points) >= n:
            break

    return key_points[:n]
