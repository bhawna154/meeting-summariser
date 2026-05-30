"""
Evaluation module for measuring system performance.
Computes WER, compression ratio, summary length ratio, and
comparison between manual notes and AI-generated summary.
"""

import re
import math
import nltk
from jiwer import wer as compute_wer
from nltk.tokenize import sent_tokenize, word_tokenize

for _resource in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_resource, quiet=True)

from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


# ── Word Error Rate ───────────────────────────────────────────────────────────

def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate between a reference (ground truth) transcript
    and the Whisper-generated hypothesis transcript.

    WER = (Substitutions + Deletions + Insertions) / Total Reference Words
    Target: WER < 20% (0.20)

    Returns WER as a float (e.g., 0.15 = 15%).
    """
    if not reference.strip() or not hypothesis.strip():
        return 1.0
    error_rate = compute_wer(reference.lower(), hypothesis.lower())
    return round(error_rate, 4)


# ── Compression Ratio ─────────────────────────────────────────────────────────

def calculate_compression_ratio(original_text: str, summary_text: str) -> float:
    """
    Compression ratio = summary word count / original word count.
    Target range: 0.15–0.25 (15–25% of original).
    """
    original_words = len(original_text.split())
    summary_words = len(summary_text.split())
    if original_words == 0:
        return 0.0
    return round(summary_words / original_words, 4)


# ── Summary Length Ratio ──────────────────────────────────────────────────────

def calculate_summary_length_ratio(original_text: str, summary_text: str) -> float:
    """
    Summary length ratio based on sentence count.
    """
    original_sentences = sent_tokenize(original_text)
    summary_sentences = sent_tokenize(summary_text)
    if len(original_sentences) == 0:
        return 0.0
    return round(len(summary_sentences) / len(original_sentences), 4)


# ── Manual vs AI Comparison ───────────────────────────────────────────────────

def _tokenize_clean(text: str) -> set:
    """Tokenise and remove stopwords for overlap comparison."""
    tokens = word_tokenize(text.lower())
    return {t for t in tokens if t.isalpha() and t not in STOP_WORDS}


def compare_with_manual_notes(manual_notes: str, ai_summary: str) -> dict:
    """
    Compare manually written notes with the AI-generated summary.

    Computes:
        - overlap_score: Jaccard similarity of content words
        - precision: fraction of AI words found in manual notes
        - recall: fraction of manual note words found in AI summary
        - f1_score: harmonic mean of precision and recall
        - unique_to_ai: important words only in AI summary
        - unique_to_manual: important words only in manual notes
    """
    manual_tokens = _tokenize_clean(manual_notes)
    ai_tokens = _tokenize_clean(ai_summary)

    if not manual_tokens and not ai_tokens:
        return {
            "overlap_score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "unique_to_ai": [],
            "unique_to_manual": [],
        }

    intersection = manual_tokens & ai_tokens
    union = manual_tokens | ai_tokens

    overlap_score = round(len(intersection) / len(union), 4) if union else 0.0
    precision = round(len(intersection) / len(ai_tokens), 4) if ai_tokens else 0.0
    recall = round(len(intersection) / len(manual_tokens), 4) if manual_tokens else 0.0
    f1 = round(
        2 * precision * recall / (precision + recall), 4
    ) if (precision + recall) > 0 else 0.0

    return {
        "overlap_score": overlap_score,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "unique_to_ai": sorted(ai_tokens - manual_tokens)[:10],
        "unique_to_manual": sorted(manual_tokens - ai_tokens)[:10],
    }


# ── Full Evaluation Report ────────────────────────────────────────────────────

def generate_evaluation_report(
    transcript: str,
    summary: str,
    action_item_count: int,
    key_point_count: int,
    processing_time: float,
    audio_duration: float,
    reference_transcript: str = "",
    manual_notes: str = "",
) -> dict:
    """
    Generate a complete evaluation report for a processed meeting.

    Returns a dict with all measurable parameters defined in the project proposal.
    """
    report = {}

    # Audio duration
    report["audio_duration_seconds"] = round(audio_duration, 2)
    report["audio_duration_minutes"] = round(audio_duration / 60, 2)

    # Processing time
    report["processing_time_seconds"] = round(processing_time, 2)

    # Word counts
    report["transcript_word_count"] = len(transcript.split())
    report["summary_word_count"] = len(summary.split())

    # Compression ratio (target: 15–25%)
    report["compression_ratio"] = calculate_compression_ratio(transcript, summary)
    report["compression_ratio_percent"] = round(report["compression_ratio"] * 100, 2)
    report["compression_within_target"] = 15.0 <= report["compression_ratio_percent"] <= 25.0

    # Summary length ratio
    report["summary_length_ratio"] = calculate_summary_length_ratio(transcript, summary)
    report["summary_length_ratio_percent"] = round(report["summary_length_ratio"] * 100, 2)

    # Key points and action items
    report["key_points_extracted"] = key_point_count
    report["action_items_detected"] = action_item_count

    # WER (only if reference transcript provided)
    if reference_transcript.strip():
        wer_value = calculate_wer(reference_transcript, transcript)
        report["word_error_rate"] = wer_value
        report["word_error_rate_percent"] = round(wer_value * 100, 2)
        report["wer_within_target"] = wer_value < 0.20
    else:
        report["word_error_rate"] = None
        report["word_error_rate_percent"] = None
        report["wer_within_target"] = None

    # Manual vs AI comparison (only if manual notes provided)
    if manual_notes.strip():
        report["manual_vs_ai_comparison"] = compare_with_manual_notes(manual_notes, summary)
    else:
        report["manual_vs_ai_comparison"] = None

    return report
