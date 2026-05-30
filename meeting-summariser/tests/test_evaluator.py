"""
Unit tests for the evaluation module.
"""

import pytest
from app.evaluator import (
    calculate_wer,
    calculate_compression_ratio,
    compare_with_manual_notes,
    generate_evaluation_report,
)


def test_wer_perfect_match():
    ref = "the quick brown fox"
    hyp = "the quick brown fox"
    assert calculate_wer(ref, hyp) == 0.0


def test_wer_complete_mismatch():
    ref = "hello world"
    hyp = "goodbye universe"
    wer = calculate_wer(ref, hyp)
    assert wer > 0.5


def test_wer_within_target():
    ref = "we need to complete the project by friday and submit the report"
    hyp = "we need to complete the project by friday and submit the reports"
    wer = calculate_wer(ref, hyp)
    assert wer < 0.20  # Should be well within target


def test_compression_ratio():
    original = " ".join(["word"] * 100)
    summary = " ".join(["word"] * 20)
    ratio = calculate_compression_ratio(original, summary)
    assert abs(ratio - 0.20) < 0.01


def test_manual_vs_ai_comparison():
    manual = "The team needs to submit the report by Friday and schedule a client meeting."
    ai = "The team should submit the report by Friday. A client meeting needs to be scheduled."
    result = compare_with_manual_notes(manual, ai)
    assert result["f1_score"] > 0
    assert 0 <= result["overlap_score"] <= 1


def test_evaluation_report_structure():
    report = generate_evaluation_report(
        transcript="This is a test transcript with many words to process.",
        summary="This is a test summary.",
        action_item_count=3,
        key_point_count=5,
        processing_time=12.5,
        audio_duration=300.0,
    )
    assert "audio_duration_minutes" in report
    assert "compression_ratio_percent" in report
    assert "action_items_detected" in report
    assert report["action_items_detected"] == 3
    assert report["key_points_extracted"] == 5
