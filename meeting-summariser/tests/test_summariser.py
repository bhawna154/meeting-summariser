"""
Unit tests for the summarisation module.
"""

import pytest
from app.summariser import textrank_summarise


SAMPLE_TRANSCRIPT = """
Good morning everyone. Today we are going to discuss the quarterly sales report and the upcoming product launch.
The sales team has exceeded their targets by fifteen percent this quarter, which is a great achievement.
We need to review the marketing strategy for the new product before the end of this month.
John will prepare the detailed financial report and share it with the team by Friday.
The engineering team should complete the testing phase by next Wednesday.
We also need to schedule a follow-up meeting with the client to discuss their requirements.
Please make sure all action items are completed before the next sprint review.
The design team needs to submit the final mockups by tomorrow morning.
Everyone should review the project timeline and confirm their availability for the demo next week.
Thank you all for your hard work and dedication to this project.
"""


def test_summary_not_empty():
    result = textrank_summarise(SAMPLE_TRANSCRIPT)
    assert result["summary"] != ""


def test_compression_ratio_within_target():
    result = textrank_summarise(SAMPLE_TRANSCRIPT, ratio=0.20)
    ratio = result["compression_ratio"]
    # Allow a slightly wider range due to sentence boundary effects
    assert 0.10 <= ratio <= 0.40, f"Compression ratio {ratio} out of expected range"


def test_key_points_extracted():
    result = textrank_summarise(SAMPLE_TRANSCRIPT)
    assert len(result["key_points"]) > 0
    assert len(result["key_points"]) <= 5


def test_single_sentence():
    result = textrank_summarise("This is a single sentence.")
    assert result["summary"] == "This is a single sentence."


def test_empty_transcript():
    result = textrank_summarise("")
    assert result["summary"] == ""
    assert result["key_points"] == []
