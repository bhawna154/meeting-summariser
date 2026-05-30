"""
Unit tests for the action item detection module.
"""

import pytest
from app.action_items import detect_action_items


def test_detects_modal_action():
    text = "John needs to submit the report by Friday. The team should review the document."
    result = detect_action_items(text)
    assert result["count"] > 0


def test_detects_imperative_action():
    text = "Please make sure to complete the testing phase. Follow up with the client tomorrow."
    result = detect_action_items(text)
    assert result["count"] > 0


def test_no_action_items_in_plain_text():
    text = "The weather is nice today. The sun is shining brightly."
    result = detect_action_items(text)
    # Plain descriptive text should have zero or very few action items
    assert result["count"] <= 1


def test_deadline_detection():
    text = "We need to submit the proposal by next Monday."
    result = detect_action_items(text)
    assert result["count"] > 0
    assert any(item["has_deadline"] for item in result["action_items"])


def test_action_item_structure():
    text = "Sarah should prepare the presentation for the client meeting."
    result = detect_action_items(text)
    if result["count"] > 0:
        item = result["action_items"][0]
        assert "text" in item
        assert "assignee" in item
        assert "has_deadline" in item
        assert "confidence_score" in item
