"""
Action Item Detection using NLP keyword and pattern matching.
Detects tasks, assignments, deadlines, and follow-up items from meeting transcripts.
"""

import re
import spacy
import nltk
from nltk.tokenize import sent_tokenize

# Download NLTK data if needed
for _resource in ("punkt", "punkt_tab"):
    nltk.download(_resource, quiet=True)

# Load spaCy model (small English model)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
    nlp = spacy.load("en_core_web_sm")


# ── Keyword patterns that signal an action item ──────────────────────────────

# Modal + verb patterns (e.g., "we need to", "you should", "must complete")
MODAL_PATTERNS = re.compile(
    r"\b(need to|needs to|have to|has to|must|should|shall|will|going to|"
    r"required to|supposed to|expected to|ought to)\b",
    re.IGNORECASE,
)

# Imperative / assignment phrases
ASSIGNMENT_PATTERNS = re.compile(
    r"\b(please|kindly|make sure|ensure|don't forget|remember to|"
    r"follow up|follow-up|action item|task|assign|assigned to|"
    r"responsible for|take care of|handle|complete|submit|send|"
    r"prepare|review|update|schedule|book|arrange|coordinate|"
    r"check|verify|confirm|report|present|deliver|implement|"
    r"create|build|test|fix|resolve|address|discuss|decide|"
    r"approve|sign off|get back to|reach out|contact|notify)\b",
    re.IGNORECASE,
)

# Deadline / time reference patterns
DEADLINE_PATTERNS = re.compile(
    r"\b(by|before|until|deadline|due|no later than|end of|"
    r"tomorrow|today|next week|next month|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|january|february|march|april|"
    r"may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)

# First-person plural ownership signals
OWNERSHIP_PATTERNS = re.compile(
    r"\b(we|our team|the team|everyone|all of us|i will|i'll|"
    r"you will|you'll|they will|they'll)\b",
    re.IGNORECASE,
)


def _score_sentence(sentence: str) -> int:
    """
    Score a sentence based on how many action-item signals it contains.
    Higher score = more likely to be an action item.
    """
    score = 0
    if MODAL_PATTERNS.search(sentence):
        score += 2
    if ASSIGNMENT_PATTERNS.search(sentence):
        score += 2
    if DEADLINE_PATTERNS.search(sentence):
        score += 1
    if OWNERSHIP_PATTERNS.search(sentence):
        score += 1
    return score


def _extract_assignee(sentence: str) -> str:
    """
    Use spaCy NER to attempt to extract a person or organisation name
    as the likely assignee. Returns empty string if none found.
    """
    doc = nlp(sentence)
    for ent in doc.ents:
        if ent.label_ in ("PERSON", "ORG"):
            return ent.text
    return ""


def detect_action_items(transcript: str, score_threshold: int = 2) -> dict:
    """
    Detect action items from a meeting transcript.

    Args:
        transcript: Full meeting transcript text.
        score_threshold: Minimum signal score for a sentence to be flagged.

    Returns dict with:
        - action_items (list[dict]): Each item has 'text', 'assignee', 'has_deadline'
        - count (int): Total number of action items detected
    """
    sentences = sent_tokenize(transcript)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    action_items = []

    for sentence in sentences:
        score = _score_sentence(sentence)
        if score >= score_threshold:
            assignee = _extract_assignee(sentence)
            has_deadline = bool(DEADLINE_PATTERNS.search(sentence))
            action_items.append({
                "text": sentence,
                "assignee": assignee,
                "has_deadline": has_deadline,
                "confidence_score": score,
            })

    # Sort by confidence score descending
    action_items.sort(key=lambda x: x["confidence_score"], reverse=True)

    # Shorten action item text to be concise
    for item in action_items:
        text = item["text"]
        # Cut at natural boundaries
        for sep in [". ", "; ", ", and ", " - "]:
            if sep in text and len(text.split(sep)[0].split()) >= 5:
                text = text.split(sep)[0].strip()
                break
        # Truncate if still too long
        words = text.split()
        if len(words) > 20:
            text = " ".join(words[:20]) + "..."
        item["text"] = text

    return {
        "action_items": action_items,
        "count": len(action_items),
    }
