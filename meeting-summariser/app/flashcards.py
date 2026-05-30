"""
Flashcard Generator — creates study-ready Q&A flashcards from any text.
Uses key terms, definitions, and important concepts extracted from the content.
"""

import re
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords

for _r in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_r, quiet=True)

STOP_WORDS = set(stopwords.words("english"))

# Patterns that indicate a definition or explanation
DEFINITION_PATTERNS = [
    re.compile(r"(.+?)\s+(?:is|are|was|were|refers to|means|defined as|known as)\s+(.+)", re.IGNORECASE),
    re.compile(r"(.+?)\s*:\s*(.{30,})", re.IGNORECASE),
]

# Patterns that indicate a key fact or concept
CONCEPT_PATTERNS = re.compile(
    r"\b(the key|the main|the primary|the most important|the goal|the purpose|"
    r"the objective|the result|the conclusion|the finding|the approach|"
    r"the method|the technique|the idea|the concept|the principle|"
    r"importantly|notably|significantly|essentially|fundamentally|"
    r"in summary|in conclusion|therefore|thus|hence|as a result)\b",
    re.IGNORECASE,
)

# Action/task patterns for meeting-style flashcards
ACTION_PATTERNS = re.compile(
    r"\b(need to|must|should|will|has to|have to|responsible for|"
    r"assigned to|deadline|by|before|complete|deliver|submit|review|"
    r"follow up|schedule|coordinate|ensure|implement|deploy)\b",
    re.IGNORECASE,
)


def _clean_sentence(s: str) -> str:
    """Remove citations, brackets, extra whitespace."""
    s = re.sub(r'\[\d+\]', '', s)       # remove [1], [2] citations
    s = re.sub(r'\s+', ' ', s)          # collapse whitespace
    return s.strip()


def _is_good_sentence(s: str) -> bool:
    """Check if sentence is suitable for a flashcard."""
    words = s.split()
    if len(words) < 8 or len(words) > 60:
        return False
    alpha_ratio = sum(c.isalpha() for c in s) / max(len(s), 1)
    if alpha_ratio < 0.6:
        return False
    return True


def _make_question_from_sentence(sentence: str) -> str:
    """
    Convert a statement into a question.
    Uses simple heuristics to form meaningful questions.
    """
    s = sentence.strip().rstrip('.')

    # Definition pattern: "X is Y" → "What is X?"
    for pat in DEFINITION_PATTERNS:
        m = pat.match(s)
        if m:
            subject = m.group(1).strip()
            if len(subject.split()) <= 6:
                return f"What is {subject}?"

    # Concept pattern: starts with "The key/main/primary..."
    if re.match(r'^the (key|main|primary|most important|goal|purpose|objective)', s, re.IGNORECASE):
        return f"What is {s[:50]}...?" if len(s) > 50 else f"What is {s}?"

    # Action pattern: convert to "Who/What needs to..."
    if ACTION_PATTERNS.search(s):
        return f"What action is required: {s[:60]}...?" if len(s) > 60 else f"What action is required here?"

    # Default: "What does the following mean?" with first few words as hint
    words = s.split()
    hint = " ".join(words[:5])
    return f"Complete or explain: '{hint}...'"


def generate_flashcards(
    text: str,
    key_points: list = None,
    action_items: list = None,
    topics: list = None,
    max_cards: int = 10,
) -> list:
    """
    Generate flashcards from text content.

    Returns list of dicts:
    {
        "question": str,
        "answer": str,
        "category": str,   # "Concept", "Definition", "Action Item", "Key Point"
        "difficulty": str  # "Easy", "Medium", "Hard"
    }
    """
    flashcards = []

    # ── 1. Flashcards from Key Points ────────────────────────────────────────
    if key_points:
        for i, point in enumerate(key_points[:5]):
            point = _clean_sentence(point)
            if not _is_good_sentence(point):
                continue
            question = _make_question_from_sentence(point)
            flashcards.append({
                "question": question,
                "answer": point,
                "category": "Key Point",
                "difficulty": "Medium",
            })

    # ── 2. Flashcards from Action Items ──────────────────────────────────────
    if action_items:
        for item in action_items[:3]:
            text_item = item.get("text", "")
            assignee = item.get("assignee", "")
            if not text_item or len(text_item.split()) < 5:
                continue
            question = f"Who is responsible for: '{text_item[:60]}'?" if assignee else f"What needs to be done: '{text_item[:60]}'?"
            answer = text_item
            if assignee:
                answer += f" (Assigned to: {assignee})"
            if item.get("has_deadline"):
                answer += " [Has a deadline]"
            flashcards.append({
                "question": question,
                "answer": answer,
                "category": "Action Item",
                "difficulty": "Easy",
            })

    # ── 3. Flashcards from Definition Sentences in Text ──────────────────────
    sentences = sent_tokenize(text)
    definition_cards = []
    for s in sentences:
        s = _clean_sentence(s)
        if not _is_good_sentence(s):
            continue
        for pat in DEFINITION_PATTERNS:
            m = pat.match(s)
            if m:
                subject = m.group(1).strip()
                definition = m.group(2).strip()
                if len(subject.split()) <= 6 and len(definition.split()) >= 5:
                    definition_cards.append({
                        "question": f"What is {subject}?",
                        "answer": s,
                        "category": "Definition",
                        "difficulty": "Hard",
                    })
                    break
        if len(definition_cards) >= 4:
            break

    flashcards.extend(definition_cards[:4])

    # ── 4. Flashcards from Concept Sentences ─────────────────────────────────
    concept_cards = []
    for s in sentences:
        s = _clean_sentence(s)
        if not _is_good_sentence(s):
            continue
        if CONCEPT_PATTERNS.search(s) and len(s.split()) >= 10:
            question = _make_question_from_sentence(s)
            concept_cards.append({
                "question": question,
                "answer": s,
                "category": "Concept",
                "difficulty": "Medium",
            })
        if len(concept_cards) >= 3:
            break

    flashcards.extend(concept_cards[:3])

    # ── 5. Topic Overview Card ────────────────────────────────────────────────
    if topics and len(topics) > 0:
        flashcards.append({
            "question": "What are the main topics covered in this content?",
            "answer": ", ".join(topics),
            "category": "Overview",
            "difficulty": "Easy",
        })

    # Deduplicate by answer similarity
    seen_answers = set()
    unique_cards = []
    for card in flashcards:
        key = card["answer"][:40].lower()
        if key not in seen_answers:
            seen_answers.add(key)
            unique_cards.append(card)

    return unique_cards[:max_cards]
