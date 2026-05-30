"""
Advanced analysis module — sentiment, topics, language detection,
email draft generation, and timeline extraction.
"""

import re
import nltk
from collections import Counter
from nltk.tokenize import sent_tokenize, word_tokenize

for _r in ("punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger"):
    nltk.download(_r, quiet=True)

from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words("english"))


# ── Language Detection ────────────────────────────────────────────────────────

def detect_language(text: str) -> dict:
    """Detect the language of the text."""
    try:
        from langdetect import detect, detect_langs
        lang_code = detect(text[:2000])
        probs = detect_langs(text[:2000])
        confidence = round(probs[0].prob * 100, 1) if probs else 0

        lang_names = {
            "en": "English", "hi": "Hindi", "fr": "French", "de": "German",
            "es": "Spanish", "zh-cn": "Chinese", "ar": "Arabic", "ja": "Japanese",
            "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "it": "Italian",
        }
        return {
            "code": lang_code,
            "name": lang_names.get(lang_code, lang_code.upper()),
            "confidence": confidence,
        }
    except Exception:
        return {"code": "en", "name": "English", "confidence": 0}


# ── Sentiment Analysis ────────────────────────────────────────────────────────

def analyse_sentiment(text: str) -> dict:
    """
    Analyse overall sentiment of the text.
    Returns polarity, subjectivity, label, and per-sentence breakdown.
    """
    try:
        from textblob import TextBlob
        blob = TextBlob(text[:5000])
        polarity    = round(blob.sentiment.polarity, 3)
        subjectivity = round(blob.sentiment.subjectivity, 3)

        if polarity > 0.15:
            label = "Positive"
            emoji = "😊"
        elif polarity < -0.15:
            label = "Negative"
            emoji = "😟"
        else:
            label = "Neutral"
            emoji = "😐"

        # Per-sentence sentiment for top 5 sentences
        sentences = sent_tokenize(text)[:20]
        sentence_sentiments = []
        for s in sentences:
            if len(s.split()) < 5:
                continue
            sb = TextBlob(s)
            p = round(sb.sentiment.polarity, 2)
            sentence_sentiments.append({
                "text": s[:100] + ("..." if len(s) > 100 else ""),
                "polarity": p,
                "label": "Positive" if p > 0.1 else ("Negative" if p < -0.1 else "Neutral"),
            })

        return {
            "polarity": polarity,
            "subjectivity": subjectivity,
            "label": label,
            "emoji": emoji,
            "description": _sentiment_description(polarity, subjectivity),
            "sentences": sentence_sentiments[:5],
        }
    except Exception as e:
        return {
            "polarity": 0, "subjectivity": 0,
            "label": "Neutral", "emoji": "😐",
            "description": "Sentiment analysis unavailable.",
            "sentences": [],
        }


def _sentiment_description(polarity: float, subjectivity: float) -> str:
    tone = "positive" if polarity > 0.15 else ("negative" if polarity < -0.15 else "neutral")
    style = "subjective/opinion-based" if subjectivity > 0.5 else "objective/factual"
    intensity = "strongly" if abs(polarity) > 0.4 else ("moderately" if abs(polarity) > 0.15 else "slightly")
    return f"The content is {intensity} {tone} and {style}."


# ── Topic Tagging ─────────────────────────────────────────────────────────────

# Domain keyword maps
TOPIC_KEYWORDS = {
    "Technology":    ["software", "hardware", "api", "code", "server", "database", "cloud", "deploy",
                      "install", "configure", "network", "system", "application", "docker", "kubernetes"],
    "Business":      ["revenue", "profit", "budget", "sales", "marketing", "strategy", "client",
                      "customer", "product", "market", "growth", "investment", "stakeholder"],
    "Project Mgmt":  ["deadline", "milestone", "sprint", "task", "deliverable", "timeline", "scope",
                      "requirement", "backlog", "priority", "resource", "schedule", "plan"],
    "HR / People":   ["team", "hire", "onboard", "performance", "review", "training", "employee",
                      "manager", "role", "responsibility", "feedback", "culture"],
    "Finance":       ["cost", "expense", "invoice", "payment", "tax", "accounting", "financial",
                      "report", "audit", "forecast", "cash", "fund"],
    "Legal":         ["contract", "agreement", "compliance", "regulation", "policy", "legal",
                      "terms", "condition", "liability", "intellectual", "property"],
    "Design / UX":   ["design", "ui", "ux", "wireframe", "prototype", "user", "interface",
                      "layout", "color", "font", "accessibility", "figma"],
    "Data / AI":     ["data", "model", "training", "dataset", "machine learning", "ai", "analytics",
                      "pipeline", "feature", "accuracy", "prediction", "neural"],
    "Security":      ["security", "authentication", "authorization", "encrypt", "vulnerability",
                      "firewall", "access", "permission", "token", "password", "ssl"],
    "DevOps":        ["ci", "cd", "pipeline", "build", "test", "deploy", "monitor", "log",
                      "container", "kubernetes", "jenkins", "github", "git"],
}


def extract_topics(text: str) -> list:
    """Extract relevant topic tags from text."""
    text_lower = text.lower()
    topic_scores = {}

    for topic, keywords in TOPIC_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            topic_scores[topic] = score

    # Return top 4 topics sorted by relevance
    sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
    return [t[0] for t in sorted_topics[:4]]


# ── Timeline Extraction ───────────────────────────────────────────────────────

TIME_PATTERNS = re.compile(
    r"\b(\d{1,2}:\d{2}(?:\s?[ap]m)?|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}|"
    r"(?:today|tomorrow|yesterday|next week|last week|next month|this week)|"
    r"(?:q[1-4]\s+\d{4}|\d{4})|"
    r"(?:by|before|until|on|at)\s+\w+)\b",
    re.IGNORECASE,
)


def extract_timeline(text: str) -> list:
    """
    Extract time-referenced events from text.
    Returns list of {time, event} dicts.
    """
    sentences = sent_tokenize(text)
    timeline = []

    for sentence in sentences:
        matches = TIME_PATTERNS.findall(sentence)
        if matches:
            # Clean up the time reference
            time_ref = matches[0].strip()
            # Shorten the event description
            event = sentence.strip()
            if len(event.split()) > 20:
                event = " ".join(event.split()[:20]) + "..."
            timeline.append({
                "time": time_ref,
                "event": event,
            })

    # Deduplicate by event similarity
    seen = set()
    unique = []
    for item in timeline:
        key = item["event"][:40]
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique[:10]


# ── Email Draft Generator ─────────────────────────────────────────────────────

def generate_email_draft(
    summary: str,
    action_items: list,
    key_points: list,
    audio_filename: str = "meeting",
) -> str:
    """
    Generate a professional follow-up email draft from meeting results.
    """
    meeting_name = audio_filename.replace("_", " ").replace("-", " ")
    # Remove file extension
    meeting_name = re.sub(r"\.\w+$", "", meeting_name).strip().title()
    if not meeting_name or meeting_name.lower() in ("meeting", "audio", "recording"):
        meeting_name = "Our Meeting"

    lines = []
    lines.append("Subject: Follow-up: " + meeting_name)
    lines.append("")
    lines.append("Hi Team,")
    lines.append("")
    lines.append("Thank you for joining the meeting. Here is a quick summary of what was discussed and the next steps.")
    lines.append("")

    if summary:
        lines.append("📋 SUMMARY")
        lines.append("-" * 40)
        # Take first 2 sentences of summary
        summary_sentences = sent_tokenize(summary)[:2]
        for s in summary_sentences:
            lines.append(s)
        lines.append("")

    if key_points:
        lines.append("🔑 KEY POINTS DISCUSSED")
        lines.append("-" * 40)
        for i, point in enumerate(key_points[:5], 1):
            lines.append(f"  {i}. {point}")
        lines.append("")

    if action_items:
        lines.append("✅ ACTION ITEMS")
        lines.append("-" * 40)
        for i, item in enumerate(action_items[:8], 1):
            text = item.get("text", "")
            assignee = item.get("assignee", "")
            deadline = " [Has Deadline]" if item.get("has_deadline") else ""
            assignee_str = f" — {assignee}" if assignee else ""
            lines.append(f"  {i}. {text}{assignee_str}{deadline}")
        lines.append("")

    lines.append("Please review the action items and confirm your responsibilities.")
    lines.append("Feel free to reach out if you have any questions.")
    lines.append("")
    lines.append("Best regards,")
    lines.append("[Your Name]")

    return "\n".join(lines)


# ── Word Frequency / Key Terms ────────────────────────────────────────────────

def extract_key_terms(text: str, top_n: int = 10) -> list:
    """Extract the most frequent meaningful terms from text."""
    try:
        words = word_tokenize(text.lower())
        # Keep only alphabetic words, remove stopwords, min length 4
        filtered = [
            w for w in words
            if w.isalpha() and w not in STOP_WORDS and len(w) >= 4
        ]
        counts = Counter(filtered)
        return [{"term": term, "count": count} for term, count in counts.most_common(top_n)]
    except Exception:
        return []


# ── Full Analysis ─────────────────────────────────────────────────────────────

def run_full_analysis(
    text: str,
    summary: str,
    action_items: list,
    key_points: list,
    audio_filename: str = "meeting",
) -> dict:
    """Run all analysis modules and return combined results."""
    return {
        "language":    detect_language(text),
        "sentiment":   analyse_sentiment(text),
        "topics":      extract_topics(text),
        "timeline":    extract_timeline(text),
        "key_terms":   extract_key_terms(text, top_n=10),
        "email_draft": generate_email_draft(summary, action_items, key_points, audio_filename),
    }
