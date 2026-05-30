"""
Title extractor — extracts the real title from document text or URL.
Used to show meaningful titles on video slides.
"""

import re


def extract_title_from_text(text: str, fallback: str = "Summary") -> str:
    """
    Extract the most likely title from document text.
    Tries multiple strategies:
    1. First non-trivial line (for papers/docs with title at top)
    2. Largest heading-like line
    3. Fallback to filename
    """
    if not text or not text.strip():
        return fallback

    lines = text.strip().splitlines()

    # Strategy 1: Find first short, capitalised, meaningful line (likely a title)
    for line in lines[:20]:
        line = line.strip()
        if not line:
            continue
        words = line.split()
        # Title characteristics: 3-15 words, not all lowercase, no sentence-ending punctuation mid-line
        if 3 <= len(words) <= 15:
            # Check it looks like a title (mostly capitalised or title case)
            cap_words = sum(1 for w in words if w and w[0].isupper())
            if cap_words >= len(words) * 0.5:
                # Skip lines that look like metadata
                if not re.match(r'^(date|author|by|from|to|subject|meeting|page|\d)', line, re.IGNORECASE):
                    # Clean up
                    title = re.sub(r'\s+', ' ', line).strip()
                    title = title.rstrip('.,;:')
                    if len(title) > 10:
                        return title

    # Strategy 2: Look for a line that's clearly a heading (all caps or title case, short)
    for line in lines[:30]:
        line = line.strip()
        if not line:
            continue
        if len(line) > 10 and len(line) < 120:
            if line.isupper() or line.istitle():
                return line.title()

    # Strategy 3: Use first sentence truncated
    first_sentence = re.split(r'[.!?]', text.strip())[0].strip()
    if 5 < len(first_sentence.split()) < 20:
        return first_sentence

    return fallback


def extract_title_from_url(url: str) -> str:
    """
    Extract a human-readable title from a URL.
    e.g. arxiv.org/pdf/1706.03762 → "arxiv 1706.03762"
    e.g. example.com/meeting-notes.pdf → "meeting notes"
    """
    if not url:
        return "Summary"

    # Known domains
    if "arxiv.org" in url:
        # Extract arxiv ID
        match = re.search(r'arxiv\.org/(?:pdf|abs)/(\d+\.\d+)', url)
        if match:
            return f"arXiv Paper {match.group(1)}"

    # Extract filename from URL path
    path = url.rstrip('/').split('/')[-1]
    # Remove extension
    name = re.sub(r'\.\w+$', '', path)
    # Replace separators with spaces
    name = re.sub(r'[-_]', ' ', name)
    # Remove query params
    name = name.split('?')[0].strip()

    if len(name) > 3:
        return name.title()

    # Use domain name
    try:
        from urllib.parse import urlparse
        domain = urlparse(url).hostname or ""
        domain = domain.replace("www.", "").split(".")[0]
        return domain.title() + " Document"
    except Exception:
        return "Summary"
