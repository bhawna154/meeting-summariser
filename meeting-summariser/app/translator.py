"""
Translation module — translates summary, key points, action items,
and flashcards into the user's chosen output language.
Uses deep-translator (Google Translate) — free, no API key needed.
"""

# Supported output languages
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "zh-CN": "Chinese (Simplified)",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
    "bn": "Bengali",
    "pa": "Punjabi",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
}


def _translate(text: str, target_lang: str) -> str:
    """Translate a single string to target language."""
    if not text or not text.strip():
        return text
    if target_lang == "en":
        return text  # no translation needed
    try:
        from deep_translator import GoogleTranslator
        # Google Translate has a 5000 char limit per request
        if len(text) <= 4500:
            return GoogleTranslator(source="auto", target=target_lang).translate(text)
        # Split long text into chunks
        chunks = [text[i:i+4500] for i in range(0, len(text), 4500)]
        translated_chunks = [
            GoogleTranslator(source="auto", target=target_lang).translate(chunk)
            for chunk in chunks
        ]
        return " ".join(translated_chunks)
    except Exception as e:
        print(f"[Translator] Translation failed: {e}")
        return text  # return original if translation fails


def translate_results(results: dict, target_lang: str) -> dict:
    """
    Translate all user-facing output fields in the results dict.
    Modifies and returns the dict with translated content.
    """
    if not target_lang or target_lang == "en":
        return results

    print(f"[Translator] Translating output to {SUPPORTED_LANGUAGES.get(target_lang, target_lang)}...")

    # Translate summary
    if results.get("summary"):
        results["summary"] = _translate(results["summary"], target_lang)

    # Translate key points
    if results.get("key_points"):
        results["key_points"] = [
            _translate(kp, target_lang) for kp in results["key_points"]
        ]

    # Translate action items
    if results.get("action_items"):
        for item in results["action_items"]:
            if item.get("text"):
                item["text"] = _translate(item["text"], target_lang)

    # Translate flashcards
    if results.get("flashcards"):
        for card in results["flashcards"]:
            if card.get("question"):
                card["question"] = _translate(card["question"], target_lang)
            if card.get("answer"):
                card["answer"] = _translate(card["answer"], target_lang)

    # Translate analysis email draft
    if results.get("analysis") and results["analysis"].get("email_draft"):
        results["analysis"]["email_draft"] = _translate(
            results["analysis"]["email_draft"], target_lang
        )

    # Add language info to results
    results["output_language"] = target_lang
    results["output_language_name"] = SUPPORTED_LANGUAGES.get(target_lang, target_lang)

    return results
