"""
Main processing pipeline.
Orchestrates: transcription → AI summarisation → action items →
              analysis (sentiment, topics, timeline, email) → evaluation → PDF.
"""

import os
import time
from app.transcriber import load_model, transcribe_audio
from app.summariser import textrank_summarise
from app.action_items import detect_action_items
from app.evaluator import generate_evaluation_report
from app.pdf_report import generate_pdf_report
from app.analyser import run_full_analysis
from app.flashcards import generate_flashcards

_whisper_model = None


def get_whisper_model(model_size: str = "base"):
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = load_model(model_size)
    return _whisper_model


def _run_summarisation(text: str, ratio: float) -> dict:
    """
    Try BART AI summarisation first, fall back to TextRank.
    """
    # Try BART
    try:
        from app.ai_summariser import bart_summarise, extract_key_points_ai
        print("[Pipeline] Trying BART AI summarisation...")
        bart_summary = bart_summarise(text, ratio=ratio)
        if bart_summary:
            key_points = extract_key_points_ai(text, n=5)
            if not key_points:
                # Fallback key points from TextRank
                tr = textrank_summarise(text, ratio=ratio)
                key_points = tr["key_points"]
            # Get metrics from TextRank
            tr = textrank_summarise(text, ratio=ratio)
            return {
                "summary": bart_summary,
                "key_points": key_points,
                "num_sentences_original": tr["num_sentences_original"],
                "num_sentences_summary": tr["num_sentences_summary"],
                "compression_ratio": tr["compression_ratio"],
                "summary_length_ratio": tr["summary_length_ratio"],
                "model_used": "BART (AI)",
            }
    except Exception as e:
        print(f"[Pipeline] BART failed ({e}), using TextRank.")

    # Fallback to TextRank
    result = textrank_summarise(text, ratio=ratio)
    result["model_used"] = "TextRank"
    return result


def process_meeting(
    audio_path: str,
    output_dir: str = "outputs",
    model_size: str = "base",
    summary_ratio: float = 0.20,
    reference_transcript: str = "",
    manual_notes: str = "",
) -> dict:
    """
    Full end-to-end pipeline for a meeting audio file.
    """
    os.makedirs(output_dir, exist_ok=True)
    pipeline_start = time.time()

    # ── Step 1: Transcription ─────────────────────────────────────────────────
    print("\n[Pipeline] Step 1/5: Transcribing audio...")
    model = get_whisper_model(model_size)
    transcription_result = transcribe_audio(audio_path, model)
    transcript = transcription_result["transcript"]
    audio_duration = transcription_result["audio_duration"]

    # ── Step 2: AI Summarisation ──────────────────────────────────────────────
    print("[Pipeline] Step 2/5: Generating AI summary...")
    summary_result = _run_summarisation(transcript, ratio=summary_ratio)

    # ── Step 3: Action Item Detection ─────────────────────────────────────────
    print("[Pipeline] Step 3/5: Detecting action items...")
    action_result = detect_action_items(transcript)

    # ── Step 4: Advanced Analysis ─────────────────────────────────────────────
    print("[Pipeline] Step 4/5: Running advanced analysis...")
    analysis = run_full_analysis(
        text=transcript,
        summary=summary_result["summary"],
        action_items=action_result["action_items"],
        key_points=summary_result["key_points"],
        audio_filename=os.path.basename(audio_path),
    )

    # ── Flashcards ────────────────────────────────────────────────────────────
    flashcards = generate_flashcards(
        text=transcript,
        key_points=summary_result["key_points"],
        action_items=action_result["action_items"],
        topics=analysis.get("topics", []),
    )

    # ── Step 5: Evaluation + PDF ──────────────────────────────────────────────
    print("[Pipeline] Step 5/5: Evaluation & PDF generation...")
    total_processing_time = time.time() - pipeline_start

    evaluation = generate_evaluation_report(
        transcript=transcript,
        summary=summary_result["summary"],
        action_item_count=action_result["count"],
        key_point_count=len(summary_result["key_points"]),
        processing_time=total_processing_time,
        audio_duration=audio_duration,
        reference_transcript=reference_transcript,
        manual_notes=manual_notes,
    )

    audio_basename = os.path.splitext(os.path.basename(audio_path))[0]
    pdf_filename = f"{audio_basename}_summary_report.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)

    generate_pdf_report(
        output_path=pdf_path,
        transcript=transcript,
        summary=summary_result["summary"],
        key_points=summary_result["key_points"],
        action_items=action_result["action_items"],
        evaluation=evaluation,
        audio_filename=os.path.basename(audio_path),
        analysis=analysis,
        flashcards=flashcards,
    )

    transcript_path = os.path.join(output_dir, f"{audio_basename}_transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"\n[Pipeline] Complete! Total time: {total_processing_time:.2f}s")
    print(f"[Pipeline] Model used: {summary_result.get('model_used','TextRank')}")

    return {
        "transcript": transcript,
        "language": transcription_result["language"],
        "summary": summary_result["summary"],
        "key_points": summary_result["key_points"],
        "action_items": action_result["action_items"],
        "action_item_count": action_result["count"],
        "evaluation": evaluation,
        "analysis": analysis,
        "flashcards": flashcards,
        "model_used": summary_result.get("model_used", "TextRank"),
        "pdf_path": pdf_path,
        "transcript_path": transcript_path,
        "processing_time": total_processing_time,
    }


def process_text(
    text: str,
    output_dir: str = "outputs",
    summary_ratio: float = 0.20,
    reference_transcript: str = "",
    manual_notes: str = "",
    source_filename: str = "document",
) -> dict:
    """
    Pipeline for text input (PDF, DOCX, URL) — skips transcription.
    """
    import uuid
    os.makedirs(output_dir, exist_ok=True)
    start = time.time()

    print("[Pipeline] Summarising text...")
    summary_result = _run_summarisation(text, ratio=summary_ratio)

    print("[Pipeline] Detecting action items...")
    action_result = detect_action_items(text)

    print("[Pipeline] Running advanced analysis...")
    analysis = run_full_analysis(
        text=text,
        summary=summary_result["summary"],
        action_items=action_result["action_items"],
        key_points=summary_result["key_points"],
        audio_filename=source_filename,
    )

    flashcards = generate_flashcards(
        text=text,
        key_points=summary_result["key_points"],
        action_items=action_result["action_items"],
        topics=analysis.get("topics", []),
    )

    elapsed = round(time.time() - start, 2)

    evaluation = generate_evaluation_report(
        transcript=text,
        summary=summary_result["summary"],
        action_item_count=action_result["count"],
        key_point_count=len(summary_result["key_points"]),
        processing_time=elapsed,
        audio_duration=0,
        reference_transcript=reference_transcript,
        manual_notes=manual_notes,
    )

    uid = uuid.uuid4().hex
    pdf_filename = f"{uid}_{source_filename[:20]}_report.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)

    generate_pdf_report(
        output_path=pdf_path,
        transcript=text,
        summary=summary_result["summary"],
        key_points=summary_result["key_points"],
        action_items=action_result["action_items"],
        evaluation=evaluation,
        audio_filename=source_filename,
        analysis=analysis,
        flashcards=flashcards,
    )

    return {
        "transcript": text,
        "language": "n/a",
        "summary": summary_result["summary"],
        "key_points": summary_result["key_points"],
        "action_items": action_result["action_items"],
        "action_item_count": action_result["count"],
        "evaluation": evaluation,
        "analysis": analysis,
        "flashcards": flashcards,
        "model_used": summary_result.get("model_used", "TextRank"),
        "pdf_download_url": f"/api/download/{pdf_filename}",
        "processing_time": elapsed,
    }
