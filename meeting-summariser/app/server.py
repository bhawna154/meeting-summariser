"""
Flask REST API server for the AI Meeting Summarisation System.
Exposes endpoints for audio upload, URL processing, and report download.
Also serves the frontend directly to avoid caching issues.
"""

import os
import re
import uuid
import tempfile
import requests as http_requests
from urllib.parse import urlparse
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from app.pipeline import process_meeting


def clean_pdf_text(raw: str) -> str:
    """
    Clean raw text extracted from a PDF using sentence-level filtering.
    pypdf often returns pages as large blobs, so we split into sentences
    and filter each one individually.
    """
    import re

    # Normalize whitespace and hyphenated line breaks
    text = re.sub(r'-\s*\n\s*', '', raw)          # join hyphenated words
    text = re.sub(r'\s+', ' ', text)               # collapse all whitespace

    # Split into sentences on . ! ? followed by space+capital
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

    cleaned = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        # Must be at least 10 words
        words = s.split()
        if len(words) < 10:
            continue
        # Must be mostly alphabetic (skip formula-heavy sentences)
        alpha_ratio = sum(c.isalpha() for c in s) / max(len(s), 1)
        if alpha_ratio < 0.65:
            continue
        # Skip sentences with ML tokens
        if re.search(r'<[A-Z]+>', s):
            continue
        # Skip sentences referencing tables/figures
        if re.search(r'\b(Table|Figure|Equation|Appendix)\s+\d+', s, re.I):
            continue
        # Skip sentences with complexity notation
        if re.search(r'O\s*\(', s):
            continue
        # Skip sentences with too many numbers (table data)
        if len(re.findall(r'\b\d+\b', s)) > 5:
            continue
        # Skip sentences that are mostly citations [1] [2] etc
        if len(re.findall(r'\[\d+\]', s)) > 3:
            continue
        cleaned.append(s)

    return " ".join(cleaned)

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend"), static_url_path="")
CORS(app)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
ALLOWED_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac", "mp4", "webm"}

# Use absolute paths so Flask works regardless of working directory
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(_BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(_BASE_DIR, "outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max upload


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    """Serve the frontend with no-cache headers."""
    response = send_from_directory(app.static_folder, "index.html")
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.after_request
def add_no_cache(response):
    """Disable caching for all frontend static files."""
    if request.path.startswith("/api"):
        return response
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "service": "AI Meeting Summariser"})


@app.route("/api/process", methods=["POST"])
def process_audio():
    """
    Upload and process a meeting audio file.

    Form fields:
        - audio (file): The audio file to process
        - model_size (str, optional): Whisper model size (default: base)
        - summary_ratio (float, optional): Summary ratio 0.15–0.25 (default: 0.20)
        - reference_transcript (str, optional): Ground-truth transcript for WER
        - manual_notes (str, optional): Manual notes for comparison

    Returns JSON with transcript, summary, key_points, action_items, evaluation.
    """
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided. Use field name 'audio'."}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # Save uploaded file with a unique name to avoid collisions
    original_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{original_name}"
    audio_path = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(audio_path)

    # Parse optional parameters
    model_size = request.form.get("model_size", "base")
    try:
        summary_ratio = float(request.form.get("summary_ratio", 0.20))
        summary_ratio = max(0.10, min(0.40, summary_ratio))  # clamp to safe range
    except ValueError:
        summary_ratio = 0.20

    reference_transcript = request.form.get("reference_transcript", "")
    manual_notes = request.form.get("manual_notes", "")
    output_language = request.form.get("output_language", "en")

    try:
        from app.translator import translate_results, SUPPORTED_LANGUAGES
        result = process_meeting(
            audio_path=audio_path,
            output_dir=OUTPUT_FOLDER,
            model_size=model_size,
            summary_ratio=summary_ratio,
            reference_transcript=reference_transcript,
            manual_notes=manual_notes,
        )

        # Translate only the user-facing fields
        translatable = {
            "summary": result["summary"],
            "key_points": result["key_points"],
            "action_items": result["action_items"],
            "flashcards": result.get("flashcards", []),
            "analysis": result.get("analysis", {}),
        }
        translatable = translate_results(translatable, output_language)

        pdf_filename = os.path.basename(result["pdf_path"])
        return jsonify({
            "transcript": result["transcript"],
            "language": result["language"],
            "summary": translatable["summary"],
            "key_points": translatable["key_points"],
            "action_items": translatable["action_items"],
            "action_item_count": result["action_item_count"],
            "evaluation": result["evaluation"],
            "analysis": translatable.get("analysis"),
            "flashcards": translatable.get("flashcards", []),
            "output_language": output_language,
            "output_language_name": SUPPORTED_LANGUAGES.get(output_language, "English"),
            "pdf_download_url": f"/api/download/{pdf_filename}",
            "processing_time": result["processing_time"],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        # Clean up uploaded file after processing
        if os.path.exists(audio_path):
            os.remove(audio_path)


@app.route("/api/process-doc", methods=["POST"])
def process_doc():
    """
    Upload and process a document file (PDF, DOCX, TXT).
    Extracts text and runs summarisation + action item detection.
    """
    if "document" not in request.files:
        return jsonify({"error": "No document file provided. Use field name 'document'."}), 400

    file = request.files["document"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in {"pdf", "docx", "doc", "txt"}:
        return jsonify({"error": "Unsupported document type. Allowed: PDF, DOCX, DOC, TXT"}), 400

    unique_id = uuid.uuid4().hex
    doc_path = os.path.join(UPLOAD_FOLDER, f"{unique_id}.{ext}")
    file.save(doc_path)

    try:
        summary_ratio = float(request.form.get("summary_ratio", 0.20))
        summary_ratio = max(0.10, min(0.40, summary_ratio))
    except (ValueError, TypeError):
        summary_ratio = 0.20

    manual_notes         = request.form.get("manual_notes", "")
    reference_transcript = request.form.get("reference_transcript", "")
    output_language      = request.form.get("output_language", "en")

    try:
        # Extract text based on file type
        text = ""
        if ext == "pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(doc_path)
                text = clean_pdf_text("\n".join(page.extract_text() or "" for page in reader.pages))
            except ImportError:
                return jsonify({"error": "PDF support requires pypdf. Run: pip3 install pypdf"}), 400

        elif ext in ("docx", "doc"):
            try:
                from docx import Document as DocxDoc
                doc = DocxDoc(doc_path)
                text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except ImportError:
                return jsonify({"error": "DOCX support requires python-docx. Run: pip3 install python-docx"}), 400

        elif ext == "txt":
            with open(doc_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        if not text.strip():
            return jsonify({"error": "Could not extract any text from the document."}), 400

        import time
        from app.summariser import textrank_summarise
        from app.action_items import detect_action_items
        from app.evaluator import generate_evaluation_report
        from app.pdf_report import generate_pdf_report
        from app.analyser import run_full_analysis
        from app.flashcards import generate_flashcards

        start = time.time()
        summary_result = textrank_summarise(text, ratio=summary_ratio)
        action_result  = detect_action_items(text)
        analysis = run_full_analysis(
            text=text,
            summary=summary_result["summary"],
            action_items=action_result["action_items"],
            key_points=summary_result["key_points"],
            audio_filename=file.filename,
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

        pdf_filename = f"{unique_id}_doc_summary_report.pdf"
        pdf_path = os.path.join(OUTPUT_FOLDER, pdf_filename)
        doc_result = {
            "summary": summary_result["summary"],
            "key_points": summary_result["key_points"],
            "action_items": action_result["action_items"],
            "flashcards": flashcards,
            "analysis": analysis,
        }
        from app.translator import translate_results, SUPPORTED_LANGUAGES
        doc_result = translate_results(doc_result, output_language)
        lang_name = SUPPORTED_LANGUAGES.get(output_language, "English")

        generate_pdf_report(
            output_path=pdf_path,
            transcript=text,
            summary=doc_result["summary"],
            key_points=doc_result["key_points"],
            action_items=doc_result["action_items"],
            evaluation=evaluation,
            audio_filename=file.filename,
            analysis=doc_result["analysis"],
            flashcards=doc_result["flashcards"],
        )

        return jsonify({
            "transcript": text,
            "language": "n/a",
            "summary": doc_result["summary"],
            "key_points": doc_result["key_points"],
            "action_items": doc_result["action_items"],
            "action_item_count": action_result["count"],
            "evaluation": evaluation,
            "analysis": doc_result["analysis"],
            "flashcards": doc_result["flashcards"],
            "output_language": output_language,
            "output_language_name": lang_name,
            "pdf_download_url": f"/api/download/{pdf_filename}",
            "processing_time": elapsed,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(doc_path):
            os.remove(doc_path)


@app.route("/api/process-url", methods=["POST"])
def process_url():
    """
    Download a file from a URL and process it.

    JSON body:
        - url (str): Direct link to video, audio, PDF, or document
        - model_size (str, optional): Whisper model size (default: base)
        - summary_ratio (float, optional): Summary ratio (default: 0.20)
        - reference_transcript (str, optional)
        - manual_notes (str, optional)

    Supports:
        - Direct audio/video links (mp3, mp4, wav, m4a, ogg, flac, webm)
        - YouTube links (via yt-dlp if installed)
        - PDF / DOCX links (text extracted, no transcription)
        - Google Drive / OneDrive direct download links
    """
    data = request.get_json()
    if not data or "url" not in data:
        return jsonify({"error": "Provide a 'url' field in the JSON body."}), 400

    url = data["url"].strip()
    if not url:
        return jsonify({"error": "URL cannot be empty."}), 400

    model_size = data.get("model_size", "base")
    try:
        summary_ratio = float(data.get("summary_ratio", 0.20))
        summary_ratio = max(0.10, min(0.40, summary_ratio))
    except (ValueError, TypeError):
        summary_ratio = 0.20

    reference_transcript = data.get("reference_transcript", "")
    manual_notes = data.get("manual_notes", "")
    output_language = data.get("output_language", "en")

    # Detect URL type
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    path_lower = parsed.path.lower()

    is_youtube = any(h in hostname for h in ("youtube.com", "youtu.be"))
    is_pdf     = (path_lower.endswith(".pdf") or
                  "arxiv.org/pdf" in url.lower() or
                  "arxiv.org/abs" in url.lower())
    is_docx    = path_lower.endswith(".docx") or path_lower.endswith(".doc")

    audio_path = None

    try:
        # ── YouTube ──────────────────────────────────────────────────────────
        if is_youtube:
            try:
                import yt_dlp
            except ImportError:
                return jsonify({
                    "error": "YouTube support requires yt-dlp. Install it with: pip3 install yt-dlp"
                }), 400

            unique_id = uuid.uuid4().hex
            audio_path = os.path.join(UPLOAD_FOLDER, f"{unique_id}.mp3")
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": os.path.join(UPLOAD_FOLDER, f"{unique_id}.%(ext)s"),
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }],
                "quiet": True,
                "no_warnings": True,
                "cookiesfrombrowser": ("chrome",),  # use Chrome cookies to bypass 403
                "extractor_retries": 3,
                "http_headers": {
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                },
            }
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
            except Exception as e:
                return jsonify({"error": f"Failed to download YouTube video: {str(e)}"}), 400

        # ── PDF ───────────────────────────────────────────────────────────────
        elif is_pdf:
            try:
                import pypdf
            except ImportError:
                return jsonify({
                    "error": "PDF links require pypdf. Install it with: pip3 install pypdf"
                }), 400

            resp = http_requests.get(url, timeout=60, allow_redirects=True, headers={
                "User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"
            })
            resp.raise_for_status()
            # If arxiv redirected to abstract page instead of PDF, fix the URL
            if "text/html" in resp.headers.get("Content-Type", ""):
                # Convert arxiv abs URL to PDF URL
                pdf_url = url.replace("arxiv.org/abs", "arxiv.org/pdf")
                if not pdf_url.endswith(".pdf"):
                    pdf_url += ".pdf"
                resp = http_requests.get(pdf_url, timeout=60, allow_redirects=True, headers={
                    "User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"
                })
                resp.raise_for_status()

            unique_id = uuid.uuid4().hex
            pdf_tmp = os.path.join(UPLOAD_FOLDER, f"{unique_id}.pdf")
            with open(pdf_tmp, "wb") as f:
                f.write(resp.content)

            reader = pypdf.PdfReader(pdf_tmp)
            text = clean_pdf_text("\n".join(page.extract_text() or "" for page in reader.pages))
            os.remove(pdf_tmp)

            if not text.strip():
                return jsonify({"error": "Could not extract text from the PDF."}), 400

            # Skip transcription — summarise the extracted text directly
            from app.summariser import textrank_summarise
            from app.action_items import detect_action_items
            from app.evaluator import generate_evaluation_report
            from app.pdf_report import generate_pdf_report
            from app.analyser import run_full_analysis
            from app.flashcards import generate_flashcards
            from app.translator import translate_results, SUPPORTED_LANGUAGES
            import time

            start = time.time()
            summary_result = textrank_summarise(text, ratio=summary_ratio)
            action_result  = detect_action_items(text)
            analysis = run_full_analysis(text=text, summary=summary_result["summary"],
                action_items=action_result["action_items"], key_points=summary_result["key_points"], audio_filename=url)
            flashcards = generate_flashcards(text=text, key_points=summary_result["key_points"],
                action_items=action_result["action_items"], topics=analysis.get("topics", []))
            elapsed = time.time() - start

            evaluation = generate_evaluation_report(
                transcript=text, summary=summary_result["summary"],
                action_item_count=action_result["count"],
                key_point_count=len(summary_result["key_points"]),
                processing_time=elapsed, audio_duration=0,
                reference_transcript=reference_transcript, manual_notes=manual_notes,
            )

            translatable = {"summary": summary_result["summary"], "key_points": summary_result["key_points"],
                "action_items": action_result["action_items"], "flashcards": flashcards, "analysis": analysis}
            translatable = translate_results(translatable, output_language)

            pdf_filename = f"{unique_id}_pdf_summary_report.pdf"
            pdf_path = os.path.join(OUTPUT_FOLDER, pdf_filename)
            generate_pdf_report(output_path=pdf_path, transcript=text,
                summary=translatable["summary"], key_points=translatable["key_points"],
                action_items=translatable["action_items"], evaluation=evaluation,
                audio_filename=url, analysis=translatable["analysis"], flashcards=translatable["flashcards"])

            return jsonify({
                "transcript": text, "language": "n/a",
                "summary": translatable["summary"], "key_points": translatable["key_points"],
                "action_items": translatable["action_items"], "action_item_count": action_result["count"],
                "evaluation": evaluation, "analysis": translatable["analysis"],
                "flashcards": translatable["flashcards"],
                "output_language": output_language,
                "output_language_name": SUPPORTED_LANGUAGES.get(output_language, "English"),
                "pdf_download_url": f"/api/download/{pdf_filename}", "processing_time": elapsed,
            })

        # ── DOCX ──────────────────────────────────────────────────────────────
        elif is_docx:
            try:
                from docx import Document as DocxDocument
            except ImportError:
                return jsonify({
                    "error": "DOCX links require python-docx. Install it with: pip3 install python-docx"
                }), 400

            resp = http_requests.get(url, timeout=30)
            resp.raise_for_status()

            unique_id = uuid.uuid4().hex
            docx_tmp = os.path.join(UPLOAD_FOLDER, f"{unique_id}.docx")
            with open(docx_tmp, "wb") as f:
                f.write(resp.content)

            doc = DocxDocument(docx_tmp)
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            os.remove(docx_tmp)

            if not text.strip():
                return jsonify({"error": "Could not extract text from the DOCX file."}), 400

            from app.summariser import textrank_summarise
            from app.action_items import detect_action_items
            from app.evaluator import generate_evaluation_report
            from app.pdf_report import generate_pdf_report
            from app.analyser import run_full_analysis
            from app.flashcards import generate_flashcards
            from app.translator import translate_results, SUPPORTED_LANGUAGES
            import time

            start = time.time()
            summary_result = textrank_summarise(text, ratio=summary_ratio)
            action_result  = detect_action_items(text)
            analysis = run_full_analysis(text=text, summary=summary_result["summary"],
                action_items=action_result["action_items"], key_points=summary_result["key_points"], audio_filename=url)
            flashcards = generate_flashcards(text=text, key_points=summary_result["key_points"],
                action_items=action_result["action_items"], topics=analysis.get("topics", []))
            elapsed = time.time() - start

            evaluation = generate_evaluation_report(
                transcript=text, summary=summary_result["summary"],
                action_item_count=action_result["count"],
                key_point_count=len(summary_result["key_points"]),
                processing_time=elapsed, audio_duration=0,
                reference_transcript=reference_transcript, manual_notes=manual_notes,
            )

            translatable = {"summary": summary_result["summary"], "key_points": summary_result["key_points"],
                "action_items": action_result["action_items"], "flashcards": flashcards, "analysis": analysis}
            translatable = translate_results(translatable, output_language)

            pdf_filename = f"{unique_id}_docx_summary_report.pdf"
            pdf_path = os.path.join(OUTPUT_FOLDER, pdf_filename)
            generate_pdf_report(output_path=pdf_path, transcript=text,
                summary=translatable["summary"], key_points=translatable["key_points"],
                action_items=translatable["action_items"], evaluation=evaluation,
                audio_filename=url, analysis=translatable["analysis"], flashcards=translatable["flashcards"])

            return jsonify({
                "transcript": text, "language": "n/a",
                "summary": translatable["summary"], "key_points": translatable["key_points"],
                "action_items": translatable["action_items"], "action_item_count": action_result["count"],
                "evaluation": evaluation, "analysis": translatable["analysis"],
                "flashcards": translatable["flashcards"],
                "output_language": output_language,
                "output_language_name": SUPPORTED_LANGUAGES.get(output_language, "English"),
                "pdf_download_url": f"/api/download/{pdf_filename}", "processing_time": elapsed,
            })

        # ── Direct audio/video URL ────────────────────────────────────────────
        else:
            resp = http_requests.get(url, timeout=60, stream=True)
            resp.raise_for_status()

            # Guess extension from URL or Content-Type
            ext = os.path.splitext(path_lower)[1].lstrip(".")
            ct = resp.headers.get("Content-Type", "").split(";")[0].strip()

            # Check Content-Type for PDF/DOCX if no extension found
            if not ext or ext not in ALLOWED_EXTENSIONS:
                if ct == "application/pdf":
                    # Re-route to PDF handler inline
                    import pypdf, time as _time
                    from app.summariser import textrank_summarise
                    from app.action_items import detect_action_items
                    from app.evaluator import generate_evaluation_report
                    from app.pdf_report import generate_pdf_report
                    unique_id = uuid.uuid4().hex
                    pdf_tmp = os.path.join(UPLOAD_FOLDER, f"{unique_id}.pdf")
                    with open(pdf_tmp, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                    reader = pypdf.PdfReader(pdf_tmp)
                    text = clean_pdf_text("\n".join(page.extract_text() or "" for page in reader.pages))
                    os.remove(pdf_tmp)
                    if not text.strip():
                        return jsonify({"error": "Could not extract text from the PDF."}), 400
                    from app.analyser import run_full_analysis
                    from app.flashcards import generate_flashcards
                    from app.translator import translate_results, SUPPORTED_LANGUAGES
                    start = _time.time()
                    summary_result = textrank_summarise(text, ratio=summary_ratio)
                    action_result  = detect_action_items(text)
                    analysis = run_full_analysis(text=text, summary=summary_result["summary"],
                        action_items=action_result["action_items"], key_points=summary_result["key_points"], audio_filename=url)
                    flashcards = generate_flashcards(text=text, key_points=summary_result["key_points"],
                        action_items=action_result["action_items"], topics=analysis.get("topics", []))
                    elapsed = round(_time.time() - start, 2)
                    evaluation = generate_evaluation_report(
                        transcript=text, summary=summary_result["summary"],
                        action_item_count=action_result["count"],
                        key_point_count=len(summary_result["key_points"]),
                        processing_time=elapsed, audio_duration=0,
                        reference_transcript=reference_transcript, manual_notes=manual_notes,
                    )
                    translatable = {"summary": summary_result["summary"], "key_points": summary_result["key_points"],
                        "action_items": action_result["action_items"], "flashcards": flashcards, "analysis": analysis}
                    translatable = translate_results(translatable, output_language)
                    pdf_filename = f"{unique_id}_url_pdf_report.pdf"
                    pdf_path = os.path.join(OUTPUT_FOLDER, pdf_filename)
                    generate_pdf_report(output_path=pdf_path, transcript=text,
                        summary=translatable["summary"], key_points=translatable["key_points"],
                        action_items=translatable["action_items"], evaluation=evaluation,
                        audio_filename=url, analysis=translatable["analysis"], flashcards=translatable["flashcards"])
                    return jsonify({
                        "transcript": text, "language": "n/a",
                        "summary": translatable["summary"], "key_points": translatable["key_points"],
                        "action_items": translatable["action_items"], "action_item_count": action_result["count"],
                        "evaluation": evaluation, "analysis": translatable["analysis"],
                        "flashcards": translatable["flashcards"],
                        "output_language": output_language,
                        "output_language_name": SUPPORTED_LANGUAGES.get(output_language, "English"),
                        "pdf_download_url": f"/api/download/{pdf_filename}", "processing_time": elapsed,
                    })

                ext_map = {
                    "audio/mpeg": "mp3", "audio/wav": "wav", "audio/mp4": "m4a",
                    "video/mp4": "mp4", "video/webm": "webm", "audio/ogg": "ogg",
                }
                ext = ext_map.get(ct, "")

            if not ext or ext not in ALLOWED_EXTENSIONS:
                return jsonify({
                    "error": f"Unsupported file type. Supported audio/video: {', '.join(ALLOWED_EXTENSIONS)}"
                }), 400

            unique_id = uuid.uuid4().hex
            audio_path = os.path.join(UPLOAD_FOLDER, f"{unique_id}.{ext}")
            with open(audio_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)

        # ── Run pipeline on downloaded audio ──────────────────────────────────
        result = process_meeting(
            audio_path=audio_path,
            output_dir=OUTPUT_FOLDER,
            model_size=model_size,
            summary_ratio=summary_ratio,
            reference_transcript=reference_transcript,
            manual_notes=manual_notes,
        )

        from app.translator import translate_results, SUPPORTED_LANGUAGES
        translatable = {
            "summary": result["summary"], "key_points": result["key_points"],
            "action_items": result["action_items"], "flashcards": result.get("flashcards", []),
            "analysis": result.get("analysis", {}),
        }
        translatable = translate_results(translatable, output_language)

        pdf_filename = os.path.basename(result["pdf_path"])
        return jsonify({
            "transcript": result["transcript"],
            "language": result["language"],
            "summary": translatable["summary"],
            "key_points": translatable["key_points"],
            "action_items": translatable["action_items"],
            "action_item_count": result["action_item_count"],
            "evaluation": result["evaluation"],
            "analysis": translatable.get("analysis"),
            "flashcards": translatable.get("flashcards", []),
            "output_language": output_language,
            "output_language_name": SUPPORTED_LANGUAGES.get(output_language, "English"),
            "pdf_download_url": f"/api/download/{pdf_filename}",
            "processing_time": result["processing_time"],
        })

    except http_requests.exceptions.RequestException as e:
        return jsonify({"error": f"Failed to download from URL: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


@app.route("/api/download/<filename>", methods=["GET"])
def download_report(filename: str):
    """Download or stream a generated PDF or video report by filename."""
    safe_name = secure_filename(filename)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, OUTPUT_FOLDER, safe_name)
    if not os.path.exists(file_path):
        return jsonify({"error": "File not found."}), 404
    if safe_name.endswith(".mp4"):
        # Stream video inline so browser <video> tag can play it
        return send_file(file_path, mimetype="video/mp4", as_attachment=False)
    return send_file(file_path, as_attachment=True, mimetype="application/pdf")


@app.route("/api/generate-video", methods=["POST"])
def generate_video():
    """
    Generate a short explainer video from processed content.

    JSON body:
        - title (str): Content title
        - summary (str): Summary text
        - key_points (list): Key points
        - action_items (list): Action items
        - topics (list): Topic tags
        - language (str): Output language code (default: en)
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided."}), 400

    try:
        from app.video_generator import generate_summary_video
        unique_id = uuid.uuid4().hex
        video_filename = f"{unique_id}_summary_video.mp4"
        video_path = os.path.join(OUTPUT_FOLDER, video_filename)

        generate_summary_video(
            output_path=video_path,
            title=data.get("title", "Meeting Summary"),
            summary=data.get("summary", ""),
            key_points=data.get("key_points", []),
            action_items=data.get("action_items", []),
            topics=data.get("topics", []),
            language=data.get("language", "en"),
        )

        return jsonify({
            "video_url": f"/api/download/{video_filename}",
            "filename": video_filename,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/evaluate/wer", methods=["POST"])
def evaluate_wer():
    """
    Standalone WER evaluation endpoint.

    JSON body:
        - reference (str): Ground-truth transcript
        - hypothesis (str): Whisper-generated transcript

    Returns WER value and whether it meets the <20% target.
    """
    data = request.get_json()
    if not data or "reference" not in data or "hypothesis" not in data:
        return jsonify({"error": "Provide 'reference' and 'hypothesis' fields."}), 400

    from app.evaluator import calculate_wer
    wer_value = calculate_wer(data["reference"], data["hypothesis"])
    return jsonify({
        "wer": wer_value,
        "wer_percent": round(wer_value * 100, 2),
        "within_target": wer_value < 0.20,
        "target": "< 20%",
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8080)
