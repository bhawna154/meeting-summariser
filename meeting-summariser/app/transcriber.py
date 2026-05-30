"""
Speech-to-Text module using OpenAI Whisper.
Handles audio chunking for long recordings (up to 60 minutes).
"""

import os
import time
import whisper
import torch
from pydub import AudioSegment

# Maximum chunk duration in milliseconds (5 minutes per chunk)
CHUNK_DURATION_MS = 5 * 60 * 1000


def _remove_repeated_sentences(text: str) -> str:
    """
    Remove consecutive duplicate sentences that Whisper hallucinates
    when transcribing music or silence.
    Also removes sentences that appear more than 3 times total.
    """
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    if not sentences:
        return text

    # Step 1: Remove consecutive duplicates
    deduped = [sentences[0]]
    for s in sentences[1:]:
        if s.strip() != deduped[-1].strip():
            deduped.append(s)

    # Step 2: Remove sentences that repeat more than 3 times overall
    from collections import Counter
    counts = Counter(s.strip() for s in deduped)
    result = []
    seen = Counter()
    for s in deduped:
        key = s.strip()
        if counts[key] <= 3 or seen[key] < 3:
            result.append(s)
            seen[key] += 1

    return " ".join(result)


def load_model(model_size: str = "base") -> whisper.Whisper:
    """
    Load the Whisper model. Supported sizes: tiny, base, small, medium, large.
    'base' offers a good balance between speed and accuracy for most use cases.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Transcriber] Loading Whisper '{model_size}' model on {device}...")
    model = whisper.load_model(model_size, device=device)
    return model


def split_audio(audio_path: str, chunk_dir: str = "temp_chunks") -> list[str]:
    """
    Split a long audio file into smaller chunks to handle recordings up to 60 minutes.
    Returns a list of chunk file paths.
    """
    os.makedirs(chunk_dir, exist_ok=True)
    audio = AudioSegment.from_file(audio_path)
    duration_ms = len(audio)
    chunks = []

    for i, start_ms in enumerate(range(0, duration_ms, CHUNK_DURATION_MS)):
        end_ms = min(start_ms + CHUNK_DURATION_MS, duration_ms)
        chunk = audio[start_ms:end_ms]
        chunk_path = os.path.join(chunk_dir, f"chunk_{i:03d}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    print(f"[Transcriber] Split audio into {len(chunks)} chunk(s).")
    return chunks


def transcribe_audio(audio_path: str, model: whisper.Whisper) -> dict:
    """
    Transcribe an audio file (1–60 minutes) using Whisper.
    Long files are automatically split into chunks.

    Returns a dict with:
        - transcript (str): Full transcribed text
        - language (str): Detected language
        - processing_time (float): Seconds taken
        - audio_duration (float): Duration of audio in seconds
    """
    start_time = time.time()

    # Measure audio duration
    audio = AudioSegment.from_file(audio_path)
    audio_duration_sec = len(audio) / 1000.0

    print(f"[Transcriber] Audio duration: {audio_duration_sec:.1f}s")

    # Split if longer than one chunk
    if len(audio) > CHUNK_DURATION_MS:
        chunk_paths = split_audio(audio_path)
    else:
        chunk_paths = [audio_path]

    full_transcript = []
    detected_language = "en"

    for idx, chunk_path in enumerate(chunk_paths):
        print(f"[Transcriber] Transcribing chunk {idx + 1}/{len(chunk_paths)}...")
        result = model.transcribe(chunk_path, fp16=False)
        full_transcript.append(result["text"].strip())
        if idx == 0:
            detected_language = result.get("language", "en")

    # Clean up temp chunks (not the original file)
    if len(chunk_paths) > 1:
        for cp in chunk_paths:
            if os.path.exists(cp) and "chunk_" in cp:
                os.remove(cp)

    transcript_text = " ".join(full_transcript)
    transcript_text = _remove_repeated_sentences(transcript_text)
    processing_time = time.time() - start_time

    print(f"[Transcriber] Done in {processing_time:.2f}s. Words: {len(transcript_text.split())}")

    return {
        "transcript": transcript_text,
        "language": detected_language,
        "processing_time": processing_time,
        "audio_duration": audio_duration_sec,
    }
