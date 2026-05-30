# AI-Powered Meeting Audio Summarisation and Action Item Extraction System

**Student:** Bhawna Bains | **University:** Chitkara University | **Guide:** Dr. Aarchit Joshi

---

## Project Overview

An end-to-end system that converts meeting audio recordings into structured summaries, key points, and action items using AI/NLP techniques.

### Evaluation Parameters (as per approved proposal)

| Parameter | Target | Implementation |
|---|---|---|
| Audio Length | 1–60 minutes | Automatic chunking (5-min chunks) |
| Word Error Rate (WER) | < 20% | Whisper STT + jiwer evaluation |
| Summary Length Ratio | 15–25% | TextRank extractive summarisation |
| Key Points Extracted | Top 5 ranked | PageRank sentence scoring |
| Action Items Detected | NLP-based | Keyword + spaCy NER detection |
| Processing Time | Measured | Full pipeline timer |
| Compression Ratio | 15–25% | Word count comparison |
| Manual vs AI Comparison | F1 / Jaccard | Overlap scoring module |

---

## Project Structure

```
├── app/
│   ├── __init__.py
│   ├── transcriber.py      # Whisper speech-to-text + audio chunking
│   ├── summariser.py       # TextRank extractive summarisation
│   ├── action_items.py     # NLP action item detection (spaCy + keywords)
│   ├── evaluator.py        # WER, compression ratio, manual vs AI comparison
│   ├── pdf_report.py       # Downloadable PDF report generator
│   ├── pipeline.py         # End-to-end orchestration
│   └── server.py           # Flask REST API
├── frontend/
│   ├── index.html          # Web UI
│   ├── style.css           # Styling
│   └── app.js              # Frontend JavaScript
├── tests/
│   ├── test_summariser.py
│   ├── test_action_items.py
│   └── test_evaluator.py
├── cli.py                  # Command-line interface
├── run.py                  # Server entry point
├── setup.py                # One-time setup (NLTK + spaCy downloads)
└── requirements.txt
```

---

## Setup Instructions

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Whisper requires `ffmpeg` to be installed on your system.
> - macOS: `brew install ffmpeg`
> - Ubuntu: `sudo apt install ffmpeg`
> - Windows: Download from https://ffmpeg.org/download.html

### 2. Run one-time setup (downloads NLTK data and spaCy model)

```bash
python setup.py
```

### 3. Start the API server

```bash
python run.py
```

### 4. Open the web interface

Open `frontend/index.html` in your browser (or serve it with any static server).

---

## Usage

### Web Interface

1. Open `frontend/index.html`
2. Upload a meeting audio file (MP3, WAV, M4A, etc.)
3. Select Whisper model size and summary ratio
4. Optionally paste manual notes or reference transcript for evaluation
5. Click **Process Meeting**
6. View results across tabs: Summary, Key Points, Action Items, Transcript, Evaluation
7. Download the PDF report

### Command Line

```bash
# Basic usage
python cli.py --audio meeting.mp3

# With all options
python cli.py --audio meeting.mp3 --model small --ratio 0.20 --output results/

# With WER evaluation (requires reference transcript)
python cli.py --audio meeting.mp3 --reference ground_truth.txt --notes my_notes.txt

# Output as JSON
python cli.py --audio meeting.mp3 --json
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/process` | Upload and process audio |
| GET | `/api/download/<filename>` | Download PDF report |
| POST | `/api/evaluate/wer` | Standalone WER evaluation |

---

## Technology Stack

| Component | Technology |
|---|---|
| Speech-to-Text | OpenAI Whisper (pre-trained, open-source) |
| Summarisation | TextRank (TF-IDF + PageRank via NetworkX) |
| Action Item Detection | Keyword patterns + spaCy NER |
| NLP Libraries | NLTK, spaCy, scikit-learn |
| WER Evaluation | jiwer library |
| PDF Generation | fpdf2 |
| Backend API | Flask + Flask-CORS |
| Frontend | HTML5, CSS3, Vanilla JavaScript |

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Future Scope

- **Speaker Labeling / Diarisation** — Identify who said what using pyannote-audio
- **Abstractive Summarisation** — Replace TextRank with transformer-based models (BART, T5)
- **Meeting History Storage** — Database to store and search past meeting summaries
- **Real-time Processing** — Live meeting transcription and summarisation
