"""
Command-line interface for the AI Meeting Summarisation System.
Useful for batch processing or testing without the web UI.

Usage:
    python cli.py --audio path/to/meeting.mp3
    python cli.py --audio meeting.wav --model small --ratio 0.20
    python cli.py --audio meeting.mp3 --reference ref.txt --notes manual_notes.txt
"""

import argparse
import json
import os
from app.pipeline import process_meeting


def main():
    parser = argparse.ArgumentParser(
        description="AI Meeting Summariser — Command Line Interface"
    )
    parser.add_argument("--audio", required=True, help="Path to the audio file")
    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.20,
        help="Summary ratio as decimal, e.g. 0.20 = 20%% (default: 0.20)",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Output directory for PDF and transcript (default: outputs/)",
    )
    parser.add_argument(
        "--reference",
        default="",
        help="Path to reference transcript text file (for WER calculation)",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Path to manual notes text file (for comparison evaluation)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full result as JSON",
    )

    args = parser.parse_args()

    if not os.path.exists(args.audio):
        print(f"Error: Audio file not found: {args.audio}")
        return

    reference_transcript = ""
    if args.reference and os.path.exists(args.reference):
        with open(args.reference, "r", encoding="utf-8") as f:
            reference_transcript = f.read()

    manual_notes = ""
    if args.notes and os.path.exists(args.notes):
        with open(args.notes, "r", encoding="utf-8") as f:
            manual_notes = f.read()

    print(f"\nProcessing: {args.audio}")
    print(f"Model: {args.model}  |  Summary ratio: {args.ratio * 100:.0f}%\n")

    result = process_meeting(
        audio_path=args.audio,
        output_dir=args.output,
        model_size=args.model,
        summary_ratio=args.ratio,
        reference_transcript=reference_transcript,
        manual_notes=manual_notes,
    )

    if args.json:
        # Remove non-serialisable items
        output = {k: v for k, v in result.items() if k not in ("pdf_path", "transcript_path")}
        print(json.dumps(output, indent=2))
        return

    # ── Human-readable output ─────────────────────────────────────────────────
    ev = result["evaluation"]
    print("\n" + "=" * 55)
    print("  EVALUATION METRICS")
    print("=" * 55)
    print(f"  Audio Duration     : {ev['audio_duration_minutes']} min")
    print(f"  Processing Time    : {ev['processing_time_seconds']}s")
    print(f"  Transcript Words   : {ev['transcript_word_count']}")
    print(f"  Summary Words      : {ev['summary_word_count']}")
    print(f"  Compression Ratio  : {ev['compression_ratio_percent']}%  (target: 15–25%)")
    print(f"  Key Points         : {ev['key_points_extracted']}")
    print(f"  Action Items       : {ev['action_items_detected']}")
    if ev["word_error_rate_percent"] is not None:
        wer_flag = "✓" if ev["wer_within_target"] else "✗"
        print(f"  WER                : {ev['word_error_rate_percent']}%  {wer_flag} (target: <20%)")

    print("\n" + "=" * 55)
    print("  SUMMARY")
    print("=" * 55)
    print(result["summary"])

    print("\n" + "=" * 55)
    print("  KEY POINTS")
    print("=" * 55)
    for i, kp in enumerate(result["key_points"], 1):
        print(f"  {i}. {kp}")

    print("\n" + "=" * 55)
    print(f"  ACTION ITEMS ({result['action_item_count']} detected)")
    print("=" * 55)
    if result["action_items"]:
        for i, item in enumerate(result["action_items"], 1):
            print(f"  {i}. {item['text']}")
            if item["assignee"]:
                print(f"     Assignee: {item['assignee']}")
            if item["has_deadline"]:
                print(f"     [Has Deadline]")
    else:
        print("  No action items detected.")

    print(f"\n  PDF Report : {result['pdf_path']}")
    print(f"  Transcript : {result['transcript_path']}")
    print()


if __name__ == "__main__":
    main()
