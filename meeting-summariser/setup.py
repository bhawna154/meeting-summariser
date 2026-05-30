"""
One-time setup script.
Downloads required NLTK data and spaCy model.
Run this once after installing requirements.txt.

Usage:
    python setup.py
"""

import subprocess
import sys


def run(cmd):
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Warning: {result.stderr.strip()}")
    else:
        print(f"  OK")


print("\n[Setup] Downloading NLTK data...")
import nltk
for resource in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(resource, quiet=False)

print("\n[Setup] Downloading spaCy English model...")
run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

print("\n[Setup] Setup complete! You can now run: python run.py\n")
