"""Folders and settings shared by the whole app."""
from pathlib import Path

import backend.env  # noqa: F401  (loads ANTHROPIC_API_KEY and HF_TOKEN from .env)

ROOT = Path(__file__).resolve().parent.parent   # the Translation App folder

UPLOAD_DIR = ROOT / "uploads"      # videos uploaded through the web page (deleted after processing)
OUTPUT_DIR = ROOT / "outputs"      # finished MKVs (deleted after download)
SUBTITLE_DIR = ROOT / "subtitles"  # .srt/.ass files made along the way
TEMP_DIR = ROOT / "temp"           # extracted audio, deleted straight away
DEBUG_DIR = ROOT / "debug"         # a record of each step of each job

for _dir in (UPLOAD_DIR, OUTPUT_DIR, SUBTITLE_DIR, TEMP_DIR, DEBUG_DIR):
    _dir.mkdir(exist_ok=True)
