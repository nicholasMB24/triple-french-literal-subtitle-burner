"""Timing and accuracy scores for every saved test clip, with no Whisper or Claude calls.

Re-runs only the subtitle-timing repairs on each saved transcription and compares
against the clip's French caption track. Use it before and after changing
v6_segmenter.py to check a change helps everywhere and hurts nowhere.

    venv/bin/python tests/score_timing.py
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tests.run_v6 as run  # noqa: E402
from backend.services.v6_segmenter import check, prepare_words, segment  # noqa: E402
from backend.services.v6_transcription import load_speech, load_words  # noqa: E402

SAVED = ROOT / "tests" / "saved_transcripts"
CLIPS = ROOT / "tests" / "clips"

for saved in sorted(SAVED.glob("*.json")):
    clip = CLIPS / f"{saved.stem}.mkv"
    if not clip.exists():
        continue
    words, speech = load_words(saved), load_speech(saved)
    run.CLIP = clip
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run.accuracy_report(prepare_words(words, speech))
    lines = buf.getvalue().splitlines()
    wer = next((l for l in lines if l.startswith("Word error")), "no captions")
    timing = next((l for l in lines if l.startswith("Timing")), "")
    print(f"{saved.stem}\n  {wer}\n  {timing}\n  subtitle rule problems: {len(check(segment(words, speech)))}"
          f"{'' if speech else '  (no speech regions saved - older transcription)'}")
    for l in lines[lines.index(timing) + 1:] if timing in lines else []:
        if l.startswith("    "):
            print("  " + l.strip())
        else:
            break
