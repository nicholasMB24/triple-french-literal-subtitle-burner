"""Check that v6 is ready to run: keys, Claude API, WhisperX and pyannote.

Run via scripts/setup_v6.command, or from the project root:
    venv/bin/python tests/check_setup.py
The first run downloads several GB of models, so it can take a while.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.env import get_secret  # noqa: E402

ok = True


def report(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok = ok and passed
    print(f"  [{'OK' if passed else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


print("1. Keys in .env")
for key in ("ANTHROPIC_API_KEY", "HF_TOKEN"):
    report(key, bool(get_secret(key)), "found" if get_secret(key) else "missing")

print("2. Claude API")
try:
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model="claude-haiku-5-5", max_tokens=10,
        messages=[{"role": "user", "content": "Translate to English, one word: bonjour"}],
    )
    report("Claude replied", True, msg.content[0].text.strip())
except Exception as exc:
    report("Claude replied", False, f"{type(exc).__name__}: {str(exc)[:200]}")

print("3. WhisperX (first run downloads the models)")
try:
    from backend.services import v6_transcription as t
    t.load_asr_model()
    report(f"Whisper {t.WHISPER_MODEL} loaded", True)
    t.load_align_model()
    report("French word-timing model loaded", True)
except Exception as exc:
    report("WhisperX", False, f"{type(exc).__name__}: {str(exc)[:300]}")

print("4. Speaker detection (pyannote)")
try:
    from backend.services import v6_transcription as t
    t.load_diarization_model()
    report("pyannote loaded", True)
except Exception as exc:
    report("pyannote", False, str(exc)[:600])

print()
print("ALL GOOD - v6 is ready." if ok else "Something failed - copy everything above and send it to Claude.")
sys.exit(0 if ok else 1)
