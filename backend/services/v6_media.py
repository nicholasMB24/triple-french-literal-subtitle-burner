"""Reading what's inside a video file (its audio tracks) with ffprobe."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

_LANG = {"fre": "fr", "fra": "fr", "eng": "en", "jpn": "ja", "ger": "de", "deu": "de",
         "spa": "es", "ita": "it", "por": "pt", "ara": "ar", "rus": "ru", "kor": "ko", "chi": "zh"}


@dataclass
class AudioTrack:
    audio_index: int   # position among the audio tracks (used as 0:a:N)
    language: str      # e.g. "fr"
    codec: str
    channels: int
    title: str


def audio_tracks(video: Path) -> list[AudioTrack]:
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams",
                          "-select_streams", "a", str(video)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe could not read the file: {out.stderr.strip()[-300:]}")
    tracks = []
    for i, s in enumerate(json.loads(out.stdout or "{}").get("streams", [])):
        tags = s.get("tags", {})
        lang = tags.get("language", "und").lower()
        tracks.append(AudioTrack(i, _LANG.get(lang, lang), s.get("codec_name", "?"),
                                 int(s.get("channels", 0) or 0), tags.get("title", "")))
    return tracks


def best_french_track(tracks: list[AudioTrack]) -> int | None:
    """Suggest the French track (prefers one not titled as audio description)."""
    fr = [t for t in tracks if t.language == "fr"]
    if not fr:
        return None
    plain = [t for t in fr if not any(k in t.title.lower() for k in ("description", " ad", "audiodesc"))]
    return (plain or fr)[0].audio_index


# ---------------------------------------------------------------------------
# Your episode library ("Learning French" folder): pick episodes without uploading
# ---------------------------------------------------------------------------

import re as _re

from backend.config import ROOT

LIBRARY = ROOT / "Learning French"
_library_cache: list[dict] | None = None


def library_episodes(refresh: bool = False) -> list[dict]:
    """Episodes in the library that have a French audio track (cached after the first look)."""
    global _library_cache
    if _library_cache is not None and not refresh:
        return _library_cache
    found = []
    if LIBRARY.exists():
        for p in sorted(LIBRARY.rglob("*")):
            if p.suffix.lower() not in {".mkv", ".mp4"} or "_subtitled" in p.name \
                    or _re.search(r"\b(OP|ED|NCOP|NCED)\d*\b", p.name):
                continue
            try:
                if best_french_track(audio_tracks(p)) is not None:
                    found.append({"path": str(p.relative_to(LIBRARY)), "name": p.name})
            except Exception:
                continue
    _library_cache = found
    return found


def library_file(relative: str) -> Path:
    """Resolve a library path safely (must stay inside the library folder)."""
    p = (LIBRARY / relative).resolve()
    if LIBRARY.resolve() not in p.parents or not p.is_file():
        raise FileNotFoundError(relative)
    return p
