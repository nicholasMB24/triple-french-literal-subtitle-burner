"""Pick an episode from 'Learning French', cut a dialogue-heavy 3-minute clip,
and run the full v6 test on it. Used by scripts/test_new_clip.command.

Choosing the 3 minutes: if the episode has French subtitles, the window with the
most subtitle lines (the most talking) is used, skipping the first 2 minutes
(opening song) and choosing randomly among the busiest windows so repeat runs
differ. Otherwise a random window after the opening.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.services.v6_glossary import guess_show  # noqa: E402

LIBRARY = ROOT / "Learning French"
CLIPS = ROOT / "tests" / "clips"
FRENCH = {"fr", "fre", "fra"}
LENGTH = 180


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                          "-show_streams", "-show_format", str(path)],
                         capture_output=True, text=True).stdout
    return json.loads(out or "{}")


def french_episodes() -> list[tuple[Path, dict]]:
    found = []
    for p in sorted(LIBRARY.rglob("*")):
        if p.suffix.lower() not in {".mkv", ".mp4"} or re.search(r"\b(OP|ED|NCOP|NCED)\d*\b", p.name) \
                or "_subtitled" in p.name:
            continue
        info = probe(p)
        if any(s.get("codec_type") == "audio" and s.get("tags", {}).get("language", "").lower() in FRENCH
               for s in info.get("streams", [])):
            found.append((p, info))
    return found


def busiest_start(path: Path, info: dict, duration: float) -> float:
    subs = [s for s in info.get("streams", []) if s.get("codec_type") == "subtitle"]
    text_subs = [i for i, s in enumerate(subs)
                 if s.get("tags", {}).get("language", "").lower() in FRENCH
                 and s.get("codec_name") in {"subrip", "ass", "ssa", "mov_text", "webvtt"}
                 and "forced" not in s.get("tags", {}).get("title", "").lower()]
    lo, hi = 120.0, max(121.0, duration - LENGTH - 60)
    if not text_subs:
        return random.uniform(lo, hi)
    srt = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(path), "-map", f"0:s:{text_subs[-1]}",
                          "-f", "srt", "-"], capture_output=True, text=True).stdout
    times = [int(h) * 3600 + int(m) * 60 + int(s)
             for h, m, s in re.findall(r"(\d\d):(\d\d):(\d\d),\d+ -->", srt)]
    windows = [(sum(t <= x < t + LENGTH for x in times), t) for t in range(int(lo), int(hi), 10)]
    if not windows:
        return random.uniform(lo, hi)
    windows.sort(reverse=True)
    return float(random.choice(windows[:8])[1])   # one of the 8 busiest windows


def main() -> None:
    print("Looking for episodes with French audio...")
    eps = french_episodes()
    if not eps:
        raise SystemExit(f"No episodes with French audio found in {LIBRARY}")
    for n, (p, _) in enumerate(eps, 1):
        print(f"  {n:2d}. {p.relative_to(LIBRARY)}")
    pick = input("\nEpisode number (or just press Enter for a random one): ").strip()
    path, info = eps[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(eps) else random.choice(eps)

    duration = float(info.get("format", {}).get("duration", 0) or 0)
    start = busiest_start(path, info, duration)
    when = input(f"Start time in minutes:seconds (Enter = busiest dialogue, around "
                 f"{int(start // 60)}:{int(start % 60):02d}): ").strip()
    if re.fullmatch(r"\d+:\d\d", when):
        m, s = when.split(":")
        start = int(m) * 60 + int(s)

    show = guess_show(path.name)
    ep = re.search(r"S\d{1,2}E\d{1,3}", path.name, re.I)
    clip = CLIPS / f"{show} {ep.group(0).upper() if ep else 'clip'} at {int(start // 60)}m{int(start % 60):02d}s.mkv"
    CLIPS.mkdir(parents=True, exist_ok=True)
    print(f"\nCutting {LENGTH // 60} minutes from {path.name} at {int(start // 60)}:{int(start % 60):02d}...")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(path), "-t", str(LENGTH),
                    "-map", "0", "-c", "copy", str(clip)], check=True)
    print(f"Saved {clip.name}\nShow: {show}\n")

    subprocess.run([sys.executable, str(ROOT / "tests" / "run_v6.py"), "--clip", str(clip), "--show", show])


if __name__ == "__main__":
    main()
