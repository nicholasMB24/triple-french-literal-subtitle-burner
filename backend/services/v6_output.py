"""v6 step 4: subtitles + translations -> four .ass files -> one MKV.

Each subtitle is written as ONE event with the lines stacked inside it
(literal on top, natural in the middle, French at the bottom). Because they
are a single block, the lines can never overlap, however much they wrap.

The MKV copies the original video and the chosen audio untouched (no
re-encoding, so it takes seconds) and adds the four subtitle tracks.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from backend.config import DEBUG_DIR, SUBTITLE_DIR
from backend.services.v6_segmenter import Cue, wrap
from backend.services.v6_translation import Translation


class V6OutputError(Exception):
    """Raised when building subtitle files or the MKV fails."""


@dataclass(frozen=True)
class Variant:
    key: str
    title: str
    literal: bool
    natural: bool


VARIANTS = [  # first one is the default track
    Variant("fr_natural", "French + English", literal=False, natural=True),
    Variant("fr_literal", "French + Literal", literal=True, natural=False),
    Variant("fr_all", "French + Literal + English", literal=True, natural=True),
    Variant("fr_only", "French only", literal=False, natural=False),
]

# Colours are &HAABBGGRR. French white, natural yellow, literal light grey italic.
_ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: French,Arial,54,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,0.5,2,120,120,40,1
Style: Natural,Arial,48,&H0000FFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,0.5,2,120,120,40,1
Style: Literal,Arial,40,&H00D2D2D2,&H000000FF,&H00000000,&H80000000,0,1,0,0,100,100,0,0,1,2,0.5,2,120,120,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc(text: str) -> str:
    # Braces start ASS override codes and backslashes start escapes.
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(cues: list[Cue], translations: list[Translation], variant: Variant) -> str:
    events: list[str] = []
    for cue, tr in zip(cues, translations):
        parts: list[str] = []
        sp = tr.speaker_parts  # two speakers in one subtitle -> dialogue dashes
        if variant.literal:
            text = "  ".join("- " + p["literal"] for p in sp) if sp else tr.literal
            parts.append(r"{\rLiteral}" + _esc(text))
        if variant.natural:
            text = "  ".join("- " + p["natural"] for p in sp) if sp else tr.natural
            parts.append(r"{\rNatural}" + _esc(text))
        fr_lines = ["- " + p["french"] for p in sp] if sp else wrap(cue.text)
        parts.append(r"{\rFrench}" + r"\N".join(_esc(l) for l in fr_lines))
        events.append(
            f"Dialogue: 0,{_ass_time(cue.start)},{_ass_time(cue.end)},French,,0,0,0,,"
            + r"\N".join(parts)
        )
    return _ASS_HEADER + "\n".join(events) + "\n"


def write_ass_files(cues: list[Cue], translations: list[Translation], job_id: str) -> dict[str, Path]:
    if len(cues) != len(translations):
        raise V6OutputError(f"{len(cues)} subtitles but {len(translations)} translations.")
    paths: dict[str, Path] = {}
    for v in VARIANTS:
        path = SUBTITLE_DIR / f"{job_id}_v6_{v.key}.ass"
        path.write_text(build_ass(cues, translations, v), encoding="utf-8")
        paths[v.key] = path
    return paths


def build_mkv(video_path: Path, audio_index: int, ass_paths: dict[str, Path],
              output_path: Path, job_id: str) -> None:
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    for v in VARIANTS:
        cmd += ["-i", str(ass_paths[v.key])]
    cmd += ["-map", "0:v:0", "-map", f"0:a:{audio_index}"]
    for n in range(len(VARIANTS)):
        cmd += ["-map", f"{n + 1}:0"]
    cmd += ["-c:v", "copy", "-c:a", "copy", "-c:s", "ass",
            "-metadata:s:a:0", "language=fre", "-disposition:a:0", "default"]
    for n, v in enumerate(VARIANTS):
        cmd += [f"-metadata:s:s:{n}", f"title={v.title}",
                f"-metadata:s:s:{n}", "language=fre",
                f"-disposition:s:{n}", "default" if n == 0 else "0"]
    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    log = DEBUG_DIR / f"{job_id}_v6_mux_log.txt"
    try:
        log.write_text(" ".join(cmd) + "\n\n" + result.stderr, encoding="utf-8")
    except Exception:
        pass
    if result.returncode != 0:
        raise V6OutputError(f"ffmpeg failed building the MKV. See {log.name}: {result.stderr[-400:]}")


def render_preview_frames(video_path: Path, ass_paths: dict[str, Path], at_seconds: float,
                          out_dir: Path) -> list[Path]:
    """Save one PNG per variant at the given time, for checking the layout by eye."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    for v in VARIANTS:
        png = out_dir / f"{v.key}.png"
        ass = str(ass_paths[v.key]).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        cmd = ["ffmpeg", "-y", "-ss", f"{at_seconds:.2f}", "-copyts", "-i", str(video_path),
               "-vf", f"ass='{ass}'", "-frames:v", "1", str(png)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            frames.append(png)
        else:
            print(f"[v6_output] preview for {v.key} failed: {r.stderr[-300:]}")
    return frames
