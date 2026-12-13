"""v6 pipeline: audio only.

  1. Whisper (WhisperX) transcribes the chosen French audio track, with
     word timings and speaker labels.            -> v6_transcription
  2. Words become readable subtitle lines.       -> v6_segmenter
  3. Claude writes literal + natural English.    -> v6_translation
  4. Four subtitle tracks are packed into an MKV -> v6_output
     with the original video and audio copied untouched.

Embedded subtitle tracks are never used, because they often follow a
different script from the dub.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from backend.config import DEBUG_DIR, OUTPUT_DIR, SUBTITLE_DIR
from backend.models import JobStatus
from backend.services import v6_glossary
from backend.services.v6_output import build_mkv, write_ass_files
from backend.services.v6_segmenter import check, segment, write_srt
from backend.services.v6_transcription import transcribe_with_speakers
from backend.services.v6_translation import apply_corrections, translate_lines


class V6Error(Exception):
    """Raised when the v6 pipeline cannot produce output."""


@dataclass
class V6PipelineResult:
    fr_srt_filename: str
    en_srt_filename: str
    output_filename: str
    subtitle_count: int
    input_tokens: int
    output_tokens: int


def dialogue_text(whole: str, t, key: str) -> str:
    """Use '- A\n- B' dialogue format when Claude split the line between speakers."""
    return "\n".join("- " + p[key] for p in t.speaker_parts) if t.speaker_parts else whole


def run_v6_pipeline(
    job_id: str,
    video_path: Path,
    audio_index: int,
    on_status: Callable[[JobStatus], None],
    on_message: Callable[[str], None],
    on_progress: Optional[Callable[[float], None]] = None,
    show: str = "",
) -> V6PipelineResult:
    progress = on_progress or (lambda _p: None)
    show = show.strip() or v6_glossary.guess_show(video_path.name)

    # 0. Names glossary (Claude's knowledge of the show), so Whisper gets name hints
    try:
        if v6_glossary.seed_from_knowledge(show):
            on_message(f"Started a {show} glossary from Claude's knowledge of the show.")
    except Exception as exc:
        print(f"[v6_pipeline] WARNING: glossary seeding failed: {exc}")

    # 1. Transcribe (the slow part: progress 0-55)
    on_status(JobStatus.transcribing)
    progress(2)
    words, speech = transcribe_with_speakers(video_path, audio_index, job_id, on_message=on_message,
                                     hint=v6_glossary.whisper_hint(show), on_progress=progress)
    if not words:
        raise V6Error("Whisper found no speech in that audio track. Is it the right track?")
    progress(55)

    # 2. Subtitle lines
    on_status(JobStatus.segmenting)
    on_message("Splitting speech into subtitle lines…")
    cues = segment(words, speech)
    problems = check(cues)
    if problems:
        print(f"[v6_pipeline] {len(problems)} subtitle timing/length warnings, first: {problems[0]}")
    fr_srt = SUBTITLE_DIR / f"{job_id}_v6_fr.srt"
    write_srt(cues, fr_srt)
    progress(60)

    # 3. Glossary + translate (60-90)
    on_status(JobStatus.translating_subtitles)
    on_message(f"Updating the {show} glossary…")
    try:
        v6_glossary.update_from_transcript(show, [c.text for c in cues])
    except Exception as exc:  # a glossary failure shouldn't stop the episode
        print(f"[v6_pipeline] WARNING: glossary update failed: {exc}")
    on_message(f"Translating {len(cues)} lines with Claude (literal + natural)…")
    translations, usage = translate_lines(
        [c.text for c in cues], job_id,
        on_progress=lambda p: progress(round(60 + p * 0.3, 1)),
        glossary=v6_glossary.as_prompt(show),
    )
    fixed = [c.text for c in cues]
    corrections = apply_corrections(fixed, translations)
    for c, text in zip(cues, fixed):
        c.text = text
    if corrections:
        on_message(f"Corrected {len(corrections)} misheard line(s).")
        try:
            (DEBUG_DIR / f"{job_id}_v6_corrections.txt").write_text(
                "\n\n".join(f"WHISPER: {a}\nFIXED:   {b}" for a, b in corrections), encoding="utf-8")
        except Exception:
            pass
    write_srt(cues, fr_srt, texts=[dialogue_text(c.text, t, "french") for c, t in zip(cues, translations)])
    en_srt = SUBTITLE_DIR / f"{job_id}_v6_en.srt"
    write_srt(cues, en_srt, texts=[dialogue_text(t.natural, t, "natural") for t in translations])

    # 4. Package (90-100)
    on_status(JobStatus.packaging)
    on_message("Building the 4-track MKV…")
    ass_paths = write_ass_files(cues, translations, job_id)
    output_filename = f"{job_id}_v6.mkv"
    build_mkv(video_path, audio_index, ass_paths, OUTPUT_DIR / output_filename, job_id)
    progress(100)

    return V6PipelineResult(
        fr_srt_filename=fr_srt.name,
        en_srt_filename=en_srt.name,
        output_filename=output_filename,
        subtitle_count=len(cues),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )
