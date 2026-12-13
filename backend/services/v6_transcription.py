"""v6 step 1: French audio -> words with timings and speaker labels.

Uses WhisperX, which combines:
  * faster-whisper (speech -> text), with voice activity detection so music
    and silence are skipped,
  * a French alignment model (exact start/end time for every word),
  * pyannote speaker diarization (who is speaking when).

Everything runs locally on this computer. Only pyannote needs HF_TOKEN,
and only to download the model the first time.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from backend.config import DEBUG_DIR, TEMP_DIR
from backend.env import get_secret

import os as _os
# large-v3-turbo is fast; large-v3 is slower but can be more accurate.
# Override with the V6_WHISPER_MODEL environment variable (see scripts/).
WHISPER_MODEL = _os.environ.get("V6_WHISPER_MODEL", "large-v3-turbo")
LANGUAGE = "fr"
DEVICE = "cpu"            # faster-whisper has no Apple GPU support; CPU int8 is fastest on a Mac
COMPUTE_TYPE = "int8"
try:                       # ...but it can use an NVIDIA card (Windows/Linux)
    import ctranslate2 as _ct2
    if _ct2.get_cuda_device_count() > 0:
        DEVICE, COMPUTE_TYPE = "cuda", "float16"
except Exception:
    pass


def gpu_device() -> str:
    """Apple's graphics chip ("mps") for the steps that can use it (speaker detection,
    voice isolation), unless switched off with V6_DEVICE=cpu or not available."""
    if _os.environ.get("V6_DEVICE", "auto").strip().lower() == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"          # NVIDIA graphics card (Windows/Linux)
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"
BATCH_SIZE = 8
# Per-region word timing (v6_regions.py): "off", "compare" (compute and save it,
# but use the normal timing) or "on" (use it). Set with V6_REGION_ALIGN.
REGION_ALIGN = _os.environ.get("V6_REGION_ALIGN", "off").strip().lower()

# Hugging Face pages whose terms must be accepted for speaker detection.
DIARIZATION_MODEL_PAGES = [
    "https://huggingface.co/pyannote/speaker-diarization-community-1",  # used by WhisperX 3.8+
]


class V6TranscriptionError(Exception):
    """Raised when audio extraction, transcription or diarization fails."""


@dataclass
class Word:
    text: str
    start: float   # seconds
    end: float     # seconds
    speaker: str   # e.g. "SPEAKER_00"; "UNKNOWN" if diarization could not decide


# ---------------------------------------------------------------------------
# Model loading (cached so the web app loads each model only once)
# ---------------------------------------------------------------------------

_cache: dict[str, object] = {}


def _whisperx():
    try:
        import whisperx  # noqa: F401
        return whisperx
    except ImportError as exc:
        raise V6TranscriptionError(
            "WhisperX is not installed. Run scripts/setup_v6.command first."
        ) from exc


def load_asr_model():
    if "asr" not in _cache:
        wx = _whisperx()
        _cache["asr"] = wx.load_model(
            WHISPER_MODEL, DEVICE, compute_type=COMPUTE_TYPE, language=LANGUAGE
        )
    return _cache["asr"]


def load_align_model():
    if "align" not in _cache:
        wx = _whisperx()
        _cache["align"] = wx.load_align_model(language_code=LANGUAGE, device=DEVICE)
    return _cache["align"]


def load_diarization_model(device: str | None = None):
    """Load pyannote via WhisperX. Works with old and new WhisperX versions."""
    device = device or gpu_device()
    key = f"diarize_{device}"
    if key in _cache:
        return _cache[key]
    token = get_secret("HF_TOKEN")
    if not token:
        raise V6TranscriptionError("HF_TOKEN is missing from .env.")
    try:
        from whisperx.diarize import DiarizationPipeline
    except ImportError:
        from whisperx import DiarizationPipeline  # older WhisperX
    params = inspect.signature(DiarizationPipeline.__init__).parameters
    token_kw = "token" if "token" in params else "use_auth_token"
    try:
        _cache[key] = DiarizationPipeline(**{token_kw: token}, device=device)
    except Exception as exc:
        msg = str(exc).lower()
        if any(k in msg for k in ("403", "401", "gated", "accept", "access", "authenticat")):
            raise V6TranscriptionError(
                "Hugging Face refused access to the speaker-detection model. "
                "Sign in to huggingface.co and accept the terms on: "
                + ", ".join(DIARIZATION_MODEL_PAGES)
                + f". Original error: {exc}"
            ) from exc
        raise
    return _cache[key]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _set_whisper_hint(model, hint: str) -> None:
    """Give Whisper a short text (e.g. character names) to bias its spelling."""
    opts = getattr(model, "options", None)
    if opts is None:
        return
    try:
        try:
            model.options = dataclasses.replace(opts, initial_prompt=hint or None)
        except TypeError:
            model.options = opts._replace(initial_prompt=hint or None)
    except Exception as exc:
        print(f"[v6_transcription] WARNING: could not set Whisper hint: {exc}")


def extract_audio(video_path: Path, audio_index: int, job_id: str) -> Path:
    """Extract one audio track as 16 kHz mono WAV (what Whisper expects)."""
    wav = TEMP_DIR / f"{job_id}_v6_audio.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", f"0:a:{audio_index}", "-vn",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise V6TranscriptionError(
            f"ffmpeg could not extract audio track {audio_index}: {result.stderr[-400:]}"
        )
    return wav


def transcribe_with_speakers(
    video_path: Path,
    audio_index: int,
    job_id: str,
    on_message: Optional[Callable[[str], None]] = None,
    diarize: bool = True,
    hint: str = "",
    on_progress: Optional[Callable[[float], None]] = None,
) -> tuple[list[Word], list[tuple[float, float]]]:
    """Return every spoken word (start/end time, speaker) plus the speech regions
    found by speaker detection (the stretches where someone is actually talking)."""
    say = on_message or (lambda m: print(f"[v6_transcription] {m}"))
    step = on_progress or (lambda _p: None)   # rough % of the whole job, for the progress bar
    wx = _whisperx()
    timings: dict[str, float] = {}
    speech: list[tuple[float, float]] = []

    from backend.services import v6_vocals
    if v6_vocals.enabled():
        t = time.time()
        say("Separating voices from music and sound effects…")
        step(3)
        wav = v6_vocals.isolate_vocals(video_path, audio_index, TEMP_DIR / f"{job_id}_v6_vocals.wav")
        timings["vocals_s"] = round(time.time() - t, 1)
        timings["vocals_device"] = v6_vocals.LAST_DEVICE
    else:
        wav = extract_audio(video_path, audio_index, job_id)
    try:
        audio = wx.load_audio(str(wav))
        step(15)

        t = time.time()
        say(f"Transcribing with Whisper {WHISPER_MODEL}…" + (" (with name hints)" if hint else ""))
        asr = load_asr_model()
        _set_whisper_hint(asr, hint)
        result = asr.transcribe(audio, batch_size=BATCH_SIZE, language=LANGUAGE)
        timings["transcribe_s"] = round(time.time() - t, 1)

        diarize_segments = None
        if diarize:
            t = time.time()
            step(27)
            say("Detecting speakers…")
            device = gpu_device()
            try:
                diarize_segments = load_diarization_model(device)(audio)
            except V6TranscriptionError:
                raise
            except Exception as exc:
                if device == "cpu":
                    raise
                print(f"[v6_transcription] speaker detection on {device} failed ({exc}); using CPU")
                device = "cpu"
                diarize_segments = load_diarization_model("cpu")(audio)
            timings["diarize_s"] = round(time.time() - t, 1)
            timings["diarize_device"] = device
            try:
                speech = sorted((round(float(r.start), 3), round(float(r.end), 3), str(r.speaker))
                                for r in diarize_segments.itertuples())
            except Exception as exc:
                print(f"[v6_transcription] WARNING: could not read speech regions: {exc}")

        t = time.time()
        step(50)
        say("Aligning word timings…")
        align_model, metadata = load_align_model()
        whisper_segments = result["segments"]
        result = wx.align(whisper_segments, align_model, metadata, audio, DEVICE,
                          return_char_alignments=False)
        if diarize_segments is not None:
            result = wx.assign_word_speakers(diarize_segments, result)
        timings["align_s"] = round(time.time() - t, 1)

        region_result = None
        if REGION_ALIGN != "off" and speech:
            from backend.services.v6_regions import region_segments
            t = time.time()
            segs = region_segments(_collect_words(result), speech)
            if segs:
                region_result = wx.align(segs, align_model, metadata, audio, DEVICE,
                                         return_char_alignments=False)
                if diarize_segments is not None:
                    region_result = wx.assign_word_speakers(diarize_segments, region_result)
            timings["region_align_s"] = round(time.time() - t, 1)
    finally:
        wav.unlink(missing_ok=True)

    words = _collect_words(result)
    region_words = _collect_words(region_result) if region_result else []
    _write_debug(job_id, words, timings, video_path, speech, region_words)
    if REGION_ALIGN == "on" and region_words:
        words = region_words
    say(f"Transcribed {len(words)} words "
        f"({len({w.speaker for w in words})} speaker labels).")
    return words, speech


def _collect_words(result: dict) -> list[Word]:
    """Flatten WhisperX segments into Word objects.

    Words the aligner could not time (often numbers) inherit times from
    their neighbours; words without a speaker inherit the segment speaker.
    """
    words: list[Word] = []
    for seg in result.get("segments", []):
        seg_speaker = seg.get("speaker", "UNKNOWN")
        seg_words = seg.get("words") or []
        for i, w in enumerate(seg_words):
            text = (w.get("word") or "").strip()
            if not text:
                continue
            start = w.get("start")
            end = w.get("end")
            if start is None:
                start = words[-1].end if words else seg.get("start", 0.0)
            if end is None:
                nxt = next((x.get("start") for x in seg_words[i + 1:] if x.get("start") is not None), None)
                end = nxt if nxt is not None else seg.get("end", start + 0.3)
            words.append(Word(
                text=text,
                start=round(float(start), 3),
                end=round(float(max(end, start)), 3),
                speaker=w.get("speaker", seg_speaker) or "UNKNOWN",
            ))
    return words


def _write_debug(job_id: str, words: list[Word], timings: dict[str, float],
                 video_path: Path | None = None,
                 speech: list[tuple[float, float]] | None = None,
                 region_words: list[Word] | None = None) -> None:
    try:
        path = DEBUG_DIR / f"{job_id}_v6_words.json"
        path.write_text(json.dumps(
            {"model": WHISPER_MODEL, "video": str(video_path or ""), "timings": timings,
             "speech": speech or [], "words": [asdict(w) for w in words],
             "words_regions": [asdict(w) for w in (region_words or [])]},
            ensure_ascii=False, indent=1,
        ), encoding="utf-8")
    except Exception as exc:
        print(f"[v6_transcription] WARNING: could not write debug file: {exc}")


def load_speech(path: Path) -> list[tuple[float, float]]:
    """Speech regions saved with a transcription (empty for older saved files)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [tuple(x) for x in data.get("speech", [])]


def load_region_words(path: Path) -> list[Word]:
    """The experimental per-region timing saved alongside (empty if not computed)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Word(**w) for w in data.get("words_regions", [])]


def load_words(path: Path) -> list[Word]:
    """Reload words saved by _write_debug (lets later steps be re-run without re-transcribing)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Word(**w) for w in data["words"]]
