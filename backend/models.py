"""Shapes of the data the web page and the server send each other."""
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel


class JobStatus(str, Enum):
    pending = "pending"
    transcribing = "transcribing"
    segmenting = "segmenting"
    translating_subtitles = "translating_subtitles"
    packaging = "packaging"
    done = "done"
    error = "error"


class AudioTrackSummary(BaseModel):
    audio_index: int
    language: str
    codec: str
    channels: int
    title: str


class InspectResult(BaseModel):
    upload_id: str
    audio_tracks: List[AudioTrackSummary]
    suggested_audio_index: Optional[int] = None
    suggested_show: str = ""


class V6StartRequest(BaseModel):
    upload_id: str
    audio_index: int      # French audio track: transcribed by Whisper and kept in the MKV
    show: str = ""        # show name for the glossary; guessed from filename if empty
    filename: str = ""    # original file name (uploads are saved under a random ID)


class Job(BaseModel):
    job_id: str
    status: JobStatus
    original_filename: str
    show: str = ""
    message: str = ""
    progress: Optional[float] = None
    srt_filename: Optional[str] = None       # French .srt
    srt_en_filename: Optional[str] = None    # English (natural) .srt
    output_filename: Optional[str] = None    # 4-track MKV
