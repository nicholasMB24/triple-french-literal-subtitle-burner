"""Web API: upload a video, start a v6 job, check progress, download results."""
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from backend.config import OUTPUT_DIR, SUBTITLE_DIR, UPLOAD_DIR
from backend.models import AudioTrackSummary, InspectResult, Job, JobStatus, V6StartRequest
from backend.services.v6_glossary import guess_show
from pydantic import BaseModel

from backend.services.v6_media import audio_tracks, best_french_track, library_episodes, library_file
from backend.services.v6_output import V6OutputError
from backend.services.v6_pipeline import V6Error, run_v6_pipeline
from backend.services.v6_transcription import V6TranscriptionError
from backend.services.v6_translation import V6TranslationError

router = APIRouter(prefix="/api")
_jobs: dict[str, Job] = {}
_names: dict[str, str] = {}   # upload id -> original file name
_library: dict[str, Path] = {}  # id -> episode in your library (used in place, never copied or deleted)


def _upload_path(upload_id: str) -> Path:
    if upload_id in _library:
        return _library[upload_id]
    for ext in (".mkv", ".mp4"):
        p = UPLOAD_DIR / f"{upload_id}{ext}"
        if p.exists():
            return p
    raise HTTPException(status_code=404, detail="Upload not found. Please upload the file again.")


@router.post("/inspect", response_model=InspectResult)
async def inspect(file: UploadFile = File(...)) -> InspectResult:
    """Save the uploaded video and list its audio tracks."""
    if not file.filename or not file.filename.lower().endswith((".mp4", ".mkv")):
        raise HTTPException(status_code=400, detail="Only .mp4 and .mkv files are supported.")
    upload_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{upload_id}{Path(file.filename).suffix.lower()}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        tracks = audio_tracks(path)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc))
    _names[upload_id] = file.filename
    return InspectResult(
        upload_id=upload_id,
        audio_tracks=[AudioTrackSummary(**t.__dict__) for t in tracks],
        suggested_audio_index=best_french_track(tracks),
        suggested_show=guess_show(file.filename),
    )


class LibraryPick(BaseModel):
    path: str


@router.get("/library")
async def library() -> list[dict]:
    """Episodes in your Learning French folder that have French audio."""
    return library_episodes()


@router.post("/library/inspect", response_model=InspectResult)
async def library_inspect(body: LibraryPick) -> InspectResult:
    """Use an episode straight from your library: no upload, no copy."""
    try:
        path = library_file(body.path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That episode isn't in the library.")
    tracks = audio_tracks(path)
    pick_id = uuid.uuid4().hex
    _library[pick_id] = path
    _names[pick_id] = path.name
    return InspectResult(
        upload_id=pick_id,
        audio_tracks=[AudioTrackSummary(**t.__dict__) for t in tracks],
        suggested_audio_index=best_french_track(tracks),
        suggested_show=guess_show(path.name),
    )


def _run(job_id: str, video: Path, audio_index: int, show: str) -> None:
    job = _jobs[job_id]
    try:
        result = run_v6_pipeline(
            job_id=job_id, video_path=video, audio_index=audio_index, show=show,
            on_status=lambda s: setattr(job, "status", s),
            on_message=lambda m: setattr(job, "message", m),
            on_progress=lambda p: setattr(job, "progress", p),
        )
        job.srt_filename = result.fr_srt_filename
        job.srt_en_filename = result.en_srt_filename
        job.output_filename = result.output_filename
        job.status = JobStatus.done
        job.message = (f"Done: {result.subtitle_count} subtitles, "
                       f"{result.input_tokens + result.output_tokens:,} Claude tokens.")
    except (V6Error, V6TranscriptionError, V6TranslationError, V6OutputError) as exc:
        job.status, job.message = JobStatus.error, str(exc)
    except Exception as exc:
        job.status, job.message = JobStatus.error, f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if UPLOAD_DIR in video.parents:     # delete our uploaded copy; never touch library files
            video.unlink(missing_ok=True)


@router.post("/start", response_model=Job)
async def start(body: V6StartRequest, background_tasks: BackgroundTasks) -> Job:
    video = _upload_path(body.upload_id)
    if body.upload_id in _jobs:
        raise HTTPException(status_code=409, detail="This upload is already being processed.")
    filename = body.filename or _names.get(body.upload_id, video.name)
    show = body.show.strip() or guess_show(filename)
    job = Job(job_id=body.upload_id, status=JobStatus.pending, original_filename=filename,
              show=show, message="Queued.")
    _jobs[job.job_id] = job
    background_tasks.add_task(_run, job.job_id, video, body.audio_index, show)
    return job


@router.get("/status/{job_id}", response_model=Job)
async def status(job_id: str) -> Job:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _jobs[job_id]


def _job_file(job_id: str, attr: str) -> tuple[Job, str]:
    job = _jobs.get(job_id)
    if job is None or not getattr(job, attr):
        raise HTTPException(status_code=404, detail="Not ready yet.")
    return job, getattr(job, attr)


@router.get("/download/video/{job_id}")
async def download_video(job_id: str) -> FileResponse:
    job, name = _job_file(job_id, "output_filename")
    path = OUTPUT_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video already downloaded or missing.")
    return FileResponse(str(path), media_type="video/x-matroska",
                        filename=f"{Path(job.original_filename).stem}_v6.mkv",
                        background=BackgroundTask(lambda: path.unlink(missing_ok=True)))


@router.get("/download/srt/{job_id}")
async def download_srt(job_id: str) -> FileResponse:
    job, name = _job_file(job_id, "srt_filename")
    return FileResponse(str(SUBTITLE_DIR / name), media_type="text/plain",
                        filename=f"{Path(job.original_filename).stem}_fr.srt")


@router.get("/download/srt-en/{job_id}")
async def download_srt_en(job_id: str) -> FileResponse:
    job, name = _job_file(job_id, "srt_en_filename")
    return FileResponse(str(SUBTITLE_DIR / name), media_type="text/plain",
                        filename=f"{Path(job.original_filename).stem}_en.srt")
