"""Optional step before Whisper: separate the voices from music and sound effects.

Uses Demucs (htdemucs), a free model that runs locally. Whisper, the word-timing
model and speaker detection then all listen to a clean voice track. The original
audio in the final MKV is not changed.

On by default. Switch off with the environment variable V6_ISOLATE_VOCALS=0.
If Demucs isn't installed, the pipeline carries on with the normal audio.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

SAMPLE_RATE = 44100
CHUNK_SECONDS = 240      # process in pieces so a full episode doesn't need lots of memory
LAST_DEVICE = "cpu"      # which device the last run used (for the report)


def enabled() -> bool:
    if os.environ.get("V6_ISOLATE_VOCALS", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    try:
        import demucs  # noqa: F401
        return True
    except ImportError:
        print("[v6_vocals] Demucs not installed - using the normal audio. Run scripts/setup_v6.command.")
        return False


def isolate_vocals(video_path: Path, audio_index: int, out_wav: Path) -> Path:
    """Write a 16 kHz mono WAV containing only the voices from one audio track."""
    import numpy as np
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-map", f"0:a:{audio_index}", "-vn",
         "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()

    global LAST_DEVICE
    from backend.services.v6_transcription import gpu_device
    device = gpu_device()
    model = get_model("htdemucs")
    model.eval()
    vocals_index = model.sources.index("vocals")
    step = CHUNK_SECONDS * SAMPLE_RATE
    pieces: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, audio.shape[1], step):
            chunk = torch.from_numpy(audio[:, start:start + step])
            ref = chunk.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            x = ((chunk - mean) / std)[None]
            try:
                out = apply_model(model, x, device=device, split=True, overlap=0.25, progress=False)[0]
            except Exception as exc:
                if device == "cpu":
                    raise
                print(f"[v6_vocals] voice isolation on {device} failed ({exc}); using CPU")
                device = "cpu"
                out = apply_model(model, x, device="cpu", split=True, overlap=0.25, progress=False)[0]
            out = out.cpu()
            vocals = out[vocals_index] * std + mean
            pieces.append(vocals.mean(0).numpy().astype(np.float32))
    mono = np.concatenate(pieces)
    LAST_DEVICE = device

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
         "-i", "-", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)],
        input=mono.tobytes(), check=True,
    )
    return out_wav
