"""Audio loading and resampling."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

BROWSER_FRIENDLY = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".webm"}


def _decode_ffmpeg(path: Path, sr: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Cannot decode {path.name}: soundfile does not support this format and ffmpeg is not on PATH."
        )
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path.name}: {proc.stderr.decode(errors='ignore')[:500]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    """Load any audio file as mono float32 in [-1, 1] at sample rate ``sr``."""
    path = Path(path)
    try:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if file_sr != sr:
            mono = soxr.resample(mono, file_sr, sr, quality="HQ")
    except Exception:
        mono = _decode_ffmpeg(path, sr)
    mono = np.asarray(mono, dtype=np.float32)
    np.clip(mono, -1.0, 1.0, out=mono)
    return mono


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    return soxr.resample(x, sr_in, sr_out, quality="HQ").astype(np.float32)


def ensure_browser_playable(src: Path, dst_dir: Path) -> Path:
    """Copy (or transcode to FLAC) an uploaded file so browsers can play it."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    if ext in BROWSER_FRIENDLY:
        dst = dst_dir / f"audio{ext}"
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst
    audio = load_audio(src, 44100)
    dst = dst_dir / "audio.flac"
    sf.write(str(dst), audio, 44100, format="FLAC")
    return dst
