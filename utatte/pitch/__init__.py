"""Pitch (F0) extraction on the shared 100 Hz frame grid."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from ..config import FRAME_RATE, SR_PITCH, device_name, n_frames_for

log = logging.getLogger(__name__)

RMVPE_REPO = "lj1995/VoiceConversionWebUI"
RMVPE_FILE = "rmvpe.pt"


@lru_cache(maxsize=1)
def _rmvpe():
    from huggingface_hub import hf_hub_download

    from .rmvpe import RMVPE

    path = hf_hub_download(RMVPE_REPO, RMVPE_FILE)
    return RMVPE(path, device=device_name())


def _pyin(audio16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    f0, _, prob = librosa.pyin(
        audio16k, fmin=60, fmax=1600, sr=SR_PITCH, frame_length=1024, hop_length=SR_PITCH // FRAME_RATE, center=True
    )
    f0 = np.nan_to_num(f0, nan=0.0).astype(np.float32)
    return f0, prob.astype(np.float32)


def extract_pitch(audio16k: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(f0_hz, confidence, backend)``; ``f0 == 0`` marks unvoiced frames."""
    n = n_frames_for(len(audio16k), SR_PITCH)
    backend = os.environ.get("UTATTE_PITCH", "rmvpe")
    if backend == "rmvpe":
        try:
            f0, conf = _rmvpe()(audio16k)
        except Exception as exc:  # network or weights problem -> CPU fallback
            log.warning("RMVPE unavailable (%s); falling back to pYIN", exc)
            backend = "pyin"
    if backend == "pyin":
        f0, conf = _pyin(audio16k)
    f0, conf = _fit(f0, n), _fit(conf, n)
    return f0, conf, backend


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)), mode="edge" if len(x) else "constant")
