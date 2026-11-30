"""Global constants and paths.

Every time-series in Utatte lives on one shared frame grid: 100 frames per second,
frame ``i`` is centred at ``i * 10 ms``. Audio is kept at two rates: 16 kHz (pitch
tracker and lyric aligner) and 24 kHz (spectral features and MERT).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

FRAME_RATE = 100  # frames per second
HOP_S = 1.0 / FRAME_RATE
SR_PITCH = 16000
SR_MODEL = 24000
HOP_PITCH = SR_PITCH // FRAME_RATE  # 160
HOP_MODEL = SR_MODEL // FRAME_RATE  # 240

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    path = Path(os.environ.get("UTATTE_DATA", REPO_ROOT / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def n_frames_for(num_samples: int, sr: int) -> int:
    """Number of frames on the shared grid for a signal of ``num_samples`` at ``sr``."""
    return int(num_samples * FRAME_RATE // sr) + 1


@lru_cache(maxsize=1)
def device_name() -> str:
    forced = os.environ.get("UTATTE_DEVICE")
    if forced:
        return forced
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # pragma: no cover - torch import problems
        pass
    return "cpu"
