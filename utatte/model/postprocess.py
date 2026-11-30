"""Frame probabilities -> technique events (median smoothing, hysteresis, gap merging, onset splitting,
min duration)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import find_peaks

from ..config import FRAME_RATE
from ..pitchproc import runs

DEFAULT_MEDIAN = 5  # frames


def decode_class(p: np.ndarray, threshold: float, min_duration: float = 0.05, merge_gap: float = 0.05,
                 median: int = DEFAULT_MEDIAN, low_ratio: float = 0.6, onset: np.ndarray | None = None,
                 split: float | None = None) -> list[tuple[int, int, float]]:
    """Return ``[(start_frame, end_frame, confidence)]`` for one class.

    Hysteresis: a region must reach ``threshold`` somewhere and extends while the
    smoothed probability stays above ``threshold * low_ratio``. With ``onset`` and
    ``split``, a region is cut where the onset head peaks above ``split`` inside it, so
    back-to-back events (vibrato on consecutive notes, two scoops in a row) stay apart.
    """
    if p.size == 0:
        return []
    ps = median_filter(p, size=median, mode="nearest") if median > 1 else p
    high = ps >= threshold
    low = ps >= threshold * low_ratio
    regions = [[a, b] for a, b in runs(low) if high[a:b].any()]
    gap = int(round(merge_gap * FRAME_RATE))
    merged: list[list[int]] = []
    for a, b in regions:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    min_len = max(1, int(round(min_duration * FRAME_RATE)))
    if onset is not None and split is not None and merged:
        peaks, _ = find_peaks(np.asarray(onset[: len(p)], dtype=np.float64), height=split, distance=max(1, min_len))
        pieces: list[list[int]] = []
        for a, b in merged:
            cuts = [int(c) for c in peaks if a + min_len <= c <= b - min_len]
            edges = [a, *cuts, b]
            pieces += [[x, y] for x, y in zip(edges[:-1], edges[1:])]
        merged = pieces
    return [(a, b, float(p[a:b].mean())) for a, b in merged if b - a >= min_len]


def voiced_mask(midi: np.ndarray, margin: int = 5) -> np.ndarray:
    v = ~np.isnan(midi)
    return binary_dilation(v, iterations=margin) if margin > 0 else v


def decode(probs: np.ndarray, label_ids: list[str], label_cfg: dict[str, dict], thresholds: dict[str, float],
           midi: np.ndarray | None = None, threshold_offset: dict[str, float] | None = None,
           onsets: np.ndarray | None = None, splits: dict[str, float] | None = None) -> list[dict]:
    """``probs [C, T]`` (and optionally onset-head ``onsets [C, T]``) -> event dicts sorted by time."""
    events = []
    vmask = voiced_mask(midi) if midi is not None else None
    for ci, lid in enumerate(label_ids):
        cfg = label_cfg.get(lid, {})
        p = probs[ci]
        if vmask is not None and cfg.get("category") == "pitch":
            p = p * vmask[: len(p)]
        thr = float(np.clip(thresholds.get(lid, 0.5) + (threshold_offset or {}).get(lid, 0.0), 0.02, 0.98))
        split = (splits or {}).get(lid) if onsets is not None else None
        for a, b, conf in decode_class(p, thr, cfg.get("min_duration", 0.05), cfg.get("merge_gap", 0.05),
                                       onset=onsets[ci] if split is not None else None, split=split):
            events.append({"label": lid, "start": round(a / FRAME_RATE, 3), "end": round(b / FRAME_RATE, 3),
                           "confidence": round(conf, 3)})
    events.sort(key=lambda e: (e["start"], e["label"]))
    return events
