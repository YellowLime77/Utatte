"""Sound-event-detection style metrics (cf. sed_eval, Mesaros et al. 2016).

* segment-based F1 with 100 ms segments (the metric used for COSIAN / PrimaDNN)
* event-based F1 with an onset collar and a duration-relative offset collar
* frame-level average precision (threshold free)
"""

from __future__ import annotations

import numpy as np

from ..config import FRAME_RATE


def events_to_frames(events: list[tuple[float, float]], T: int) -> np.ndarray:
    y = np.zeros(T, dtype=bool)
    for s, e in events:
        if e <= s:
            continue
        a, b = int(round(s * FRAME_RATE)), int(round(e * FRAME_RATE))
        y[max(0, a) : min(T, max(b, a + 1))] = True
    return y


def segment_counts(ref: np.ndarray, est: np.ndarray, valid: np.ndarray | None = None, seg: int = 10) -> tuple[int, int, int]:
    """Counts TP/FP/FN over fixed-length segments; a segment is active if any frame is."""
    T = len(ref)
    n = int(np.ceil(T / seg))
    pad = n * seg - T

    def pool(x):
        return np.pad(x, (0, pad)).reshape(n, seg).any(axis=1)

    r, e = pool(ref), pool(est)
    if valid is not None:
        v = np.pad(valid, (0, pad)).reshape(n, seg).mean(axis=1) >= 0.5
        r, e = r[v], e[v]
    tp = int((r & e).sum())
    return tp, int((~r & e).sum()), int((r & ~e).sum())


def event_counts(ref: list[tuple[float, float]], est: list[tuple[float, float]], onset_collar: float = 0.1,
                 offset_ratio: float = 0.5, offset_min: float = 0.1) -> tuple[int, int, int]:
    """Greedy one-to-one matching on onset (collar) and offset (max(offset_min, ratio * ref duration))."""
    used = set()
    tp = 0
    for rs, re_ in sorted(ref):
        best, best_d = None, None
        off_tol = max(offset_min, offset_ratio * (re_ - rs))
        for j, (es, ee) in enumerate(est):
            if j in used:
                continue
            d = abs(es - rs)
            if d <= onset_collar and abs(ee - re_) <= off_tol and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(est) - tp, len(ref) - tp


def f1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    labels = labels.astype(bool)
    if labels.sum() == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    l = labels[order]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    return float((prec * l).sum() / l.sum())


def bootstrap_f1(counts: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> dict | None:
    """Percentile confidence intervals for F1, resampling whole units with replacement.

    ``counts [U, C, 3]`` holds segment TP / FP / FN per unit (singer, song or clip) and
    class. Resampling units rather than frames keeps the interval honest about how few
    voices the score rests on. Returns ``None`` with fewer than two units.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 3 or counts.shape[0] < 2:
        return None
    U, C, _ = counts.shape
    rng = np.random.default_rng(seed)
    s = counts[rng.integers(0, U, size=(n_boot, U))].sum(axis=1)  # [B, C, 3]
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    f = np.full(tp.shape, np.nan)
    has = tp + fn > 0
    f[has] = 2 * tp[has] / (2 * tp[has] + fp[has] + fn[has])
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    rows = ~np.isnan(f).all(axis=1)
    macro = np.nanmean(f[rows], axis=1) if rows.any() else np.array([])
    per_class = []
    for ci in range(C):
        col = f[:, ci][~np.isnan(f[:, ci])]
        per_class.append([float(v) for v in np.percentile(col, q)] if col.size >= n_boot // 2 else None)
    return {"level": level, "n_units": U, "macro_f1": [float(v) for v in np.percentile(macro, q)] if macro.size else None,
            "per_class": per_class}


def summarize(per_class: dict[str, dict], key: str) -> dict:
    vals = [m[key]["f1"] for m in per_class.values() if m.get(key) and (m[key]["tp"] + m[key]["fn"]) > 0]
    tp = sum(m[key]["tp"] for m in per_class.values() if m.get(key))
    fp = sum(m[key]["fp"] for m in per_class.values() if m.get(key))
    fn = sum(m[key]["fn"] for m in per_class.values() if m.get(key))
    return {"macro_f1": float(np.mean(vals)) if vals else 0.0, "micro": f1(tp, fp, fn)}
