"""Pitch-contour processing: cleanup, note segmentation and vibrato analysis.

All functions operate on the shared 100 Hz grid. Pitch is expressed in (fractional)
MIDI semitones with ``nan`` for unvoiced frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d

from .config import FRAME_RATE


def hz_to_midi(f0: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0, dtype=np.float64)
    out = np.full(f0.shape, np.nan)
    v = f0 > 0
    out[v] = 69.0 + 12.0 * np.log2(f0[v] / 440.0)
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[start, end)`` index pairs of consecutive True values."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def clean_pitch(f0: np.ndarray, conf: np.ndarray, min_voiced: float = 0.04, max_gap: float = 0.03) -> np.ndarray:
    """Hz -> MIDI with octave-blip repair, short-run removal and tiny-gap filling."""
    midi = hz_to_midi(f0)
    voiced = ~np.isnan(midi)

    # Octave errors: frames that sit ~12 semitones away from the local median.
    if voiced.sum() > 7:
        filled = midi.copy()
        idx = np.flatnonzero(voiced)
        filled[~voiced] = np.interp(np.flatnonzero(~voiced), idx, midi[idx]) if (~voiced).any() else 0
        med = median_filter(filled, size=9, mode="nearest")
        diff = midi - med
        for k in (12.0, -12.0):
            fix = voiced & (np.abs(diff - k) < 2.0)
            midi[fix] -= k

    # Drop voiced fragments that are too short to be sung notes.
    min_len = max(1, int(round(min_voiced * FRAME_RATE)))
    for a, b in runs(~np.isnan(midi)):
        if b - a < min_len:
            midi[a:b] = np.nan

    # Fill short unvoiced gaps when the pitch on both sides is close.
    gap_len = int(round(max_gap * FRAME_RATE))
    for a, b in runs(np.isnan(midi)):
        if a == 0 or b >= len(midi) or b - a > gap_len:
            continue
        left, right = midi[a - 1], midi[b]
        if abs(left - right) < 3.0:
            midi[a:b] = np.linspace(left, right, b - a + 2)[1:-1]
    return midi


@dataclass
class Note:
    start: int  # first frame (inclusive)
    end: int  # last frame (exclusive)
    core_start: int
    core_end: int
    pitch: float  # sung centre pitch in MIDI semitones
    segment: int  # index of the voiced segment that contains the note

    def to_json(self) -> dict:
        d = asdict(self)
        d["start_s"] = self.start / FRAME_RATE
        d["end_s"] = self.end / FRAME_RATE
        return d


def _box(x: np.ndarray, size: int) -> np.ndarray:
    return uniform_filter1d(x, size=max(1, min(size, len(x))), mode="nearest")


def segment_notes(midi: np.ndarray, plateau_range: float = 0.35, min_core: float = 0.06) -> tuple[list[Note], list[tuple[int, int]]]:
    """Find sustained pitch plateaus ("notes") inside each voiced segment.

    Two vibrato-suppressing trends are tested: a 150 ms moving average (keeps short
    notes) and two cascaded 200 ms averages (removes even wide 4-8 Hz vibrato). Frames
    whose trend stays within ``plateau_range`` semitones over +/-50 ms form note cores,
    which are then extended outward while the contour stays within a vibrato-aware band.
    """
    segments = runs(~np.isnan(midi))
    notes: list[Note] = []
    min_core_len = max(3, int(round(min_core * FRAME_RATE)))
    for si, (a, b) in enumerate(segments):
        x = midi[a:b]
        n = len(x)
        if n < min_core_len:
            continue
        sm = median_filter(x, size=min(5, n), mode="nearest")
        t_short = _box(sm, 15)
        t_long = _box(_box(sm, 20), 20)

        def span(t):
            return maximum_filter1d(t, 11, mode="nearest") - minimum_filter1d(t, 11, mode="nearest")

        stable = (span(t_short) < plateau_range) | (span(t_long) < 0.6 * plateau_range)
        cores = []
        for ca, cb in runs(stable):
            if cb - ca < min_core_len:
                continue
            # Trim monotonic approaches/departures (scoops, falls) that the smoothed
            # trend let into the core: keep frames between the first and last time the
            # raw contour is near the core's centre pitch.
            c = float(np.median(x[ca:cb]))
            near = np.flatnonzero(np.abs(x[ca:cb] - c) < 0.3)
            if near.size == 0:
                continue
            ta, tb = ca + int(near[0]), ca + int(near[-1]) + 1
            if tb - ta >= min_core_len:
                cores.append((ta, tb))
        if not cores:
            continue
        # Merge neighbouring cores at the same pitch (e.g. split by a short wobble).
        merged: list[list] = []
        for ca, cb in cores:
            c = float(np.median(x[ca:cb]))
            if merged and ca - merged[-1][1] <= 8 and abs(c - merged[-1][2]) < 0.5:
                merged[-1][1] = cb
                merged[-1][2] = float(np.median(x[merged[-1][0] : cb]))
            else:
                merged.append([ca, cb, c])
        # A short plateau sandwiched between two plateaus at the same pitch is an
        # ornament (flick / turn) inside one note, not a note of its own.
        i = 1
        while i < len(merged) - 1:
            p, cur, nx = merged[i - 1], merged[i], merged[i + 1]
            short = (cur[1] - cur[0]) < 0.2 * FRAME_RATE
            close = cur[0] - p[1] <= 15 and nx[0] - cur[1] <= 15
            if short and close and abs(p[2] - nx[2]) < 0.4:
                outer = np.concatenate([x[p[0] : p[1]], x[nx[0] : nx[1]]])
                merged[i - 1 : i + 2] = [[p[0], nx[1], float(np.median(outer))]]
            else:
                i += 1
        seg_notes = []
        for ca, cb, c in merged:
            dev = np.abs(x[ca:cb] - c)
            band = float(np.clip(1.3 * np.quantile(dev, 0.9), 0.45, 1.2))
            s = ca
            while s > 0 and abs(x[s - 1] - c) < band:
                s -= 1
            e = cb
            while e < n and abs(x[e] - c) < band:
                e += 1
            seg_notes.append([s, e, ca, cb, c])
        # Resolve overlaps created by the extension step.
        for i in range(1, len(seg_notes)):
            prev, cur = seg_notes[i - 1], seg_notes[i]
            if cur[0] < prev[1]:
                mid = (prev[3] + cur[2]) // 2
                prev[1] = max(prev[3], min(prev[1], mid))
                cur[0] = min(cur[2], max(cur[0], prev[1]))
        for s, e, ca, cb, c in seg_notes:
            notes.append(Note(a + s, a + e, a + ca, a + cb, c, si))
    return notes, segments


def peak_valley(x: np.ndarray, delta: float) -> list[tuple[int, int]]:
    """Alternating extrema with hysteresis ``delta``; returns ``(index, +1 max / -1 min)``."""
    out: list[tuple[int, int]] = []
    if len(x) == 0:
        return out
    mx, mn = x[0], x[0]
    mx_i = mn_i = 0
    looking_for_max = None
    for i in range(1, len(x)):
        v = x[i]
        if v > mx:
            mx, mx_i = v, i
        if v < mn:
            mn, mn_i = v, i
        if looking_for_max is not False and v < mx - delta:
            out.append((mx_i, 1))
            mn, mn_i = v, i
            looking_for_max = False
        elif looking_for_max is not True and v > mn + delta:
            out.append((mn_i, -1))
            mx, mx_i = v, i
            looking_for_max = True
    return out


@dataclass
class VibratoConfig:
    min_rate: float = 3.8  # Hz
    max_rate: float = 9.0
    min_extent: float = 0.2  # peak-to-peak semitones
    max_extent: float = 3.0
    min_half_cycles: int = 3
    max_irregularity: float = 0.4  # std/mean of half-periods
    max_amp_ratio: float = 3.5


def vibrato_analysis(midi: np.ndarray, notes: list[Note], cfg: VibratoConfig | None = None) -> dict[str, np.ndarray]:
    """Detect regular pitch oscillations inside notes from chains of alternating extrema.

    Returns per-frame ``rate`` (Hz), ``extent`` (peak-to-peak semitones), ``score``
    (0..1, how vibrato-like) and ``excursion`` (largest non-periodic deviation from
    the note centre, in semitones; useful for kobushi/bend cues).
    """
    from scipy.signal import butter, filtfilt

    cfg = cfg or VibratoConfig()
    T = len(midi)
    rate = np.zeros(T)
    extent = np.zeros(T)
    score = np.zeros(T)
    excursion = np.zeros(T)
    b, a = butter(2, 2.0 / (FRAME_RATE / 2), btype="high")
    min_half = FRAME_RATE / (2 * cfg.max_rate)
    max_half = FRAME_RATE / (2 * cfg.min_rate)
    for note in notes:
        n = note.end - note.start
        if n < 12:
            continue
        dev = midi[note.start : note.end] - note.pitch
        resid = filtfilt(b, a, dev, padlen=min(9, n - 1))
        ext_list = peak_valley(resid, delta=0.08)
        # Chains of half-cycles with plausible period and amplitude.
        chain: list[int] = []
        chains: list[list[int]] = []
        for k in range(1, len(ext_list)):
            (i0, _), (i1, _) = ext_list[k - 1], ext_list[k]
            dt = i1 - i0
            amp = abs(resid[i1] - resid[i0])
            ok = min_half <= dt <= max_half and cfg.min_extent <= amp <= cfg.max_extent
            if ok:
                if not chain:
                    chain = [k - 1]
                chain.append(k)
            else:
                if len(chain) > cfg.min_half_cycles:
                    chains.append(chain)
                chain = []
        if len(chain) > cfg.min_half_cycles:
            chains.append(chain)
        in_vib = np.zeros(n, dtype=bool)
        for ch in chains:
            idx = np.array([ext_list[k][0] for k in ch])
            vals = resid[idx]
            dts = np.diff(idx).astype(float)
            amps = np.abs(np.diff(vals))
            irregular = dts.std() / max(dts.mean(), 1e-6)
            amp_ratio = amps.max() / max(amps.min(), 1e-6)
            if irregular > cfg.max_irregularity or amp_ratio > cfg.max_amp_ratio:
                continue
            pad = int(round(dts.mean() / 2))
            s, e = max(0, idx[0] - pad), min(n, idx[-1] + pad + 1)
            in_vib[s:e] = True
            # Interpolate local rate/extent between extrema.
            centres = (idx[1:] + idx[:-1]) / 2.0
            fr = np.arange(s, e)
            rate[note.start + s : note.start + e] = np.interp(fr, centres, FRAME_RATE / (2 * dts))
            extent[note.start + s : note.start + e] = np.interp(fr, centres, amps)
            n_cycles = len(ch) / 2.0
            score[note.start + s : note.start + e] = min(1.0, 0.4 + 0.25 * n_cycles)
        exc = np.where(in_vib, 0.0, dev)
        excursion[note.start : note.end] = exc
    return {"rate": rate, "extent": extent, "score": score, "excursion": excursion}
