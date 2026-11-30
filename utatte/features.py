"""Per-frame descriptor tracks fed to the neural detector alongside spectrograms and SSL features.

Groups (all roughly unit-scaled):
  pitch    voicing, absolute/singer-relative pitch, deviation from the current note,
           velocity/acceleration, vibrato rate/extent/score, non-periodic excursion
  context  distances to note / phrase (voiced-segment) boundaries, boundary bumps
  cues     rule-detector scores (vibrato, shakuri, fall, kobushi, bends, slide, hiccup)
  vq       voice quality: H1-H2, spectral tilt, harmonicity, subharmonics, HF noise,
           flatness, relative loudness, centroid, cepstral peak prominence, H1 vs 2-4.5 kHz
           "ring", inter-harmonic noise 1-4 kHz, envelope-modulation roughness
  lyrics   availability flag, mora-onset bump, time since onset, vowel identity,
           moraic nasal (ん) / nasal-onset flags
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .analysis import EXTRA_VQ_KEYS, VQ_KEYS, Analysis
from .config import FRAME_RATE
from .rules import RULE_LABELS

VOWEL_IDX = {"a": 0, "i": 1, "u": 2, "e": 3, "o": 4}

FEATURE_NAMES: list[str] = (
    ["voiced", "conf", "pitch_abs", "pitch_rel", "note_dev", "vel", "acc", "vib_rate", "vib_extent", "vib_score", "excursion",
     "in_note", "since_note_on", "until_note_off", "note_on", "note_off", "since_seg_on", "until_seg_off", "seg_on", "seg_off",
     "note_pitch_rel"]
    + [f"cue_{k}" for k in RULE_LABELS]
    + [f"vq_{k}" for k in VQ_KEYS + EXTRA_VQ_KEYS]
    + ["lyr_avail", "mora_on", "since_mora_on", "until_mora_off", "v_a", "v_i", "v_u", "v_e", "v_o", "moraic_n", "nasal_onset"]
)
N_FEATURES = len(FEATURE_NAMES)
LYRIC_SLICE = slice(FEATURE_NAMES.index("lyr_avail"), N_FEATURES)


def _bump(T: int, positions, sigma: float = 2.0) -> np.ndarray:
    out = np.zeros(T, dtype=np.float32)
    rad = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    for p in positions:
        a, b = max(0, p - rad), min(T, p + rad + 1)
        if a < b:
            out[a:b] = np.maximum(out[a:b], k[a - p + rad : b - p + rad])
    return out


def _ramp_since(T: int, intervals, cap: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    since = np.full(T, cap, dtype=np.float32)
    until = np.full(T, cap, dtype=np.float32)
    for a, b in intervals:
        n = b - a
        lo, hi = max(a, 0), min(b, T)  # an interval may start before or end after the window
        if n <= 0 or lo >= hi:
            continue
        t = np.arange(n) / FRAME_RATE
        since[lo:hi] = np.minimum(t[lo - a : hi - a], cap)
        until[lo:hi] = np.minimum(t[::-1][lo - a : hi - a], cap)
    return since / cap, until / cap


def pitch_features(an: Analysis) -> np.ndarray:
    T = an.n_frames
    F = {}
    midi = an.midi
    voiced = ~np.isnan(midi)
    F["voiced"] = voiced.astype(np.float32)
    F["conf"] = an.conf.astype(np.float32)
    m = np.where(voiced, midi, 0.0)
    F["pitch_abs"] = np.where(voiced, (midi - 60.0) / 12.0, 0.0)
    F["pitch_rel"] = np.where(voiced, (midi - an.median_pitch) / 12.0, 0.0)

    note_pitch = np.full(T, np.nan)
    in_note = np.zeros(T, dtype=np.float32)
    for n in an.notes:
        note_pitch[n.start : n.end] = n.pitch
        in_note[n.core_start : n.core_end] = 1.0
    has_note = ~np.isnan(note_pitch) & voiced
    F["note_dev"] = np.where(has_note, np.clip((midi - note_pitch) / 2.0, -3, 3), 0.0)
    F["note_pitch_rel"] = np.where(~np.isnan(note_pitch), (np.nan_to_num(note_pitch) - an.median_pitch) / 12.0, 0.0)

    vel = np.zeros(T)
    acc = np.zeros(T)
    for a, b in an.segments:
        if b - a >= 7:
            seg = m[a:b]
            vel[a:b] = savgol_filter(seg, 7, 2, deriv=1) * FRAME_RATE  # semitones / s
            acc[a:b] = savgol_filter(seg, 7, 2, deriv=2) * FRAME_RATE**2
    F["vel"] = np.clip(vel / 20.0, -3, 3)
    F["acc"] = np.clip(acc / 1000.0, -3, 3)
    F["vib_rate"] = an.vib["rate"] / 8.0
    F["vib_extent"] = np.clip(an.vib["extent"], 0, 3)
    F["vib_score"] = an.vib["score"]
    F["excursion"] = np.clip(an.vib["excursion"], -3, 3)
    F["in_note"] = in_note
    notes_iv = [(n.start, n.end) for n in an.notes]
    F["since_note_on"], F["until_note_off"] = _ramp_since(T, notes_iv, cap=0.5)
    F["note_on"] = _bump(T, [n.start for n in an.notes])
    F["note_off"] = _bump(T, [n.end - 1 for n in an.notes])
    F["since_seg_on"], F["until_seg_off"] = _ramp_since(T, an.segments, cap=1.0)
    F["seg_on"] = _bump(T, [a for a, _ in an.segments])
    F["seg_off"] = _bump(T, [b - 1 for _, b in an.segments])
    for k in RULE_LABELS:
        F[f"cue_{k}"] = an.cues.get(k, np.zeros(T))
    scale = {"h1h2": 20.0, "tilt": 30.0, "hnr": 20.0, "shr": 20.0, "hf_ratio": 20.0, "flatness": 0.2, "rms_db": 20.0, "centroid": 1.0}
    for k in VQ_KEYS:
        v = an.vq[k] / scale[k]
        F[f"vq_{k}"] = np.clip(v, -4, 4)
    # Newer tracks are centred on typical sung values (0 stays "unvoiced", like the others).
    centre_scale = {"cpp": (22.0, 6.0), "h1_ring": (32.0, 12.0), "noise14": (-19.0, 10.0), "am_rough": (-9.0, 6.0)}
    for k in EXTRA_VQ_KEYS:
        c, sc = centre_scale[k]
        F[f"vq_{k}"] = np.where(voiced, np.clip((an.vq[k] - c) / sc, -4, 4), 0.0)
    names = FEATURE_NAMES[: LYRIC_SLICE.start]
    return np.stack([np.asarray(F[k], dtype=np.float32)[:T] for k in names])


Mora = tuple[float, float, str, int]  # start s, end s, romaji, index of its lyric token


def mora_list(tokens: list[dict] | None) -> list[Mora]:
    """Timed morae of a lyric token list, in order."""
    return [(float(m["start"]), float(m["end"]), m.get("romaji", ""), ti)
            for ti, tok in enumerate(tokens or []) for m in tok.get("morae", [])
            if m.get("start") is not None and m.get("end") is not None]


def lyric_tracks(morae: list[Mora], n: int, start: int = 0, total: int | None = None) -> np.ndarray:
    """Lyric rows for frames ``[start, start + n)`` of a clip ``total`` frames long.

    A window cut this way matches the same frames of the whole-clip tracks, so training
    crops can rebuild them from perturbed mora times.
    """
    total = start + n if total is None else total
    out = np.zeros((N_FEATURES - LYRIC_SLICE.start, n), dtype=np.float32)
    if not morae:
        return out
    out[0] = 1.0
    iv = [(int(round(m[0] * FRAME_RATE)) - start, min(total, int(round(m[1] * FRAME_RATE))) - start) for m in morae]
    out[1] = _bump(n, [a for a, _ in iv])
    out[2], out[3] = _ramp_since(n, iv, cap=0.5)
    for m, (a, b) in zip(morae, iv):
        lo, hi = max(a, 0), min(b, n)
        if b <= a or lo >= hi:
            continue
        rom = m[2]
        vow = next((c for c in reversed(rom) if c in VOWEL_IDX), None)
        if vow is not None:
            out[4 + VOWEL_IDX[vow], lo:hi] = 1.0
        if rom == "n":
            out[9, lo:hi] = 1.0
        if rom[:1] in ("m", "n") and rom != "n":
            out[10, lo:hi] = 1.0
    return out


def lyric_features(tokens: list[dict] | None, T: int) -> np.ndarray:
    return lyric_tracks(mora_list(tokens), T)


def frame_features(an: Analysis, tokens: list[dict] | None) -> np.ndarray:
    """``[N_FEATURES, T]`` float32 matrix."""
    return np.concatenate([pitch_features(an), lyric_features(tokens, an.n_frames)], axis=0)
