"""Rule-based detectors for pitch ornaments.

These run without any training data. They provide (1) pre-annotations in the
annotation studio, (2) a fallback when no model is trained yet, and (3) soft
per-frame cue tracks that the neural model receives as input features.

Definitions follow the J-POP technique vocabulary of Yamamoto et al. (ISMIR 2022)
and the karaoke-scoring notion of しゃくり/フォール/こぶし: ornaments are judged
relative to the note being sung, not to absolute pitch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import FRAME_RATE
from .pitchproc import Note, VibratoConfig, peak_valley, runs

RULE_LABELS = ["vibrato", "shakuri", "fall", "kobushi", "bend_up_end", "bend_down_start", "slide", "hiccup"]


@dataclass
class RuleConfig:
    scoop_depth: float = 0.6  # semitones below target to count as shakuri
    scoop_max_dur: float = 0.4
    fall_depth: float = 0.8
    fall_max_dur: float = 0.5
    bend_depth: float = 0.8
    arrive_tol: float = 0.3
    slide_min_interval: float = 1.0
    slide_min_dur: float = 0.12
    kobushi_amp: float = 0.6
    kobushi_max_dur: float = 0.3
    hiccup_jump: float = 3.0
    vibrato_min_dur: float = 0.25
    vibrato: VibratoConfig = field(default_factory=VibratoConfig)


def _event(label: str, a: int, b: int, conf: float, **extra) -> dict:
    return {"label": label, "start": a / FRAME_RATE, "end": b / FRAME_RATE, "confidence": round(float(conf), 3), **extra}


def detect(midi: np.ndarray, notes: list[Note], segments: list[tuple[int, int]], vib: dict[str, np.ndarray],
           cfg: RuleConfig | None = None) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Return ``(events, cue_tracks)``; cue tracks are per-frame scores in 0..1."""
    cfg = cfg or RuleConfig()
    T = len(midi)
    cues = {lab: np.zeros(T, dtype=np.float32) for lab in RULE_LABELS}
    events: list[dict] = []

    def add(label: str, a: int, b: int, conf: float, **extra):
        a, b = max(0, int(a)), min(T, int(b))
        if b <= a:
            return
        cues[label][a:b] = np.maximum(cues[label][a:b], conf)
        events.append(_event(label, a, b, conf, **extra))

    # --- vibrato -----------------------------------------------------------------
    min_vib = int(cfg.vibrato_min_dur * FRAME_RATE)
    for a, b in runs(vib["score"] > 0.3):
        if b - a >= min_vib:
            add("vibrato", a, b, float(vib["score"][a:b].mean()),
                rate=round(float(np.median(vib["rate"][a:b])), 2), extent=round(float(np.median(vib["extent"][a:b])), 2))

    by_seg: dict[int, list[Note]] = {}
    for note in notes:
        by_seg.setdefault(note.segment, []).append(note)

    tol = cfg.arrive_tol
    for si, seg_notes in by_seg.items():
        seg_a, seg_b = segments[si]
        for k, note in enumerate(seg_notes):
            P = note.pitch
            prev = seg_notes[k - 1] if k > 0 else None
            nxt = seg_notes[k + 1] if k + 1 < len(seg_notes) else None

            # --- onset: shakuri / bend down / slide / onset kobushi ------------------
            ap_a = prev.core_end if prev else seg_a
            ap_b = min(note.core_start + 3, note.core_end)
            x = midi[ap_a:ap_b]
            if len(x) >= 3:
                i_min = int(np.argmin(x))
                i_max = int(np.argmax(x))
                lo, hi = x[i_min], x[i_max]
                arrive_from_below = next((i for i in range(i_min, len(x)) if x[i] >= P - tol), None)
                if prev is None:
                    start_val = float(np.median(x[:3]))
                    if P - lo >= cfg.scoop_depth and arrive_from_below is not None and i_min < len(x) * 0.6:
                        low_start = next((i for i in range(i_min + 1) if x[i] < P - tol), i_min)
                        a = ap_a + low_start
                        b = ap_a + arrive_from_below + 1
                        if (b - a) / FRAME_RATE <= cfg.scoop_max_dur:
                            add("shakuri", a, b, min(1.0, 0.5 + 0.25 * (P - lo)), depth=round(float(P - lo), 2))
                    elif start_val - P >= cfg.scoop_depth:
                        arrive = next((i for i in range(len(x)) if x[i] <= P + tol), None)
                        if arrive is not None and arrive / FRAME_RATE <= cfg.scoop_max_dur:
                            add("bend_down_start", ap_a, ap_a + arrive + 1, min(1.0, 0.5 + 0.25 * (start_val - P)))
                else:
                    Pp = prev.pitch
                    undershoot = min(Pp, P) - lo
                    if undershoot >= cfg.scoop_depth and arrive_from_below is not None:
                        b = ap_a + arrive_from_below + 1
                        a = ap_a + i_min
                        # extend back to where the dip began
                        while a > ap_a and midi[a - 1] < min(Pp, P) - 0.2:
                            a -= 1
                        if (b - a) / FRAME_RATE <= cfg.scoop_max_dur:
                            add("shakuri", a, b, min(1.0, 0.5 + 0.25 * undershoot), depth=round(float(undershoot), 2))
                    elif abs(P - Pp) >= cfg.slide_min_interval:
                        up = P > Pp
                        leave = next((i for i in range(len(x)) if (x[i] > Pp + tol if up else x[i] < Pp - tol)), None)
                        enter = next((i for i in range(len(x)) if (x[i] >= P - tol if up else x[i] <= P + tol)), None)
                        if leave is not None and enter is not None and enter > leave:
                            dur = (enter - leave) / FRAME_RATE
                            if dur >= cfg.slide_min_dur:
                                add("slide", ap_a + leave, ap_a + enter + 1, min(1.0, 0.4 + dur))
                    # Overshoot above target right after arriving = onset flick (kobushi-like).
                    overshoot = hi - max(Pp, P)
                    if P > Pp and overshoot >= cfg.kobushi_amp and i_max < len(x) - 1:
                        settle = next((i for i in range(i_max, len(x)) if x[i] <= P + tol), None)
                        if settle is not None and (settle - i_max) / FRAME_RATE <= cfg.kobushi_max_dur:
                            a = ap_a + max(0, i_max - 4)
                            add("kobushi", a, ap_a + settle + 1, min(1.0, 0.4 + 0.3 * overshoot))

            # --- offset: fall / bend up / hiccup (only at the end of a voiced segment) ---
            if nxt is None:
                y = midi[note.core_end:seg_b]
                if len(y) >= 3:
                    j_min, j_max = int(np.argmin(y)), int(np.argmax(y))
                    drop, rise = P - y[j_min], y[j_max] - P
                    if drop >= cfg.fall_depth and j_min > len(y) * 0.4 and drop >= rise:
                        depart = max((i for i in range(j_min + 1) if y[i] >= P - tol), default=0)
                        if (seg_b - (note.core_end + depart)) / FRAME_RATE <= cfg.fall_max_dur:
                            add("fall", note.core_end + depart, seg_b, min(1.0, 0.5 + 0.2 * drop), depth=round(float(drop), 2))
                    elif rise >= cfg.bend_depth and j_max > len(y) * 0.4:
                        depart = max((i for i in range(j_max + 1) if y[i] <= P + tol), default=0)
                        jump_frames = j_max - depart
                        if rise >= cfg.hiccup_jump and jump_frames <= 5 and len(y) - j_max <= 12:
                            add("hiccup", note.core_end + depart, seg_b, min(1.0, 0.4 + 0.1 * rise))
                        elif (seg_b - (note.core_end + depart)) / FRAME_RATE <= cfg.fall_max_dur:
                            add("bend_up_end", note.core_end + depart, seg_b, min(1.0, 0.5 + 0.2 * rise))

            # --- mid-note excursions that are not vibrato: kobushi ---------------------
            a0, b0 = note.core_start, note.core_end
            if b0 - a0 >= 8:
                dev = np.where(vib["score"][a0:b0] > 0.3, 0.0, midi[a0:b0] - P)
                ext = peak_valley(dev, delta=cfg.kobushi_amp * 0.8)
                for idx, sign in ext:
                    amp = dev[idx] * sign
                    if amp < cfg.kobushi_amp:
                        continue
                    left = idx
                    while left > 0 and abs(dev[left - 1]) > tol:
                        left -= 1
                    right = idx
                    while right < len(dev) - 1 and abs(dev[right + 1]) > tol:
                        right += 1
                    if left == 0 or right == len(dev) - 1:
                        continue  # touches the core edge: a transition, not an ornament
                    if (right - left) / FRAME_RATE <= cfg.kobushi_max_dur:
                        add("kobushi", a0 + left - 1, a0 + right + 2, min(1.0, 0.4 + 0.3 * amp))

    events.sort(key=lambda e: (e["start"], e["label"]))
    return events, cues
