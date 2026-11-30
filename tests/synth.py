"""Tiny additive "singing" synthesizer used to build test material with known ground truth."""

from __future__ import annotations

import numpy as np

FR = 100


def _runs(mask):
    d = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


class Score:
    """Builds per-frame control tracks (pitch, breathiness, register, roughness) plus labels."""

    def __init__(self):
        self.midi: list[float] = []
        self.breath: list[float] = []
        self.falsetto: list[float] = []
        self.rough: list[float] = []
        self.labels: list[tuple[str, float, float]] = []

    @property
    def t(self) -> float:
        return len(self.midi) / FR

    def rest(self, dur: float):
        n = int(round(dur * FR))
        self.midi += [np.nan] * n
        self.breath += [0.0] * n
        self.falsetto += [0.0] * n
        self.rough += [0.0] * n

    def note(self, pitch: float, dur: float, *, scoop: float = 0.0, scoop_dur: float = 0.12, fall: float = 0.0,
             fall_dur: float = 0.2, vib_extent: float = 0.0, vib_rate: float = 5.5, vib_start: float = 0.25,
             bend_in: float = 0.0, bend_end: float = 0.0, flick: float = 0.0, flick_at: float = 0.4,
             breath: float = 0.0, falsetto: float = 0.0, rough: float = 0.0, from_pitch: float | None = None,
             slide_dur: float = 0.0):
        n = int(round(dur * FR))
        t = np.arange(n) / FR
        x = np.full(n, float(pitch))
        t0 = self.t
        if from_pitch is not None and slide_dur > 0:
            k = int(round(slide_dur * FR))
            x[:k] = from_pitch + (pitch - from_pitch) * (0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k))
            self.labels.append(("slide", t0, t0 + slide_dur))
        if scoop:
            k = int(round(scoop_dur * FR))
            x[:k] = pitch - scoop * (1 - np.sin(0.5 * np.pi * np.arange(k) / k))
            self.labels.append(("shakuri", t0, t0 + scoop_dur))
        if bend_in:
            k = int(round(scoop_dur * FR))
            x[:k] = pitch + bend_in * (1 - np.sin(0.5 * np.pi * np.arange(k) / k))
            self.labels.append(("bend_down_start", t0, t0 + scoop_dur))
        if vib_extent:
            m = t >= vib_start
            ramp = np.clip((t - vib_start) / 0.15, 0, 1)
            x[m] += (vib_extent / 2) * ramp[m] * np.sin(2 * np.pi * vib_rate * (t[m] - vib_start))
            self.labels.append(("vibrato", t0 + vib_start, t0 + dur - (fall_dur if fall else 0)))
        if flick:
            k = int(0.14 * FR)
            i0 = int(flick_at * FR)
            x[i0 : i0 + k] += flick * np.sin(np.pi * np.arange(k) / k)
            self.labels.append(("kobushi", t0 + flick_at, t0 + flick_at + 0.14))
        if fall:
            k = int(round(fall_dur * FR))
            x[-k:] -= fall * (np.arange(k) / k) ** 1.5
            self.labels.append(("fall", t0 + dur - fall_dur, t0 + dur))
        if bend_end:
            k = int(round(fall_dur * FR))
            x[-k:] += bend_end * (np.arange(k) / k) ** 1.5
            self.labels.append(("bend_up_end", t0 + dur - fall_dur, t0 + dur))
        for name, val in (("breathy", breath), ("falsetto", falsetto), ("ganari", rough)):
            if val:
                self.labels.append((name, t0, t0 + dur))
        self.midi += x.tolist()
        self.breath += [breath] * n
        self.falsetto += [falsetto] * n
        self.rough += [rough] * n

    def render(self, sr: int = 24000, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        midi = np.array(self.midi)
        n = len(midi)
        voiced = ~np.isnan(midi)
        f0f = np.where(voiced, 440 * 2 ** ((np.nan_to_num(midi, nan=60) - 69) / 12), 0)
        tf = np.arange(n) / FR
        ts = np.arange(int(n * sr / FR)) / sr
        # Hold pitch through rests (first half: previous note, second half: next note)
        # so the attack/release ramps do not glide between notes.
        held = f0f.copy()
        for a, b in _runs(~voiced):
            prev_v = f0f[a - 1] if a > 0 else (f0f[b] if b < n else 220.0)
            next_v = f0f[b] if b < n else prev_v
            mid = (a + b) // 2
            held[a:mid] = prev_v
            held[mid:b] = next_v
        f0 = np.interp(ts, tf, held)
        amp_f = voiced.astype(float)
        # 15 ms attack/release
        k = np.hanning(7)
        amp_f = np.convolve(amp_f, k / k.sum(), mode="same")
        amp = np.interp(ts, tf, amp_f)
        breath = np.interp(ts, tf, np.array(self.breath))
        fals = np.interp(ts, tf, np.array(self.falsetto))
        rough = np.interp(ts, tf, np.array(self.rough))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        out = np.zeros_like(ts)
        formants = [(750, 90), (1200, 110), (2600, 160), (3400, 200)]

        def env(freq):
            e = np.zeros_like(freq)
            for fc, bw in formants:
                e += 1.0 / (1 + ((freq - fc) / bw) ** 2)
            return 0.15 + e

        for h in range(1, 40):
            fh = h * f0
            alive = fh < sr / 2 - 500
            if not alive.any():
                break
            tilt = (1.0 - fals) * (1.0 / h) + fals * (1.0 / h**2.2)
            out += alive * tilt * env(fh) * np.sin(h * phase)
            if h <= 8:
                sub_phase = (h - 0.5) * phase
                out += alive * rough * 0.5 * tilt * env((h - 0.5) * f0) * np.sin(sub_phase + rng.uniform(0, 6.28))
        noise = rng.standard_normal(len(ts))
        noise = np.convolve(noise, np.ones(4) / 4, mode="same")
        out = out * (1 - 0.6 * breath) + noise * (0.02 + 0.6 * breath)
        out *= amp
        out /= max(1e-6, np.abs(out).max()) / 0.8
        return out.astype(np.float32)


def demo_score(seed: int = 0) -> Score:
    s = Score()
    s.rest(0.3)
    s.note(57, 0.6, scoop=1.5)
    s.note(60, 1.2, vib_extent=1.2, vib_start=0.35, fall=3.0, fall_dur=0.25)
    s.rest(0.3)
    s.note(62, 0.5, bend_in=1.5)
    s.note(65, 0.9, from_pitch=62, slide_dur=0.25, flick=1.0, flick_at=0.45)
    s.rest(0.25)
    s.note(64, 0.8, bend_end=2.0, fall_dur=0.2)
    s.rest(0.3)
    return s


def random_score(seed: int, n_phrases: int = 3) -> Score:
    """Random phrases mixing ornaments and timbre states, for training sanity checks."""
    rng = np.random.default_rng(seed)
    s = Score()
    s.rest(0.2)
    base = rng.uniform(52, 64)
    for _ in range(n_phrases):
        pitch = base + rng.integers(-3, 4)
        for k in range(int(rng.integers(2, 5))):
            kw = {}
            r = rng.random()
            if k == 0 and r < 0.4:
                kw["scoop"] = rng.uniform(0.8, 2.0)
            elif k == 0 and r < 0.55:
                kw["bend_in"] = rng.uniform(0.8, 1.8)
            dur = rng.uniform(0.35, 1.2)
            if dur > 0.8 and rng.random() < 0.6:
                kw.update(vib_extent=rng.uniform(0.5, 1.6), vib_rate=rng.uniform(4.5, 7.0), vib_start=rng.uniform(0.2, 0.35))
            t = rng.random()
            if t < 0.2:
                kw["falsetto"] = 1.0
            elif t < 0.35:
                kw["breath"] = rng.uniform(0.5, 0.9)
            elif t < 0.45:
                kw["rough"] = rng.uniform(0.6, 1.0)
            s.note(float(pitch), dur, **kw)
            pitch += rng.choice([-2, -1, 1, 2, 3])
        last = s.midi[-1]
        if rng.random() < 0.5:
            # append a falling tail to the last note
            k = int(0.2 * FR)
            tail = np.linspace(0, -rng.uniform(1.5, 3.5), k) + last
            s.midi += tail.tolist()
            s.breath += [s.breath[-1]] * k
            s.falsetto += [s.falsetto[-1]] * k
            s.rough += [s.rough[-1]] * k
            s.labels.append(("fall", s.t - 0.2, s.t))
        s.rest(rng.uniform(0.25, 0.5))
    return s
