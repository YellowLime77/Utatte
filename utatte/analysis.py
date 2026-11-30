"""Per-recording signal analysis, cached on disk.

``analyze(audio_path, out_dir)`` produces everything the UI and the model need that
does not depend on labels or lyrics:

* F0 (RMVPE) and voicing confidence, cleaned MIDI pitch contour
* note plateaus, voiced segments, vibrato rate/extent
* rule-based ornament events and their per-frame cue tracks
* voice-quality descriptors (H1-H2, spectral tilt, harmonicity, subharmonics, ...)
* a log-frequency display spectrogram (uint8, 3 bins per semitone)
* resampled audio caches (int16 .npy) for fast training-time cropping
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rules
from .audio import load_audio, resample
from .config import FRAME_RATE, HOP_MODEL, SR_MODEL, SR_PITCH, n_frames_for
from .pitch import extract_pitch
from .pitchproc import Note, clean_pitch, segment_notes, vibrato_analysis

log = logging.getLogger(__name__)

ANALYSIS_VERSION = 3
SPEC_MIDI_LO = 28  # E1
SPEC_MIDI_HI = 120  # C9 (~8.4 kHz)
SPEC_BINS_PER_SEMITONE = 3
VQ_KEYS = ["h1h2", "tilt", "hnr", "shr", "hf_ratio", "flatness", "rms_db", "centroid"]
# Added later; computed on first load for caches that predate them (see ``_ensure_extra_vq``).
EXTRA_VQ_KEYS = ["cpp", "h1_ring", "noise14", "am_rough"]


@dataclass
class Analysis:
    duration: float
    n_frames: int
    f0: np.ndarray
    conf: np.ndarray
    midi: np.ndarray
    notes: list[Note]
    segments: list[tuple[int, int]]
    vib: dict[str, np.ndarray]
    cues: dict[str, np.ndarray]
    vq: dict[str, np.ndarray]
    rule_events: list[dict]
    pitch_backend: str
    out_dir: Path | None = None

    @property
    def median_pitch(self) -> float:
        v = self.midi[~np.isnan(self.midi)]
        return float(np.median(v)) if v.size else 60.0


def _log_freq_filterbank(n_fft: int, sr: int) -> np.ndarray:
    """Triangular filters centred on 1/3-semitone steps, at least ~2 FFT bins wide."""
    bin_hz = sr / n_fft
    fft_freqs = np.arange(n_fft // 2 + 1) * bin_hz
    midis = np.arange(SPEC_MIDI_LO, SPEC_MIDI_HI, 1.0 / SPEC_BINS_PER_SEMITONE)
    centres = 440.0 * 2 ** ((midis - 69) / 12)
    step = centres * (2 ** (1 / (12 * SPEC_BINS_PER_SEMITONE)) - 1)
    width = np.maximum(step, 1.5 * bin_hz)
    w = np.maximum(0.0, 1.0 - np.abs(fft_freqs[None, :] - centres[:, None]) / width[:, None])
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    return w.astype(np.float32)


def _spectral_analysis(audio24: np.ndarray, f0: np.ndarray, n: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n_fft = 2048
    hop = HOP_MODEL
    bin_hz = SR_MODEL / n_fft
    fb = _log_freq_filterbank(n_fft, SR_MODEL)
    win = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(audio24, (n_fft // 2, n_fft // 2 + hop * 2), mode="reflect" if len(audio24) > n_fft else "constant")
    spec_db = np.zeros((fb.shape[0], n), dtype=np.float32)
    vq = {k: np.zeros(n, dtype=np.float32) for k in VQ_KEYS}
    freqs = np.arange(n_fft // 2 + 1) * bin_hz
    lo4k = freqs < 4000
    hi4k = (freqs >= 4000) & (freqs < 11000)
    below5k = freqs < 5000
    below8k = (freqs > 50) & (freqs < 8000)
    K = 10
    offs = np.arange(-2, 3)
    chunk = 1024
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        idx = np.arange(n_fft)[None, :] + hop * (s + np.arange(m))[:, None]
        frames = padded[idx] * win
        mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)  # [m, bins]
        pw = mag**2
        spec_db[:, s : s + m] = 10 * np.log10(fb @ pw.T + 1e-10)
        total = pw.sum(axis=1) + 1e-10
        vq["rms_db"][s : s + m] = 10 * np.log10(total)
        vq["hf_ratio"][s : s + m] = 10 * np.log10((pw[:, hi4k].sum(1) + 1e-10) / (pw[:, lo4k].sum(1) + 1e-10))
        band = pw[:, below8k] + 1e-10
        vq["flatness"][s : s + m] = np.exp(np.log(band).mean(1)) / band.mean(1)
        vq["centroid"][s : s + m] = np.log2(((pw * freqs).sum(1) / total + 1.0) / 1000.0)

        f = f0[s : s + m]
        v = f > 50
        if not v.any():
            continue
        fv = f[v]
        pv = pw[v]
        harm_bins = (np.arange(1, K + 1)[None, :] * fv[:, None]) / bin_hz  # [mv, K]
        gather = np.clip(np.rint(harm_bins)[..., None].astype(int) + offs, 0, pw.shape[1] - 1)  # [mv, K, 5]
        rows = np.arange(len(fv))[:, None, None]
        hp = pv[rows, gather]  # [mv, K, 5]
        amp_db = 10 * np.log10(hp.max(axis=2) + 1e-10)
        valid_k = (np.arange(1, K + 1)[None, :] * fv[:, None]) < 5000
        h_energy = np.where(valid_k, hp.sum(axis=2), 0).sum(axis=1)
        tot5 = pv[:, below5k].sum(axis=1) + 1e-10
        hfrac = np.clip(h_energy / tot5, 1e-4, 1 - 1e-4)
        sub_bins = ((np.arange(K) + 0.5)[None, :] * fv[:, None]) / bin_hz
        g2 = np.clip(np.rint(sub_bins)[..., None].astype(int) + offs[1:-1], 0, pw.shape[1] - 1)
        sp = pv[np.arange(len(fv))[:, None, None], g2].max(axis=2)
        valid_s = (np.arange(K)[None, :] + 0.5) * fv[:, None] < 3000
        valid_h = (np.arange(1, K + 1)[None, :] * fv[:, None]) < 3000
        sub_e = np.where(valid_s, sp, 0).sum(1) + 1e-10
        har_e = np.where(valid_h, hp.max(axis=2), 0).sum(1) + 1e-10
        upper = np.where(valid_k[:, 4:], amp_db[:, 4:], np.nan)
        with np.errstate(all="ignore"):
            upper_mean = np.nanmean(upper, axis=1)
        upper_mean = np.where(np.isnan(upper_mean), amp_db[:, 0] - 40, upper_mean)
        sl = slice(s, s + m)
        vq["h1h2"][sl][v] = amp_db[:, 0] - amp_db[:, 1]
        vq["tilt"][sl][v] = amp_db[:, 0] - upper_mean
        vq["hnr"][sl][v] = 10 * np.log10(hfrac / (1 - hfrac))
        vq["shr"][sl][v] = 10 * np.log10(sub_e / har_e)

    peak = np.percentile(spec_db, 99.5) if spec_db.size else 0
    spec_u8 = np.clip((spec_db - (peak - 80.0)) / 80.0 * 255.0, 0, 255).astype(np.uint8)
    ref = np.percentile(vq["rms_db"], 95) if n else 0
    vq["rms_db"] = vq["rms_db"] - ref
    return spec_u8, vq


def _frames(audio24: np.ndarray, n_fft: int) -> np.ndarray:
    return np.pad(audio24, (n_fft // 2, n_fft // 2 + HOP_MODEL * 2), mode="reflect" if len(audio24) > n_fft else "constant")


def extra_voice_quality(audio24: np.ndarray, f0: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Phonation measures that hold up across pitch, on the shared 100 Hz grid (0 when unvoiced).

    * ``cpp``: cepstral peak prominence at the tracked F0 (dB). The standard breathiness
      measure: high for a clean periodic tone, low for breathy or rough phonation, and far
      less pitch-dependent than a fixed-width harmonic-to-noise ratio.
    * ``h1_ring``: first harmonic minus the strongest harmonic between 2 and 4.5 kHz (dB).
      Low or negative for twangy / pressed / belted tone ("ring"), high for falsetto.
    * ``noise14``: mean power between harmonics vs. on them, 1-4 kHz (dB). Windows scale with
      F0, so aspiration noise reads the same for low and high voices.
    * ``am_rough``: share of 1-4 kHz envelope modulation between 25 Hz and the lower of
      0.75 x F0 and 150 Hz (dB): the rattle of growl / rasp (ganari) and creak, excluding
      vibrato-rate and pitch-pulse modulation.
    """
    from scipy.fft import next_fast_len
    from scipy.signal import butter, hilbert, sosfiltfilt

    sr = SR_MODEL
    n_fft = 2048
    hop = HOP_MODEL
    bin_hz = sr / n_fft
    out = {k: np.zeros(n, dtype=np.float32) for k in EXTRA_VQ_KEYS}
    f0 = np.asarray(f0[:n], dtype=np.float64)
    if len(f0) < n:
        f0 = np.pad(f0, (0, n - len(f0)))
    padded = _frames(audio24.astype(np.float32), n_fft)
    win = np.hanning(n_fft).astype(np.float32)
    qlo, qhi = int(sr / 1200), int(sr / 55)
    quef = np.arange(qlo, qhi) / sr
    qx = quef - quef.mean()
    chunk = 512
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        f = f0[s : s + m]
        v = f > 50
        if not v.any():
            continue
        idx = np.arange(n_fft)[None, :] + hop * (s + np.flatnonzero(v))[:, None]
        pw = np.abs(np.fft.rfft(padded[idx] * win, axis=1)) ** 2  # [mv, bins]
        fv = f[v]
        sl = np.arange(s, s + m)[v]

        # cepstral peak prominence, peak searched within +-12% of the tracked period
        ceps = np.fft.irfft(10 * np.log10(pw + 1e-10), axis=1)[:, qlo:qhi]
        cdb = 10 * np.log10(ceps**2 + 1e-10)
        slope = (cdb * qx).sum(1) / (qx**2).sum()
        icpt = cdb.mean(1) - slope * quef.mean()
        q0 = sr / fv
        cols = np.arange(qlo, qhi)[None, :]
        near = (cols >= q0[:, None] * 0.88) & (cols <= q0[:, None] * 1.12)
        masked = np.where(near, cdb, -np.inf)
        k = masked.argmax(1)
        peak = masked[np.arange(len(k)), k]
        ok = np.isfinite(peak)
        cpp = np.where(ok, peak - (slope * quef[k] + icpt), 0.0)
        out["cpp"][sl] = cpp

        # harmonic amplitudes up to 4.5 kHz
        K = int(4500 / max(fv.min(), 50)) + 1
        hk = np.arange(1, K + 1)[None, :] * fv[:, None]  # [mv, K] Hz
        offs = np.arange(-2, 3)
        gather = np.clip(np.rint(hk / bin_hz)[..., None].astype(int) + offs, 0, pw.shape[1] - 1)
        amp = 10 * np.log10(pw[np.arange(len(fv))[:, None, None], gather].max(axis=2) + 1e-10)  # [mv, K]
        ring = np.where((hk >= 2000) & (hk <= 4500), amp, -np.inf).max(1)
        out["h1_ring"][sl] = np.where(np.isfinite(ring), amp[:, 0] - ring, 0.0)

        # inter-harmonic vs harmonic power density, 1-4 kHz, windows of +-0.12 F0 (at least one bin)
        cs = np.concatenate([np.zeros((len(fv), 1)), np.cumsum(pw, axis=1)], axis=1)

        def density(centres: np.ndarray) -> np.ndarray:
            half = np.maximum(0.12 * fv[:, None] / bin_hz, 1.0)
            lo = np.clip(np.floor(centres / bin_hz - half).astype(int), 0, pw.shape[1])
            hi = np.clip(np.ceil(centres / bin_hz + half).astype(int) + 1, 0, pw.shape[1])
            rows = np.arange(len(fv))[:, None]
            return (cs[rows, hi] - cs[rows, lo]) / np.maximum(hi - lo, 1)

        band = (hk >= 1000) & (hk + 0.5 * fv[:, None] <= 4000)
        h = np.where(band, density(hk), 0).sum(1)
        ih = np.where(band, density(hk + 0.5 * fv[:, None]), 0).sum(1)
        out["noise14"][sl] = np.where(band.any(1), 10 * np.log10((ih + 1e-12) / (h + 1e-12)), 0.0)

    # amplitude-modulation roughness of the 1-4 kHz envelope (80 ms windows, 1.2 kHz envelope rate)
    voiced = f0 > 50
    if voiced.any() and len(audio24) > sr // 10:
        sos = butter(4, [1000, 4000], btype="band", fs=sr, output="sos")
        band = sosfiltfilt(sos, audio24.astype(np.float64))
        env = np.abs(hilbert(band, N=next_fast_len(len(band)))[: len(band)])
        env = sosfiltfilt(butter(4, 500, fs=sr, output="sos"), env)[::20]
        er = sr / 20
        L = int(0.08 * er)
        env = np.pad(env, (L // 2, L))
        nfft = 512
        fr = np.fft.rfftfreq(nfft, 1 / er)
        hann = np.hanning(L)
        vi = np.flatnonzero(voiced)
        for s in range(0, len(vi), 4096):
            rows = vi[s : s + 4096]
            centre = (rows * er / FRAME_RATE).astype(int)
            seg = env[centre[:, None] + np.arange(L)[None, :]]
            seg = seg / (seg.mean(1, keepdims=True) + 1e-12) - 1.0
            P = np.abs(np.fft.rfft(seg * hann, nfft, axis=1)) ** 2
            top = np.minimum(0.75 * f0[rows], 150.0)[:, None]
            rough = ((fr[None, :] >= 25) & (fr[None, :] <= top)) * P
            total = ((fr[None, :] >= 1) & (fr[None, :] <= 2 * top)) * P
            out["am_rough"][rows] = 10 * np.log10((rough.sum(1) + 1e-12) / (total.sum(1) + 1e-12))
    return out


def _f0_from_midi(midi: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(midi), 0.0, 440 * 2 ** ((np.nan_to_num(midi) - 69) / 12))


def _ensure_extra_vq(an: Analysis) -> None:
    """Fill the extra voice-quality tracks, computing and caching them for older analyses."""
    if all(k in an.vq for k in EXTRA_VQ_KEYS):
        return
    path = an.out_dir / "vq_extra.npz" if an.out_dir else None
    if path is not None and path.exists():
        z = np.load(path)
        if all(k in z.files for k in EXTRA_VQ_KEYS) and len(z[EXTRA_VQ_KEYS[0]]) == an.n_frames:
            an.vq.update({k: z[k] for k in EXTRA_VQ_KEYS})
            return
    if an.out_dir is None:
        raise ValueError("analysis has no cache directory to compute voice-quality tracks from")
    audio24 = np.asarray(load_audio_cache(an.out_dir), dtype=np.float32) / 32767.0
    extra = extra_voice_quality(audio24, _f0_from_midi(an.midi), an.n_frames)
    an.vq.update(extra)
    try:
        np.savez_compressed(path, **extra)
    except OSError:
        log.warning("could not cache voice-quality tracks in %s", an.out_dir)


def analyze_arrays(audio16: np.ndarray, audio24: np.ndarray) -> tuple[Analysis, np.ndarray]:
    n = n_frames_for(len(audio16), SR_PITCH)
    f0, conf, backend = extract_pitch(audio16)
    midi = clean_pitch(f0, conf)
    notes, segments = segment_notes(midi)
    vib = vibrato_analysis(midi, notes)
    events, cues = rules.detect(midi, notes, segments, vib)
    f0_clean = _f0_from_midi(midi)
    spec, vq = _spectral_analysis(audio24, f0_clean, n)
    vq.update(extra_voice_quality(audio24, f0_clean, n))
    an = Analysis(
        duration=len(audio16) / SR_PITCH, n_frames=n, f0=f0, conf=conf, midi=midi, notes=notes, segments=segments,
        vib=vib, cues=cues, vq=vq, rule_events=events, pitch_backend=backend,
    )
    return an, spec


def analyze(audio_path: str | Path, out_dir: str | Path, force: bool = False) -> Analysis:
    out_dir = Path(out_dir)
    meta_path = out_dir / "analysis.json"
    if not force and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
            if meta.get("version") == ANALYSIS_VERSION:
                return load(out_dir)
        except Exception:
            log.warning("Corrupt analysis cache in %s; recomputing", out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio24 = load_audio(audio_path, SR_MODEL)
    audio16 = resample(audio24, SR_MODEL, SR_PITCH)
    an, spec = analyze_arrays(audio16, audio24)
    np.save(out_dir / "audio24k.npy", (np.clip(audio24, -1, 1) * 32767).astype(np.int16))
    np.save(out_dir / "spec.npy", spec)
    np.savez_compressed(
        out_dir / "frames.npz", f0=an.f0, conf=an.conf, midi=an.midi,
        **{f"vib_{k}": v for k, v in an.vib.items()}, **{f"cue_{k}": v for k, v in an.cues.items()},
        **{f"vq_{k}": v for k, v in an.vq.items()},
    )
    meta = {
        "version": ANALYSIS_VERSION, "duration": an.duration, "n_frames": an.n_frames, "frame_rate": FRAME_RATE,
        "pitch_backend": an.pitch_backend, "notes": [nt.to_json() for nt in an.notes], "segments": an.segments,
        "rule_events": an.rule_events, "spec": {"midi_lo": SPEC_MIDI_LO, "midi_hi": SPEC_MIDI_HI,
                                               "bins_per_semitone": SPEC_BINS_PER_SEMITONE, "bins": int(spec.shape[0])},
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    an.out_dir = out_dir
    return an


def load(out_dir: str | Path) -> Analysis:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "analysis.json").read_text("utf-8"))
    z = np.load(out_dir / "frames.npz")
    notes = [Note(d["start"], d["end"], d["core_start"], d["core_end"], d["pitch"], d["segment"]) for d in meta["notes"]]
    an = Analysis(
        duration=meta["duration"], n_frames=meta["n_frames"], f0=z["f0"], conf=z["conf"], midi=z["midi"], notes=notes,
        segments=[tuple(s) for s in meta["segments"]],
        vib={k[4:]: z[k] for k in z.files if k.startswith("vib_")},
        cues={k[4:]: z[k] for k in z.files if k.startswith("cue_")},
        vq={k[3:]: z[k] for k in z.files if k.startswith("vq_")},
        rule_events=meta["rule_events"], pitch_backend=meta["pitch_backend"], out_dir=out_dir,
    )
    _ensure_extra_vq(an)
    return an


def load_audio_cache(out_dir: str | Path, mmap: bool = True) -> np.ndarray:
    return np.load(Path(out_dir) / "audio24k.npy", mmap_mode="r" if mmap else None)
