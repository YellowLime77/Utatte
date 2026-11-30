"""Pitch tracking, note segmentation and rule detectors on synthetic singing with known ground truth."""

import numpy as np
import pytest

from synth import demo_score
from utatte.audio import resample
from utatte.pitchproc import clean_pitch, peak_valley, segment_notes, vibrato_analysis


@pytest.fixture(scope="module")
def demo_analysis():
    from utatte.analysis import analyze_arrays

    s = demo_score()
    a24 = s.render()
    a16 = resample(a24, 24000, 16000)
    an, spec = analyze_arrays(a16, a24)
    return s, an, spec


def overlaps(ev, a, b, tol=0.08):
    return ev["start"] < b + tol and ev["end"] > a - tol


def test_pitch_tracking_accuracy(demo_analysis):
    s, an, _ = demo_analysis
    gt = np.array(s.midi)
    est = an.midi[: len(gt)]
    both = ~np.isnan(gt) & ~np.isnan(est)
    assert both.sum() / (~np.isnan(gt)).sum() > 0.95
    assert np.median(np.abs(gt[both] - est[both])) < 0.1  # < 10 cents


@pytest.mark.parametrize("label", ["shakuri", "vibrato", "fall", "bend_down_start", "kobushi", "bend_up_end"])
def test_rule_detectors_find_ornaments(demo_analysis, label):
    s, an, _ = demo_analysis
    truth = [(a, b) for lab, a, b in s.labels if lab == label]
    found = [e for e in an.rule_events if e["label"] == label]
    assert truth
    for a, b in truth:
        assert any(overlaps(e, a, b) for e in found), f"{label} at {a:.2f}-{b:.2f} not detected: {found}"


def test_no_vibrato_on_straight_notes():
    from synth import Score

    s = Score()
    s.rest(0.2)
    s.note(60, 1.5)
    s.note(63, 1.0)
    s.rest(0.2)
    midi = np.array(s.midi)
    notes, _ = segment_notes(midi)
    vib = vibrato_analysis(midi, notes)
    assert vib["score"].max() == 0
    assert len(notes) == 2


def test_wide_vibrato_stays_one_note():
    from synth import Score

    s = Score()
    s.rest(0.1)
    s.note(60, 2.0, vib_extent=2.0, vib_rate=5.0, vib_start=0.3)
    s.rest(0.1)
    midi = clean_pitch(440 * 2 ** ((np.nan_to_num(np.array(s.midi), nan=-1000) - 69) / 12), np.ones(len(s.midi)))
    notes, _ = segment_notes(midi)
    assert len(notes) == 1
    vib = vibrato_analysis(midi, notes)
    assert vib["score"].max() > 0.5
    assert 4.5 < np.median(vib["rate"][vib["score"] > 0]) < 5.5


def test_peak_valley_alternates():
    x = np.sin(np.linspace(0, 6 * np.pi, 300))
    ext = peak_valley(x, 0.5)
    signs = [s for _, s in ext]
    assert len(ext) >= 5 and all(a != b for a, b in zip(signs, signs[1:]))


def test_spectrogram_shape(demo_analysis):
    _, an, spec = demo_analysis
    assert spec.dtype == np.uint8 and spec.shape[1] == an.n_frames


def _tone(f0, seconds=1.0, sr=24000, noise=0.0, am_hz=0.0, seed=0):
    t = np.arange(int(seconds * sr)) / sr
    x = sum((0.6 ** k) * np.sin(2 * np.pi * f0 * (k + 1) * t) for k in range(min(40, int(5000 / f0))))
    if am_hz:
        x = x * (1 + 0.6 * np.sin(2 * np.pi * am_hz * t))
    rng = np.random.default_rng(seed)
    x = x / np.abs(x).max() * 0.3 + noise * rng.standard_normal(len(t))
    return x.astype(np.float32)


@pytest.mark.parametrize("f0", [140.0, 440.0])
def test_extra_voice_quality_tracks_breathiness_and_roughness(f0):
    from utatte.analysis import extra_voice_quality

    n = 101
    f = np.full(n, f0)
    clean = extra_voice_quality(_tone(f0), f, n)
    breathy = extra_voice_quality(_tone(f0, noise=0.05), f, n)
    rough = extra_voice_quality(_tone(f0, am_hz=min(60.0, 0.5 * f0)), f, n)
    mid = slice(20, 80)
    assert np.median(clean["cpp"][mid]) > np.median(breathy["cpp"][mid]) + 3
    assert np.median(breathy["noise14"][mid]) > np.median(clean["noise14"][mid]) + 6
    assert np.median(rough["am_rough"][mid]) > np.median(clean["am_rough"][mid]) + 6
    # unvoiced frames stay at zero, like the other voice-quality tracks
    silent = extra_voice_quality(_tone(f0), np.zeros(n), n)
    assert all(not v.any() for v in silent.values())
