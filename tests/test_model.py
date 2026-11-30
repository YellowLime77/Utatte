import numpy as np
import soundfile as sf
import torch

from synth import random_score
from utatte import store
from utatte.features import N_FEATURES
from utatte.model.metrics import event_counts, f1, segment_counts
from utatte.model.net import NetConfig, UtatteNet
from utatte.model.postprocess import decode_class


def test_decode_hysteresis_and_min_duration():
    p = np.zeros(200)
    p[20:60] = 0.9
    p[60:70] = 0.4  # above low threshold -> extends region
    p[100:103] = 0.95  # too short
    p[150:170] = 0.8
    p[173:190] = 0.8  # merged across a 30 ms gap
    ev = decode_class(p, 0.5, min_duration=0.05, merge_gap=0.05, median=1)
    assert [(a, b) for a, b, _ in ev] == [(20, 70), (150, 190)]


def test_metrics():
    ref = np.zeros(100, bool)
    ref[10:30] = True
    est = np.zeros(100, bool)
    est[15:35] = True
    tp, fp, fn = segment_counts(ref, est, seg=10)
    assert (tp, fp, fn) == (2, 1, 0)
    assert event_counts([(1.0, 2.0)], [(1.05, 2.1)]) == (1, 0, 0)
    assert event_counts([(1.0, 2.0)], [(1.3, 2.0)]) == (0, 1, 1)
    assert abs(f1(2, 1, 0)["f1"] - 0.8) < 1e-9


def test_network_shapes():
    cfg = NetConfig(n_classes=5, ssl=None, d_model=64, n_conformer=1)
    net = UtatteNet(cfg)
    T = 300
    out = net(torch.randn(2, T * 240), torch.randn(2, N_FEATURES, T), torch.full((2, T), 60.0))
    assert out["frame"].shape == (2, 5, T) and out["onset"].shape == (2, 5, T)


def test_train_on_short_ranges_and_ignore_unresolved_timestamps(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from utatte.model import dataset

    monkeypatch.setattr(store, "clip_audio_path", lambda *_: tmp_path / "audio.wav")
    monkeypatch.setattr(store, "clip_analysis_dir", lambda *_: tmp_path)
    monkeypatch.setattr(dataset, "analyze", lambda *_: SimpleNamespace(n_frames=100, midi=np.ones(100)))
    monkeypatch.setattr(dataset, "frame_features", lambda *_: np.zeros((1, 100)))
    clip = {"id": "clip", "name": "Falls", "status": "done", "review_range": [.25, .75],
            "annotations": [{"label": "fall", "start": a, "end": b}
                            for a, b in [(.2, .23), (.5, .5), (.6, .63), (.61, .61)]]}
    data = dataset.build_clip_data("proj", clip, ["fall"], [{"id": "fall"}])
    assert data.events[0] == [(20, 23), (60, 63)]
    assert not data.target[0, 50] and not data.eval_mask[0, 50] and not data.mask[0, 50]
    assert data.eval_mask[0, 61] and data.target[0, 61]
    assert np.flatnonzero(data.target[0] & data.mask[0]).tolist() == [61]


def _clip(key, singer, song, T=100, test_set=False):
    from utatte.model.dataset import ClipData

    z = np.zeros((1, T), dtype=np.uint8)
    return ClipData(key=key, name=key, group="", singer=singer, song=song, analysis_dir=None, feats=np.zeros((1, T)),
                    midi=np.zeros(T), target=z, mask=z.astype(bool), eval_mask=z.astype(bool), test_set=test_set)


def test_split_holds_out_tune_and_test_singers():
    from utatte.model.dataset import split_clips

    clips = [_clip(f"c{i}", f"singer{i % 6}", f"song{i}") for i in range(18)]
    sp = split_clips(clips, 0.2, "auto", seed=0, test_fraction=0.2)
    assert sp.split_by == "singer"
    singers = [{c.singer for c in part} for part in (sp.train, sp.tune, sp.test)]
    assert all(singers) and not (singers[0] & singers[1]) and not (singers[0] & singers[2]) and not (singers[1] & singers[2])
    assert len(sp.train) + len(sp.tune) + len(sp.test) == 18

    # Adding a new singer must not move existing singers between train and the held-out sets
    # unless the newcomer itself takes a held-out slot.
    more = clips + [_clip(f"n{i}", "singer_new", f"new{i}") for i in range(3)]
    sp2 = split_clips(more, 0.2, "auto", seed=0, test_fraction=0.2)
    if "singer_new" not in {c.singer for c in sp2.test + sp2.tune}:
        assert {c.singer for c in sp2.test} == singers[2] and {c.singer for c in sp2.tune} == singers[1]

    # Two singers: a tuning set but no automatic test set.
    sp3 = split_clips([_clip(f"d{i}", f"s{i % 2}", "x") for i in range(4)], 0.2, "singer", 0, 0.2)
    assert sp3.tune and not sp3.test

    # Pinned clips always form the test set and never reach training or tuning.
    pinned = [_clip(f"p{i}", f"singer{i % 6}", f"song{i}", test_set=i < 3) for i in range(18)]
    sp4 = split_clips(pinned, 0.2, "auto", seed=0, test_fraction=0.2)
    assert {c.key for c in sp4.test} == {"p0", "p1", "p2"} and sp4.test_pinned == 3
    assert not any(c.test_set for c in sp4.train + sp4.tune)


def test_bootstrap_interval_contains_point_estimate():
    from utatte.model.metrics import bootstrap_f1

    rng = np.random.default_rng(0)
    counts = np.stack([rng.integers(5, 30, size=(2, 3)) for _ in range(8)])  # 8 units, 2 classes, tp/fp/fn
    rep = bootstrap_f1(counts, n_boot=500)
    tot = counts.sum(axis=0)
    point = np.mean([2 * tp / (2 * tp + fp + fn) for tp, fp, fn in tot])
    lo, hi = rep["macro_f1"]
    assert lo <= point <= hi and hi - lo > 0
    assert all(c is not None and c[0] <= c[1] for c in rep["per_class"])
    assert bootstrap_f1(counts[:1]) is None


def test_training_learns_synthetic_techniques(data_dir, tmp_path):
    """End to end: annotated clips -> analysis -> training -> held-out metrics -> inference."""
    from utatte.model.infer import Detector
    from utatte.model.train import TrainConfig, train
    from utatte import analysis, pipeline

    pid = store.create_project("synthetic")["id"]
    for i in range(18):
        s = random_score(i)
        wav = s.render(seed=i)
        path = tmp_path / f"clip{i}.wav"
        sf.write(path, wav, 24000)
        clip = store.create_clip(pid, path, name=f"clip{i}", singer=f"singer{i % 6}", song=f"song{i}")
        anns = [{"id": store.new_id("a"), "label": l, "start": a, "end": b} for l, a, b in s.labels]
        store.update_clip(pid, clip["id"], annotations=anns, status="done")
    labels = ["vibrato", "falsetto", "breathy", "ganari"]
    mid = train(TrainConfig(projects=[pid], labels=labels, ssl=None, epochs=8, patience=50, d_model=96, n_conformer=1),
                log_fn=lambda *_: None)
    meta = store.get_model_meta(mid)
    assert meta["status"] == "ready"
    # six singers: final scores come from a test set disjoint from training and tuning
    assert meta["metrics"]["split"] == "test" and meta["data"]["n_test"] > 0
    assert not set(meta["data"]["test_groups"]) & set(meta["data"]["val_groups"])
    assert meta["tune_metrics"]["split"] == "tune"
    per = meta["metrics"]["per_class"]
    # timbre states are easy on synthetic voices; the model must clearly beat chance
    assert per["falsetto"]["segment"]["f1"] > 0.7
    assert per["breathy"]["segment"]["f1"] > 0.7
    assert meta["metrics"]["segment"]["macro_f1"] > 0.55

    # inference through the public pipeline on an unseen clip
    s = random_score(99)
    path = tmp_path / "new.wav"
    sf.write(path, s.render(seed=99), 24000)
    res = pipeline.run(path, tmp_path / "an_new", "", mid)
    assert res["model"]["id"] == mid
    assert any(e["source"] == "model" for e in res["events"])
    det = Detector(mid)
    assert det.window == torch.load(store.model_dir(mid) / "model.pt", weights_only=False)["window"]
    an = analysis.load(tmp_path / "an_new")
    probs, _ = det.probabilities(an, None)
    assert probs.shape == (len(det.label_ids), an.n_frames)


def test_decode_splits_at_onset_peaks():
    p = np.zeros(200)
    p[20:120] = 0.9  # one long region...
    onset = np.zeros(200)
    onset[20], onset[70] = 0.8, 0.8  # ...with a second onset inside it
    onset[118] = 0.9  # too close to the end to start a new event
    whole = decode_class(p, 0.5, min_duration=0.05, merge_gap=0.05, median=1)
    cut = decode_class(p, 0.5, min_duration=0.05, merge_gap=0.05, median=1, onset=onset, split=0.5)
    assert [(a, b) for a, b, _ in whole] == [(20, 120)]
    assert [(a, b) for a, b, _ in cut] == [(20, 70), (70, 120)]
    assert decode_class(p, 0.5, median=1, onset=onset, split=0.95) == whole


def _tokens():
    t, toks = 0.3, []
    for w, roms in enumerate([["ka", "n"], ["mi"], ["no", "u", "ta"], ["e"]]):
        morae = []
        for r in roms:
            morae.append({"romaji": r, "start": t, "end": t + 0.28})
            t += 0.3
        toks.append({"surface": str(w), "morae": morae})
    toks[-1]["morae"][-1]["end"] = 9.0  # runs past the end of the clip
    return toks


def test_lyric_crop_matches_whole_clip_tracks():
    from utatte.features import lyric_features, lyric_tracks, mora_list

    T = 260
    full = lyric_features(_tokens(), T)
    assert full[0].all() and full[1].max() > 0.99 and full[4:9].sum() > 0
    morae = mora_list(_tokens())
    for s, n in [(0, 100), (37, 80), (95, 120), (200, 60), (250, 10)]:
        assert np.allclose(lyric_tracks(morae, n, start=s, total=T), full[:, s : s + n]), (s, n)


def test_jitter_morae_resembles_aligner_error():
    from utatte.model.dataset import jitter_morae

    rng = np.random.default_rng(0)
    morae, t = [], 0.5
    for w in range(2000):
        for _ in range(rng.integers(1, 4)):
            d = rng.uniform(0.15, 0.5)
            morae.append((t, t + d, "ka", w))
            t += d
        t += rng.uniform(0.2, 1.0) if rng.random() < 0.2 else 0.0
    assert jitter_morae(morae, rng, 0.0) == morae
    out = jitter_morae(morae, rng, 1.0)
    first = {}
    for i, m in enumerate(morae):
        first.setdefault(m[3], i)
    err = np.array([abs(out[i][0] - morae[i][0]) for i in first.values()])
    # measured on the real aligner (README): median 35 ms, 68% within 100 ms, 76% within 200 ms
    assert 0.028 < np.median(err) < 0.048 and 0.62 < (err < 0.1).mean() < 0.74 and 0.71 < (err < 0.2).mean() < 0.81
    flat = np.array([(a, b) for a, b, _, _ in out]).ravel()
    assert np.all(np.diff(flat) >= 0)  # still in order, never overlapping


def test_crops_jitter_lyrics_but_not_other_tracks():
    from utatte.features import LYRIC_SLICE, lyric_features, mora_list
    from utatte.model.dataset import CropDataset

    T, L, s = 260, 120, 70
    c = _clip("c", "s", "x", T=T)
    c.morae = mora_list(_tokens())
    c.feats = np.concatenate([np.ones((LYRIC_SLICE.start, T), np.float32), lyric_features(_tokens(), T)])
    want = c.feats[:, s : s + L]
    crops = {}
    for jitter in (0.0, 1.0):
        ds = CropDataset([c], L, 8, lyric_dropout=0.0, lyric_jitter=jitter)
        ds._choose = lambda: (0, s)
        ds._audio = lambda i: np.zeros(T * 240, np.int16)
        crops[jitter] = [ds[0]["feats"].numpy() for _ in range(30)]
    assert all(np.array_equal(f, want) for f in crops[0.0])
    assert all(np.array_equal(f[: LYRIC_SLICE.start + 1], want[: LYRIC_SLICE.start + 1]) for f in crops[1.0])
    assert sum(not np.allclose(f, want) for f in crops[1.0]) > 20
