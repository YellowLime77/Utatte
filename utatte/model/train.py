"""Training: class-balanced crops, focal BCE with label masks, EMA weights, singer/song-disjoint
validation, per-class threshold tuning and final SED metrics."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .. import store
from ..analysis import load_audio_cache
from ..config import FRAME_RATE, SR_MODEL, device_name
from ..features import FEATURE_NAMES
from .dataset import ClipData, CropDataset, class_stats, load_clips, split_clips
from .infer import WINDOW, predict_arrays
from .metrics import average_precision, bootstrap_f1, event_counts, f1, segment_counts, summarize
from .net import NetConfig, UtatteNet
from .postprocess import decode_class, voiced_mask

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    projects: list[str]
    labels: list[str] | None = None  # default: all labels of the first project
    name: str = ""
    ssl: str | None = "mert-95m"
    ssl_finetune_layers: int = 0
    epochs: int = 60
    batch_size: int = 8
    crop_seconds: float = 6.0
    lr: float = 1e-3
    weight_decay: float = 1e-2
    focal_gamma: float = 1.5
    onset_weight: float = 0.3
    val_fraction: float = 0.2  # tuning set: picks the epoch and thresholds
    test_fraction: float = 0.2  # held out for the final scores (unless clips are pinned to the test set)
    split_by: str = "auto"
    patience: int = 15
    ema_decay: float = 0.995
    seed: int = 0
    init_from: str | None = None  # model id to warm-start from (e.g. pretrained on GTSinger)
    d_model: int = 192
    n_conformer: int = 3
    epoch_passes: float = 1.5  # how many times each training frame is seen per epoch (on average)
    # Split events where the onset head peaks (tuned per label). Off by default: on GTSinger it never
    # improved event-F1 on unseen songs, and once cost slides 1.2 points.
    onset_split: bool = False
    # Simulated aligner error on lyric times (0 = off, 1 = up to the measured error; each crop draws its own level).
    lyric_jitter: float = 1.0
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers

class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point and not k.startswith("ssl.model.")}
        self.trainable_ssl = {n for n, p in model.named_parameters() if p.requires_grad and n.startswith("ssl.model.")}
        for n in self.trainable_ssl:
            self.shadow[n] = model.state_dict()[n].detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(sd[k].detach(), alpha=1 - self.decay)

    def apply_to(self, model: torch.nn.Module) -> dict:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        return backup


def augment(wav: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random spectral tilt/peaking EQ (+-6 dB) and light noise; pitch and timing are untouched."""
    B, N = wav.shape
    dev = wav.device
    X = torch.fft.rfft(wav.float(), dim=-1)
    nb = X.shape[-1]
    freqs = torch.linspace(0, SR_MODEL / 2, nb, device=dev)
    logf = torch.log2(freqs.clamp(min=50.0) / 50.0)  # 0 .. ~8
    knots = torch.linspace(0, float(logf.max()), 7, device=dev)
    gains_db = (torch.rand(B, 7, generator=rng, device=dev) * 2 - 1) * 6.0
    idx = torch.bucketize(logf, knots).clamp(1, 6)
    lo, hi = knots[idx - 1], knots[idx]
    frac = ((logf - lo) / (hi - lo)).clamp(0, 1)
    g = gains_db[:, idx - 1] * (1 - frac) + gains_db[:, idx] * frac
    X = X * (10 ** (g / 20)).to(X.dtype)
    out = torch.fft.irfft(X, n=N, dim=-1)
    rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt()
    snr_db = 25 + 25 * torch.rand(B, 1, generator=rng, device=dev)
    use = (torch.rand(B, 1, generator=rng, device=dev) < 0.3).float()
    noise = torch.randn(B, N, generator=rng, device=dev) * rms / (10 ** (snr_db / 20))
    out = out + use * noise
    peak = out.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    return out / peak


def masked_focal_bce(logits, target, mask, pos_weight, gamma):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if gamma > 0:
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        bce = bce * (1 - pt).pow(gamma)
    w = mask.float() * (1 + (pos_weight[None, :, None] - 1) * target)
    return (bce * w).sum() / mask.float().sum().clamp(min=1.0)


# ----------------------------------------------------------------------------- evaluation

SPLIT_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
SPLIT_MIN_GAIN = 0.03  # event-F1 a split level must add on the tuning set
SPLIT_MIN_EVENTS = 20  # reference events needed before the gain is trusted


def clip_probabilities(model: UtatteNet, clips: list[ClipData], device, window: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Frame and onset-head probabilities ``[C, T]`` for each clip, using the inference window."""
    frames, onsets = [], []
    for c in clips:
        wav = np.asarray(load_audio_cache(c.analysis_dir), dtype=np.float32) / 32767.0
        probs, onset = predict_arrays(model, wav, c.feats, c.midi, device, window=window)
        frames.append(probs)
        onsets.append(onset)
    return frames, onsets


def _decode_for_eval(c: ClipData, p: np.ndarray, ci: int, cfg: dict, thr: float, onset: np.ndarray | None = None,
                     split: float | None = None) -> tuple[list, np.ndarray]:
    pc = p[ci] * (voiced_mask(np.where(c.midi > 0, c.midi, np.nan)) if cfg.get("category") == "pitch" else 1.0)
    dec = decode_class(pc, float(thr), cfg.get("min_duration", 0.05), cfg.get("merge_gap", 0.05),
                       onset=onset[ci] if onset is not None and split is not None else None, split=split)
    est = np.zeros(c.T, dtype=bool)
    for a, b, _ in dec:
        est[a:b] = True
    return dec, est


def _relevant(clips: list[ClipData], probs: list[np.ndarray], ci: int,
              onsets: list[np.ndarray] | None = None) -> tuple[list, int]:
    rel = [(c, p, o) for c, p, o in zip(clips, probs, onsets or [None] * len(clips)) if c.eval_mask[ci].any()]
    return rel, sum(int(c.target[ci][c.eval_mask[ci]].sum()) for c, _, _ in rel)


def score_class(rel: list, ci: int, cfg: dict, thr: float, full: bool, split: float | None = None) -> tuple[dict, list]:
    """Metrics for one class at a fixed threshold, plus ``(group, tp, fp, fn)`` segment counts per clip."""
    seg = np.zeros(3, dtype=np.int64)
    ev = np.zeros(3, dtype=np.int64)
    scores, labs, per_clip = [], [], []
    for c, p, o in rel:
        dec, est = _decode_for_eval(c, p, ci, cfg, thr, o, split)
        counts = segment_counts(c.target[ci].astype(bool), est, c.eval_mask[ci])
        seg += counts
        per_clip.append((c.group, c.key, *counts))
        if full:
            valid = c.eval_mask[ci]
            ref_ev = [(a / FRAME_RATE, b / FRAME_RATE) for a, b in c.events.get(ci, []) if valid[min(a, c.T - 1)]]
            est_ev = [(a / FRAME_RATE, b / FRAME_RATE) for a, b, _ in dec if valid[min(a, c.T - 1)]]
            ev += event_counts(ref_ev, est_ev)
            scores.append(p[ci][valid])
            labs.append(c.target[ci][valid])
    m = {"threshold": float(thr), "split": split, "segment": f1(*map(int, seg))}
    if full:
        m["event"] = f1(*map(int, ev))
        m["ap"] = average_precision(np.concatenate(scores), np.concatenate(labs))
    return m, per_clip


def _report(per_class: dict[str, dict], clips: list[ClipData], full: bool) -> dict:
    report = {"per_class": per_class, "segment": summarize(per_class, "segment"), "n_clips": len(clips),
              "seconds": round(sum(c.T for c in clips) / FRAME_RATE, 1), "groups": sorted({c.group for c in clips})}
    if full:
        report["event"] = summarize(per_class, "event")
        aps = [m["ap"] for m in per_class.values() if m.get("ap") is not None]
        report["mean_ap"] = float(np.mean(aps)) if aps else None
    return report


def tune_and_score(clips: list[ClipData], probs: list[np.ndarray], label_ids: list[str], label_cfg: dict[str, dict],
                   grid: np.ndarray, full: bool = False,
                   onsets: list[np.ndarray] | None = None) -> tuple[dict[str, float], dict]:
    """Pick each class's threshold maximising segment-F1 on these clips; report metrics on the same clips.

    With ``onsets`` (and ``full``), also pick where the onset head may split events: the
    split level that maximises event-F1, kept only if it beats not splitting by a point.
    The choice is reported as ``per_class[label]["split"]``. Because everything is fitted
    here, these scores run high: report them only as tuning-set scores, and score a
    separate test set with :func:`evaluate`.
    """
    thresholds: dict[str, float] = {}
    per_class: dict[str, dict] = {}
    for ci, lid in enumerate(label_ids):
        cfg = label_cfg.get(lid, {})
        rel, n_pos = _relevant(clips, probs, ci, onsets)
        if not rel or n_pos == 0:
            continue
        best = (-1.0, 0.5)
        for thr in grid:
            tp = fp = fn = 0
            for c, p, _ in rel:
                _, est = _decode_for_eval(c, p, ci, cfg, float(thr))
                t, f_, n_ = segment_counts(c.target[ci].astype(bool), est, c.eval_mask[ci])
                tp, fp, fn = tp + t, fp + f_, fn + n_
            score = f1(tp, fp, fn)["f1"]
            if score > best[0] + 1e-9:
                best = (score, float(thr))
        thresholds[lid] = best[1]
        m, _ = score_class(rel, ci, cfg, best[1], full)
        n_events = sum(len(c.events.get(ci, [])) for c, _, _ in rel)
        if full and onsets is not None and n_events >= SPLIT_MIN_EVENTS:
            # On GTSinger, splits picked for a one-point gain did worse on unseen songs, so
            # only switch splitting on for a clear gain measured on enough events.
            base = m["event"]["f1"]
            for split in SPLIT_GRID:
                cand, _ = score_class(rel, ci, cfg, best[1], full, split)
                if cand["event"]["f1"] >= max(base + SPLIT_MIN_GAIN, m["event"]["f1"] + 1e-9):
                    m = cand
        per_class[lid] = {**m, "n_pos_frames": n_pos}
    return thresholds, _report(per_class, clips, full)


def evaluate(clips: list[ClipData], probs: list[np.ndarray], label_ids: list[str], label_cfg: dict[str, dict],
             thresholds: dict[str, float], unit: str = "clip", n_boot: int = 2000,
             onsets: list[np.ndarray] | None = None, splits: dict[str, float] | None = None) -> dict:
    """Score clips at fixed thresholds, with bootstrap confidence intervals over singers/songs/clips.

    Intervals resample whole groups when there are at least four of them; with fewer
    they resample clips, which understates the real uncertainty.
    """
    per_class: dict[str, dict] = {}
    per_clip: dict[int, list] = {}
    for ci, lid in enumerate(label_ids):
        rel, n_pos = _relevant(clips, probs, ci, onsets)
        if not rel or n_pos == 0:
            continue
        split = (splits or {}).get(lid) if onsets is not None else None
        m, counts = score_class(rel, ci, label_cfg.get(lid, {}), thresholds.get(lid, 0.5), full=True, split=split)
        per_class[lid] = {**m, "n_pos_frames": n_pos}
        per_clip[ci] = counts
    report = _report(per_class, clips, full=True)
    by_group = len({c.group for c in clips}) >= 4
    names = sorted({c.group if by_group else c.key for c in clips})
    index = {n: i for i, n in enumerate(names)}
    counts = np.zeros((len(names), len(label_ids), 3), dtype=np.int64)
    for ci, rows in per_clip.items():
        for group, key, tp, fp, fn in rows:
            counts[index[group if by_group else key], ci] += (tp, fp, fn)
    scored = sorted(per_clip)
    ci_rep = bootstrap_f1(counts[:, scored], n_boot=n_boot)
    if ci_rep:
        ci_rep["unit"] = unit if by_group else "clip"
        for ci, interval in zip(scored, ci_rep.pop("per_class")):
            per_class[label_ids[ci]]["segment_ci"] = interval
    report["ci"] = ci_rep
    return report


# ----------------------------------------------------------------------------- warm start

def warm_start(model: UtatteNet, src_id: str, label_ids: list[str], log_fn) -> None:
    ckpt = torch.load(store.model_dir(src_id) / "model.pt", map_location="cpu", weights_only=False)
    src_labels = ckpt["label_ids"]
    src_feats = ckpt.get("feature_names") or []
    sd = ckpt["state_dict"]
    own = model.state_dict()
    loaded = 0
    for k, v in sd.items():
        if k not in own:
            continue
        if k == "feats.net.0.weight" and own[k].shape != v.shape and own[k].shape[0] == v.shape[0] and src_feats:
            # The source model predates some descriptor tracks: copy the columns it has, by name.
            for j, name in enumerate(src_feats):
                if name in FEATURE_NAMES:
                    own[k][:, FEATURE_NAMES.index(name)] = v[:, j]
            loaded += 1
        elif any(k.startswith(h) for h in ("head.", "onset_head.", "offset_head.")):
            for ci, lid in enumerate(label_ids):
                if lid in src_labels:
                    own[k][ci] = v[src_labels.index(lid)]
            loaded += 1
        elif own[k].shape == v.shape:
            own[k] = v
            loaded += 1
    model.load_state_dict(own)
    log_fn(f"warm start from {src_id}: {loaded} tensors, shared classes {[l for l in label_ids if l in src_labels]}")


# ----------------------------------------------------------------------------- main loop

def train(cfg: TrainConfig, model_id: str | None = None, log_fn=print, should_stop=lambda: False) -> str:
    t_start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(device_name())
    model_id = model_id or store.new_id("m")
    mdir = store.model_dir(model_id)
    mdir.mkdir(parents=True, exist_ok=True)
    log_path = mdir / "train_log.jsonl"

    first = store.get_project(cfg.projects[0])
    all_labels: dict[str, dict] = {}
    for pid in cfg.projects:
        for lab in store.get_project(pid)["labels"]:
            all_labels.setdefault(lab["id"], lab)
    label_ids = cfg.labels or [lab["id"] for lab in first["labels"]]
    label_ids = [l for l in label_ids if l in all_labels]
    meta = {"id": model_id, "name": cfg.name or f"model {time.strftime('%Y-%m-%d %H:%M')}", "created": time.time(),
            "status": "preparing", "train_config": asdict(cfg), "projects": cfg.projects}
    store.write_model_meta(model_id, meta)

    def status(**kw):
        meta.update(kw, heartbeat=time.time())
        store.write_model_meta(model_id, meta)

    log_fn(f"[{model_id}] loading clips (signal analysis runs once per clip and is cached)")
    clips = load_clips(cfg.projects, label_ids, progress=lambda s: (log_fn(s), status(status="preparing", progress=s)))
    if not clips:
        status(status="failed", error="No clips with reviewed labels in the selected projects.")
        raise RuntimeError("No clips with reviewed labels in the selected projects.")
    C = len(label_ids)
    pos, neg = class_stats(clips, C)
    keep = [i for i in range(C) if pos[i] > 0]
    dropped = [label_ids[i] for i in range(C) if pos[i] == 0]
    if dropped:
        log_fn(f"labels without any positive frames are dropped: {dropped}")
    if not keep:
        status(status="failed", error="No positive annotations found.")
        raise RuntimeError("No positive annotations found.")
    if len(keep) < C:
        label_ids = [label_ids[i] for i in keep]
        for c in clips:
            c.target, c.mask, c.eval_mask = c.target[keep], c.mask[keep], c.eval_mask[keep]
            c.events = {keep.index(ci): ev for ci, ev in c.events.items() if ci in keep}
        C = len(label_ids)
    split = split_clips(clips, cfg.val_fraction, cfg.split_by, cfg.seed, cfg.test_fraction)
    train_clips, val_clips, test_clips, split_by = split.train, split.tune, split.test, split.split_by
    if not train_clips:
        status(status="failed", error="Every clip is marked as test set; nothing is left to train on.")
        raise RuntimeError("Every clip is marked as test set; nothing is left to train on.")
    pos, neg = class_stats(train_clips, C)
    pos_weight = torch.tensor(np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, 10.0), dtype=torch.float32, device=device)

    def overlap(attr: str) -> list[str]:
        seen = {getattr(c, attr) for c in train_clips + val_clips if getattr(c, attr)}
        return sorted({getattr(c, attr) for c in test_clips if getattr(c, attr)} & seen)

    summary = {
        "n_clips": len(clips), "n_train": len(train_clips), "n_val": len(val_clips), "n_test": len(test_clips),
        "split_by": split_by,
        "train_seconds": round(sum(c.T for c in train_clips) / FRAME_RATE, 1),
        "val_seconds": round(sum(c.T for c in val_clips) / FRAME_RATE, 1),
        "test_seconds": round(sum(c.T for c in test_clips) / FRAME_RATE, 1),
        "val_groups": sorted({c.group for c in val_clips}),
        "test_groups": sorted({c.group for c in test_clips}),
        "test_pinned": split.test_pinned,
        # test material whose singer / song also appears in training: scores then measure new songs by known voices
        "test_seen_singers": overlap("singer"),
        "test_seen_songs": overlap("song"),
        "positives_seconds": {label_ids[i]: round(float(pos[i]) / FRAME_RATE, 1) for i in range(C)},
        "dropped_labels": dropped,
    }
    log_fn(json.dumps(summary, ensure_ascii=False))
    if not test_clips:
        log_fn("no separate test set (needs 3+ singers or songs, or clips marked as test set): "
               "the final scores come from the tuning clips and run high")
    status(status="training", data=summary, label_ids=label_ids)

    net_cfg = NetConfig(n_classes=C, ssl=cfg.ssl, ssl_finetune_layers=cfg.ssl_finetune_layers, d_model=cfg.d_model,
                        n_conformer=cfg.n_conformer, n_features=len(FEATURE_NAMES))
    model = UtatteNet(net_cfg).to(device)
    if cfg.init_from:
        warm_start(model, cfg.init_from, label_ids, log_fn)
    ssl_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("ssl.model.")]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("ssl.model.")]
    groups = [{"params": other, "lr": cfg.lr}]
    if ssl_params:
        groups.append({"params": ssl_params, "lr": 2e-5})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    crop = int(cfg.crop_seconds * FRAME_RATE)
    window = WINDOW  # tuning and test scores use the window the saved model will run with
    train_frames = sum(c.T for c in train_clips)
    steps_per_epoch = max(10, math.ceil(train_frames * cfg.epoch_passes / crop / cfg.batch_size))
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    ds = CropDataset(train_clips, crop, steps_per_epoch * cfg.batch_size, seed=cfg.seed, lyric_jitter=cfg.lyric_jitter)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, num_workers=0, drop_last=True)
    ema = EMA(model, cfg.ema_decay)
    rng = torch.Generator(device=device)
    rng.manual_seed(cfg.seed)
    label_cfg = {lid: all_labels[lid] for lid in label_ids}
    coarse = np.round(np.arange(0.1, 0.91, 0.1), 3)
    best = {"score": -1.0, "epoch": -1}
    best_state = None
    use_amp = device.type == "cuda"
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        losses = []
        for batch in loader:
            if should_stop():
                break
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            wav = augment(b["wav"], rng)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(wav, b["feats"], b["midi"], pad_mask=None)
            logits = out["frame"].float()
            loss = masked_focal_bce(logits, b["target"], b["mask"], pos_weight, cfg.focal_gamma)
            m = b["cmask"]  # onset/offset supervision on reviewed classes, boundaries included
            onset_w = torch.full_like(pos_weight, 5.0)
            loss_on = masked_focal_bce(out["onset"].float(), b["onset"], m, onset_w, 0.0)
            loss_off = masked_focal_bce(out["offset"].float(), b["offset"], m, onset_w, 0.0)
            total = loss + cfg.onset_weight * (loss_on + loss_off)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            losses.append(float(loss.item()))
            step += 1
        if should_stop():
            log_fn("stopped by user")
            break
        rec = {"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None, "time": round(time.time() - t0, 1),
               "lr": sched.get_last_lr()[0]}
        if val_clips:
            backup = ema.apply_to(model)
            probs, _ = clip_probabilities(model, val_clips, device, window)
            _, rep = tune_and_score(val_clips, probs, label_ids, label_cfg, coarse)
            model.load_state_dict(backup, strict=False)
            score = rep["segment"]["macro_f1"]
            rec["val_macro_f1"] = round(score, 4)
            rec["val_per_class"] = {k: round(v["segment"]["f1"], 3) for k, v in rep["per_class"].items()}
            if score > best["score"]:
                best = {"score": score, "epoch": epoch + 1}
                best_state = copy.deepcopy(ema.shadow)
        else:
            best = {"score": None, "epoch": epoch + 1}
            best_state = copy.deepcopy(ema.shadow)
        rec["best_epoch"] = best["epoch"]
        log_fn(json.dumps(rec, ensure_ascii=False))
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        status(status="training", epoch=epoch + 1, epochs=cfg.epochs, last=rec, best=best)
        if val_clips and epoch + 1 - best["epoch"] >= cfg.patience:
            log_fn(f"early stopping (no improvement for {cfg.patience} epochs)")
            break

    if best_state is None:
        best_state = copy.deepcopy(ema.shadow)
    model.load_state_dict(best_state, strict=False)
    thresholds = {lid: 0.5 for lid in label_ids}
    splits: dict[str, float] = {}
    tune_report = test_report = None
    if val_clips or test_clips:
        status(status="evaluating")
    if val_clips:
        probs, onsets = clip_probabilities(model, val_clips, device, window)
        fine = np.round(np.arange(0.05, 0.951, 0.025), 3)
        tuned, tune_report = tune_and_score(val_clips, probs, label_ids, label_cfg, fine, full=True,
                                            onsets=onsets if cfg.onset_split else None)
        thresholds.update(tuned)
        splits = {lid: m["split"] for lid, m in tune_report["per_class"].items() if m.get("split") is not None}
        tune_report["split"] = "tune"
        log_fn("tuning set: " + json.dumps({k: tune_report[k] for k in ("segment", "event", "mean_ap")}, ensure_ascii=False))
    if test_clips:
        probs, onsets = clip_probabilities(model, test_clips, device, window)
        test_report = evaluate(test_clips, probs, label_ids, label_cfg, thresholds, unit=split_by, onsets=onsets,
                               splits=splits)
        test_report["split"] = "test"
        log_fn("test set: " + json.dumps({k: test_report[k] for k in ("segment", "event", "mean_ap", "ci")}, ensure_ascii=False))
    report = test_report or tune_report
    ckpt = {
        "version": 1, "net_config": net_cfg.to_dict(), "state_dict": model.trainable_state_dict(),
        "label_ids": label_ids, "labels": [label_cfg[l] for l in label_ids], "thresholds": thresholds,
        "split_thresholds": splits, "window": window,
        "feature_names": FEATURE_NAMES, "train_config": asdict(cfg),
    }
    torch.save(ckpt, mdir / "model.pt")
    status(status="ready", thresholds=thresholds, split_thresholds=splits, metrics=report, tune_metrics=tune_report if test_report else None,
           best=best, label_ids=label_ids, train_time_s=round(time.time() - t_start, 1))
    log_fn(f"[{model_id}] saved to {mdir}")
    return model_id


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a singing-technique detector on annotated projects")
    ap.add_argument("--project", action="append", required=True, help="project id (repeatable)")
    ap.add_argument("--labels", help="comma-separated label ids (default: all labels of the first project)")
    ap.add_argument("--name", default="")
    ap.add_argument("--ssl", default="mert-95m", help="mert-95m | wavlm-base-plus | none")
    ap.add_argument("--ssl-finetune-layers", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-seconds", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-fraction", type=float, default=0.2, help="tuning set: picks the epoch and thresholds")
    ap.add_argument("--test-fraction", type=float, default=0.2,
                    help="held out for the final scores; ignored when clips are marked as test set")
    ap.add_argument("--split-by", default="auto", choices=["auto", "singer", "song", "clip"])
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onset-split", action="store_true",
                    help="let the onset head split back-to-back events where that helps on the tuning set")
    ap.add_argument("--lyric-jitter", type=float, default=1.0,
                    help="largest simulated lyric-alignment error during training, as a fraction of the measured error")
    ap.add_argument("--model-id", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = TrainConfig(
        projects=args.project, labels=args.labels.split(",") if args.labels else None, name=args.name,
        ssl=None if args.ssl == "none" else args.ssl, ssl_finetune_layers=args.ssl_finetune_layers, epochs=args.epochs,
        batch_size=args.batch_size, crop_seconds=args.crop_seconds, lr=args.lr, val_fraction=args.val_fraction,
        test_fraction=args.test_fraction, split_by=args.split_by, patience=args.patience, init_from=args.init_from, seed=args.seed,
        onset_split=args.onset_split, lyric_jitter=args.lyric_jitter,
    )
    model_id = args.model_id or store.new_id("m")
    stop_file = store.model_dir(model_id) / "STOP"
    stop_file.unlink(missing_ok=True)
    try:
        train(cfg, model_id=model_id, log_fn=lambda s: print(s, flush=True), should_stop=stop_file.exists)
    except Exception as exc:
        try:
            meta = store.get_model_meta(model_id)
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            store.write_model_meta(model_id, meta)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
