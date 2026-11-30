"""Loading trained detectors and running sliding-window inference."""

from __future__ import annotations

import logging
import threading

import numpy as np
import torch

from .. import store
from ..analysis import Analysis, load_audio_cache
from ..config import HOP_MODEL, device_name
from ..features import FEATURE_NAMES, frame_features
from .net import NetConfig, UtatteNet
from .postprocess import decode

log = logging.getLogger(__name__)

# 12 s windows, although training crops are 6 s: on GTSinger's held-out songs, 6, 9 and 12 s
# windows scored within noise of each other (segment macro-F1 0.77 +- 0.01 for both
# encoders), and 12 s runs 1.5x faster. The window is saved with each model so its
# thresholds are always applied at the window they were tuned on.
WINDOW = 1200
OVERLAP = 200
RAMP = 100


@torch.no_grad()
def predict_arrays(model: UtatteNet, wav24: np.ndarray, feats: np.ndarray, midi: np.ndarray, device: torch.device,
                   batch: int = 4, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frame_probs [C, T], onset_probs [C, T])`` stitched from overlapping windows."""
    model.eval()
    T = feats.shape[1]
    C = model.cfg.n_classes
    if T <= window:
        starts = [0]
    else:
        step = window - OVERLAP
        starts = list(range(0, T - window, step)) + [T - window]
    acc = np.zeros((C, T), dtype=np.float64)
    acc_on = np.zeros((C, T), dtype=np.float64)
    wsum = np.zeros(T, dtype=np.float64)
    L = min(window, T)
    for bi in range(0, len(starts), batch):
        chunk = starts[bi : bi + batch]
        W = np.zeros((len(chunk), L * HOP_MODEL), dtype=np.float32)
        Fe = np.zeros((len(chunk), feats.shape[0], L), dtype=np.float32)
        M = np.zeros((len(chunk), L), dtype=np.float32)
        for j, s in enumerate(chunk):
            seg = np.asarray(wav24[s * HOP_MODEL : (s + L) * HOP_MODEL], dtype=np.float32)
            W[j, : len(seg)] = seg
            Fe[j] = feats[:, s : s + L]
            M[j] = midi[s : s + L]
        dev_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(torch.from_numpy(W).to(device), torch.from_numpy(Fe).to(device), torch.from_numpy(M).to(device))
        p = torch.sigmoid(out["frame"].float()).cpu().numpy()
        po = torch.sigmoid(out["onset"].float()).cpu().numpy()
        for j, s in enumerate(chunk):
            w = np.ones(L)
            if s > 0:
                w[:RAMP] = np.linspace(0.01, 1, RAMP)
            if s + L < T:
                w[-RAMP:] = np.linspace(1, 0.01, RAMP)
            acc[:, s : s + L] += p[j] * w
            acc_on[:, s : s + L] += po[j] * w
            wsum[s : s + L] += w
    wsum = np.maximum(wsum, 1e-8)
    return (acc / wsum).astype(np.float32), (acc_on / wsum).astype(np.float32)


class Detector:
    _lock = threading.Lock()

    def __init__(self, model_id: str, device: str | None = None):
        self.model_id = model_id
        mdir = store.model_dir(model_id)
        ckpt = torch.load(mdir / "model.pt", map_location="cpu", weights_only=False)
        names = ckpt.get("feature_names") or []
        missing_feats = [n for n in names if n not in FEATURE_NAMES]
        if not names or missing_feats:
            raise RuntimeError("Model was trained with a different feature set; retrain it with this version of Utatte.")
        # Feature tracks are only ever added, so an older model takes its own tracks by name.
        self.feature_index = None if names == FEATURE_NAMES else [FEATURE_NAMES.index(n) for n in names]
        self.cfg = NetConfig.from_dict(ckpt["net_config"])
        self.cfg.n_features = len(names)
        self.label_ids: list[str] = ckpt["label_ids"]
        self.labels: list[dict] = ckpt["labels"]
        self.thresholds: dict[str, float] = ckpt.get("thresholds", {})
        self.splits: dict[str, float] = ckpt.get("split_thresholds") or {}
        self.window = int(ckpt.get("window") or WINDOW)  # the window its thresholds were tuned with
        self.device = torch.device(device or device_name())
        self.model = UtatteNet(self.cfg)
        missing, unexpected = self.model.load_state_dict(ckpt["state_dict"], strict=False)
        bad = [k for k in missing if not k.startswith("ssl.model.")]
        if bad or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
        self.model.to(self.device).eval()

    def probabilities(self, an: Analysis, tokens: list[dict] | None, wav24: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        feats = frame_features(an, tokens)
        if self.feature_index is not None:
            feats = feats[self.feature_index]
        if wav24 is None:
            wav24 = np.asarray(load_audio_cache(an.out_dir), dtype=np.float32) / 32767.0
        elif wav24.dtype == np.int16:
            wav24 = wav24.astype(np.float32) / 32767.0
        midi = np.nan_to_num(an.midi, nan=0.0).astype(np.float32)
        with self._lock:
            return predict_arrays(self.model, wav24, feats, midi, self.device, window=self.window)

    def events(self, probs: np.ndarray, an: Analysis, label_cfg: dict[str, dict] | None = None,
               threshold_offset: dict[str, float] | None = None, onsets: np.ndarray | None = None) -> list[dict]:
        cfg = {lab["id"]: lab for lab in self.labels}
        if label_cfg:
            cfg.update(label_cfg)
        return decode(probs, self.label_ids, cfg, self.thresholds, midi=an.midi, threshold_offset=threshold_offset,
                      onsets=onsets, splits=self.splits)


_detectors: dict[str, Detector] = {}
_det_lock = threading.Lock()


def get_detector(model_id: str) -> Detector:
    with _det_lock:
        det = _detectors.get(model_id)
        if det is None:
            # keep at most two models resident (GPU memory)
            while len(_detectors) >= 2:
                _detectors.pop(next(iter(_detectors)))
            det = Detector(model_id)
            _detectors[model_id] = det
        return det


def drop_detector(model_id: str) -> None:
    with _det_lock:
        _detectors.pop(model_id, None)
