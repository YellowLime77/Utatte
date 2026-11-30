"""Training data: annotated clips -> frame targets/masks -> class-balanced random crops."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .. import store
from ..analysis import analyze, load_audio_cache
from ..config import FRAME_RATE, HOP_MODEL
from ..features import LYRIC_SLICE, Mora, frame_features, lyric_tracks, mora_list

log = logging.getLogger(__name__)

BOUNDARY_IGNORE = 2  # frames on each side of an annotated boundary excluded from the loss

# Forced-alignment error on 1,939 word onsets of 200 GTSinger clips (README, `utatte
# bench-align`): median 35 ms, 56% within 50 ms, 68% within 100 ms, 24% more than 200 ms
# off. These constants reproduce that; separated stems are unlikely to align better.
ALIGN_FAR_RATE = 0.24
ALIGN_FAR_RANGE = (0.2, 0.6)  # seconds, for a word the aligner misplaces
ALIGN_NEAR_SCALE = 0.028  # Laplace scale (s) of a word's offset otherwise
ALIGN_MORA_SCALE = 0.012  # extra Laplace scale (s) per mora boundary


@dataclass
class ClipData:
    key: str
    name: str
    group: str
    singer: str
    song: str
    analysis_dir: Path
    feats: np.ndarray  # [F, T]
    midi: np.ndarray  # [T], 0 = unvoiced
    target: np.ndarray  # [C, T] uint8
    mask: np.ndarray  # [C, T] bool (loss mask)
    eval_mask: np.ndarray  # [C, T] bool (reviewed classes & range, no boundary ignore)
    events: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    test_set: bool = False  # pinned to the test set by the user: never trained or tuned on
    morae: list[Mora] = field(default_factory=list)  # timed lyric morae behind the lyric feature rows

    @property
    def T(self) -> int:
        return self.feats.shape[1]


def _bump_track(T: int, positions: list[int], sigma: float = 1.5) -> np.ndarray:
    y = np.zeros(T, dtype=np.float32)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    for p in positions:
        a, b = max(0, p - r), min(T, p + r + 1)
        if a < b:
            y[a:b] = np.maximum(y[a:b], k[a - p + r : b - p + r])
    return y


def build_clip_data(pid: str, clip: dict, label_ids: list[str], project_labels: list[dict]) -> ClipData | None:
    reviewed = set(store.effective_reviewed(clip, project_labels))
    known = {lab["id"] for lab in project_labels}
    class_on = np.array([lid in reviewed and lid in known for lid in label_ids])
    if not class_on.any():
        return None
    adir = store.clip_analysis_dir(pid, clip["id"])
    an = analyze(store.clip_audio_path(pid, clip["id"]), adir)
    T = an.n_frames
    feats = frame_features(an, clip.get("lyrics"))
    C = len(label_ids)
    target = np.zeros((C, T), dtype=np.uint8)
    mask = np.repeat(class_on[:, None], T, axis=1)
    rr = clip.get("review_range")
    if rr:
        a, b = int(round(rr[0] * FRAME_RATE)), int(round(rr[1] * FRAME_RATE))
        mask[:, : max(0, a)] = False
        mask[:, min(T, b) :] = False
    eval_mask = mask.copy()
    events: dict[int, list[tuple[int, int]]] = {}
    untimed: list[tuple[int, int]] = []
    index = {lid: i for i, lid in enumerate(label_ids)}
    for ann in clip.get("annotations", []):
        ci = index.get(ann["label"])
        if ci is None or not class_on[ci]:
            continue
        a, b = int(round(ann["start"] * FRAME_RATE)), int(round(ann["end"] * FRAME_RATE))
        if ann["end"] <= ann["start"]:
            if ann["end"] == ann["start"] and 0 <= ann["start"] * FRAME_RATE < T:
                untimed.append((ci, min(a, T - 1)))
            continue
        a, b = max(0, a), min(T, max(b, a + 1))
        if a >= T:
            continue
        target[ci, a:b] = 1
        events.setdefault(ci, []).append((a, b))
        for edge in (a, b):
            mask[ci, max(0, edge - BOUNDARY_IGNORE) : min(T, edge + BOUNDARY_IGNORE)] = False
    for ci, frame in untimed:
        if not target[ci, frame]:
            mask[ci, frame] = eval_mask[ci, frame] = False
    # Boundary tolerance can cover an entire short fall. Keep a reviewed
    # interior frame for the loss even when both boundary bands overlap.
    for ci, spans in events.items():
        for a, b in spans:
            if not mask[ci, a:b].any():
                reviewed_frames = np.flatnonzero(eval_mask[ci, a:b])
                if reviewed_frames.size:
                    mask[ci, a + reviewed_frames[reviewed_frames.size // 2]] = True
    midi = np.nan_to_num(an.midi, nan=0.0).astype(np.float32)
    group = clip.get("singer") or clip.get("song") or clip["id"]
    return ClipData(key=f"{pid}/{clip['id']}", name=clip.get("name", clip["id"]), group=group, singer=clip.get("singer", ""),
                    song=clip.get("song", ""), analysis_dir=adir, feats=feats, midi=midi, target=target, mask=mask,
                    eval_mask=eval_mask, events=events, test_set=bool(clip.get("test_set")),
                    morae=mora_list(clip.get("lyrics")))


def load_clips(project_ids: list[str], label_ids: list[str], progress=None) -> list[ClipData]:
    out = []
    for pid in project_ids:
        project = store.get_project(pid)
        clips = store.list_clips(pid)
        for i, summary in enumerate(clips):
            clip = store.get_clip(pid, summary["id"])
            try:
                cd = build_clip_data(pid, clip, label_ids, project["labels"])
            except Exception as exc:  # unreadable audio etc.
                log.warning("Skipping clip %s: %s", clip.get("name"), exc)
                continue
            if cd is not None:
                out.append(cd)
            if progress and ((i + 1) % 25 == 0 or i + 1 == len(clips)):
                progress(f"prepared {i + 1}/{len(clips)} clips of project {project['name']}")
    return out


@dataclass
class Split:
    train: list[ClipData]
    tune: list[ClipData]  # picks the epoch and each label's threshold
    test: list[ClipData]  # scored once at the end, never used for any choice
    split_by: str
    test_pinned: int = 0  # clips the user marked as test set


def _stable_rank(name: str, seed: int) -> str:
    # Hash order instead of a seeded shuffle: adding a singer or song later does not
    # reshuffle which of the existing groups are held out.
    return hashlib.sha1(f"{seed}:{name}".encode("utf-8")).hexdigest()


def split_clips(clips: list[ClipData], val_fraction: float, split_by: str = "auto", seed: int = 0,
                test_fraction: float = 0.2) -> Split:
    """Group-disjoint train / tune / test split.

    Clips the user pinned to the test set always go there. Otherwise a test set is held out
    automatically once there are at least three groups (singers, else songs, else clips),
    so that the reported scores never come from the clips that chose the epoch and
    thresholds.
    """
    if split_by == "auto":
        singers = {c.singer for c in clips if c.singer}
        songs = {c.song for c in clips if c.song}
        split_by = "singer" if len(singers) >= 3 else ("song" if len(songs) >= 2 else "clip")

    def key(c: ClipData) -> str:
        return {"singer": c.singer or c.key, "song": c.song or c.key, "clip": c.key}[split_by]

    for c in clips:
        c.group = key(c)
    pinned = [c for c in clips if c.test_set]
    rest = [c for c in clips if not c.test_set]
    if val_fraction <= 0 or len(rest) < 2:
        return Split(rest, [], pinned, split_by if pinned else "none", len(pinned))

    groups: dict[str, list[ClipData]] = {}
    for c in rest:
        groups.setdefault(c.group, []).append(c)
    names = sorted(groups, key=lambda g: _stable_rank(g, seed))
    total = sum(c.T for c in clips)
    frames = {g: sum(c.T for c in groups[g]) for g in names}
    auto_test = not pinned and test_fraction > 0 and len(names) >= 3

    def take(target: float, keep: int) -> list[str]:
        """Pop groups off ``names`` until ``target`` frames are held out, leaving ``keep`` groups."""
        out, n = [], 0
        while names and len(names) > keep and (not out or n < target):
            g = names.pop(0)
            out.append(g)
            n += frames[g]
        return out

    test_groups = take(test_fraction * total, keep=2) if auto_test else []
    tune_groups = take(val_fraction * total, keep=1)
    test = pinned + [c for g in test_groups for c in groups[g]]
    tune = [c for g in tune_groups for c in groups[g]]
    train = [c for g in names for c in groups[g]]
    return Split(train, tune, test, split_by, len(pinned))


def class_stats(clips: list[ClipData], C: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.zeros(C)
    neg = np.zeros(C)
    for c in clips:
        m = c.mask
        pos += (c.target.astype(bool) & m).sum(axis=1)
        neg += (~c.target.astype(bool) & m).sum(axis=1)
    return pos, neg


def jitter_morae(morae: list[Mora], rng: np.random.Generator, scale: float) -> list[Mora]:
    """Mora times with simulated forced-alignment error, ``scale`` 0 (none) to 1 (as measured).

    Each word gets one offset: with probability ``ALIGN_FAR_RATE * scale`` it is misplaced by
    200-600 ms, otherwise it is off by a few tens of ms, plus a little noise per boundary.
    Sorting the boundaries keeps the morae in order, as a monotonic aligner would: a word
    pushed into its neighbour squeezes the neighbour rather than swapping with it.
    """
    if scale <= 0 or not morae:
        return morae
    _, word = np.unique([m[3] for m in morae], return_inverse=True)
    k = int(word.max()) + 1
    far = rng.random(k) < ALIGN_FAR_RATE * scale
    shift = np.where(far, rng.choice([-1.0, 1.0], k) * rng.uniform(*ALIGN_FAR_RANGE, k),
                     rng.laplace(0.0, ALIGN_NEAR_SCALE * scale, k))
    bounds = np.array([(m[0], m[1]) for m in morae]) + shift[word][:, None]
    bounds += rng.laplace(0.0, ALIGN_MORA_SCALE * scale, bounds.shape)
    bounds = np.sort(bounds.ravel()).reshape(-1, 2)
    return [(float(a), float(b), m[2], m[3]) for (a, b), m in zip(bounds, morae)]


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, clips: list[ClipData], crop_frames: int, epoch_size: int, pos_prob: float = 0.5, seed: int = 0,
                 lyric_dropout: float = 0.5, lyric_jitter: float = 1.0):
        self.clips = clips
        self.L = crop_frames
        self.epoch_size = epoch_size
        self.pos_prob = pos_prob
        self.rng = np.random.default_rng(seed)
        self.lyric_dropout = lyric_dropout
        # Lyric times at inference come from the aligner. Training lyrics may be exact (hand
        # corrected) or aligned already, so each crop draws its own error level up to this.
        self.lyric_jitter = lyric_jitter
        lengths = np.array([c.T for c in clips], dtype=float)
        self.clip_p = lengths / lengths.sum()
        self.by_class: dict[int, list[tuple[int, int, int]]] = {}
        for i, c in enumerate(clips):
            for ci, evs in c.events.items():
                for a, b in evs:
                    self.by_class.setdefault(ci, []).append((i, a, b))
        self.audio_cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return self.epoch_size

    def _audio(self, i: int) -> np.ndarray:
        if i not in self.audio_cache:
            self.audio_cache[i] = load_audio_cache(self.clips[i].analysis_dir)
        return self.audio_cache[i]

    def _choose(self) -> tuple[int, int]:
        if self.by_class and self.rng.random() < self.pos_prob:
            ci = self.rng.choice(list(self.by_class))
            evs = self.by_class[ci]
            i, a, b = evs[self.rng.integers(len(evs))]
            centre = (a + b) // 2
            start = centre - int(self.rng.integers(self.L // 8, self.L - self.L // 8))
        else:
            i = int(self.rng.choice(len(self.clips), p=self.clip_p))
            start = int(self.rng.integers(-self.L // 8, max(1, self.clips[i].T - self.L + self.L // 8)))
        T = self.clips[i].T
        start = int(np.clip(start, 0, max(0, T - self.L)))
        return i, start

    def __getitem__(self, _):
        i, s = self._choose()
        c = self.clips[i]
        L = self.L
        e = min(c.T, s + L)
        n = e - s
        audio = self._audio(i)
        a0, a1 = s * HOP_MODEL, e * HOP_MODEL
        wav = np.zeros(L * HOP_MODEL, dtype=np.float32)
        chunk = np.asarray(audio[a0:a1], dtype=np.float32) / 32767.0
        wav[: len(chunk)] = chunk
        feats = np.zeros((c.feats.shape[0], L), dtype=np.float32)
        feats[:, :n] = c.feats[:, s:e]
        if self.rng.random() < self.lyric_dropout:
            feats[LYRIC_SLICE] = 0.0
        elif self.lyric_jitter > 0 and c.morae:
            lo, hi = (s - 100) / FRAME_RATE, (e + 100) / FRAME_RATE  # wider than any simulated offset
            near = [m for m in c.morae if m[1] > lo - ALIGN_FAR_RANGE[1] and m[0] < hi + ALIGN_FAR_RANGE[1]]
            if near:
                near = jitter_morae(near, self.rng, float(self.rng.uniform(0.0, self.lyric_jitter)))
                feats[LYRIC_SLICE, :n] = lyric_tracks(near, n, start=s, total=c.T)
        C = c.target.shape[0]
        target = np.zeros((C, L), dtype=np.float32)
        target[:, :n] = c.target[:, s:e]
        mask = np.zeros((C, L), dtype=bool)
        mask[:, :n] = c.mask[:, s:e]
        cmask = np.zeros((C, L), dtype=bool)
        cmask[:, :n] = c.eval_mask[:, s:e]
        onset = np.zeros((C, L), dtype=np.float32)
        offset = np.zeros((C, L), dtype=np.float32)
        for ci, evs in c.events.items():
            on = [a - s for a, b in evs if s - 5 <= a < e + 5]
            off = [b - s for a, b in evs if s - 5 <= b < e + 5]
            if on:
                onset[ci] = _bump_track(L, on)
            if off:
                offset[ci] = _bump_track(L, off)
        midi = np.zeros(L, dtype=np.float32)
        midi[:n] = c.midi[s:e]
        pad = np.ones(L, dtype=bool)
        pad[:n] = False
        return {"wav": torch.from_numpy(wav), "feats": torch.from_numpy(feats), "midi": torch.from_numpy(midi),
                "target": torch.from_numpy(target), "mask": torch.from_numpy(mask), "cmask": torch.from_numpy(cmask),
                "onset": torch.from_numpy(onset),
                "offset": torch.from_numpy(offset), "pad": torch.from_numpy(pad)}
