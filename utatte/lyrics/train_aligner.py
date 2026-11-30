"""Fine-tune the CTC lyric aligner on sung recordings (``utatte train-aligner``).

The stock MMS aligner is trained on read speech. On singing it often hears nothing at
all: high or falsetto passages and band-limited effects come out as pure "blank", so the
lyrics there are placed by guesswork. Fine-tuning on sung clips with their lyrics fixes
most of that. CTC training needs only the audio and the text of each clip, not syllable
times. The audio is degraded the way separated stems are (reverb, band-pass and EQ
effects, saturation, noise, a quiet second voice) so the model also hears those.

Clips longer than ``MAX_CLIP_S`` are cut at line breaks using their saved lyric times,
so only use long clips whose lyric timing you have checked.

Whole songs are held out for testing and listed in the model's ``aligner.json``;
``bench-align`` scores a project the aligner was trained on only on those songs.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..config import SR_PITCH, data_dir

MAX_CLIP_S = 30.0
SR = SR_PITCH


def aligners_root() -> Path:
    return data_dir() / "aligners"


def sung_aligner_dir(language: str) -> Path:
    return aligners_root() / f"sung-{language}"


def sung_aligner_meta(language: str) -> dict | None:
    path = sung_aligner_dir(language) / "aligner.json"
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- data

def held_out(song: str, every: int) -> bool:
    """Deterministic song-level split: about one song in ``every`` is held out (0: none).

    GTSinger songs are ``singer/title``, so both singers' takes of a title go together.
    """
    title = song.split("/", 1)[-1]
    return every > 0 and int(hashlib.sha1(title.encode("utf-8")).hexdigest(), 16) % every == 0


def _pieces(clip: dict, audio16: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """``(audio, romanized lyrics)`` for a clip, cut at line breaks when it is long."""
    sung = [t for t in clip["lyrics"] if t.get("morae") and not t.get("inserted")]
    if not sung:
        return []
    if len(audio16) / SR <= MAX_CLIP_S:
        return [(audio16, "".join(m["romaji"] for t in sung for m in t["morae"]))]
    if any(m.get("start") is None or m.get("end") is None for t in sung for m in t["morae"]):
        return []
    lines: dict[int, list[dict]] = {}
    for t in sung:
        lines.setdefault(t.get("line", 0), []).append(t)
    spans = [(ts[0]["morae"][0]["start"], ts[-1]["morae"][-1]["end"], "".join(m["romaji"] for t in ts for m in t["morae"]))
             for _, ts in sorted(lines.items())]
    out, group = [], []
    for span in spans + [None]:
        if group and (span is None or span[1] - group[0][0] > MAX_CLIP_S - 1.0):
            a, b = max(0.0, group[0][0] - 0.3), group[-1][1] + 0.3
            out.append((audio16[int(a * SR):int(b * SR)], "".join(s[2] for s in group)))
            group = []
        if span is not None and span[1] - span[0] <= MAX_CLIP_S - 1.0:
            group.append(span)
    return out


def collect(projects: list[str], language: str, test_every: int, progress=print) -> tuple[list, list, list[str]]:
    from .. import analysis as ana, store
    from ..audio import resample

    train, test, held = [], [], set()
    for pid in projects:
        for summary in store.list_clips(pid):
            if not summary.get("has_lyrics"):
                continue
            clip = store.get_clip(pid, summary["id"])
            if clip.get("language", "ja") != language:
                continue
            d = store.clip_dir(pid, clip["id"]) / "analysis"
            ana.analyze(store.clip_audio_path(pid, clip["id"]), d)
            audio16 = resample(np.asarray(ana.load_audio_cache(d), dtype=np.float32) / 32767.0, 24000, SR)
            song = clip.get("song") or clip["id"]
            is_test = held_out(song, test_every)
            if is_test:
                held.add(song.split("/", 1)[-1])
            for audio, text in _pieces(clip, audio16):
                if text and len(audio) > SR // 2:
                    item = {"audio": np.clip(audio * 32767, -32768, 32767).astype(np.int16), "romaji": text}
                    (test if is_test else train).append(item)
        progress(f"{pid}: {len(train)} training pieces, {len(test)} held out so far")
    return train, test, sorted(held)


# ----------------------------------------------------------------------------- augmentation

class Augment:
    """Random degradations that separated vocal stems show."""

    def __init__(self, rng: np.random.Generator, pool: list[dict]):
        self.rng, self.pool = rng, pool

    def reverb(self, x):
        import scipy.signal as ss

        rng = self.rng
        rt60 = rng.uniform(0.2, 2.2)
        t = np.arange(int(min(rt60, 1.5) * SR)) / SR
        ir = ss.lfilter(*ss.butter(1, rng.uniform(2000, 7000) / (SR / 2)), rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60))
        ir = np.concatenate([np.zeros(int(rng.uniform(0.0, 0.03) * SR)), ir])
        ir /= np.sqrt((ir ** 2).sum()) + 1e-9
        wet = ss.fftconvolve(x, ir)[: len(x)]
        return x + rng.uniform(0.15, 0.9) * wet * np.std(x) / (np.std(wet) + 1e-9)

    def bandpass(self, x):
        import scipy.signal as ss

        lo, hi = self.rng.uniform(150, 800), self.rng.uniform(1800, 5000)
        sos = ss.butter(int(self.rng.integers(2, 5)), [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
        return ss.sosfilt(sos, x)

    def shelves(self, x):
        import scipy.signal as ss

        for kind, (lo, hi) in (("low", (200, 1000)), ("high", (2000, 6000))):
            sos = ss.butter(1, self.rng.uniform(lo, hi) / (SR / 2), btype=kind, output="sos")
            x = x + (10 ** (self.rng.uniform(-12, 9) / 20) - 1) * ss.sosfilt(sos, x)
        return x

    def noise(self, x):
        import scipy.signal as ss

        n = ss.lfilter(*ss.butter(1, self.rng.uniform(500, 6000) / (SR / 2)), self.rng.standard_normal(len(x)))
        return x + n * np.std(x) / (np.std(n) + 1e-9) * 10 ** (-self.rng.uniform(8, 35) / 20)

    def second_voice(self, x):
        other = self.pool[int(self.rng.integers(len(self.pool)))]["audio"].astype(np.float32) / 32767.0
        other = np.pad(other, (0, max(0, len(x) - len(other))))
        s = int(self.rng.integers(0, len(other) - len(x) + 1))
        o = other[s: s + len(x)]
        return x + o * np.std(x) / (np.std(o) + 1e-9) * 10 ** (self.rng.uniform(-26, -10) / 20)

    def saturate(self, x):
        g, m = self.rng.uniform(1.5, 5), np.max(np.abs(x)) + 1e-9
        return np.tanh(g * x / m) * m / np.tanh(g)

    def speed(self, x):
        import soxr

        return soxr.resample(x, SR, SR / self.rng.uniform(0.9, 1.1))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        r = self.rng
        x = x.astype(np.float64)
        if r.random() < 0.3:
            x = self.speed(x)
        if r.random() < 0.25:
            x = self.second_voice(x)
        if r.random() < 0.5:
            x = self.reverb(x)
        u = r.random()
        if u < 0.3:
            x = self.bandpass(x)
        elif u < 0.75:
            x = self.shelves(x)
        if r.random() < 0.3:
            x = self.saturate(x)
        if r.random() < 0.35:
            x = self.noise(x)
        return x.astype(np.float32)


# ----------------------------------------------------------------------------- training

def _batches(data, encode, batch_seconds, augment=None, shuffle=False, rng=None):
    import torch

    order = sorted(range(len(data)), key=lambda i: len(data[i]["audio"]))
    groups, cur, longest = [], [], 0
    for i in order:
        n = len(data[i]["audio"])
        if cur and (len(cur) + 1) * max(longest, n) > batch_seconds * SR:
            groups.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        xs = []
        for i in g:
            x = data[i]["audio"].astype(np.float32) / 32767.0
            x = augment(x) if augment else x
            xs.append((x - x.mean()) / (x.std() + 1e-7))
        ys = [encode(data[i]["romaji"]) for i in g]
        X = np.zeros((len(xs), max(map(len, xs))), np.float32)
        M = np.zeros(X.shape, np.int64)
        Y = np.full((len(ys), max(map(len, ys))), -100, np.int64)
        for k, (x, y) in enumerate(zip(xs, ys)):
            X[k, :len(x)], M[k, :len(x)], Y[k, :len(y)] = x, 1, y
        yield torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(Y)


def train(projects: list[str], language: str = "ja", epochs: int = 2, lr: float = 3e-5, batch_seconds: float = 20.0,
          freeze_layers: int = 12, test_every: int = 5, seed: int = 0, out: Path | None = None, progress=print) -> Path:
    import torch
    from transformers import Wav2Vec2ForCTC
    from transformers.optimization import Adafactor

    from .align import MMS_REPO, CTCAligner

    out = Path(out or sung_aligner_dir(language))
    train_set, test_set, held = collect(projects, language, test_every, progress)
    if not train_set:
        raise SystemExit("No sung clips with lyrics to train on.")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(train_set))
    dev = [train_set[i] for i in order[: max(1, len(order) // 20)]]
    fit = [train_set[i] for i in order[max(1, len(order) // 20):]]
    vocab = CTCAligner.load_vocab(MMS_REPO)
    blank = vocab.get("<blank>", 0)

    def encode(text):
        return [vocab[c] for c in text if c in vocab and vocab[c] != blank and c != "<pad>"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    model = Wav2Vec2ForCTC.from_pretrained(MMS_REPO, ctc_loss_reduction="mean", ctc_zero_infinity=True,
                                           mask_time_prob=0.05, mask_time_length=5, layerdrop=0.0,
                                           attention_dropout=0.05, hidden_dropout=0.05, feat_proj_dropout=0.05)
    model.freeze_feature_encoder()
    # The lower layers stay as trained on speech: half the memory, and enough to hear singing.
    for layer in model.wav2vec2.encoder.layers[:freeze_layers]:
        layer.requires_grad_(False)
    getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)()
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    # Adafactor keeps factored second moments only: fits next to a running app on an 8 GB card.
    opt = Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False,
                    beta1=None, weight_decay=0.01, clip_threshold=1.0)
    per_epoch = sum(1 for _ in _batches(fit, encode, batch_seconds))
    total = per_epoch * epochs
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    @torch.no_grad()
    def dev_loss():
        model.eval()
        losses = []
        for X, M, Y in _batches(dev, encode, batch_seconds):
            with torch.autocast(**autocast):
                losses.append(model(X.to(device), attention_mask=M.to(device), labels=Y.to(device)).loss.item() * len(X))
        model.train()
        return sum(losses) / len(dev)

    progress(f"{len(fit)} training pieces ({sum(len(x['audio']) for x in fit) / SR / 3600:.2f} h), {len(dev)} for "
             f"validation, {len(test_set)} held out ({len(held)} songs); dev loss {dev_loss():.3f}")
    augment = Augment(rng, fit)
    step, t0 = 0, time.time()
    for epoch in range(epochs):
        for X, M, Y in _batches(fit, encode, batch_seconds, augment, shuffle=True, rng=rng):
            with torch.autocast(**autocast):
                loss = model(X.to(device), attention_mask=M.to(device), labels=Y.to(device)).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 25 == 0:
                progress(f"step {step}/{total} loss {loss.item():.3f} ({(time.time() - t0) / step:.1f} s/step)")
        progress(f"epoch {epoch + 1}/{epochs}: dev loss {dev_loss():.3f}")
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out)
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), "utf-8")
    meta = {"language": language, "base": MMS_REPO, "projects": projects, "held_out_songs": held,
            "test_every": test_every, "freeze_layers": freeze_layers, "epochs": epochs, "lr": lr, "seed": seed, "created": time.time(),
            "hours": round(sum(len(x["audio"]) for x in fit) / SR / 3600, 2)}
    (out / "aligner.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    progress(f"saved {out}")
    return out
