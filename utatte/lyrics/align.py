"""Lyrics-to-audio forced alignment with a multilingual CTC model (MMS, romanised text).

The acoustic model emits per-20 ms character posteriors; a Viterbi pass finds the
monotonic path through the romanised mora sequence. Mora boundaries are then
tightened with the pitch tracker's voicing so that the last mora of a phrase ends
when the voice stops instead of stretching into the following rest.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import numpy as np
import torch

from ..config import FRAME_RATE, SR_PITCH, device_name
from .japanese import iter_morae, update_token_times

log = logging.getLogger(__name__)

MMS_REPO = "MahmoudAshraf/mms-300m-1130-forced-aligner"
EMISSION_RATE = 50.0  # frames per second (wav2vec2 stride 320 at 16 kHz)


class CTCAligner:
    _lock = threading.Lock()

    def __init__(self, device: str | None = None, model: str | None = None):
        """``model``: a local fine-tuned copy (see ``train_aligner``) instead of the stock MMS weights."""
        from transformers import Wav2Vec2ForCTC

        self.device = torch.device(device or device_name())
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        source = str(model or MMS_REPO)
        self.model = Wav2Vec2ForCTC.from_pretrained(source, dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        self.source = source
        self.vocab = self.load_vocab(source)
        self.blank = self.vocab.get("<blank>", 0)

    @staticmethod
    def load_vocab(source: str) -> dict[str, int]:
        import json
        from pathlib import Path

        local = Path(source) / "vocab.json"
        if not local.is_file():
            from huggingface_hub import hf_hub_download

            local = hf_hub_download(MMS_REPO, "vocab.json")
        return json.loads(Path(local).read_text("utf-8"))

    @torch.no_grad()
    def emissions(self, audio16k: np.ndarray, chunk_s: float = 20.0, ctx_s: float = 1.0) -> np.ndarray:
        """Log-posteriors ``[frames, vocab]`` at 50 Hz, computed in overlapping chunks."""
        sr = SR_PITCH
        n = len(audio16k)
        chunk, ctx = int(chunk_s * sr), int(ctx_s * sr)
        total_frames = int(np.ceil(n / 320))
        out = None
        with self._lock:
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                a, b = max(0, s - ctx), min(n, e + ctx)
                x = audio16k[a:b].astype(np.float32)
                x = (x - x.mean()) / (x.std() + 1e-7)
                if len(x) < 400:
                    x = np.pad(x, (0, 400 - len(x)))
                inp = torch.from_numpy(x)[None].to(self.device, self.dtype)
                logits = self.model(inp).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
                if out is None:
                    out = np.full((total_frames, lp.shape[1]), -1e4, dtype=np.float32)
                fa, fs, fe = a // 320, s // 320, min(total_frames, int(np.ceil(e / 320)))
                seg = lp[fs - fa : fs - fa + (fe - fs)]
                out[fs : fs + len(seg)] = seg
        return out

    def encode(self, text: str) -> list[int]:
        return [self.vocab[c] for c in text if c in self.vocab and c not in ("<blank>", "<pad>")]


def ctc_viterbi(log_probs: np.ndarray, targets: list[int], blank: int = 0, entry_bonus: np.ndarray | None = None,
                bonus_mask: np.ndarray | None = None, groups: np.ndarray | None = None,
                min_frames: int = 1) -> np.ndarray:
    """Return, for each target token, the first frame index at which it is emitted.

    ``entry_bonus[t]`` (log domain) is added whenever a token flagged in ``bonus_mask``
    starts at frame ``t``; it biases syllable onsets towards sung-note onsets.

    With ``groups`` (the syllable index of each token) and ``min_frames`` > 1, every
    syllable lasts at least that many frames, from its first token to the next
    syllable's first token.
    """
    T, L = log_probs.shape[0], len(targets)
    if L == 0:
        return np.zeros(0, dtype=int)
    if groups is not None and min_frames > 1:
        return _ctc_viterbi_min_frames(log_probs, targets, blank, entry_bonus, bonus_mask, np.asarray(groups), min_frames)
    S = 2 * L + 1
    labels = np.full(S, blank, dtype=int)
    labels[1::2] = targets
    can_skip = np.zeros(S, dtype=bool)
    can_skip[3::2] = np.array(targets[1:]) != np.array(targets[:-1])
    gets_bonus = np.zeros(S, dtype=bool)
    if entry_bonus is not None:
        gets_bonus[1::2] = bonus_mask if bonus_mask is not None else True
    neg = -1e30
    dp = np.full(S, neg)
    dp[0] = log_probs[0, blank]
    dp[1] = log_probs[0, labels[1]] + (entry_bonus[0] if entry_bonus is not None and gets_bonus[1] else 0.0)
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        p1 = np.concatenate(([neg], dp[:-1]))
        p2 = np.concatenate(([neg, neg], dp[:-2]))
        p2 = np.where(can_skip, p2, neg)
        if entry_bonus is not None:
            b = np.where(gets_bonus, entry_bonus[t], 0.0)
            p1 = p1 + b
            p2 = p2 + b
        stack = np.stack([dp, p1, p2])
        choice = stack.argmax(axis=0)
        dp = stack[choice, np.arange(S)] + log_probs[t, labels]
        bp[t] = choice
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] <= neg / 2:
        raise ValueError("Audio is too short for the given lyrics")
    first = np.full(L, -1, dtype=int)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            first[(s - 1) // 2] = t
        s -= int(bp[t, s])
    # Tokens never visited (should not happen) inherit their successor's frame.
    for i in range(L - 2, -1, -1):
        if first[i] < 0:
            first[i] = first[i + 1]
    return first


def _ctc_viterbi_min_frames(log_probs, targets, blank, entry_bonus, bonus_mask, groups, D) -> np.ndarray:
    """``ctc_viterbi`` with a minimum syllable length of ``D`` frames.

    Each state carries how long its syllable has lasted (capped at ``D - 1``), and a
    syllable's first token can only be entered once the previous syllable has lasted
    ``D`` frames. Without it, a passage the acoustic model does not hear collapses:
    nothing stops several syllables landing on one frame, all next to the same
    sung-note onset, while blanks fill the rest.
    """
    T, L = log_probs.shape[0], len(targets)
    S = 2 * L + 1
    labels = np.full(S, blank, dtype=int)
    labels[1::2] = targets
    can_skip = np.zeros(S, dtype=bool)
    can_skip[3::2] = np.array(targets[1:]) != np.array(targets[:-1])
    starts = np.zeros(S, dtype=bool)
    starts[1::2] = np.concatenate(([True], groups[1:] != groups[:-1]))
    gets_bonus = np.zeros(S, dtype=bool)
    if entry_bonus is not None:
        gets_bonus[1::2] = bonus_mask if bonus_mask is not None else True
    neg = -1e30
    dp = np.full((D, S), neg)
    dp[D - 1, 0] = log_probs[0, blank]  # leading silence never delays the first syllable
    dp[0, 1] = log_probs[0, labels[1]] + (entry_bonus[0] if entry_bonus is not None and gets_bonus[1] else 0.0)
    # Back-pointer code: move * D + the previous counter (move 0 stay, 1 next state, 2 skip a blank).
    bp = np.zeros((T, D, S), dtype=np.int8)
    rows = np.arange(D)[:, None]
    for t in range(1, T):
        p1 = np.full((D, S), neg)
        p1[:, 1:] = dp[:, :-1]
        p2 = np.full((D, S), neg)
        p2[:, 2:] = dp[:, :-2]
        p2[:, ~can_skip] = neg
        if entry_bonus is not None:
            b = np.where(gets_bonus, entry_bonus[t], 0.0)
            p1 += b
            p2 += b
        # Inside a syllable (or staying put) the counter advances by one frame.
        moves = np.stack([dp, np.where(starts, neg, p1), np.where(starts, neg, p2)])  # [move, old c, S]
        move = moves.argmax(axis=0)
        inner = np.take_along_axis(moves, move[None], 0)[0]
        new = np.full((D, S), neg)
        code = np.zeros((D, S), dtype=np.int8)
        new[1:D - 1] = inner[:D - 2]
        code[1:D - 1] = move[:D - 2] * D + rows[:D - 2]
        last = inner[D - 2] >= inner[D - 1]
        new[D - 1] = np.where(last, inner[D - 2], inner[D - 1])
        code[D - 1] = np.where(last, move[D - 2] * D + D - 2, move[D - 1] * D + D - 1)
        # A new syllable starts only after the previous one has lasted D frames.
        enter_skip = p2[D - 1] > p1[D - 1]
        enter = np.where(enter_skip, p2[D - 1], p1[D - 1])
        new[0, starts] = enter[starts]
        code[0, starts] = np.where(enter_skip, 2 * D + D - 1, D + D - 1)[starts]
        dp = new + log_probs[t, labels]
        bp[t] = code
    ends = np.stack([dp[:, S - 1], dp[:, S - 2]])
    which, c = np.unravel_index(int(ends.argmax()), ends.shape)
    s = S - 1 - int(which)
    if dp[c, s] <= neg / 2:
        raise ValueError("Audio is too short for the given lyrics")
    first = np.full(L, -1, dtype=int)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            first[(s - 1) // 2] = t
        if t == 0:
            break
        move, c = divmod(int(bp[t, c, s]), D)
        s -= move
    for i in range(L - 2, -1, -1):
        if first[i] < 0:
            first[i] = first[i + 1]
    return first


@lru_cache(maxsize=2)
def _load_aligner(source: str | None) -> CTCAligner:
    return CTCAligner(model=source)


def get_aligner(language: str | None = None) -> CTCAligner:
    """The aligner fine-tuned on singing in ``language`` when one exists (``utatte
    train-aligner``), else the stock MMS model."""
    from .train_aligner import sung_aligner_dir

    if language:
        path = sung_aligner_dir(language)
        if (path / "config.json").is_file():
            try:
                return _load_aligner(str(path))
            except (OSError, ValueError) as exc:
                log.warning("Using the stock aligner. Could not load %s: %s", path, exc)
    return _load_aligner(None)


def lyrics_language(tokens: list[dict]) -> str:
    """The language most sung syllables in ``tokens`` are in."""
    counts: dict[str, int] = {}
    for token in tokens:
        if token.get("morae"):
            language = token.get("language", "ja")
            counts[language] = counts.get(language, 0) + len(token["morae"])
    return max(counts, key=counts.get) if counts else "ja"


def _onset_bonus(midi: np.ndarray, n_frames: int, weight: float = 2.5, sigma: float = 1.5) -> np.ndarray:
    """Log-domain bonus at 50 Hz around sung-note and phrase onsets."""
    from ..pitchproc import segment_notes

    notes, segments = segment_notes(midi)
    onsets = {n.start for n in notes} | {n.core_start for n in notes} | {a for a, _ in segments}
    bonus = np.zeros(n_frames)
    r = int(3 * sigma)
    k = weight * np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    for f in onsets:
        c = int(f * EMISSION_RATE / FRAME_RATE)
        a, b = max(0, c - r), min(n_frames, c + r + 1)
        if a < b:
            bonus[a:b] = np.maximum(bonus[a:b], k[a - c + r : b - c + r])
    return bonus


# Sung syllables that lyric sheets leave out (ad-libs, interjections), per language:
# (display text, romanized CTC target). One may be inserted at any word boundary.
FILLERS = {
    "ja": (("あ", "a"), ("お", "o"), ("え", "e"), ("う", "u"), ("ん", "n"), ("うぉ", "wo")),
    "en": (("ah", "a"), ("oh", "o"), ("ooh", "u"), ("yeah", "yea"), ("hey", "hei"), ("whoa", "woa")),
    "zh": (("啊", "a"), ("哦", "o"), ("呀", "ya"), ("哎", "ai"), ("嗯", "en"), ("喔", "wo")),
}
FILLER_READINGS = {"啊": "a", "哦": "ó", "呀": "ya", "哎": "āi", "嗯": "ńg", "喔": "ō"}
INSERT_COST = -6.0  # log-probability an extra syllable must win back from the audio
PHRASE_BONUS = 2.0  # cheaper after a rest, where ad-libs usually start
ALTERNATIVE_COST = -2.0  # default for a candidate reading that does not name its own cost
# An inserted syllable's first character must be emitted between GATE_BEFORE frames (20 ms)
# before and GATE_AFTER frames after a note or phrase onset: CTC fires late into a vowel.
GATE_BEFORE, GATE_AFTER = 3, 12


def _onset_gate(midi: np.ndarray, n_frames: int) -> np.ndarray:
    """Log-domain bonus where a separate extra syllable may begin: near note onsets,
    more after a rest, and -inf elsewhere."""
    from ..pitchproc import segment_notes

    notes, segments = segment_notes(midi)
    gate = np.full(n_frames, -np.inf)
    for onsets, value in (({n.start for n in notes}, 0.0), ({a for a, _ in segments}, PHRASE_BONUS)):
        for f in onsets:
            c = int(f * EMISSION_RATE / FRAME_RATE)
            a, b = max(0, c - GATE_BEFORE), min(n_frames, c + GATE_AFTER + 1)
            gate[a:b] = np.maximum(gate[a:b], value)
    return gate


def _variants(token) -> list[tuple[list[dict], float, dict | None]]:
    out = [(token["morae"], 0.0, None)]
    for alt in token.get("alternatives") or []:
        out.append((alt["morae"], float(alt.get("cost", ALTERNATIVE_COST)), alt))
    if token.get("alternative"):
        out.append((token["alternative"]["morae"], ALTERNATIVE_COST, token["alternative"]))
    return out


def _vowel(romaji: str, last: bool) -> str:
    for c in (reversed(romaji) if last else romaji):
        if c in "aiueon":
            return c
    return ""


def _slot_fillers(prev, nxt) -> list[tuple[str, str, str]]:
    """Fillers allowed between two sung tokens: ``(display, romaji, language)``.

    A filler that repeats the vowel before it would just be a melisma of that
    syllable, and one that matches the next onset could steal it, so neither is offered.
    """
    language = (nxt or prev).get("language") or "ja"
    before = _vowel(prev["morae"][-1]["romaji"], True) if prev else ""
    after = nxt["morae"][0]["romaji"][:1] if nxt else ""
    return [(text, rom, language) for text, rom in FILLERS.get(language, ())
            if rom[0] != before and _vowel(rom, False) != before and rom[-1] != after]


def _words_with_candidates(tokens) -> list[list[int]]:
    """Indices of the words that have candidate readings, grouped by spelling."""
    import unicodedata

    groups: dict[tuple, list[int]] = {}
    for ti, token in enumerate(tokens):
        if token["morae"] and token.get("surface") and len(_variants(token)) > 1:
            key = (token.get("language", "ja"), unicodedata.normalize("NFKC", token["surface"]))
            groups.setdefault(key, []).append(ti)
    return list(groups.values())


def _max_marginals(pred, weight, symbols, gated_idx, gate, emissions, finals, track, alpha) -> np.ndarray:
    """Best complete-path score through each ``track`` state, from forward scores ``alpha``.

    Runs the lattice of ``_choose_readings`` backwards. A path that uses one reading of
    a word passes through that reading's last character, so the result scores every
    reading of every occurrence with all other choices left free.
    """
    n = len(symbols)
    gated_mask = np.zeros(n, dtype=bool)
    gated_mask[gated_idx] = True
    src, dst, w, g = [], [], [], []
    for r in range(pred.shape[0]):
        ks = np.flatnonzero(np.isfinite(weight[r]))
        src.append(pred[r, ks])
        dst.append(ks)
        w.append(weight[r, ks])
        g.append(gated_mask[ks] & (r > 0))
    src, dst, w, g = (np.concatenate(x) for x in (src, dst, w, g))
    order = np.argsort(src, kind="stable")
    src, dst, w, g = src[order], dst[order], w[order], g[order]
    counts = np.bincount(src, minlength=n)
    slot = np.arange(len(src)) - np.repeat(np.cumsum(counts) - counts, counts)
    out_dst = np.zeros((counts.max(), n), dtype=int)
    out_w = np.full((counts.max(), n), -np.inf)
    out_g = np.zeros((counts.max(), n), dtype=bool)
    out_dst[slot, src], out_w[slot, src], out_g[slot, src] = dst, w, g
    use_gate = gate is not None and out_g.any()
    beta = np.full(n, -np.inf)
    beta[finals] = 0.0
    best = alpha[-1] + beta[track]
    for i in range(len(emissions) - 2, -1, -1):
        cand = out_w + (emissions[i + 1][symbols] + beta)[out_dst]
        if use_gate:
            cand = np.where(out_g, cand + gate[i + 1], cand)
        beta = cand.max(axis=0)
        np.maximum(best, alpha[i] + beta[track], out=best)
    return best


# Non-blank posterior mass per character, around a word, below which the acoustic model
# is taken not to hear it (falsetto, band-limited effects): its reading is then not
# judged from the audio. Without this the shorter reading wins there, because every
# character the model does not hear costs about as much as a mismatch.
HEARD_MIN = 0.3
HEARD_MARGIN = 5  # frames either side of the span the best path gives the word


# A word a singer repeats is almost always sung the same way, so the song shares one
# reading: the audio evidence of every occurrence is pooled against the reading's cost
# once. An occurrence still keeps another reading when its own evidence beats that cost.
def _song_readings(tokens, groups, through: dict[tuple, float], heard: dict[int, bool] | None = None) -> dict[int, int]:
    """Variant index per word with candidates, from ``through[(ti, variant)]`` (see ``_max_marginals``).

    Where ``heard[ti]`` is false that occurrence abstains: all its readings get equal evidence.
    """
    decisions = {}
    for occurrences in groups:
        per = []
        for ti in occurrences:
            token, options = tokens[ti], {}
            for index, (_, cost, alt) in enumerate(_variants(token)):
                if (ti, index) not in through or not np.isfinite(through[(ti, index)]):
                    continue
                reading = alt["reading"] if alt else token["reading"]
                evidence = through[(ti, index)] - cost if heard is None or heard.get(ti, True) else 0.0
                if reading not in options or evidence > options[reading][0]:
                    options[reading] = (evidence, cost, index)
            per.append((ti, options))
        common = [r for r in per[0][1] if all(r in options for _, options in per)]
        if len(common) < 2:
            continue
        total = {r: float(np.median([o[r][1] for _, o in per])) + sum(o[r][0] for _, o in per) for r in common}
        song = max(common, key=total.__getitem__)
        for ti, options in per:
            default = tokens[ti]["reading"]

            def cost(r, options=options, default=default):
                if song == default:
                    return options[r][1]
                return 0.0 if r == song else options[song][1] if r == default else options[r][1]

            decisions[ti] = options[max(options, key=lambda r: options[r][0] + cost(r))][2]
    return decisions


def _heard(tokens, groups, words: np.ndarray, emissions: np.ndarray, aligner) -> dict[int, bool]:
    """Whether the acoustic model hears anything where each word with candidates was placed."""
    speech = 1.0 - np.exp(emissions[:, aligner.blank])
    out = {}
    for ti in (ti for g in groups for ti in g):
        frames = np.flatnonzero(words == ti)
        chars = len(aligner.encode("".join(m["romaji"] for m in tokens[ti]["morae"])))
        if not frames.size or not chars:
            out[ti] = False
            continue
        a, b = max(0, frames[0] - HEARD_MARGIN), frames[-1] + HEARD_MARGIN + 1
        out[ti] = float(speech[a:b].sum()) >= HEARD_MIN * chars
    return out


def _choose_readings(tokens, emissions, aligner, gate: np.ndarray | None = None) -> list[tuple[int, dict]]:
    """Choose each word's reading, and any extra sung syllables, on one shared CTC lattice.

    A word branches into its candidate readings and rejoins at the next word. With a
    ``gate`` (see ``_onset_gate``), every word boundary also offers an optional filler
    syllable that can only start where the gate is finite. Silence, repeated
    characters and skips follow the same CTC rules as alignment.

    A word that occurs more than once gets one reading for the whole song (see
    ``_song_readings``): one clearly heard 的 dí makes the quieter ones dí too.

    Applies the chosen readings in place and returns ``(token index, filler token)``
    for each inserted syllable, the filler to go before that token.
    """
    symbols = [aligner.blank]
    predecessors = [[0]]
    costs = [[0.0]]
    choices = [None]
    gated: list[int] = []
    ends = [(0, None)]
    exits: dict[tuple, int] = {}  # (ti, variant) -> state of the variant's last character
    word_of = [-1]  # token index each state spells, -1 for silence and fillers

    def state(symbol, incoming, owner=None, entry_cost=0.0, word=-1):
        k = len(symbols)
        symbols.append(symbol)
        predecessors.append([k, *incoming])
        costs.append([0.0, *([entry_cost] * len(incoming))])
        choices.append(owner)
        word_of.append(word)
        return k

    def branch(options, owner_of, optional):
        nonlocal ends
        next_ends = list(ends) if optional else []
        for index, (morae, cost) in enumerate(options):
            ids = aligner.encode("".join(m["romaji"] for m in morae))
            if not ids:
                continue
            prev = ends
            word = -1 if optional else owner_of(index)[1]
            for j, symbol in enumerate(ids):
                incoming = [blank for blank, _ in prev]
                incoming += [char for _, char in prev if char is not None and symbols[char] != symbol]
                char = state(symbol, incoming, owner_of(index), cost if j == 0 else 0.0, word)
                if optional and j == 0:
                    gated.append(char)
                blank = state(aligner.blank, [char], word=word)
                prev = [(blank, char)]
            if not optional:
                exits[owner_of(index)[1:]] = prev[0][1]
            next_ends.extend(prev)
        if next_ends:
            ends = next_ends

    sung = [ti for ti, token in enumerate(tokens) if token["morae"]]
    slots: dict[int, list] = {}
    if gate is not None:
        for n, ti in enumerate(sung + [len(tokens)]):
            prev = tokens[sung[n - 1]] if n else None
            nxt = tokens[ti] if ti < len(tokens) else None
            slots[ti] = _slot_fillers(prev, nxt)
    for ti, token in enumerate([*tokens, None]):
        if slots.get(ti):
            branch([([{"romaji": rom}], INSERT_COST) for _, rom, _ in slots[ti]],
                   lambda i, ti=ti: ("slot", ti, i), True)
        if token is not None and token["morae"]:
            branch([(morae, cost) for morae, cost, _ in _variants(token)], lambda i, ti=ti: ("token", ti, i), False)
    n = len(symbols)
    degree = max(map(len, predecessors))
    pred = np.zeros((degree, n), dtype=int)
    weight = np.full((degree, n), -np.inf)
    for k, incoming in enumerate(predecessors):
        pred[:len(incoming), k] = incoming
        weight[:len(incoming), k] = costs[k]
    symbols = np.asarray(symbols, dtype=int)
    gated_idx = np.asarray(gated, dtype=int)
    groups = _words_with_candidates(tokens)
    tracked = sorted(exits[key] for key in exits if len(_variants(tokens[key[0]])) > 1)
    track = np.asarray(tracked, dtype=int)
    alpha = np.empty((len(emissions), len(track))) if track.size else None
    dp = np.full(n, -np.inf)
    dp[0] = 0
    columns = np.arange(n)
    history = np.empty((len(emissions), n), dtype=np.uint8)
    for i, frame in enumerate(emissions):
        scores = dp[pred] + weight
        if gated_idx.size:
            scores[1:, gated_idx] += gate[i]
        best = scores.argmax(axis=0)
        history[i] = best
        dp = scores[best, columns] + frame[symbols]
        if alpha is not None:
            alpha[i] = dp[track]
    finals = sorted({k for pair in ends for k in pair if k is not None})
    last = max(finals, key=dp.__getitem__)
    picked = set()
    if np.isfinite(dp[last]):
        path = np.empty(len(emissions), dtype=int)
        for t in range(len(emissions) - 1, -1, -1):
            path[t] = last
            if choices[last]:
                picked.add(choices[last])
            last = pred[history[t, last], last]
        if alpha is not None:
            best_through = _max_marginals(pred, weight, symbols, gated_idx, gate, emissions, finals, track, alpha)
            column = {k: c for c, k in enumerate(tracked)}
            through = {key: float(best_through[column[k]]) for key, k in exits.items() if k in column}
            heard = _heard(tokens, groups, np.asarray(word_of)[path], emissions, aligner)
            for ti, index in _song_readings(tokens, groups, through, heard).items():
                picked = {p for p in picked if p[:2] != ("token", ti)} | {("token", ti, index)}
    inserted = []
    for kind, ti, index in sorted(picked):
        if kind == "slot":
            text, rom, language = slots[ti][index]
            reading = FILLER_READINGS.get(text, text) if language == "zh" else text
            inserted.append((ti, {"surface": text, "reading": reading, "language": language, "inserted": True,
                                  "morae": [{"kana": reading, "romaji": rom, "start": None, "end": None}]}))
        elif index:
            morae, _, alt = _variants(tokens[ti])[index]
            tokens[ti].update(reading=alt["reading"], morae=morae, heard=True)
    for token in tokens:
        token.pop("alternative", None)
        token.pop("alternatives", None)
    return inserted


def _insert_fillers(tokens: list[dict], inserted: list[tuple[int, dict]]) -> None:
    """Put each filler before its token (or at the end) on the line of the next sung word."""
    for ti, filler in sorted(inserted, key=lambda x: x[0], reverse=True):
        nxt = next((t for t in tokens[ti:] if t["morae"]), None)
        prev = next((t for t in reversed(tokens[:ti]) if t["morae"]), None)
        filler["line"] = (nxt or prev or {}).get("line", 0)
        tokens.insert(ti, filler)


def _settle_filler_lines(tokens: list[dict]) -> None:
    """A filler between two lines belongs to the one it is sung closer to."""
    for i, token in enumerate(tokens):
        if not token.get("inserted") or token.get("start") is None:
            continue
        prev = next((t for t in reversed(tokens[:i]) if t["morae"] and not t.get("inserted")), None)
        nxt = next((t for t in tokens[i + 1:] if t["morae"] and not t.get("inserted")), None)
        if prev and nxt and prev["line"] != nxt["line"] and prev.get("end") is not None and nxt.get("start") is not None:
            token["line"] = prev["line"] if token["start"] - prev["end"] < nxt["start"] - token["end"] else nxt["line"]
    # Keep the list in line order: a filler moved to the previous line follows that line's tokens.
    order = sorted(range(len(tokens)), key=lambda i: (tokens[i]["line"], i))
    tokens[:] = [tokens[i] for i in order]


# Qwen3-ForcedAligner places syllable onsets more precisely than the CTC model
# (GTSinger word onsets: median error 32 vs 52 ms) but loses its place more often
# (20% vs 14% off by over half a second). Its onset replaces the CTC one only where
# the two agree to within this many seconds; 0 turns the refinement off.
QWEN_AGREE = 0.10
QWEN_CHUNK_S = 30.0  # audio per Qwen pass; longer recordings are cut at word boundaries
QWEN_MIN_GAP = 0.06  # seconds a refined onset keeps from its neighbours, as MIN_MORA_FRAMES for CTC


def _qwen_units(tokens) -> tuple[list[str], list[int]]:
    """Text units for Qwen3-ForcedAligner and the mora index each one starts."""
    from .japanese import kata_to_hira

    units, starts = [], []
    k = 0
    for token in tokens:
        morae = token["morae"]
        if not morae:
            continue
        language = token.get("language", "ja")
        if language == "zh" or language == "en" or not token.get("reading"):
            # Whole words (English) and Han characters (Mandarin) are the units it was trained on.
            text = token["surface"] if language == "zh" else token.get("reading") or token["surface"]
            units.append("".join(c for c in text if c.isalnum() or c == "'") or text)
            starts.append(k)
        else:
            for i, m in enumerate(morae):
                units.append(kata_to_hira(m["kana"]))
                starts.append(k + i)
        k += len(morae)
    return units, starts


def _qwen_onsets(tokens, audio16k: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Qwen3 onset per mora (NaN where it gives none), run on chunks of at most ``QWEN_CHUNK_S``."""
    from .qwen_align import get_qwen_aligner

    units, unit_mora = _qwen_units(tokens)
    out = np.full(len(starts), np.nan)
    if not units:
        return out
    duration = len(audio16k) / SR_PITCH
    model = get_qwen_aligner()
    word_start, k = set(), 0
    for token in tokens:
        if token["morae"]:
            word_start.add(k)
            k += len(token["morae"])
    i = 0
    while i < len(units):
        # Grow the chunk while its audio (from the CTC onsets, with 1 s margins) stays short enough.
        t0 = max(0.0, starts[unit_mora[i]] - 1.0)
        j = i + 1
        while j < len(units) and starts[unit_mora[j]] + 1.0 - t0 <= QWEN_CHUNK_S:
            j += 1
        if j < len(units):
            # Cut before a word, at the widest pause in the last third of the chunk.
            word_starts = [u for u in range(i + 1, j) if unit_mora[u] in word_start]
            tail = [u for u in word_starts if u >= i + (j - i) * 2 // 3] or word_starts
            if tail:
                j = max(tail, key=lambda u: starts[unit_mora[u]] - starts[unit_mora[u - 1]])
        t1 = min(duration, starts[unit_mora[j]] + 0.2) if j < len(units) else duration
        a, b = int(t0 * SR_PITCH), int(t1 * SR_PITCH)
        if b - a >= SR_PITCH // 2:
            times = model.unit_times(audio16k[a:b], units[i:j])
            for u, (s, _) in zip(range(i, j), times):
                out[unit_mora[u]] = t0 + float(s)
        i = j
    return out


def refine_onsets(tokens, audio16k: np.ndarray, starts: np.ndarray, agree: float | None = None) -> np.ndarray:
    """Replace CTC onsets with Qwen3's where both models agree, keeping the order of syllables."""
    agree = QWEN_AGREE if agree is None else agree
    if agree <= 0 or not len(starts):
        return starts
    try:
        qwen = _qwen_onsets(tokens, audio16k, starts)
    except Exception as exc:  # an optional refinement must never block alignment
        log.warning("Qwen3 onset refinement skipped: %s", exc)
        return starts
    new = starts.copy()
    for k, q in enumerate(qwen):
        if np.isnan(q) or abs(q - starts[k]) >= agree:
            continue
        lo = new[k - 1] + QWEN_MIN_GAP if k else 0.0
        hi = starts[k + 1] - QWEN_MIN_GAP if k + 1 < len(starts) else len(audio16k) / SR_PITCH
        if lo <= q <= hi:
            new[k] = q
    return new


# Shortest sung syllable, in 20 ms CTC frames (see ``_ctc_viterbi_min_frames``). 60 ms is
# below any sung mora; on GTSinger it changed word onsets by under half a point either way.
MIN_MORA_FRAMES = 3
REST_GAP = 0.2  # seconds without pitch that end a sung syllable
END_PAD = 0.05  # a syllable ends this long after its last voiced frame (release, consonant)
UNVOICED_MAX = 0.3  # length of a syllable with no voiced frame at all


def sung_end(midi: np.ndarray, start: float, limit: float) -> float:
    """Where a syllable starting at ``start`` stops sounding, at most ``limit`` (the next onset).

    It ends with its own voiced stretch: from the first voiced frame after its onset up to
    the first pause of ``REST_GAP`` or more. Shorter dropouts of the pitch tracker are
    bridged. Anything pitched later in a rest (a breath, reverb, leftover backing vocals in
    a separated stem) is not part of it. Ending at the last voiced frame before the next
    onset instead let a syllable run on through the whole rest.
    """
    a, b = int(start * FRAME_RATE), min(len(midi), int(limit * FRAME_RATE))
    frames = np.flatnonzero(~np.isnan(midi[a:b]))
    if not frames.size:
        return min(limit, start + UNVOICED_MAX)
    pauses = np.flatnonzero(np.diff(frames) > REST_GAP * FRAME_RATE)
    last = frames[pauses[0]] if pauses.size else frames[-1]
    return min(limit, (a + int(last) + 1) / FRAME_RATE + END_PAD)


def align_tokens(tokens: list[dict], audio16k: np.ndarray, midi: np.ndarray | None = None,
                 aligner: CTCAligner | None = None, qwen_agree: float | None = None,
                 adlibs: bool = True) -> list[dict]:
    """Fill ``start``/``end`` (seconds) of every mora in ``tokens`` in place and return them.

    When the pitch contour is given, each mora's vowel is nudged towards sung-note
    onsets: in singing, a new syllable almost always coincides with a new note or a
    re-attack, which the speech-trained acoustic model alone does not know.
    """
    aligner = aligner or get_aligner(lyrics_language(tokens))
    lp = None
    use_gate = adlibs and midi is not None and any(t["morae"] for t in tokens)
    if use_gate or any(token.get("alternative") or token.get("alternatives") for token in tokens):
        lp = aligner.emissions(audio16k)
        gate = _onset_gate(midi, lp.shape[0]) if use_gate else None
        _insert_fillers(tokens, _choose_readings(tokens, lp, aligner, gate))
    morae = list(iter_morae(tokens))
    ids: list[int] = []
    owner: list[int] = []
    vowel_onset: list[bool] = []
    for k, (_, _, m) in enumerate(morae):
        enc = aligner.encode(m["romaji"])
        rom = [c for c in m["romaji"] if c in aligner.vocab]
        first_v = next((i for i, c in enumerate(rom) if c in "aiueo"), 0 if rom else None)
        ids += enc
        owner += [k] * len(enc)
        vowel_onset += [i == first_v for i in range(len(enc))]
    if not ids:
        return tokens
    if lp is None:
        lp = aligner.emissions(audio16k)
    bonus = _onset_bonus(midi, lp.shape[0]) if midi is not None else None
    first = ctc_viterbi(lp, ids, aligner.blank, entry_bonus=bonus, bonus_mask=np.array(vowel_onset),
                        groups=np.array(owner), min_frames=MIN_MORA_FRAMES)
    starts = np.full(len(morae), np.nan)
    for tok_i, k in enumerate(owner):
        if np.isnan(starts[k]):
            starts[k] = first[tok_i] / EMISSION_RATE
    # Morae without encodable characters take the next mora's start.
    for k in range(len(morae) - 2, -1, -1):
        if np.isnan(starts[k]):
            starts[k] = starts[k + 1]
    if np.isnan(starts[-1]):
        starts[-1] = len(audio16k) / SR_PITCH
    starts = refine_onsets(tokens, audio16k, starts, qwen_agree)
    duration = len(audio16k) / SR_PITCH
    for k, (_, _, m) in enumerate(morae):
        s = float(starts[k])
        e = float(starts[k + 1]) if k + 1 < len(morae) else duration
        if midi is not None:
            e = sung_end(midi, s, e)
        m["start"] = round(s, 3)
        m["end"] = round(max(e, s + 0.02), 3)
    update_token_times(tokens)
    _settle_filler_lines(tokens)
    return tokens
