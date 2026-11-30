"""End-to-end inference: audio (+ lyrics) -> techniques attached to lyric morae."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

import numpy as np

from . import analysis as ana
from .analysis import Analysis
from .audio import resample
from .config import FRAME_RATE, SR_MODEL, SR_PITCH
from .labels import default_labels
from .lyrics import Language, iter_morae, parse_lyrics
from .rules import RULE_LABELS

log = logging.getLogger(__name__)


def analysis_payload(an: Analysis) -> dict:
    """Compact JSON for the UI: pitch contour, notes, segments, vibrato, rule events."""
    midi = [None if np.isnan(v) else round(float(v), 2) for v in an.midi]
    return {
        "duration": an.duration, "n_frames": an.n_frames, "frame_rate": FRAME_RATE, "midi": midi,
        "conf": [round(float(v), 2) for v in an.conf],
        "notes": [n.to_json() for n in an.notes], "segments": an.segments, "rule_events": an.rule_events,
        "vib_rate": [round(float(v), 2) for v in an.vib["rate"]], "vib_extent": [round(float(v), 2) for v in an.vib["extent"]],
        "spec": {"midi_lo": ana.SPEC_MIDI_LO, "midi_hi": ana.SPEC_MIDI_HI, "bins_per_semitone": ana.SPEC_BINS_PER_SEMITONE},
        "pitch_backend": an.pitch_backend,
    }


def align_lyrics(an: Analysis, lyrics_text: str, previous: list[dict] | None = None, language: Language = "ja",
                 adlibs: bool = True) -> list[dict]:
    from .lyrics.align import align_tokens

    tokens = parse_lyrics(lyrics_text, language, candidates=True)
    # Syllables the aligner inserted last time are not in the text; they are found again or not.
    previous = [t for t in previous or [] if not t.get("inserted")]
    # Reuse hand-corrected tokenization if the source text still matches. This
    # also supports projects imported with phoneme-level word boundaries.
    if previous and any(t.get("corrected") for t in previous):
        def source(items):
            return [(t["line"], t.get("language", "ja"), c) for t in items for c in t["surface"]]
        if source(tokens) == source(previous):
            tokens = [{**t, "morae": [{**m, "start": None, "end": None} for m in t["morae"]]} for t in previous]
        else:
            from difflib import SequenceMatcher

            unchanged = SequenceMatcher(None, [t["surface"] for t in previous],
                                        [t["surface"] for t in tokens], autojunk=False)
            for left, right, size in unchanged.get_matching_blocks():
                for old, new in zip(previous[left:left + size], tokens[right:right + size]):
                    if old.get("corrected") and old.get("language", "ja") == new.get("language", "ja"):
                        new.update(reading=old["reading"], corrected=True,
                                   morae=[{**m, "start": None, "end": None} for m in old["morae"]])
                        new.pop("alternative", None)
                        new.pop("alternatives", None)
    if not any(t["morae"] for t in tokens):
        return tokens
    audio24 = np.asarray(ana.load_audio_cache(an.out_dir), dtype=np.float32) / 32767.0
    audio16 = resample(audio24, SR_MODEL, SR_PITCH)
    align_tokens(tokens, audio16, an.midi, adlibs=adlibs)
    return tokens


def _between_index(morae: list, t: float) -> int:
    """Index of the syllable a between-syllables event centred at ``t`` is written next to.

    The symbol goes after the syllable the event leaves, so a breath or slide at the end of a
    lyric line stays on that line. Only an event that arrives in a syllable with no syllable
    close before it is written before that syllable.
    """
    k = -1
    for i, (_, _, m) in enumerate(morae):
        if m["start"] > t:
            break
        k = i
    if k < 0:
        return 0
    m = morae[k][2]
    in_first_half = t < m["end"] and t - m["start"] < m["end"] - t
    if in_first_half and k > 0 and m["start"] - morae[k - 1][2]["end"] <= 0.35:
        return k - 1
    return k


def attach_events(tokens: list[dict], events: list[dict], labels: dict[str, dict]) -> None:
    """Annotate each event with the morae it covers and the mora that carries its symbol.

    A technique's ``anchor`` (its placement) chooses that mora: ``start`` the one where the event
    begins, ``end`` the one where it ends, ``between`` the one it leaves (see ``_between_index``)
    and ``span`` the middle one, or the first one for a timbre state.
    """
    morae = [(ti, mi, m) for ti, mi, m in iter_morae(tokens)
             if m.get("start") is not None and m.get("end") is not None]
    for ev in events:
        ev["morae"] = []
        ev["anchor_mora"] = None
        if not morae:
            continue
        s, e = ev["start"], ev["end"]
        overlapping = [unit for unit in morae if min(e, unit[2]["end"]) > max(s, unit[2]["start"])]
        covered = [(ti, mi) for ti, mi, _ in overlapping]
        lab = labels.get(ev["label"], {})
        anchor = lab.get("anchor", "span")
        if anchor == "between":
            ti, mi, _ = morae[_between_index(morae, (s + e) / 2)]
            ev["anchor_mora"] = [ti, mi]
            ev["morae"] = [list(c) for c in covered] or [[ti, mi]]
            continue
        if anchor == "span" and lab.get("category") == "timbre":
            anchor = "start"  # a phonation state is marked where it begins
        t_ref = s if anchor == "start" else e if anchor == "end" else (s + e) / 2

        def dist(m):
            if m["start"] <= t_ref <= m["end"]:
                return 0.0
            return min(abs(t_ref - m["start"]), abs(t_ref - m["end"]))

        candidates = overlapping or morae
        best = min(candidates, key=lambda x: (dist(x[2]), x[2]["end"] == t_ref and anchor != "end"))
        if dist(best[2]) <= 0.35:
            ev["anchor_mora"] = [best[0], best[1]]
            if not covered:
                covered = [(best[0], best[1])]
        ev["morae"] = [list(c) for c in covered]


def encode_probs(probs: np.ndarray) -> str:
    return base64.b64encode(np.clip(probs * 255.0 + 0.5, 0, 255).astype(np.uint8).tobytes()).decode("ascii")


def detect(an: Analysis, tokens: list[dict], model_id: str | None, threshold_offset: dict[str, float] | None = None,
           probs_cache: Path | None = None, refresh_probs: bool = False) -> dict:
    """Run the trained model (if any) and fill unknown pitch labels with the rule detectors."""
    labels: dict[str, dict] = {lab["id"]: lab for lab in default_labels()}
    events: list[dict] = []
    model_info = None
    probs_payload = None
    covered: set[str] = set()
    if model_id:
        from . import store
        from .model.infer import get_detector

        det = get_detector(model_id)
        probs = onsets = None
        onset_cache = probs_cache.with_name(probs_cache.stem + "_onset.npy") if probs_cache is not None else None
        if probs_cache is not None and probs_cache.exists() and not refresh_probs:
            probs = np.load(probs_cache)
            if onset_cache.exists():
                onsets = np.load(onset_cache)
            shape = (len(det.label_ids), an.n_frames)
            # caches written before onset splitting lack the onset file: recompute when the model splits
            if probs.shape != shape or (det.splits and (onsets is None or onsets.shape != shape)):
                probs = onsets = None
        if probs is None:
            probs, onsets = det.probabilities(an, tokens)
            if probs_cache is not None:
                np.save(probs_cache, probs)
                np.save(onset_cache, onsets)
        for lab in det.labels:
            labels[lab["id"]] = lab
        for ev in det.events(probs, an, threshold_offset=threshold_offset, onsets=onsets):
            ev["source"] = "model"
            events.append(ev)
        covered = set(det.label_ids)
        try:
            meta = store.get_model_meta(model_id)
        except Exception:
            meta = {}
        model_info = {"id": model_id, "name": meta.get("name", model_id), "labels": det.label_ids,
                      "thresholds": det.thresholds}
        probs_payload = {"labels": det.label_ids, "frames": int(probs.shape[1]), "b64": encode_probs(probs)}
    for ev in an.rule_events:
        if ev["label"] not in covered:
            off = (threshold_offset or {}).get(ev["label"], 0.0)
            if ev.get("confidence", 1.0) >= 0.3 + off:
                events.append({**ev, "source": "rules"})
    events.sort(key=lambda e: (e["start"], e["label"]))
    attach_events(tokens, events, labels)
    used = sorted({e["label"] for e in events} | covered | set(RULE_LABELS), key=lambda l: list(labels).index(l) if l in labels else 999)
    return {"events": events, "labels": [labels[l] for l in used if l in labels], "model": model_info, "probs": probs_payload}


def run(audio_path: Path, analysis_dir: Path, lyrics_text: str, model_id: str | None, progress=None, previous=None,
        language: Language = "ja") -> dict:
    progress = progress or (lambda *_: None)
    progress(0.05, "analysing pitch and spectrum")
    an = ana.analyze(audio_path, analysis_dir)
    tokens: list[dict] = []
    if lyrics_text.strip():
        progress(0.45, "aligning lyrics")
        tokens = align_lyrics(an, lyrics_text, previous, language)
    progress(0.7, "detecting techniques")
    res = detect(an, tokens, model_id, probs_cache=analysis_dir / f"probs_{model_id}.npy" if model_id else None,
                 refresh_probs=True)
    res.update({"lyrics": tokens, "lyrics_text": lyrics_text, "language": language, "duration": an.duration})
    progress(1.0, "done")
    return res


def annotated_lyrics_text(tokens: list[dict], events: list[dict], labels: dict[str, dict]) -> str:
    """Plain-text rendering: symbols inserted before/after the mora that carries them."""
    before: dict[tuple, list[str]] = {}
    after: dict[tuple, list[str]] = {}
    for ev in events:
        if not ev.get("anchor_mora"):
            continue
        key = tuple(ev["anchor_mora"])
        lab = labels.get(ev["label"], {})
        sym = lab.get("symbol", "?")
        anchor = lab.get("anchor")
        is_before = anchor == "start" or (anchor == "span" and lab.get("category") == "timbre")
        if anchor == "between":
            unit = tokens[key[0]]["morae"][key[1]]
            if unit.get("start") is not None and unit.get("end") is not None:
                is_before = ev["start"] + ev["end"] < unit["start"] + unit["end"]
        (before if is_before else after).setdefault(key, []).append(sym)
    lines: dict[int, list[str]] = {}
    for ti, tok in enumerate(tokens):
        parts = []
        if tok.get("inserted"):
            parts.append("(" + "".join(before.get((ti, 0), [])) + tok["surface"] + "".join(after.get((ti, 0), [])) + ")")
        elif tok["morae"] and tok.get("reading") and tok["surface"] != tok["reading"]:
            # kanji: put symbols around the whole token
            pre = [s for mi in range(len(tok["morae"])) for s in before.get((ti, mi), [])]
            post = [s for mi in range(len(tok["morae"])) for s in after.get((ti, mi), [])]
            parts.append("".join(pre) + tok["surface"] + "".join(post))
        elif tok["morae"]:
            for mi, m in enumerate(tok["morae"]):
                parts.append("".join(before.get((ti, mi), [])) + m["kana"] + "".join(after.get((ti, mi), [])))
        else:
            parts.append(tok["surface"])
        lines.setdefault(tok["line"], []).append("".join(parts))
    return "\n".join("".join(v) for _, v in sorted(lines.items()))
