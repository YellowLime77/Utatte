"""Score lyric alignment against reference syllable times.

References are clips whose lyric times were recorded or checked by hand: GTSinger
imports (word onsets only, internal mora times there are interpolated) and Studio
clips after a lyrics pass. The aligner re-reads the clip's lyrics text from scratch,
so reading choices are scored as well as timing.

Onsets are matched by position in the lyrics text, not by token index, so a
different word grouping or reading does not break the comparison.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .japanese import KANA_RE, kata_to_hira

Key = tuple


def _char_offsets(surface: str, morae: list[dict]) -> list[int | None]:
    """Offset of each mora's first character within ``surface`` where the spelling shows it."""
    kana = [kata_to_hira(m["kana"]) for m in morae]
    text = kata_to_hira(surface)
    out: list[int | None] = [None] * len(morae)
    if not morae:
        return out
    out[0] = 0
    if "".join(kana) == text:
        pos = 0
        for i, k in enumerate(kana):
            out[i] = pos
            pos += len(k)
        return out
    # Okurigana and kana prefixes: 強く -> つよ|く, お祭り -> お|まつ|り
    end = len(text)
    for i in range(len(morae) - 1, 0, -1):
        k = kana[i]
        if k and all(KANA_RE.match(c) for c in k) and text[:end].endswith(k) and end - len(k) > 0:
            end -= len(k)
            out[i] = end
        else:
            break
    return out


def onset_points(tokens: list[dict], starts_only: bool = False) -> dict[Key, float]:
    """Onset time per text position. ``starts_only`` keeps the first mora of each token."""
    points: dict[Key, float] = {}
    cursor: dict[int, int] = {}
    for token in tokens:
        line = token.get("line", 0)
        offset = cursor.get(line, 0)
        if token.get("inserted"):
            continue  # sung but not in the text: no text position
        cursor[line] = offset + len(token["surface"])
        morae = token.get("morae") or []
        chars = _char_offsets(token["surface"], morae)
        for i, m in enumerate(morae):
            if m.get("start") is None or not m.get("romaji"):
                continue
            if i and starts_only:
                break
            if chars[i] is not None:
                key = ("c", line, offset + chars[i])
            else:
                key = ("m", line, offset, len(token["surface"]), len(morae), i)
            points[key] = float(m["start"])
    return points


def reading_spans(tokens: list[dict]) -> dict[Key, str]:
    out, cursor = {}, {}
    for token in tokens:
        line = token.get("line", 0)
        if token.get("inserted"):
            continue
        offset = cursor.get(line, 0)
        cursor[line] = offset + len(token["surface"])
        if token.get("morae"):
            out[(line, offset, len(token["surface"]))] = kata_to_hira("".join(m["kana"] for m in token["morae"]))
    return out


def summarize(errors: list[float], n_ref: int) -> dict:
    e = np.abs(np.asarray(errors, dtype=float))
    if not len(e):
        return {"n": 0, "coverage": 0.0}
    return {
        "n": int(len(e)), "coverage": round(len(e) / max(1, n_ref), 3),
        "median_ms": round(float(np.median(e)) * 1000, 1), "mean_ms": round(float(e.mean()) * 1000, 1),
        "p90_ms": round(float(np.percentile(e, 90)) * 1000, 1),
        **{f"within_{t}ms": round(float((e <= t / 1000).mean()), 3) for t in (50, 100, 200)},
        "over_500ms": round(float((e > 0.5).mean()), 3),
    }


def grid_point(t: float, rate: float = 50.0) -> bool:
    """True for times on the current aligner's 20 ms grid, i.e. not moved by hand."""
    return abs(t * rate - round(t * rate)) < 1e-6


AlignFn = Callable[[list[dict], np.ndarray, np.ndarray | None], list[dict]]


def run(clips: list[tuple[str, dict]], align: AlignFn, starts_only: bool, log=print, details: Path | None = None) -> dict:
    """Align each ``(project id, clip)`` from its lyrics text and score it against the clip's lyric times."""
    from .. import analysis as ana, store
    from ..audio import resample
    from ..config import SR_MODEL, SR_PITCH
    from . import parse_lyrics

    errors: list[float] = []
    moved: list[float] = []
    kept: list[float] = []
    n_ref = n_moved = n_kept = 0
    readings = {"compared": 0, "differ": []}
    seconds = audio_seconds = 0.0
    rows = []
    for i, (pid, clip) in enumerate(clips):
        an = ana.analyze(store.clip_audio_path(pid, clip["id"]), store.clip_dir(pid, clip["id"]) / "analysis")
        audio24 = np.asarray(ana.load_audio_cache(store.clip_dir(pid, clip["id"]) / "analysis"), dtype=np.float32) / 32767.0
        audio16 = resample(audio24, SR_MODEL, SR_PITCH)
        tokens = parse_lyrics(clip["lyrics_text"], clip.get("language", "ja"), candidates=True)
        t0 = time.perf_counter()
        align(tokens, audio16, an.midi)
        seconds += time.perf_counter() - t0
        audio_seconds += len(audio16) / SR_PITCH
        ref = onset_points(clip["lyrics"], starts_only)
        pred = onset_points(tokens, starts_only)
        n_ref += len(ref)
        clip_err = []
        for key, t in ref.items():
            if key not in pred:
                continue
            err = pred[key] - t
            errors.append(err)
            clip_err.append((key, t, pred[key]))
            if not starts_only:
                (kept if grid_point(t) else moved).append(err)
        if not starts_only:
            n_moved += sum(1 for t in ref.values() if not grid_point(t))
            n_kept += sum(1 for t in ref.values() if grid_point(t))
            want, got = reading_spans(clip["lyrics"]), reading_spans(tokens)
            for key, reading in want.items():
                if key in got:
                    readings["compared"] += 1
                    if got[key] != reading:
                        readings["differ"].append({"text": clip["lyrics_text"].splitlines()[key[0]][key[1]:key[1] + key[2]],
                                                   "reference": reading, "aligned": got[key]})
        rows.append({"clip": clip["id"], "name": clip.get("name"), "points": [[str(k), a, b] for k, a, b in clip_err],
                     "inserted": [[t["surface"], t.get("start")] for t in tokens if t.get("inserted")],
                     "heard": [[t["surface"], t["reading"]] for t in tokens if t.get("heard")]})
        if log and (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(clips)} clips")
    result = {"clips": len(clips), "onsets": summarize(errors, n_ref),
              "speed_x_realtime": round(audio_seconds / max(seconds, 1e-9), 1)}
    if not starts_only:
        result["moved_by_hand"] = summarize(moved, n_moved)
        result["left_as_aligned"] = summarize(kept, n_kept)
        result["readings"] = {"compared": readings["compared"], "differ": readings["differ"]}
    result["inserted_syllables"] = sum(len(r["inserted"]) for r in rows)
    result["readings_from_audio"] = sum(len(r["heard"]) for r in rows)
    if details:
        details.write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    return result


def held_out_songs(pid: str, language: str = "ja") -> list[str] | None:
    """Song titles the sung aligner never saw, if it was trained on project ``pid`` (else None)."""
    from .train_aligner import sung_aligner_meta

    meta = sung_aligner_meta(language)
    if not meta or pid not in meta.get("projects", []):
        return None
    return list(meta.get("held_out_songs", []))


def sample_clips(pid: str, limit: int | None, seed: int = 0, clip_ids: list[str] | None = None,
                 songs: list[str] | None = None) -> list[tuple[str, dict]]:
    """Clips with lyrics; ``songs`` keeps only those titles (``singer/title`` or ``title``)."""
    from .. import store

    clips = [c for c in store.list_clips(pid) if c.get("has_lyrics")]
    if clip_ids:
        clips = [c for c in clips if c["id"] in clip_ids]
    if songs is not None:
        clips = [c for c in clips if (c.get("song") or "").split("/", 1)[-1] in songs]
    clips.sort(key=lambda c: c["id"])
    if limit and len(clips) > limit:
        clips = random.Random(seed).sample(clips, limit)
    full = [store.get_clip(pid, c["id"]) for c in clips]
    return [(pid, c) for c in full if (c.get("lyrics_text") or "").strip()]
