"""Import GTSinger (Zhang et al., NeurIPS 2024; CC BY-NC-SA 4.0) as an annotation project.

GTSinger provides phoneme-level binary labels for six techniques. They map onto the
Utatte taxonomy as falsetto -> falsetto, vibrato -> vibrato, breathy -> breathy,
glissando -> slide (optionally mix -> mixed_voice, pharyngeal -> pharyngeal).
Only these labels are marked as reviewed, so other labels are not treated as
negatives during training.

Download (Japanese singing only, ~3.3 GB)::

    huggingface-cli download GTSinger/GTSinger --repo-type dataset --include "Japanese/*" \
        --exclude "*Paired_Speech_Group*" "*.musicxml" "*.TextGrid"
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from .. import store
from ..labels import default_labels
from ..lyrics import Language, parse_lyrics, update_token_times

log = logging.getLogger(__name__)

TECH_MAP = {"falsetto": "falsetto", "vibrato": "vibrato", "breathy": "breathy", "glissando": "slide"}
LANGUAGE_FOLDERS: dict[str, Language] = {"english": "en", "chinese": "zh", "mandarin": "zh", "japanese": "ja"}
EXTRA_MAP = {"mix": "mixed_voice", "pharyngeal": "pharyngeal"}
# GTSinger records each technique in its own folder (technique take + control take). Labels
# are only exhaustive for the folder's own technique: e.g. natural vibrato in the Breathy
# folder is not annotated, so vibrato must not count as a negative there.
FOLDER_TECHS = {
    "breathy": ["breathy"],
    "glissando": ["glissando"],
    "mixed_voice_and_falsetto": ["falsetto", "mix"],
    "pharyngeal": ["pharyngeal"],
    "vibrato": ["vibrato"],
}
EXTRA_LABELS = {
    "mixed_voice": {"id": "mixed_voice", "name": "Mixed voice", "name_ja": "ミックスボイス", "symbol": "ᵐ", "color": "#a29bfe",
                    "category": "timbre", "anchor": "span", "key": "y", "min_duration": 0.08, "merge_gap": 0.06,
                    "description": "Blend of chest and head register."},
    "pharyngeal": {"id": "pharyngeal", "name": "Pharyngeal", "name_ja": "咽頭共鳴", "symbol": "ᵖ", "color": "#fab1a0",
                   "category": "timbre", "anchor": "span", "key": "u", "min_duration": 0.08, "merge_gap": 0.06,
                   "description": "Bright, pharynx-resonant tone."},
}


def _intervals(words: list[dict], key: str, gap: float = 0.03) -> list[tuple[float, float]]:
    spans: list[list[float]] = []
    for w in words:
        flags = w.get(key)
        if not flags:
            continue
        for flag, s, e in zip(flags, w.get("ph_start", []), w.get("ph_end", [])):
            if str(flag) != "1" or e <= s:
                continue
            if spans and s - spans[-1][1] <= gap:
                spans[-1][1] = max(spans[-1][1], e)
            else:
                spans.append([s, e])
    rounded = [(round(a, 3), round(b, 3)) for a, b in spans]
    return [(a, b) for a, b in rounded if b > a]


def _lyrics(words: list[dict], language: Language = "ja") -> tuple[str, list[dict]]:
    # The corpus often divides a kanji compound across separately timed notes.
    # Decode the whole phrase before assigning its recorded boundaries.
    from bisect import bisect_left, bisect_right
    from ..lyrics.japanese import kata_to_hira

    source = [w for w in words if w.get("word") and not w["word"].startswith("<")]
    if language == "en":
        spaced = []
        for word in source:
            if spaced:
                spaced.append({"word": " ", "start_time": spaced[-1]["end_time"], "end_time": word["start_time"]})
            spaced.append(word)
        source = spaced
    text = "".join(w["word"] for w in source)
    tokens = parse_lyrics(text, language)
    boundaries = [0]
    for w in source:
        boundaries.append(boundaries[-1] + len(w["word"]))

    def time_at(offset, end):
        i = (bisect_left if end else bisect_right)(boundaries, offset) - 1
        i = max(0, min(len(source) - 1, i))
        w = source[i]
        fraction = (offset - boundaries[i]) / len(w["word"])
        return round(w["start_time"] + fraction * (w["end_time"] - w["start_time"]), 3)

    cursor = 0
    for token in tokens:
        surface = token["surface"]
        units = token["morae"]
        literal = kata_to_hira("".join(m["kana"] for m in units)) == kata_to_hira(surface)
        consumed = 0
        for i, m in enumerate(units):
            start = consumed if literal else len(surface) * i / len(units)
            consumed += len(m["kana"])
            end = consumed if literal else len(surface) * (i + 1) / len(units)
            m["start"] = time_at(cursor + start, False)
            m["end"] = time_at(cursor + end, True)
        cursor += len(surface)
    update_token_times(tokens)
    return text, tokens


@lru_cache(maxsize=192)
def _contextual_import(spans):
    words = [{"word": surface, "start_time": start, "end_time": end} for surface, start, end in spans]
    return _lyrics(words)[1]


def legacy_readings(clip: dict) -> list[dict]:
    """Render old per-word GTSinger imports with phrase context and their recorded times."""
    from copy import deepcopy
    from ..lyrics.japanese import kata_to_hira

    old = clip.get("lyrics") or []
    parts = clip.get("name", "").split("/")
    if not old or clip.get("lyrics_version") or len(parts) < 5 or parts[-4].lower() not in FOLDER_TECHS or not parts[-2].endswith("_Group"):
        return old
    if any(not t.get("surface") or t.get("corrected") or t.get("line", 0) != 0 for t in old):
        return old
    if "".join(t["surface"] for t in old) != clip.get("lyrics_text"):
        return old
    spans = []
    last = 0
    for t in old:
        a, b = t.get("start"), t.get("end")
        if a is None or b is None:
            if t.get("morae"):
                return old
            a = b = last
        spans.append((t["surface"], a, b))
        last = b
    new = deepcopy(_contextual_import(tuple(spans)))
    # Retain exact hand-adjusted internal boundaries wherever the mora sequence
    # agrees across a shared token boundary, even when the word grouping changes.
    lookup = {}
    offset = 0
    for t in old:
        lookup[offset] = t
        offset += len(t["surface"])
    offset = 0
    for t in new:
        stop = offset + len(t["surface"])
        i, units = offset, []
        while i in lookup and i < stop:
            prior = lookup[i]
            units.extend(prior["morae"])
            i += len(prior["surface"])
        if i == stop and len(units) == len(t["morae"]) and all(
            kata_to_hira(a["kana"]) == kata_to_hira(b["kana"]) for a, b in zip(units, t["morae"])
        ):
            for prior, m in zip(units, t["morae"]):
                m.update(start=prior["start"], end=prior["end"])
        offset = stop
    update_token_times(new)
    return new


def import_gtsinger(root: str | Path, project_id: str | None = None, project_name: str = "GTSinger",
                    include_extra: bool = False, singers: list[str] | None = None, limit: int | None = None,
                    progress=print) -> str:
    root = Path(root)
    files = sorted(p for p in root.rglob("*.json") if p.parent.name.endswith("_Group") and "Paired_Speech" not in p.parent.name)
    if singers:
        files = [p for p in files if any(s in p.parts for s in singers)]
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"No GTSinger annotation files under {root}")
    mapping = dict(TECH_MAP)
    labels = default_labels()
    if include_extra:
        mapping.update(EXTRA_MAP)
        labels += [EXTRA_LABELS[v] for v in EXTRA_MAP.values()]
    if project_id:
        try:
            store.get_project(project_id)
        except KeyError:
            store.create_project(project_name, labels, pid=project_id)
    else:
        project_id = store.create_project(project_name, labels)["id"]
    existing = {c["name"] for c in store.list_clips(project_id)}
    n_new = 0
    for i, jf in enumerate(files):
        wav = jf.with_suffix(".wav")
        if not wav.exists():
            continue
        rel = jf.relative_to(root).with_suffix("")
        name = "/".join(rel.parts[-5:]) if len(rel.parts) >= 5 else str(rel)
        if name in existing:
            continue
        try:
            words = json.loads(jf.read_text("utf-8"))
        except Exception as exc:
            log.warning("skip %s: %s", jf, exc)
            continue
        parts = rel.parts
        singer = parts[-5] if len(parts) >= 5 else ""
        song = parts[-3] if len(parts) >= 3 else name
        folder = parts[-4].lower() if len(parts) >= 4 else ""
        scope = FOLDER_TECHS.get(folder)
        anns, reviewed = [], []
        for key, lid in mapping.items():
            if not any(key in w for w in words):
                continue
            if scope is not None and key not in scope:
                continue
            reviewed.append(lid)
            for a, b in _intervals(words, key):
                anns.append({"id": store.new_id("a"), "label": lid, "start": a, "end": b, "source": "gtsinger"})
        language = next((LANGUAGE_FOLDERS[p.lower()] for p in reversed(jf.parts) if p.lower() in LANGUAGE_FOLDERS), "ja")
        text, tokens = _lyrics(words, language)
        clip = store.create_clip(project_id, wav, name=name, singer=singer, song=f"{singer}/{song}")
        duration = max([float(w.get("end_time", 0)) for w in words] + [0.0])
        store.update_clip(project_id, clip["id"], annotations=anns, reviewed=reviewed, lyrics_text=text, lyrics=tokens, lyrics_version=2,
                          language=language, status="in_progress", duration=duration)
        n_new += 1
        if progress and (i + 1) % 25 == 0:
            progress(f"imported {i + 1}/{len(files)}")
    if progress:
        progress(f"imported {n_new} clips into project {project_id}")
    return project_id
