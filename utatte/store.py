"""JSON-on-disk storage for annotation projects, clips, analysis sessions and models.

Layout under ``data_dir()``::

    projects/<pid>/project.json             name, label taxonomy
    projects/<pid>/clips/<cid>/clip.json    metadata, lyrics, annotations, suggestions
    projects/<pid>/clips/<cid>/audio.<ext>  original audio (browser playable)
    projects/<pid>/clips/<cid>/analysis/    cached signal analysis
    sessions/<sid>/session.json             user-facing analysis results
    models/<mid>/model.pt, model.json       trained detectors

Annotation semantics: a clip is *exhaustively* annotated for every label listed in
``reviewed`` (or all labels when ``status == "done"``) inside ``review_range``
(whole clip when null). Unreviewed labels are excluded from the training loss
instead of being treated as negatives.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from .config import data_dir
from .labels import default_labels
from .lyrics.multilingual import expand_english_words

_lock = threading.RLock()
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def new_id(prefix: str = "") -> str:
    return prefix + uuid.uuid4().hex[:10]


def _check_id(value: str) -> str:
    if not ID_RE.match(value or ""):
        raise ValueError(f"Invalid id: {value!r}")
    return value


def _read(path: Path) -> dict:
    for attempt in range(20):
        try:
            return json.loads(path.read_text("utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise RuntimeError("unreachable")


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    # On Windows the replace fails while another process has the target open for reading
    # (e.g. the server polling a training run's status), so retry briefly.
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.02 * (attempt + 1))


# ----------------------------------------------------------------------------- projects

def projects_root() -> Path:
    return data_dir() / "projects"


def project_dir(pid: str) -> Path:
    return projects_root() / _check_id(pid)


def list_projects() -> list[dict]:
    root = projects_root()
    out = []
    if root.exists():
        for p in sorted(root.iterdir()):
            f = p / "project.json"
            if f.exists():
                meta = _read(f)
                clips = list_clips(meta["id"])
                meta["n_clips"] = len(clips)
                latest = max(clips, key=lambda c: c.get("updated") or 0, default={})
                meta["resume_clip"] = latest.get("id")
                meta["n_done"] = sum(1 for c in clips if c.get("status") == "done")
                meta["annotated_seconds"] = round(sum(c.get("duration") or 0 for c in clips if c.get("status") == "done"), 1)
                out.append(meta)
    return out


def create_project(name: str, labels: list[dict] | None = None, pid: str | None = None) -> dict:
    with _lock:
        pid = _check_id(pid) if pid else new_id("p")
        meta = {"id": pid, "name": name, "created": time.time(), "labels": labels or default_labels()}
        _write(project_dir(pid) / "project.json", meta)
        return meta


def get_project(pid: str) -> dict:
    f = project_dir(pid) / "project.json"
    if not f.exists():
        raise KeyError(f"Project {pid} not found")
    return _read(f)


def update_project(pid: str, **fields) -> dict:
    with _lock:
        meta = get_project(pid)
        for k in ("name", "labels"):
            if k in fields and fields[k] is not None:
                meta[k] = fields[k]
        _write(project_dir(pid) / "project.json", meta)
        return meta


def delete_project(pid: str) -> None:
    with _lock:
        shutil.rmtree(project_dir(pid), ignore_errors=True)


# ----------------------------------------------------------------------------- clips

def clip_dir(pid: str, cid: str) -> Path:
    return project_dir(pid) / "clips" / _check_id(cid)


CLIP_SUMMARY_KEYS = ("id", "name", "singer", "song", "duration", "status", "reviewed", "updated", "n_annotations", "has_lyrics",
                     "test_set")


def list_clips(pid: str) -> list[dict]:
    root = project_dir(pid) / "clips"
    out = []
    if root.exists():
        for d in root.iterdir():
            f = d / "clip.json"
            if f.exists():
                c = _read(f)
                c["n_annotations"] = len(c.get("annotations", []))
                c["has_lyrics"] = bool(c.get("lyrics"))
                c["test_set"] = bool(c.get("test_set"))
                out.append({k: c.get(k) for k in CLIP_SUMMARY_KEYS})
    out.sort(key=lambda c: (c.get("song") or "", c.get("name") or ""))
    return out


def create_clip(pid: str, audio_file: Path, name: str, singer: str = "", song: str = "", cid: str | None = None,
                move: bool = False) -> dict:
    from .audio import BROWSER_FRIENDLY, ensure_browser_playable

    get_project(pid)
    with _lock:
        cid = _check_id(cid) if cid else new_id("c")
        d = clip_dir(pid, cid)
        d.mkdir(parents=True, exist_ok=True)
        if move and audio_file.suffix.lower() in BROWSER_FRIENDLY:
            dst = d / f"audio{audio_file.suffix.lower()}"
            shutil.move(str(audio_file), dst)
        else:
            dst = ensure_browser_playable(audio_file, d)
        now = time.time()
        clip = {
            "id": cid, "project": pid, "name": name, "singer": singer, "song": song or name, "audio": dst.name,
            "duration": None, "status": "new", "reviewed": [], "review_range": None, "annotations": [],
            "suggestions": [], "lyrics_text": "", "lyrics": [], "language": "ja", "notes": "", "created": now, "updated": now,
        }
        _write(d / "clip.json", clip)
        return clip


def get_clip(pid: str, cid: str) -> dict:
    f = clip_dir(pid, cid) / "clip.json"
    if not f.exists():
        raise KeyError(f"Clip {cid} not found")
    clip = _read(f)
    clip.setdefault("language", "ja")
    clip.setdefault("test_set", False)
    if clip.get("lyrics") and not clip.get("lyrics_version"):
        from .importers.gtsinger import legacy_readings
        clip["lyrics"] = legacy_readings(clip)
    expand_english_words(clip.get("lyrics") or [])
    return clip


EDITABLE_CLIP_FIELDS = ("name", "singer", "song", "status", "reviewed", "review_range", "annotations", "suggestions",
                        "lyrics_text", "lyrics", "language", "notes", "duration", "lyrics_version", "test_set")


class ClipConflict(Exception):
    pass


def _validate_region_ranges(clip: dict, field: str, regions: list[dict]) -> None:
    # Remember original timestamps so autosave and undo can round-trip a legacy
    # annotation after the user sets its bounds or deletes it.
    legacy = dict(clip.get("legacy_point_times", {}).get(field, {}))
    for old in clip.get(field, []):
        if old.get("id") and old["start"] == old["end"]:
            legacy[old["id"]] = old["start"]
    available = legacy.copy()
    for region in regions:
        start, end = region.get("start"), region.get("end")
        if all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in (start, end)):
            if end > start:
                continue
            if end == start and available.pop(region.get("id"), None) == start:
                continue
        raise ValueError("A technique needs a nonnegative start time and a later end time.")
    if legacy:
        clip.setdefault("legacy_point_times", {})[field] = legacy


def update_clip(pid: str, cid: str, expected: dict | None = None, **fields) -> dict:
    with _lock:
        clip = get_clip(pid, cid)
        for key, value in (expected or {}).items():
            if key in EDITABLE_CLIP_FIELDS and clip.get(key) != value and clip.get(key) != fields.get(key):
                raise ClipConflict(f"Another edit changed {key}. Reopen the clip to load the latest version.")
        for key in ("annotations", "suggestions"):
            if fields.get(key) is not None:
                _validate_region_ranges(clip, key, fields[key])
        for k in EDITABLE_CLIP_FIELDS:
            if k in fields and fields[k] is not None:
                clip[k] = fields[k]
        if "review_range" in fields and fields["review_range"] is None:
            clip["review_range"] = None
        if clip.get("lyrics"):
            clip["lyrics_version"] = 2
        clip["updated"] = time.time()
        _write(clip_dir(pid, cid) / "clip.json", clip)
        return clip


def delete_clip(pid: str, cid: str) -> None:
    with _lock:
        shutil.rmtree(clip_dir(pid, cid), ignore_errors=True)


def clip_audio_path(pid: str, cid: str) -> Path:
    clip = get_clip(pid, cid)
    return clip_dir(pid, cid) / clip["audio"]


def clip_analysis_dir(pid: str, cid: str) -> Path:
    return clip_dir(pid, cid) / "analysis"


def effective_reviewed(clip: dict, project_labels: list[dict]) -> list[str]:
    ids = [lab["id"] for lab in project_labels]
    if clip.get("status") == "done":
        return ids
    return [r for r in clip.get("reviewed", []) if r in ids]


# ----------------------------------------------------------------------------- sessions (user app)

def sessions_root() -> Path:
    return data_dir() / "sessions"


def session_dir(sid: str) -> Path:
    return sessions_root() / _check_id(sid)


def create_session(audio_file: Path, name: str, lyrics_text: str = "", language: str = "ja") -> dict:
    from .audio import ensure_browser_playable

    with _lock:
        sid = new_id("s")
        d = session_dir(sid)
        dst = ensure_browser_playable(audio_file, d)
        sess = {"id": sid, "name": name, "audio": dst.name, "lyrics_text": lyrics_text, "created": time.time(),
                "language": language, "status": "pending", "result": None, "error": None}
        _write(d / "session.json", sess)
        return sess


def get_session(sid: str) -> dict:
    f = session_dir(sid) / "session.json"
    if not f.exists():
        raise KeyError(f"Session {sid} not found")
    session = _read(f)
    session.setdefault("language", "ja")
    result = session.get("result")
    if result and expand_english_words(result.get("lyrics") or []):
        from .pipeline import attach_events
        attach_events(result["lyrics"], result["events"], {lab["id"]: lab for lab in result["labels"]})
    return session


def update_session(sid: str, **fields) -> dict:
    with _lock:
        s = get_session(sid)
        s.update(fields)
        _write(session_dir(sid) / "session.json", s)
        return s


def edit_session(sid: str, change) -> dict:
    with _lock:
        session = get_session(sid)
        change(session)
        _write(session_dir(sid) / "session.json", session)
        return session


def list_sessions() -> list[dict]:
    root = sessions_root()
    out = []
    if root.exists():
        for d in root.iterdir():
            f = d / "session.json"
            if f.exists():
                s = _read(f)
                out.append({k: s.get(k) for k in ("id", "name", "created", "status", "error")} | {"model": (s.get("result") or {}).get("model")})
    out.sort(key=lambda s: -(s.get("created") or 0))
    return out


def delete_session(sid: str) -> None:
    with _lock:
        shutil.rmtree(session_dir(sid), ignore_errors=True)


# ----------------------------------------------------------------------------- models

def models_root() -> Path:
    return data_dir() / "models"


def model_dir(mid: str) -> Path:
    return models_root() / _check_id(mid)


def list_models() -> list[dict]:
    root = models_root()
    out = []
    if root.exists():
        for d in root.iterdir():
            f = d / "model.json"
            if f.exists():
                m = _read(f)
                m["ready"] = (d / "model.pt").exists()
                out.append(m)
    out.sort(key=lambda m: -(m.get("created") or 0))
    return out


def get_model_meta(mid: str) -> dict:
    return _read(model_dir(mid) / "model.json")


def write_model_meta(mid: str, meta: dict) -> None:
    _write(model_dir(mid) / "model.json", meta)


def settings_path() -> Path:
    return data_dir() / "settings.json"


def get_settings() -> dict:
    p = settings_path()
    return _read(p) if p.exists() else {}


def update_settings(**fields) -> dict:
    with _lock:
        s = get_settings()
        s.update(fields)
        _write(settings_path(), s)
        return s
