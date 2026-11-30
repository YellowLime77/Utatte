"""HTTP API + static web UI."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__, analysis as ana, pipeline, store
from ..config import REPO_ROOT, device_name
from ..lyrics import Language, correct_reading, parse_lyrics
from ..labels import default_labels
from .jobs import jobs

log = logging.getLogger(__name__)
app = FastAPI(title="Utatte", version=__version__)
WEB_DIST = REPO_ROOT / "web" / "dist"
ACTIVE_TRAINING = ("preparing", "training", "evaluating")


@app.exception_handler(KeyError)
async def not_found(_: Request, exc: KeyError):
    return JSONResponse(status_code=404, content={"detail": str(exc).strip("'")})


@app.exception_handler(ValueError)
async def bad_request(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ----------------------------------------------------------------------------- misc

@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "device": device_name()}


@app.get("/api/labels/default")
def labels_default():
    return default_labels()


@app.get("/api/settings")
def get_settings():
    return store.get_settings()


class SettingsIn(BaseModel):
    default_model: str | None = None


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    return store.update_settings(**body.model_dump())


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "job not found")
    return job.to_json()


async def _save_upload(upload: UploadFile, tmpdir: Path) -> Path:
    name = Path(upload.filename or "audio.wav").name
    dst = tmpdir / name
    with open(dst, "wb") as fh:
        while chunk := await upload.read(1 << 20):
            fh.write(chunk)
    return dst


def _spectrogram_response(adir: Path) -> Response:
    path = adir / "spec.npy"
    if not path.exists():
        raise HTTPException(409, "analysis not ready")
    spec = np.load(path)
    return Response(content=np.ascontiguousarray(spec).tobytes(), media_type="application/octet-stream",
                    headers={"X-Bins": str(spec.shape[0]), "X-Frames": str(spec.shape[1]), "Cache-Control": "no-cache"})


def _analysis_ready(adir: Path) -> bool:
    meta = adir / "analysis.json"
    if not meta.exists():
        return False
    try:
        return json.loads(meta.read_text("utf-8")).get("version") == ana.ANALYSIS_VERSION
    except Exception:
        return False


# ----------------------------------------------------------------------------- projects

class ProjectIn(BaseModel):
    name: str
    labels: list[dict] | None = None


@app.get("/api/projects")
def projects():
    return store.list_projects()


@app.post("/api/projects")
def create_project(body: ProjectIn):
    return store.create_project(body.name.strip() or "Untitled", body.labels)


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    meta = store.get_project(pid)
    meta["clips"] = store.list_clips(pid)
    return meta


class ProjectUpdate(BaseModel):
    name: str | None = None
    labels: list[dict] | None = None


@app.put("/api/projects/{pid}")
def update_project(pid: str, body: ProjectUpdate):
    if body.labels is not None:
        ids = [lab.get("id") for lab in body.labels]
        if len(set(ids)) != len(ids) or not all(isinstance(i, str) and store.ID_RE.match(i) for i in ids):
            raise HTTPException(400, "label ids must be unique and contain only letters, digits, _ or -")
    return store.update_project(pid, name=body.name, labels=body.labels)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    store.delete_project(pid)
    return {"ok": True}


# ----------------------------------------------------------------------------- clips

def _queue_clip_analysis(pid: str, cid: str):
    def work(progress):
        progress(0.1, "analysing")
        an = ana.analyze(store.clip_audio_path(pid, cid), store.clip_analysis_dir(pid, cid))
        store.update_clip(pid, cid, duration=round(an.duration, 3))
        return {"duration": an.duration}

    return jobs.submit("analysis", work, {"project": pid, "clip": cid})


@app.post("/api/projects/{pid}/clips")
async def upload_clips(pid: str, files: list[UploadFile] = File(...), singer: str = Form(""), song: str = Form("")):
    store.get_project(pid)
    out = []
    tmpdir = Path(tempfile.mkdtemp(prefix="utatte_"))
    try:
        for f in files:
            src = await _save_upload(f, tmpdir)
            clip = store.create_clip(pid, src, name=Path(f.filename or "clip").stem, singer=singer, song=song)
            job = _queue_clip_analysis(pid, clip["id"])
            clip["job"] = job.id
            out.append(clip)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return out


@app.get("/api/projects/{pid}/clips/{cid}")
def get_clip(pid: str, cid: str):
    clip = store.get_clip(pid, cid)
    adir = store.clip_analysis_dir(pid, cid)
    clip["analysis_ready"] = _analysis_ready(adir)
    if not clip["analysis_ready"]:
        job = jobs.find("analysis", project=pid, clip=cid)
        if job is None or job.status in ("failed", "done"):
            job = _queue_clip_analysis(pid, cid)
        clip["analysis_job"] = job.to_json()
    return clip


class ClipUpdate(BaseModel):
    language: Language | None = None
    expected: dict | None = None
    name: str | None = None
    singer: str | None = None
    song: str | None = None
    status: str | None = None
    reviewed: list[str] | None = None
    review_range: list[float] | None = None
    clear_review_range: bool = False
    annotations: list[dict] | None = None
    suggestions: list[dict] | None = None
    lyrics_text: str | None = None
    lyrics: list[dict] | None = None
    notes: str | None = None
    test_set: bool | None = None


@app.put("/api/projects/{pid}/clips/{cid}")
def update_clip(pid: str, cid: str, body: ClipUpdate):
    fields = body.model_dump(exclude={"clear_review_range"})
    if body.status is not None and body.status not in ("new", "in_progress", "done"):
        raise HTTPException(400, "invalid status")
    if body.clear_review_range:
        fields["review_range"] = None
    elif body.review_range is None:
        fields.pop("review_range")
    try:
        return store.update_clip(pid, cid, **fields)
    except store.ClipConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.delete("/api/projects/{pid}/clips/{cid}")
def delete_clip(pid: str, cid: str):
    store.delete_clip(pid, cid)
    return {"ok": True}


@app.get("/api/projects/{pid}/clips/{cid}/audio")
def clip_audio(pid: str, cid: str):
    return FileResponse(store.clip_audio_path(pid, cid))


@app.get("/api/projects/{pid}/clips/{cid}/analysis")
def clip_analysis(pid: str, cid: str):
    adir = store.clip_analysis_dir(pid, cid)
    if not _analysis_ready(adir):
        raise HTTPException(409, "analysis not ready")
    return pipeline.analysis_payload(ana.load(adir))


@app.get("/api/projects/{pid}/clips/{cid}/spectrogram")
def clip_spectrogram(pid: str, cid: str):
    return _spectrogram_response(store.clip_analysis_dir(pid, cid))


class ReadingIn(BaseModel):
    token: dict
    reading: str


class LyricTextIn(BaseModel):
    text: str
    language: Language


@app.post("/api/lyrics/parse")
def preview_lyrics(body: LyricTextIn):
    return parse_lyrics(body.text, body.language)


@app.post("/api/lyrics/reading")
def preview_reading(body: ReadingIn):
    return correct_reading(body.token, body.reading)


class AlignIn(BaseModel):
    lyrics_text: str
    language: Language | None = None
    adlibs: bool = True  # also detect sung syllables the text leaves out


@app.post("/api/projects/{pid}/clips/{cid}/align")
def clip_align(pid: str, cid: str, body: AlignIn):
    clip = store.get_clip(pid, cid)
    language = body.language or clip["language"]

    def work(progress):
        progress(0.1, "analysing")
        an = ana.analyze(store.clip_audio_path(pid, cid), store.clip_analysis_dir(pid, cid))
        progress(0.4, "aligning lyrics")
        tokens = pipeline.align_lyrics(an, body.lyrics_text, clip.get("lyrics"), language, adlibs=body.adlibs)
        store.update_clip(pid, cid, lyrics_text=body.lyrics_text, lyrics=tokens, language=language,
                          expected={k: clip[k] for k in ("language", "lyrics_text", "lyrics")})
        return {"lyrics": tokens}

    return jobs.submit("align", work, {"project": pid, "clip": cid}).to_json()


class SuggestIn(BaseModel):
    model_id: str | None = None  # None -> rule detectors
    labels: list[str] | None = None


@app.post("/api/projects/{pid}/clips/{cid}/suggest")
def clip_suggest(pid: str, cid: str, body: SuggestIn):
    clip = store.get_clip(pid, cid)

    def work(progress):
        progress(0.1, "analysing")
        an = ana.analyze(store.clip_audio_path(pid, cid), store.clip_analysis_dir(pid, cid))
        progress(0.5, "detecting")
        if body.model_id:
            res = pipeline.detect(an, clip.get("lyrics") or [], body.model_id)
            evs = [e for e in res["events"] if e["source"] == "model"]
        else:
            evs = [dict(e, source="rules") for e in an.rule_events]
        if body.labels:
            evs = [e for e in evs if e["label"] in body.labels]
        sugg = [{"id": store.new_id("s"), "label": e["label"], "start": e["start"], "end": e["end"],
                 "confidence": e.get("confidence"), "source": e.get("source", "model")} for e in evs]
        store.update_clip(pid, cid, suggestions=sugg)
        return {"suggestions": sugg}

    return jobs.submit("suggest", work, {"project": pid, "clip": cid}).to_json()


class GTSingerIn(BaseModel):
    root: str
    include_extra: bool = False


@app.post("/api/projects/import-gtsinger")
def import_gtsinger(body: GTSingerIn):
    from ..importers.gtsinger import import_gtsinger as run_import

    root = Path(body.root)
    if not root.exists():
        raise HTTPException(400, f"folder not found: {root}")

    def work(progress):
        pid = run_import(root, project_name=f"GTSinger ({root.name})", include_extra=body.include_extra,
                         progress=lambda m: progress(0.5, m))
        return {"project": pid}

    return jobs.submit("import", work).to_json()


# ----------------------------------------------------------------------------- models

def _model_view(meta: dict) -> dict:
    m = dict(meta)
    if m.get("status") in ACTIVE_TRAINING and not jobs.training_running(m["id"]):
        # Not started by this server: trust a recent heartbeat (CLI runs), otherwise the
        # process is gone (crash or restart) without writing a final status.
        stale = time.time() - (m.get("heartbeat") or m.get("created") or 0) > 1800
        if stale:
            m["status"] = "interrupted"
    return m


@app.get("/api/models")
def models():
    return [_model_view(m) for m in store.list_models()]


@app.get("/api/models/{mid}")
def model_detail(mid: str):
    meta = store.get_model_meta(mid)
    meta["ready"] = (store.model_dir(mid) / "model.pt").exists()
    out = _model_view(meta)
    log_path = store.model_dir(mid) / "stdout.log"
    out["log_tail"] = log_path.read_text("utf-8", errors="ignore")[-6000:] if log_path.exists() else ""
    hist = store.model_dir(mid) / "train_log.jsonl"
    out["history"] = [json.loads(l) for l in hist.read_text("utf-8").splitlines() if l.strip()] if hist.exists() else []
    return out


class TrainIn(BaseModel):
    projects: list[str]
    labels: list[str] | None = None
    name: str = ""
    ssl: str = "mert-95m"
    epochs: int = 60
    batch_size: int = 8
    val_fraction: float = 0.2
    test_fraction: float = 0.2
    split_by: str = "auto"
    init_from: str | None = None
    ssl_finetune_layers: int = 0


@app.post("/api/models/train")
def start_training(body: TrainIn):
    if not body.projects:
        raise HTTPException(400, "select at least one project")
    for pid in body.projects:
        store.get_project(pid)
    if any(jobs.training_running(m["id"]) or _model_view(m)["status"] in ACTIVE_TRAINING for m in store.list_models()):
        raise HTTPException(409, "a training run is already in progress")
    mid = store.new_id("m")
    args = []
    for pid in body.projects:
        args += ["--project", pid]
    if body.labels:
        args += ["--labels", ",".join(body.labels)]
    args += ["--name", body.name or f"model {time.strftime('%Y-%m-%d %H:%M')}", "--ssl", body.ssl or "none",
             "--epochs", str(body.epochs), "--batch-size", str(body.batch_size), "--val-fraction", str(body.val_fraction),
             "--test-fraction", str(body.test_fraction),
             "--split-by", body.split_by, "--ssl-finetune-layers", str(body.ssl_finetune_layers)]
    if body.init_from:
        args += ["--init-from", body.init_from]
    store.write_model_meta(mid, {"id": mid, "name": body.name or mid, "created": time.time(), "status": "preparing",
                                 "projects": body.projects})
    jobs.start_training(mid, args, store.model_dir(mid) / "stdout.log")
    return {"id": mid}


@app.post("/api/models/{mid}/stop")
def stop_training(mid: str):
    (store.model_dir(mid) / "STOP").touch()
    return {"ok": True}


class ModelUpdate(BaseModel):
    name: str | None = None


@app.put("/api/models/{mid}")
def rename_model(mid: str, body: ModelUpdate):
    meta = store.get_model_meta(mid)
    if body.name:
        meta["name"] = body.name
    store.write_model_meta(mid, meta)
    return meta


@app.delete("/api/models/{mid}")
def delete_model(mid: str):
    from ..model.infer import drop_detector

    if jobs.training_running(mid):
        raise HTTPException(409, "stop training first")
    drop_detector(mid)
    shutil.rmtree(store.model_dir(mid), ignore_errors=True)
    s = store.get_settings()
    if s.get("default_model") == mid:
        store.update_settings(default_model=None)
    return {"ok": True}


# ----------------------------------------------------------------------------- sessions (user-facing analysis)

def _resolve_model(model_id: str | None) -> str | None:
    if model_id == "rules":
        return None
    if model_id:
        return model_id
    default = store.get_settings().get("default_model")
    if default and (store.model_dir(default) / "model.pt").exists():
        return default
    return None


def _run_session(sid: str, model_id: str | None):
    def work(progress):
        sess = store.get_session(sid)
        store.update_session(sid, status="running", error=None)
        d = store.session_dir(sid)
        try:
            res = pipeline.run(d / sess["audio"], d / "analysis", sess.get("lyrics_text", ""), model_id, progress,
                               previous=(sess.get("result") or {}).get("lyrics"), language=sess["language"])
        except Exception as exc:
            store.update_session(sid, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        store.update_session(sid, status="done", result=res)
        return {"session": sid}

    return jobs.submit("session", work, {"session": sid})


@app.get("/api/sessions")
def sessions():
    return store.list_sessions()


@app.post("/api/sessions")
async def create_session(file: UploadFile = File(...), lyrics_text: str = Form(""), model_id: str = Form(""),
                         language: Language = Form("ja")):
    tmpdir = Path(tempfile.mkdtemp(prefix="utatte_"))
    try:
        src = await _save_upload(file, tmpdir)
        sess = store.create_session(src, Path(file.filename or "audio").stem, lyrics_text, language)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    job = _run_session(sess["id"], _resolve_model(model_id or None))
    store.update_session(sess["id"], job=job.id)
    return store.get_session(sess["id"]) | {"job": job.id}


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    s = store.get_session(sid)
    if s.get("status") in ("pending", "running"):
        job = jobs.get(s.get("job") or "")
        if job is None:
            s["status"] = "interrupted"
        else:
            s["job_info"] = job.to_json()
    return s


@app.get("/api/sessions/{sid}/audio")
def session_audio(sid: str):
    s = store.get_session(sid)
    return FileResponse(store.session_dir(sid) / s["audio"])


@app.get("/api/sessions/{sid}/analysis")
def session_analysis(sid: str):
    adir = store.session_dir(sid) / "analysis"
    if not _analysis_ready(adir):
        raise HTTPException(409, "analysis not ready")
    return pipeline.analysis_payload(ana.load(adir))


@app.get("/api/sessions/{sid}/spectrogram")
def session_spectrogram(sid: str):
    return _spectrogram_response(store.session_dir(sid) / "analysis")


class RerunIn(BaseModel):
    lyrics_text: str | None = None
    language: Language | None = None
    model_id: str | None = None


@app.post("/api/sessions/{sid}/rerun")
def rerun_session(sid: str, body: RerunIn):
    s = store.get_session(sid)
    store.update_session(sid, status="pending", **body.model_dump(include={"lyrics_text", "language"}, exclude_none=True))
    model_id = _resolve_model(body.model_id) if body.model_id is not None else ((s.get("result") or {}).get("model") or {}).get("id")
    job = _run_session(sid, model_id)
    store.update_session(sid, job=job.id)
    return {"job": job.id}


class SessionReadingIn(BaseModel):
    index: int
    surface: str
    reading: str
    previous_reading: str


@app.put("/api/sessions/{sid}/reading")
def session_reading(sid: str, body: SessionReadingIn):
    def change(session):
        result = session.get("result")
        if session.get("status") != "done" or not result or not 0 <= body.index < len(result["lyrics"]):
            raise HTTPException(409, "The lyrics changed. Reopen the recording.")
        token = result["lyrics"][body.index]
        if token["surface"] != body.surface or token["reading"] != body.previous_reading:
            raise HTTPException(409, "This word changed. Reopen the recording.")
        result["lyrics"][body.index] = correct_reading(token, body.reading)
        pipeline.attach_events(result["lyrics"], result["events"], {lab["id"]: lab for lab in result["labels"]})
    return store.edit_session(sid, change)["result"]


class RedecodeIn(BaseModel):
    offsets: dict[str, float] = {}
    global_offset: float = 0.0


@app.post("/api/sessions/{sid}/redecode")
def redecode_session(sid: str, body: RedecodeIn):
    s = store.get_session(sid)
    res = s.get("result")
    if not res:
        raise HTTPException(409, "session has no result yet")
    d = store.session_dir(sid)
    an = ana.load(d / "analysis")
    model_id = (res.get("model") or {}).get("id")
    labels = [l["id"] for l in res.get("labels", [])]
    offsets = {l: body.global_offset + body.offsets.get(l, 0.0) for l in labels}
    out = pipeline.detect(an, res.get("lyrics") or [], model_id, threshold_offset=offsets,
                          probs_cache=d / "analysis" / f"probs_{model_id}.npy" if model_id else None)
    def change(session):
        result = session["result"]
        pipeline.attach_events(result["lyrics"], out["events"], {lab["id"]: lab for lab in out["labels"]})
        result.update(events=out["events"], labels=out["labels"], offsets=offsets)
    return store.edit_session(sid, change)["result"]


@app.get("/api/sessions/{sid}/export")
def export_session(sid: str, fmt: str = "json"):
    s = store.get_session(sid)
    res = s.get("result") or {}
    if fmt == "txt":
        labels = {l["id"]: l for l in res.get("labels", [])}
        text = pipeline.annotated_lyrics_text(res.get("lyrics") or [], res.get("events") or [], labels)
        legend = "\n".join(f"{l['symbol']} {l['name']} ({l.get('name_ja', '')})" for l in res.get("labels", []))
        return Response(text + "\n\n" + legend + "\n", media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=\"{sid}.txt\""})
    payload = {"name": s["name"], "duration": res.get("duration"), "model": res.get("model"), "labels": res.get("labels"),
               "events": res.get("events"), "lyrics": res.get("lyrics"), "language": res.get("language", "ja")}
    return Response(json.dumps(payload, ensure_ascii=False, indent=1), media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename=\"{sid}.json\""})


class ToProjectIn(BaseModel):
    project_id: str
    singer: str = ""
    song: str = ""


@app.post("/api/sessions/{sid}/to-project")
def session_to_project(sid: str, body: ToProjectIn):
    """Copy a analysed recording into an annotation project; predictions become suggestions to review."""
    s = store.get_session(sid)
    d = store.session_dir(sid)
    clip = store.create_clip(body.project_id, d / s["audio"], name=s["name"], singer=body.singer, song=body.song or s["name"])
    adir = d / "analysis"
    if adir.exists():
        shutil.copytree(adir, store.clip_analysis_dir(body.project_id, clip["id"]), dirs_exist_ok=True)
    res = s.get("result") or {}
    sugg = [{"id": store.new_id("s"), "label": e["label"], "start": e["start"], "end": e["end"],
             "confidence": e.get("confidence"), "source": e.get("source", "model")} for e in res.get("events", [])]
    lyrics = [{k: v for k, v in t.items()} for t in (res.get("lyrics") or [])]
    store.update_clip(body.project_id, clip["id"], suggestions=sugg, lyrics=lyrics, lyrics_text=s.get("lyrics_text", ""),
                      language=res.get("language", "ja"), duration=res.get("duration"), status="in_progress")
    return {"project": body.project_id, "clip": clip["id"]}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    store.delete_session(sid)
    return {"ok": True}


# ----------------------------------------------------------------------------- static UI

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith("api/"):
        raise HTTPException(404)
    target = WEB_DIST / path
    if path and target.is_file() and WEB_DIST in target.resolve().parents:
        return FileResponse(target)
    index = WEB_DIST / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return Response("Web UI not built. Run: cd web && npm install && npm run build", media_type="text/plain")
