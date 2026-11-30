"""Background jobs: one GPU worker thread for analysis/alignment/inference, subprocesses for training."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    result: Any = None
    created: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 3),
                "message": self.message, "error": self.error, "result": self.result, "meta": self.meta}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="utatte-gpu")
        self.lock = threading.Lock()
        self.train_procs: dict[str, subprocess.Popen] = {}

    def submit(self, kind: str, fn: Callable[[Callable[[float, str], None]], Any], meta: dict | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, meta=meta or {})
        with self.lock:
            self.jobs[job.id] = job
            # forget old finished jobs
            if len(self.jobs) > 500:
                for jid in sorted(self.jobs, key=lambda k: self.jobs[k].created)[:100]:
                    if self.jobs[jid].status in ("done", "failed"):
                        self.jobs.pop(jid, None)

        def progress(p: float, msg: str = ""):
            job.progress = float(p)
            if msg:
                job.message = msg

        def run():
            job.status = "running"
            try:
                job.result = fn(progress)
                job.status = "done"
                job.progress = 1.0
            except Exception as exc:  # report to the UI
                log.error("job %s (%s) failed: %s", job.id, kind, traceback.format_exc())
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"

        self.pool.submit(run)
        return job

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

    def find(self, kind: str, **meta) -> Job | None:
        for job in sorted(self.jobs.values(), key=lambda j: -j.created):
            if job.kind == kind and all(job.meta.get(k) == v for k, v in meta.items()):
                return job
        return None

    # ------------------------------------------------------------------ training

    def start_training(self, model_id: str, args: list[str], log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(log_path, "a", encoding="utf-8")
        cmd = [sys.executable, "-u", "-m", "utatte.model.train", "--model-id", model_id, *args]
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[2]))
        self.train_procs[model_id] = proc

    def training_running(self, model_id: str) -> bool:
        p = self.train_procs.get(model_id)
        return p is not None and p.poll() is None

    def stop_training(self, model_id: str) -> bool:
        p = self.train_procs.get(model_id)
        if p and p.poll() is None:
            p.terminate()
            return True
        return False


jobs = JobManager()
