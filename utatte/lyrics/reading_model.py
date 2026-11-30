"""Local, contextual kanji readings from the Kashi-G2P lyrics model."""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import shutil
import tempfile
import threading
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

URL = "https://github.com/Xiantaidu/kashi-g2p/releases/download/v1.0.0/models_onnx.zip"
SHA256 = "47b46e8028cfae5b908c08845796f661c8b8f8c7e5a8bb65a64d4bbc61dd35b3"
FILES = ("g2p_onnx_runtime.py", "model.onnx", "resources/lexicon.txz")
_lock = threading.Lock()


def _install(dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "model.zip"
        with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with archive.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Kashi-G2P model bundle checksum mismatch")
        staged = Path(tmp) / "runtime"
        with zipfile.ZipFile(archive) as bundle:
            for name in FILES:
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open("models_onnx/" + name) as source, path.open("wb") as out:
                    shutil.copyfileobj(source, out)
        try:
            staged.rename(dest)
        except OSError:
            if not all((dest / name).is_file() for name in FILES):
                raise


@lru_cache(maxsize=1)
def _runtime():
    base = Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    dest = base / "Utatte" / "kashi-g2p" / "v1.0.0"
    try:
        if not dest.exists():
            _install(dest)
        spec = importlib.util.spec_from_file_location("utatte_kashi_runtime", dest / FILES[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.G2POnnxRuntime(prefer_dml=False)
    except (OSError, ImportError, ValueError, zipfile.BadZipFile) as exc:
        logging.getLogger(__name__).warning("Using UniDic for this run. Kashi-G2P unavailable: %s", exc)
        return None


@lru_cache(maxsize=1024)
def predict(text: str) -> tuple[tuple[int, int, str], ...]:
    with _lock:
        model = _runtime()
        if model is None:
            return ()
        return tuple((edge["start"], edge["end"], edge["reading"]) for edge in model.predict(text)["edges"])
