import time

import soundfile as sf
from fastapi.testclient import TestClient

from synth import demo_score


def wait(client, job_id, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.3)
    raise TimeoutError(job_id)


def test_project_clip_session_flow(data_dir, tmp_path):
    from utatte.server.app import app

    wav = tmp_path / "demo.wav"
    sf.write(wav, demo_score().render(), 24000)
    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]

    p = c.post("/api/projects", json={"name": "test"}).json()
    labels = p["labels"]
    assert any(l["id"] == "shakuri" for l in labels)
    with open(wav, "rb") as fh:
        clips = c.post(f"/api/projects/{p['id']}/clips", files=[("files", ("demo.wav", fh, "audio/wav"))], data={"singer": "s1"}).json()
    clip = clips[0]
    assert wait(c, clip["job"])["status"] == "done"
    got = c.get(f"/api/projects/{p['id']}/clips/{clip['id']}").json()
    assert got["analysis_ready"] and got["duration"] > 4

    an = c.get(f"/api/projects/{p['id']}/clips/{clip['id']}/analysis").json()
    assert len(an["midi"]) == an["n_frames"] and an["notes"]
    spec = c.get(f"/api/projects/{p['id']}/clips/{clip['id']}/spectrogram")
    assert len(spec.content) == int(spec.headers["X-Bins"]) * int(spec.headers["X-Frames"])
    assert c.get(f"/api/projects/{p['id']}/clips/{clip['id']}/audio").status_code == 200

    job = c.post(f"/api/projects/{p['id']}/clips/{clip['id']}/suggest", json={"model_id": None}).json()
    sugg = wait(c, job["id"])["result"]["suggestions"]
    assert {s["label"] for s in sugg} >= {"vibrato", "shakuri", "fall"}

    ann = [{"id": "a1", "label": "vibrato", "start": 1.25, "end": 1.85, "source": "manual"}]
    upd = c.put(f"/api/projects/{p['id']}/clips/{clip['id']}", json={"annotations": ann, "reviewed": ["vibrato"], "status": "in_progress"}).json()
    assert upd["annotations"] == ann and upd["reviewed"] == ["vibrato"]
    assert c.put(f"/api/projects/{p['id']}/clips/{clip['id']}", json={"status": "bogus"}).status_code == 400
    assert c.get("/api/projects/../etc").status_code in (400, 404)

    # user-facing session, rule detectors only
    with open(wav, "rb") as fh:
        sess = c.post("/api/sessions", files={"file": ("demo.wav", fh, "audio/wav")}, data={"lyrics_text": "", "model_id": "rules"}).json()
    assert wait(c, sess["job"])["status"] == "done"
    s = c.get(f"/api/sessions/{sess['id']}").json()
    assert s["status"] == "done" and s["result"]["events"]
    assert c.get(f"/api/sessions/{sess['id']}/export?fmt=json").status_code == 200
    red = c.post(f"/api/sessions/{sess['id']}/redecode", json={"global_offset": 0.3}).json()
    assert len(red["events"]) <= len(s["result"]["events"])
    moved = c.post(f"/api/sessions/{sess['id']}/to-project", json={"project_id": p["id"]}).json()
    clip2 = c.get(f"/api/projects/{p['id']}/clips/{moved['clip']}").json()
    assert clip2["suggestions"] and clip2["analysis_ready"]


def test_session_reading_updates_export_and_event_anchors(data_dir):
    from utatte import store
    from utatte.server.app import app
    from utatte.labels import default_labels

    client = TestClient(app)
    label = default_labels()[0]
    token = {"surface": "明日", "reading": "あす", "line": 0, "morae": [
        {"kana": "あ", "romaji": "a", "start": 1, "end": 1.3},
        {"kana": "す", "romaji": "su", "start": 1.3, "end": 2}]}
    event = {"label": label["id"], "start": 1.65, "end": 1.9}
    store._write(store.session_dir("demo") / "session.json", {
        "name": "demo", "status": "done", "result": {"lyrics": [token], "labels": [label], "events": [event]}})
    change = {"index": 0, "surface": "明日", "previous_reading": "あす", "reading": "アシタ"}
    assert client.put("/api/sessions/demo/reading", json=change).status_code == 200
    result = client.get("/api/sessions/demo/export?fmt=json").json()
    assert result["lyrics"][0]["reading"] == "あした"
    assert result["events"][0]["anchor_mora"] == [0, 2]
    assert client.put("/api/sessions/demo/reading", json=change).status_code == 409


def test_range_only_edits_and_legacy_timestamp_repair(data_dir):
    from utatte import store
    from utatte.server.app import app

    client = TestClient(app)
    point = {"id": "old", "label": "fall", "start": 1.5, "end": 1.5}
    interval = {"id": "new", "label": "vibrato", "start": 2, "end": 2.4}
    store._write(store.clip_dir("p", "c") / "clip.json", {"annotations": [point], "lyrics": []})
    url = "/api/projects/p/clips/c"
    for field in ("annotations", "suggestions"):
        for start, end in [(1.5, 1.5), (1.6, 1.5)]:
            assert client.put(url, json={field: [{**interval, "start": start, "end": end}]}).status_code == 400
    assert store.get_clip("p", "c")["annotations"] == [point]
    for replacement in [point, {**point, "start": 1.42}, point]:  # edit other ranges, repair, undo
        regions = [replacement, interval]
        result = client.put(url, json={"annotations": regions})
        assert result.status_code == 200 and result.json()["annotations"] == regions
    assert client.put(url, json={"annotations": [{**point, "start": 2, "end": 2}]}).status_code == 400


def test_conflicting_edits_preserve_other_devices_work(data_dir):
    from utatte import store
    from utatte.server.app import app

    client = TestClient(app)
    store._write(store.clip_dir("p", "c") / "clip.json", {"name": "version one", "lyrics": []})
    url = "/api/projects/p/clips/c"
    edit = {"name": "version two", "expected": {"name": "version one"}}
    assert client.put(url, json=edit).status_code == 200
    assert client.put(url, json=edit).status_code == 200
    assert client.put(url, json={**edit, "name": "stale edit"}).status_code == 409
    assert store.get_clip("p", "c")["name"] == "version two"


def test_saved_english_word_expands_and_reanchors_without_reanalysis(data_dir):
    from utatte import store
    from utatte.server.app import app

    token = {"surface": "Hello", "reading": "Hello", "language": "en", "line": 0,
             "morae": [{"kana": "Hello", "romaji": "hello", "start": 1, "end": 2}]}
    label = {"id": "fall", "anchor": "end"}
    event = {"label": "fall", "start": 1.8, "end": 1.95, "morae": [[0, 0]], "anchor_mora": [0, 0]}
    store._write(store.session_dir("legacy") / "session.json", {
        "status": "done", "result": {"lyrics": [token], "labels": [label], "events": [event]}})
    store._write(store.clip_dir("p", "c") / "clip.json", {"lyrics_version": 2, "lyrics": [token]})
    result = TestClient(app).get("/api/sessions/legacy").json()["result"]
    assert result["events"][0]["anchor_mora"] == [0, 1]
    assert result["events"][0]["morae"] == [[0, 1]]
    assert result["lyrics"] == store.get_clip("p", "c")["lyrics"]
    assert [(m["kana"], m["start"], m["end"]) for m in result["lyrics"][0]["morae"]] == [
        ("Hel", 1, 1.5), ("lo", 1.5, 2)]
