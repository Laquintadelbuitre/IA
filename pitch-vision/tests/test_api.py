import time

import pytest
from fastapi.testclient import TestClient

from tests import synthetic as syn


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import app.main as m
    monkeypatch.setattr(m, "DATA_DIR", tmp_path)
    monkeypatch.setattr(m, "_detector_factory", lambda s: syn.StubDetector())
    m.JOBS.clear()
    return TestClient(m.app)


def _points():
    img, pitch = syn.calibration_pairs()
    return [{"px": a[0], "py": a[1], "x": b[0], "y": b[1]} for a, b in zip(img, pitch)]


def test_full_flow(client, tmp_path):
    video = tmp_path / "clip.mp4"
    syn.write_video(str(video), 50)
    r = client.post("/api/jobs", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")})
    assert r.status_code == 200, r.text
    job = r.json()
    assert (job["width"], job["height"]) == (syn.WIN_W, syn.WIN_H)

    assert client.get(f"/api/jobs/{job['id']}/frame.jpg").status_code == 200
    lm = client.get("/api/landmarks").json()
    assert len(lm["landmarks"]) > 20
    assert client.get(lm["pitch_png"]).status_code == 200

    pv = client.post(f"/api/jobs/{job['id']}/preview", json={"points": _points()})
    assert pv.status_code == 200 and max(pv.json()["errors_m"]) < 0.1
    assert client.get(pv.json()["image"]).status_code == 200

    r = client.post(f"/api/jobs/{job['id']}/process", json={"points": _points(), "max_seconds": 3})
    assert r.status_code == 200, r.text
    for _ in range(120):
        st = client.get(f"/api/jobs/{job['id']}").json()
        if st["state"] != "running":
            break
        time.sleep(0.5)
    assert st["state"] == "done", st
    for name in ("dashboard.mp4", "positions.csv", "stats.json"):
        assert client.get(st["files"][name]).status_code == 200


def test_rejects_bad_input(client):
    assert client.post("/api/jobs", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/api/jobs", files={"file": ("x.mp4", b"not a video", "video/mp4")}).status_code == 400
    assert client.get("/api/jobs/unknown").status_code == 404
    assert client.get("/api/jobs/../etc/passwd/files/stats.json").status_code in (404, 422)
