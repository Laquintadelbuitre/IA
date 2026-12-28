import csv
import json
import os

import numpy as np

from app.pipeline import Settings, process_video
from app.pitch import fit_homography, landmarks, project
from app.stats import analyse
from tests import synthetic as syn


def test_landmarks_inside_pitch():
    for lm in landmarks(105, 68):
        assert 0 <= lm["x"] <= 105 and 0 <= lm["y"] <= 68


def test_homography_roundtrip():
    img, pitch = syn.calibration_pairs()
    H, err = fit_homography(img, pitch)
    assert err.max() < 0.05
    back = project(H, img)
    assert np.allclose(back, pitch, atol=0.1)


def test_stats_possession_and_pass():
    fps = 25.0
    frames = []
    for k in range(75):
        t = k / fps
        a = (30 + t, 25.0)
        b = (36 + 0.5 * t, 32.0)
        ball = (a[0] + 0.5, a[1]) if t < 1.2 else (b[0] + 0.5, b[1])
        frames.append({"t": t, "ball": ball, "tracks": {1: {"xy": a}, 2: {"xy": b}, 3: {"xy": (60.0, 10.0)}}})
    snaps, summary = analyse(frames, {1: 0, 2: 0, 3: 1}, fps)
    assert summary["possession_pct"][0] == 100.0
    assert snaps[-1].passes[0] == 1


def test_full_pipeline_with_panning_camera(tmp_path):
    video = str(tmp_path / "clip.mp4")
    syn.write_video(video, 75)
    img, pitch = syn.calibration_pairs()
    out = str(tmp_path / "out")
    summary = process_video(video, img, pitch, Settings(max_seconds=5), out, detector=syn.StubDetector())

    assert os.path.getsize(os.path.join(out, "dashboard.mp4")) > 10_000
    assert summary["analysed_frames"] == 75
    assert summary["ball_visible_pct"] > 90
    # le suivi de caméra doit garder les positions terrain cohérentes malgré le panoramique
    rows = list(csv.DictReader(open(os.path.join(out, "positions.csv"))))
    last_frame = max(int(r["frame"]) for r in rows)
    t = last_frame / syn.FPS
    expected = {p[0]: (p[1] + p[3] * t, p[2] + p[4] * t) for p in syn.PLAYERS[:1]}
    first_player_rows = [r for r in rows if int(r["frame"]) == last_frame and r["track_id"] != "ball"]
    dists = [min(np.hypot(float(r["x_m"]) - x, float(r["y_m"]) - y) for x, y in
                 [(p[1] + p[3] * t, p[2] + p[4] * t) for p in syn.PLAYERS]) for r in first_player_rows]
    assert max(dists) < 3.0, dists
    assert len(set(summary["team_colors_bgr"])) == 3
    assert json.load(open(os.path.join(out, "stats.json")))["possession_pct"]


def test_degenerate_calibration_is_rejected():
    import pytest
    # haut, centre, bas du rond central + un point de la ligne médiane : 3 points alignés
    pitch = [(52.5, 24.85), (52.5, 34.0), (52.5, 43.15), (43.35, 34.0)]
    img = [(x * 10, y * 10) for x, y in pitch]
    with pytest.raises(ValueError, match="mal répartis"):
        fit_homography(img, pitch)


def test_start_offset_cache_resume_and_outputs(tmp_path):
    video = str(tmp_path / "clip.mp4")
    syn.write_video(video, 75)
    img, pitch = syn.calibration_pairs()
    cache = str(tmp_path / "cache")
    out1 = str(tmp_path / "o1")
    s = Settings(max_seconds=3, cache_dir=cache)
    r1 = process_video(video, img, pitch, s, out1, detector=syn.StubDetector(), render=False)
    assert r1["detection_cache"]["misses"] == r1["analysed_frames"]

    class Boom:                                   # la 2e exécution ne doit plus appeler le détecteur
        def __call__(self, frame):
            raise AssertionError("détecteur appelé malgré le cache")
    out2 = str(tmp_path / "o2")
    r2 = process_video(video, img, pitch, s, out2, detector=Boom(), render=False)
    assert r2["detection_cache"]["hits"] == r2["analysed_frames"]
    assert open(os.path.join(out1, "positions.csv")).read() == open(os.path.join(out2, "positions.csv")).read()

    rows = list(csv.DictReader(open(os.path.join(out1, "positions.csv"))))
    assert set(rows[0]) == {"frame", "time_s", "track_id", "role", "x_m", "y_m", "observed", "confidence", "shot"}
    assert {r["role"] for r in rows} >= {"ballon"}
    frag = list(csv.DictReader(open(os.path.join(out1, "fragments.csv"))))
    assert frag and "mean_confidence" in frag[0]
    scene = json.load(open(os.path.join(out1, "scene3d.json")))
    assert scene["players"] and scene["ball"]
    assert json.load(open(os.path.join(out1, "calibration.json")))["pitch"] == [105.0, 68.0]


def test_unknown_scale_drops_distances(tmp_path):
    video = str(tmp_path / "clip.mp4")
    syn.write_video(video, 40)
    img, pitch = syn.calibration_pairs()
    r = process_video(video, img, pitch, Settings(max_seconds=2, scale_known=False), str(tmp_path / "o"),
                      detector=syn.StubDetector(), render=False)
    assert r["players"] and all("distance_m" not in p for p in r["players"].values())


def test_cli_end_to_end(tmp_path, monkeypatch):
    from app import cli, pipeline
    video = str(tmp_path / "clip.mp4")
    syn.write_video(video, 40)
    img, pitch = syn.calibration_pairs()
    calib = tmp_path / "c.json"
    calib.write_text(json.dumps({"points": [{"px": a, "py": b, "x": x, "y": y} for (a, b), (x, y) in zip(img, pitch)]}))
    monkeypatch.setattr(pipeline, "YoloDetector", lambda s: syn.StubDetector())
    rc = cli.main([video, "--calib", str(calib), "--out", str(tmp_path / "o"), "--seconds", "2", "--stride", "1", "--no-render"])
    assert rc == 0 and (tmp_path / "o" / "positions.csv").exists()


def test_multi_shot_autoregister_and_closeup_skipped(tmp_path):
    video = str(tmp_path / "multi.mp4")
    dets = syn.multi_shot_video(video)
    img, pitch = syn.calibration_pairs()
    out = str(tmp_path / "o")
    r = process_video(video, img, pitch, Settings(max_seconds=5, register_min_inliers=20), out, detector=syn.ReplayDetector(dets), render=False)
    shots = r["shots"]
    assert len(shots) == 3, shots
    assert [x["analysed"] for x in shots] == [True, True, False], shots
    assert shots[0]["calibration"]["source"] == "manuel"
    assert shots[1]["calibration"]["source"] == "auto"
    assert "gros plan" in shots[2]["reason"]
    # positions du plan zoomé : doivent rester cohérentes avec la vérité terrain malgré le changement d'angle
    rows = [x for x in csv.DictReader(open(os.path.join(out, "positions.csv"))) if x["shot"] == "1" and x["track_id"] != "ball"]
    assert rows
    errs = []
    for x in rows:
        t = int(x["frame"]) / syn.FPS
        errs.append(min(np.hypot(float(x["x_m"]) - (p[1] + p[3] * t), float(x["y_m"]) - (p[2] + p[4] * t)) for p in syn.PLAYERS))
    assert np.median(errs) < 2.0 and max(errs) < 5.0, (np.median(errs), max(errs))


def test_uncalibrated_shot_is_reported_not_guessed(tmp_path):
    video = str(tmp_path / "multi.mp4")
    dets = syn.multi_shot_video(video)
    img, pitch = syn.calibration_pairs()
    r = process_video(video, img, pitch, Settings(max_seconds=5, auto_register=False), str(tmp_path / "o"),
                      detector=syn.ReplayDetector(dets), render=False)
    assert [x["analysed"] for x in r["shots"]] == [True, False, False]
    assert "calibration" in r["shots"][1]["reason"]
