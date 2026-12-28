"""API web : chargement d'une vidéo, calibration, traitement en arrière-plan, résultats."""
from __future__ import annotations

import os
import shutil
import threading
import traceback
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import Settings, process_video
from .pitch import draw_pitch, fit_homography, landmarks, overlay_pitch_on_frame

DATA_DIR = Path(os.environ.get("PITCH_VISION_DATA", "data")).resolve()
MAX_UPLOAD_MB = int(os.environ.get("PITCH_VISION_MAX_MB", "500"))
RESULT_FILES = {"dashboard.mp4": "video/mp4", "positions.csv": "text/csv", "fragments.csv": "text/csv",
                "stats.json": "application/json", "scene3d.json": "application/json", "calibration.json": "application/json"}

app = FastAPI(title="Pitch Vision")
JOBS: dict[str, dict] = {}
_lock = threading.Lock()
_detector_factory = None  # permet de brancher un autre détecteur (tests)


class Point(BaseModel):
    px: float
    py: float
    x: float
    y: float


class ProcessRequest(BaseModel):
    points: list[Point] = Field(min_length=4)
    pitch_length: float = Field(105.0, gt=20, lt=140)
    pitch_width: float = Field(68.0, gt=20, lt=100)
    stride: int = Field(1, ge=1, le=10)
    max_seconds: float = Field(30.0, gt=1, le=300)
    ball_conf: float = Field(0.12, gt=0.01, lt=0.9)
    static_camera: bool = False
    start_seconds: float = Field(0.0, ge=0, le=36000)
    tiles: int = Field(0, ge=0, le=4)
    scale_known: bool = True


class PreviewRequest(BaseModel):
    points: list[Point] = Field(min_length=4)
    pitch_length: float = 105.0
    pitch_width: float = 68.0


def _job(job_id: str) -> dict:
    if not job_id.isalnum() or job_id not in JOBS:
        raise HTTPException(404, "Job inconnu.")
    return JOBS[job_id]


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/landmarks")
def get_landmarks(length: float = 105.0, width: float = 68.0):
    scale, margin = 8.0, 20
    return {"landmarks": landmarks(length, width), "scale": scale, "margin": margin,
            "pitch_png": f"/api/pitch.png?length={length}&width={width}"}


@app.get("/api/pitch.png")
def pitch_png(length: float = 105.0, width: float = 68.0):
    img = draw_pitch(length, width, 8.0, 20)
    ok, buf = cv2.imencode(".png", img)
    return Response(buf.tobytes(), media_type="image/png")


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex[:12]
    folder = DATA_DIR / job_id
    folder.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}:
        raise HTTPException(400, "Format non pris en charge (mp4, mov, avi, mkv, webm).")
    src = folder / f"input{ext}"
    size = 0
    with open(src, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                fh.close()
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"Fichier trop volumineux (max {MAX_UPLOAD_MB} Mo).")
            fh.write(chunk)
    cap = cv2.VideoCapture(str(src))
    ok, frame = cap.read()
    if not ok:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, "Vidéo illisible.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    cv2.imwrite(str(folder / "frame0.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    JOBS[job_id] = {"id": job_id, "state": "uploaded", "progress": 0.0, "message": "", "src": str(src),
                    "dir": str(folder), "size": [frame.shape[1], frame.shape[0]]}
    return {"id": job_id, "width": frame.shape[1], "height": frame.shape[0], "fps": fps,
            "duration_s": round(n / fps, 1) if n else None}


@app.get("/api/jobs/{job_id}/frame.jpg")
def first_frame(job_id: str):
    job = _job(job_id)
    return FileResponse(Path(job["dir"]) / "frame0.jpg", media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/preview")
def preview(job_id: str, req: PreviewRequest):
    """Reprojette les lignes du terrain sur la première image pour vérifier la calibration."""
    job = _job(job_id)
    try:
        H, err = fit_homography([(p.px, p.py) for p in req.points], [(p.x, p.y) for p in req.points])
    except ValueError as e:
        raise HTTPException(400, str(e))
    frame = cv2.imread(str(Path(job["dir"]) / "frame0.jpg"))
    out = overlay_pitch_on_frame(frame, H, req.pitch_length, req.pitch_width)
    cv2.imwrite(str(Path(job["dir"]) / "preview.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"errors_m": [round(float(e), 2) for e in err], "image": f"/api/jobs/{job_id}/preview.jpg"}


@app.get("/api/jobs/{job_id}/preview.jpg")
def preview_image(job_id: str):
    job = _job(job_id)
    p = Path(job["dir"]) / "preview.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _run(job: dict, req: ProcessRequest):
    def progress(p: float, msg: str):
        job["progress"], job["message"] = round(p, 3), msg
    try:
        s = Settings(pitch_length=req.pitch_length, pitch_width=req.pitch_width, stride=req.stride,
                     max_seconds=req.max_seconds, ball_conf=req.ball_conf, static_camera=req.static_camera,
                     start_seconds=req.start_seconds, tiles=req.tiles, scale_known=req.scale_known)
        det = _detector_factory(s) if _detector_factory else None
        summary = process_video(job["src"], [(p.px, p.py) for p in req.points], [(p.x, p.y) for p in req.points],
                                s, str(Path(job["dir"]) / "out"), detector=det, progress=progress)
        job["summary"] = summary
        job["state"] = "done"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job["state"], job["message"] = "error", f"{type(e).__name__}: {e}"


@app.post("/api/jobs/{job_id}/process")
def start(job_id: str, req: ProcessRequest):
    job = _job(job_id)
    with _lock:
        if any(j["state"] == "running" for j in JOBS.values()):
            raise HTTPException(409, "Une analyse est déjà en cours, réessayez dans un instant.")
        try:
            fit_homography([(p.px, p.py) for p in req.points], [(p.x, p.y) for p in req.points])
        except ValueError as e:
            raise HTTPException(400, str(e))
        job.update(state="running", progress=0.0, message="Démarrage…")
    threading.Thread(target=_run, args=(job, req), daemon=True).start()
    return {"state": "running"}


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    job = _job(job_id)
    out = {k: job.get(k) for k in ("id", "state", "progress", "message")}
    if job["state"] == "done":
        out["summary"] = job["summary"]
        out["files"] = {n: f"/api/jobs/{job_id}/files/{n}" for n in RESULT_FILES}
    return out


@app.get("/api/jobs/{job_id}/files/{name}")
def get_file(job_id: str, name: str):
    job = _job(job_id)
    if name not in RESULT_FILES:
        raise HTTPException(404)
    p = Path(job["dir"]) / "out" / name
    if not p.exists():
        raise HTTPException(404, "Résultat indisponible.")
    return FileResponse(p, media_type=RESULT_FILES[name], filename=name if name != "dashboard.mp4" else None)
