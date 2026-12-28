"""Pipeline : vidéo -> détection -> suivi -> mouvement de caméra -> positions terrain -> statistiques -> rendu."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .pitch import fit_homography, project
from .ball import interpolate_short_gaps, select_ball
from .cache import DetectionCache
from .stats import analyse
from .tiling import TiledDetector
from .tracker import SimpleTracker


@dataclass
class Settings:
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    stride: int = 1                 # 1 = toutes les images, 2 = une sur deux...
    max_seconds: float = 60.0
    start_seconds: float = 0.0      # début de l'extrait ; la calibration se fait sur la 1re image analysée
    person_conf: float = 0.30
    ball_conf: float = 0.12
    imgsz: int = 1280
    weights: str = os.environ.get("PITCH_VISION_WEIGHTS", "yolov8m.pt")
    static_camera: bool = False     # True si la caméra ne bouge pas (pas de suivi de mouvement)
    tiles: int = 0                  # 0 = image entière ; 2 ou 3 = découpe en tuiles (petits objets, plus lent)
    scale_known: bool = True        # False : repères non métriques -> pas de distances/vitesses en unités réelles
    ignore_rects: tuple = ()        # incrustations (x1, y1, x2, y2) à ignorer pour le mouvement de caméra
    cache_dir: str = ""             # si renseigné : détections mises en cache, reprise possible
    ambiguity_margin: float = 0.02  # rupture de fragment si deux associations sont presque aussi plausibles
    appearance_weight: float = 1.0


class Detector(Protocol):
    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """-> (boîtes joueurs xyxy, confiances, boîtes ballon xyxy, confiances)"""


class YoloDetector:
    """Détecteur par défaut (Ultralytics YOLO, classes COCO personne=0 et ballon=32).

    Remplaçable : tout objet respectant le protocole `Detector` convient (RF-DETR, modèle entraîné
    sur vos images, etc.). Attention à la licence AGPL d'Ultralytics si vous redistribuez le service.
    """

    def __init__(self, s: Settings):
        from ultralytics import YOLO  # import tardif : dépendance lourde
        self.model = YOLO(s.weights)
        self.s = s

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.s.imgsz, conf=min(self.s.person_conf, self.s.ball_conf),
                               classes=[0, 32], verbose=False)[0]
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy().reshape(-1, 4)
        conf = b.conf.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        pm = (cls == 0) & (conf >= self.s.person_conf)
        bm = (cls == 32) & (conf >= self.s.ball_conf)
        return xyxy[pm], conf[pm], xyxy[bm], conf[bm]


class CameraMotion:
    """Estime l'homographie image courante -> image de référence (flux optique sur le décor, joueurs masqués)."""

    def __init__(self, static: bool, ignore: list[tuple[int, int, int, int]] | None = None):
        """ignore : rectangles (x1, y1, x2, y2) à exclure (incrustations télé : score, logo, chronomètre)."""
        self.static = static
        self.ignore = ignore or []
        self.prev_gray: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None
        self.H = np.eye(3)

    def update(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in self.ignore:
            mask[max(y1, 0):y2, max(x1, 0):x2] = 0
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(mask, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 0, -1)
        if not self.static and self.prev_gray is not None:
            pts = cv2.goodFeaturesToTrack(self.prev_gray, 500, 0.01, 10, mask=self.prev_mask)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None)
                ok = st.reshape(-1) == 1
                if ok.sum() >= 12:
                    M, _ = cv2.findHomography(nxt[ok], pts[ok], cv2.RANSAC, 3.0)  # courant -> précédent
                    if M is not None and np.all(np.isfinite(M)):
                        self.H = self.H @ M
        self.prev_gray, self.prev_mask = gray, mask
        return self.H.copy()


def _jersey_feature(frame: np.ndarray, box) -> np.ndarray | None:
    """Couleur médiane du maillot (buste), herbe exclue. Renvoie BGR."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 4:
        return None
    crop = frame[max(y1 + int(h * .12), 0): y1 + int(h * .55), max(x1 + int(w * .2), 0): x2 - int(w * .2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= 33) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 50)
    px = crop[~grass]
    if len(px) < 10:
        px = crop.reshape(-1, 3)
    return np.median(px, axis=0)


def assign_teams(track_feats: dict[int, list[np.ndarray]]) -> tuple[dict[int, int], dict[int, tuple[int, int, int]]]:
    """Clustering des couleurs de maillots : 2 équipes + 1 groupe « autres » (arbitre/gardiens)."""
    tids = [t for t, f in track_feats.items() if len(f) >= 3]
    if not tids:
        return {}, {0: (60, 60, 220), 1: (230, 230, 230), 2: (0, 220, 255)}
    bgr = np.array([np.median(track_feats[t], axis=0) for t in tids], np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    k = 3 if len(tids) >= 7 else 2
    k = min(k, len(np.unique(lab, axis=0)))
    lbl = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(lab)
    order = np.argsort([-(lbl == c).sum() for c in range(k)])      # clusters du plus gros au plus petit
    remap = {int(c): i for i, c in enumerate(order)}
    team_of = {t: min(remap[int(l)], 2) for t, l in zip(tids, lbl)}
    colors: dict[int, tuple[int, int, int]] = {2: (0, 220, 255)}
    for team in (0, 1):
        members = [bgr[i, 0] for i, t in enumerate(tids) if team_of[t] == team]
        colors[team] = tuple(int(v) for v in np.mean(members, axis=0)) if members else (180, 180, 180)
    return team_of, colors


def interpolate_ball(ball_xy: list, max_gap: int) -> list:
    n = len(ball_xy)
    known = [i for i, b in enumerate(ball_xy) if b is not None]
    out = list(ball_xy)
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap + 1:
            for i in range(a + 1, b):
                u = (i - a) / (b - a)
                out[i] = (ball_xy[a][0] * (1 - u) + ball_xy[b][0] * u, ball_xy[a][1] * (1 - u) + ball_xy[b][1] * u)
    return out


def _lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def _in_field(p, L, W, m) -> bool:
    return -m <= p[0] <= L + m and -m <= p[1] <= W + m


def process_video(video_path: str, calib_img_pts, calib_pitch_pts, settings: Settings, out_dir: str,
                  detector: Detector | None = None,
                  progress: Callable[[float, str], None] | None = None,
                  render: bool = True) -> dict:
    prog = progress or (lambda p, m: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = settings
    L, W = s.pitch_length, s.pitch_width

    H_ref2pitch, calib_err = fit_homography(calib_img_pts, calib_pitch_pts)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la vidéo.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first_idx = int(s.start_seconds * fps)
    last_idx = first_idx + int(s.max_seconds * fps)
    if total:
        last_idx = min(total, last_idx)
    if first_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
    stride = max(1, s.stride)
    eff_fps = fps / stride

    prog(0.01, "Chargement du modèle de détection…")
    det = detector or YoloDetector(s)
    if s.tiles and s.tiles > 1:
        det = TiledDetector(det, tiles=(s.tiles, max(1, s.tiles - 1)))
    cache = None
    if s.cache_dir:
        cache = DetectionCache(s.cache_dir, video_path, {"w": s.weights, "sz": s.imgsz, "tiles": s.tiles,
                                                         "pc": s.person_conf, "bc": s.ball_conf, "stride": stride})
    tracker = SimpleTracker(eff_fps, max_lost_s=0.8, iou_min=0.15, appearance_weight=s.appearance_weight,
                            ambiguity_margin=s.ambiguity_margin)
    cam = CameraMotion(s.static_camera, [tuple(r) for r in s.ignore_rects])

    frames: list[dict] = []
    cands: list[list[tuple]] = []          # candidats ballon (x_m, y_m, conf, px, py) par image
    feats: dict[int, list] = {}
    margin = 4.0

    i = first_idx - 1
    while True:
        ok, frame = cap.read()
        i += 1
        if not ok or i >= last_idx:
            break
        if (i - first_idx) % stride:
            continue
        res = cache.get(i) if cache else None
        if res is None:
            res = det(frame)
            if cache:
                cache.put(i, res)
        pb, pc, bb, bc = res
        pb = np.asarray(pb, float).reshape(-1, 4)
        f_det = [_jersey_feature(frame, b) for b in pb]
        have = [f is not None for f in f_det]
        app = np.array([_lab(f) if f is not None else np.zeros(3) for f in f_det]).reshape(-1, 3) if len(pb) else None
        confirmed = tracker.update(pb, app)
        H_cur2ref = cam.update(frame, pb if len(pb) else np.zeros((0, 4)))
        H = H_ref2pitch @ H_cur2ref

        tracks: dict[int, dict] = {}
        if confirmed:
            bx = np.array([b for _, b, _ in confirmed], float)
            foot = np.c_[(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3]]
            xy = project(H, foot)
            for (tid, box, j), p in zip(confirmed, xy):
                if not _in_field(p, L, W, margin):
                    continue                                   # hors du terrain (public, remplaçants...)
                tracks[tid] = {"xy": (float(p[0]), float(p[1])), "box": [float(v) for v in box], "conf": float(pc[j])}
                if have[j]:
                    feats.setdefault(tid, []).append(f_det[j])

        fc = []
        if len(bb):
            cx = np.c_[(bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2]
            pm = project(H, cx)
            for (px, py), (mx, my), c in zip(cx, pm, bc):
                if _in_field((mx, my), L, W, 6):
                    fc.append((float(mx), float(my), float(c), float(px), float(py)))
        cands.append(fc)
        frames.append({"i": i, "t": i / fps, "H": H, "tracks": tracks})
        prog(0.05 + 0.6 * min(1.0, (i - first_idx) / max(last_idx - first_idx, 1)), f"Analyse des images ({i - first_idx}/{last_idx - first_idx})")
    cap.release()
    if cache:
        cache.flush()
    if not frames:
        raise RuntimeError("Aucune image lue dans la vidéo.")

    prog(0.68, "Équipes, ballon et statistiques…")
    team_of, colors = assign_teams(feats)
    # ballon : trajectoire la plus plausible (programmation dynamique) ; seules les observations servent aux stats
    pick = select_ball([[(c[0], c[1], c[2]) for c in fc] for fc in cands], eff_fps)
    obs = [None if k is None else cands[n][k] for n, k in enumerate(pick)]
    disp = interpolate_short_gaps([None if o is None else (o[0], o[1]) for o in obs], max(1, round(0.6 * eff_fps)))
    for f, o, d in zip(frames, obs, disp):
        f["ball_obs"] = None if o is None else (o[0], o[1])
        f["ball_px"] = None if o is None else (o[3], o[4])
        f["ball"] = d
        f["ball_interp"] = o is None and d is not None
    snaps, summary = analyse(frames, team_of, eff_fps)
    if not s.scale_known:
        for p in summary["players"].values():
            p.pop("distance_m", None); p.pop("max_speed_kmh", None)
        summary["caveats"].append("Échelle inconnue : distances et vitesses non fournies.")
    summary.update({"fps": fps, "analysed_frames": len(frames), "duration_s": round(frames[-1]["t"], 2),
                    "calibration_error_m": [round(float(e), 2) for e in calib_err], "scale_known": s.scale_known,
                    "settings": asdict(s), "team_colors_bgr": {str(k): list(v) for k, v in colors.items()}})
    if cache:
        summary["detection_cache"] = {"hits": cache.hits, "misses": cache.misses}

    names = {0: "equipe_A", 1: "equipe_B", 2: "autre"}
    spans: dict[int, list] = {}
    with open(out / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(out / "positions.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "track_id", "role", "x_m", "y_m", "observed", "confidence"])
        for f in frames:
            for tid, tr in f["tracks"].items():
                wr.writerow([f["i"], round(f["t"], 3), tid, names[team_of.get(tid, 2)], round(tr["xy"][0], 2),
                             round(tr["xy"][1], 2), 1, round(tr["conf"], 2)])
                spans.setdefault(tid, []).append((f["t"], tr["conf"]))
            if f["ball"] is not None:
                wr.writerow([f["i"], round(f["t"], 3), "ball", "ballon", round(f["ball"][0], 2), round(f["ball"][1], 2),
                             0 if f["ball_interp"] else 1, ""])
    with open(out / "fragments.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["track_id", "role", "first_s", "last_s", "n_obs", "mean_confidence"])
        for tid, v in sorted(spans.items()):
            wr.writerow([tid, names[team_of.get(tid, 2)], round(v[0][0], 2), round(v[-1][0], 2), len(v),
                         round(float(np.mean([c for _, c in v])), 2)])
    players3d = []
    for tid in sorted(spans):
        rows = [(f["t"] - frames[0]["t"], *f["tracks"][tid]["xy"]) for f in frames if tid in f["tracks"]]
        players3d.append({"id": f"T{tid}", "team": {0: "A", 1: "B"}.get(team_of.get(tid, 2), "?"),
                          "t": [round(r[0], 2) for r in rows], "x": [round(r[1], 2) for r in rows],
                          "y": [round(r[2], 2) for r in rows]})
    json.dump({"title": Path(video_path).stem, "duration": round(frames[-1]["t"] - frames[0]["t"], 2), "key": {}, "events": [[0, ""]],
               "players": players3d,
               "ball": [{"t": round(f["t"] - frames[0]["t"], 2), "x": None if f["ball"] is None else round(f["ball"][0], 2),
                         "y": None if f["ball"] is None else round(f["ball"][1], 2), "obs": f["ball_obs"] is not None} for f in frames]},
              open(out / "scene3d.json", "w"), separators=(",", ":"))
    json.dump({"image_points": [list(map(float, p)) for p in calib_img_pts],
               "pitch_points_m": [list(map(float, p)) for p in calib_pitch_pts],
               "residual_m": [round(float(e), 3) for e in calib_err], "pitch": [L, W]},
              open(out / "calibration.json", "w"), indent=2)

    if render:
        from .render import render_dashboard  # import tardif
        render_dashboard(video_path, frames, snaps, team_of, colors, summary, s, eff_fps, str(out / "dashboard.mp4"),
                         lambda p: prog(0.7 + 0.29 * p, "Rendu de la vidéo…"))
    prog(1.0, "Terminé")
    return summary
