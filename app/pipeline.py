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
from .registration import plausible_view, register
from .shots import detect_cuts, grass_fraction, shot_is_usable
from .stats import Snapshot, analyse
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
    auto_shots: bool = True         # découpe automatique en plans (coupes de réalisation)
    register_min_inliers: int = 40  # points concordants exigés pour un recalage automatique (plus bas = plus risqué)
    auto_register: bool = True      # tente de recaler seul un plan non calibré sur un plan calibré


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


@dataclass
class Anchor:
    """Calibration manuelle : repères cliqués sur l'image numéro `frame` (absolue) de la vidéo."""
    frame: int
    img: list
    pitch: list


def _mask_for(shape, boxes, ignore) -> np.ndarray:
    m = np.full(shape[:2], 255, np.uint8)
    for x1, y1, x2, y2 in ignore:
        m[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)] = 0
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4).astype(int):
        cv2.rectangle(m, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 0, -1)
    return m


def _merge_analyses(parts: list[tuple[list, dict]]) -> tuple[list, dict]:
    """Fusionne les statistiques de plusieurs plans (compteurs cumulés recalés bout à bout)."""
    snaps_all: list[Snapshot] = []
    base = Snapshot()
    summary: dict = {}
    players: dict = {}
    n_frames = vis = 0
    for snaps, sm, n in parts:
        for sn in snaps:
            c = sn.copy()
            c.possession_frames = [a + b for a, b in zip(base.possession_frames, sn.possession_frames)]
            c.passes = [a + b for a, b in zip(base.passes, sn.passes)]
            c.turnovers = [a + b for a, b in zip(base.turnovers, sn.turnovers)]
            c.duels_won = [a + b for a, b in zip(base.duels_won, sn.duels_won)]
            snaps_all.append(c)
        if snaps:
            base = snaps_all[-1].copy()
        players.update(sm["players"])
        n_frames += n
        vis += sm["ball_visible_pct"] * n / 100.0
        summary.setdefault("caveats", sm["caveats"])
    final = snaps_all[-1] if snaps_all else Snapshot()
    tot = sum(final.possession_frames) or 1
    summary.update({
        "possession_pct": [round(100 * final.possession_frames[i] / tot, 1) for i in (0, 1)],
        "possession_frames": final.possession_frames, "passes": final.passes, "turnovers": final.turnovers,
        "duels_won": final.duels_won, "ball_visible_pct": round(100 * vis / max(n_frames, 1), 1), "players": players})
    return snaps_all, summary


def process_video(video_path: str, calib_img_pts, calib_pitch_pts, settings: Settings, out_dir: str,
                  detector: Detector | None = None,
                  progress: Callable[[float, str], None] | None = None,
                  render: bool = True, anchors: list[Anchor] | None = None) -> dict:
    """Analyse une séquence, plan par plan.

    Calibration : soit un seul jeu de repères (valable pour la 1re image analysée), soit `anchors`
    (plusieurs jeux, à des instants et dans des plans différents). Un plan sans calibration est recalé
    automatiquement sur un plan calibré si c'est sûr, sinon il est écarté et signalé dans stats.json."""
    prog = progress or (lambda p, m: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = settings
    L, W = s.pitch_length, s.pitch_width

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la vidéo.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first_idx = int(s.start_seconds * fps)
    last_idx = first_idx + int(s.max_seconds * fps)
    if total:
        last_idx = min(total, last_idx)
    stride = max(1, s.stride)
    eff_fps = fps / stride
    if anchors is None:
        anchors = [Anchor(first_idx, [tuple(p) for p in calib_img_pts], [tuple(p) for p in calib_pitch_pts])]
    anchors = sorted(anchors, key=lambda a: a.frame)
    anchor_fit = []
    for a in anchors:                                   # valide chaque jeu de repères (lève ValueError si dégénéré)
        anchor_fit.append(fit_homography(a.img, a.pitch))
    anchor_frames = {a.frame for a in anchors}

    prog(0.01, "Découpe en plans…")
    cuts = detect_cuts(video_path, first_idx, last_idx) if s.auto_shots else []
    bounds = [first_idx] + [c for c in cuts if first_idx < c < last_idx] + [last_idx]
    shot_ranges = list(zip(bounds[:-1], bounds[1:]))

    prog(0.03, "Chargement du modèle de détection…")
    det = detector or YoloDetector(s)
    if s.tiles and s.tiles > 1:
        det = TiledDetector(det, tiles=(s.tiles, max(1, s.tiles - 1)))
    cache = None
    if s.cache_dir:
        cache = DetectionCache(s.cache_dir, video_path, {"w": s.weights, "sz": s.imgsz, "tiles": s.tiles,
                                                         "pc": s.person_conf, "bc": s.ball_conf, "stride": stride})
    ignore = [tuple(r) for r in s.ignore_rects]
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)

    # ---------- passe 1 : détection, suivi, mouvement de caméra, plan par plan ----------
    shots: list[dict] = []
    feats: dict[int, list] = {}
    id_offset = 0
    i = first_idx - 1
    fh = fw = 0
    for sid, (a, b) in enumerate(shot_ranges):
        shot = {"id": sid, "start": a, "end": b, "usable": None, "reason": "", "recs": [], "keys": {}, "calib": None}
        shots.append(shot)
        tracker = SimpleTracker(eff_fps, max_lost_s=0.8, iou_min=0.15, appearance_weight=s.appearance_weight,
                                ambiguity_margin=s.ambiguity_margin)
        cam = CameraMotion(s.static_camera, ignore)
        heights: list[float] = []
        grass = 0.0
        n_an = 0
        while i + 1 < b:
            ok, frame = cap.read()
            i += 1
            if not ok:
                break
            fh, fw = frame.shape[:2]
            on_grid = (i - first_idx) % stride == 0
            if not (on_grid or i == a or i in anchor_frames):
                continue
            if shot["usable"] is False:
                continue
            res = cache.get(i) if cache else None
            if res is None:
                res = det(frame)
                if cache:
                    cache.put(i, res)
            pb, pc, bb, bc = res
            pb = np.asarray(pb, float).reshape(-1, 4)
            if shot["usable"] is None:                         # décision sur les premières images du plan
                if n_an == 0:
                    grass = grass_fraction(frame)
                heights += [(y2 - y1) / fh for (_, y1, _, y2), c in zip(pb, pc) if c >= 0.5]
                n_an += 1
                if n_an >= 3 or i + stride >= b:
                    shot["usable"], shot["reason"] = shot_is_usable(grass, heights)
                    if not shot["usable"]:
                        continue
            f_det = [_jersey_feature(frame, bx) for bx in pb]
            have = [f is not None for f in f_det]
            app = np.array([_lab(f) if f is not None else np.zeros(3) for f in f_det]).reshape(-1, 3) if len(pb) else None
            confirmed = tracker.update(pb, app)
            C = cam.update(frame, pb if len(pb) else np.zeros((0, 4)))
            gray = None
            if i == a or i in anchor_frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                shot["keys"][i] = (gray, _mask_for(frame.shape, pb, ignore), C.copy())
            rec = {"i": i, "t": i / fps, "C": C, "pb": pb, "pc": np.asarray(pc, float), "bb": np.asarray(bb, float).reshape(-1, 4),
                   "bc": np.asarray(bc, float), "conf": [(id_offset + t, bx, j) for t, bx, j in confirmed]}
            for t, bx, j in confirmed:
                if have[j]:
                    feats.setdefault(id_offset + t, []).append(f_det[j])
            shot["recs"].append(rec)
            prog(0.05 + 0.55 * (i - first_idx) / max(last_idx - first_idx, 1), f"Analyse des images ({i - first_idx}/{last_idx - first_idx})")
        id_offset += tracker._next
        if shot["usable"] is None:
            shot["usable"], shot["reason"] = shot_is_usable(grass, heights)
        if shot["usable"] and shot["recs"]:                    # dernière image comme point de repère supplémentaire
            r = shot["recs"][-1]
            if r["i"] not in shot["keys"]:
                shot["keys"][r["i"]] = (None, None, r["C"].copy())   # gris absent : non utilisé pour le recalage
    cap.release()
    if cache:
        cache.flush()

    # ---------- calibration de chaque plan ----------
    def shot_of(frame_idx):
        for sh in shots:
            if sh["start"] <= frame_idx < sh["end"]:
                return sh
        return None

    for a, (Hm, err) in zip(anchors, anchor_fit):
        sh = shot_of(a.frame)
        if sh is None or not sh["usable"] or a.frame not in sh["keys"]:
            sh2 = sh["id"] if sh else None
            prog(0.6, f"Repères à l'image {a.frame} ignorés (plan {sh2} non exploitable).")
            continue
        C_at = sh["keys"][a.frame][2]
        Href = Hm @ np.linalg.inv(C_at)                           # image de référence du plan -> terrain
        sh.setdefault("anchors", []).append((a.frame, Href, [round(float(e), 2) for e in err]))
        sh["calib"] = {"source": "manuel", "anchors": len(sh["anchors"]),
                       "residual_m_max": max(max(x[2]) for x in sh["anchors"])}

    def keyframe_H(sh, frame_idx):
        """Homographie image(frame_idx) -> terrain d'un plan calibré."""
        An = min(sh["anchors"], key=lambda t: abs(t[0] - frame_idx))
        return An[1] @ sh["keys"][frame_idx][2]

    if s.auto_register:
        changed = True
        while changed:
            changed = False
            for sh in shots:
                if not sh["usable"] or sh["calib"] or not sh["recs"]:
                    continue
                a0 = sh["recs"][0]["i"]
                src_g, src_m, _ = sh["keys"][a0]
                best = None
                for ref in shots:
                    if ref is sh or not ref["calib"]:
                        continue
                    for kf, (g, m, _) in ref["keys"].items():
                        if g is None:
                            continue
                        mt = register(src_g, src_m, g, m, min_inliers=s.register_min_inliers)
                        if mt and (best is None or mt.inliers > best[0].inliers):
                            best = (mt, ref, kf)
                if best:
                    mt, ref, kf = best
                    Hn = keyframe_H(ref, kf) @ mt.M
                    if plausible_view(Hn, fw, fh, L, W):
                        sh["anchors"] = [(a0, Hn, [])]          # C(a0) = identité : image de référence = image a0
                        sh["calib"] = {"source": "auto", "inliers": best[0].inliers, "matched_shot": ref["id"]}
                        changed = True
                    else:
                        sh["reg_note"] = "recalage automatique rejeté (vue incohérente) : repères à cliquer"
            if not s.auto_register:
                break

    # ---------- passe 2 : projection sur le terrain, ballon, statistiques ----------
    prog(0.64, "Projection, ballon, équipes…")
    team_of, colors = assign_teams(feats)
    frames: list[dict] = []
    parts = []
    margin = 4.0
    for sh in shots:
        sh["frames"] = []
        if not (sh["usable"] and sh["calib"] and sh["recs"]):
            continue
        cands = []
        for r in sh["recs"]:
            An = min(sh["anchors"], key=lambda t: abs(t[0] - r["i"]))
            H = An[1] @ r["C"]
            tracks = {}
            if r["conf"]:
                bx = np.array([b for _, b, _ in r["conf"]], float)
                xy = project(H, np.c_[(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3]])
                for (tid, box, j), p in zip(r["conf"], xy):
                    if _in_field(p, L, W, margin):
                        tracks[tid] = {"xy": (float(p[0]), float(p[1])), "box": [float(v) for v in box], "conf": float(r["pc"][j])}
            fc = []
            if len(r["bb"]):
                cx = np.c_[(r["bb"][:, 0] + r["bb"][:, 2]) / 2, (r["bb"][:, 1] + r["bb"][:, 3]) / 2]
                for (px, py), (mx, my), c in zip(cx, project(H, cx), r["bc"]):
                    if _in_field((mx, my), L, W, 6):
                        fc.append((float(mx), float(my), float(c), float(px), float(py)))
            cands.append(fc)
            sh["frames"].append({"i": r["i"], "t": r["t"], "H": H, "tracks": tracks, "shot": sh["id"]})
        pick = select_ball([[(c[0], c[1], c[2]) for c in fc] for fc in cands], eff_fps)
        obs = [None if k is None else cands[n][k] for n, k in enumerate(pick)]
        disp = interpolate_short_gaps([None if o is None else (o[0], o[1]) for o in obs], max(1, round(0.6 * eff_fps)))
        for f, o, d in zip(sh["frames"], obs, disp):
            f["ball_obs"] = None if o is None else (o[0], o[1])
            f["ball_px"] = None if o is None else (o[3], o[4])
            f["ball"] = d
            f["ball_interp"] = o is None and d is not None
        sn, sm = analyse(sh["frames"], team_of, eff_fps)
        parts.append((sn, sm, len(sh["frames"])))
        frames += sh["frames"]
    if not frames:
        raise RuntimeError("Aucun plan exploitable : " + " | ".join(
            f"plan {sh['id']} : {sh['reason'] or 'non calibré'}" for sh in shots))
    snaps, summary = _merge_analyses(parts)
    if not s.scale_known:
        for p in summary["players"].values():
            p.pop("distance_m", None); p.pop("max_speed_kmh", None)
    summary["caveats"] = list(summary.get("caveats", [])) + (["Échelle inconnue : distances et vitesses non fournies."] if not s.scale_known else [])
    errs = [e for sh in shots if sh["calib"] for (_, _, e) in sh.get("anchors", []) if e]
    shot_info = []
    for sh in shots:
        used = bool(sh["usable"] and sh["calib"] and sh["recs"])
        why = "" if used else (sh["reason"] if not sh["usable"] else sh.get("reg_note", "plan sans calibration : cliquer des repères"))
        shot_info.append({"shot": sh["id"], "start_s": round(sh["start"] / fps, 2), "end_s": round(sh["end"] / fps, 2),
                          "analysed": used, "reason": why or "plan exploité", "calibration": sh["calib"]})
    summary.update({"fps": fps, "analysed_frames": len(frames), "duration_s": round(frames[-1]["t"] - frames[0]["t"], 2),
                    "calibration_error_m": errs[0] if len(errs) == 1 else [x for e in errs for x in e],
                    "scale_known": s.scale_known, "shots": shot_info, "settings": asdict(s),
                    "team_colors_bgr": {str(k): list(v) for k, v in colors.items()}})
    if any(not x["analysed"] for x in shot_info):
        summary["caveats"].append("Certains plans n'ont pas été analysés (gros plans ou plans non calibrés) : voir « shots ».")
    if cache:
        summary["detection_cache"] = {"hits": cache.hits, "misses": cache.misses}

    names = {0: "equipe_A", 1: "equipe_B", 2: "autre"}
    spans: dict[int, list] = {}
    shot_of_track: dict[int, int] = {}
    with open(out / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(out / "positions.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "track_id", "role", "x_m", "y_m", "observed", "confidence", "shot"])
        for f in frames:
            for tid, tr in f["tracks"].items():
                wr.writerow([f["i"], round(f["t"], 3), tid, names[team_of.get(tid, 2)], round(tr["xy"][0], 2),
                             round(tr["xy"][1], 2), 1, round(tr["conf"], 2), f["shot"]])
                spans.setdefault(tid, []).append((f["t"], tr["conf"]))
                shot_of_track[tid] = f["shot"]
            if f["ball"] is not None:
                wr.writerow([f["i"], round(f["t"], 3), "ball", "ballon", round(f["ball"][0], 2), round(f["ball"][1], 2),
                             0 if f["ball_interp"] else 1, "", f["shot"]])
    with open(out / "fragments.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["track_id", "role", "shot", "first_s", "last_s", "n_obs", "mean_confidence"])
        for tid, v in sorted(spans.items()):
            wr.writerow([tid, names[team_of.get(tid, 2)], shot_of_track[tid], round(v[0][0], 2), round(v[-1][0], 2), len(v),
                         round(float(np.mean([c for _, c in v])), 2)])
    t0 = frames[0]["t"]
    players3d = []
    for tid in sorted(spans):
        rows = [(f["t"] - t0, *f["tracks"][tid]["xy"]) for f in frames if tid in f["tracks"]]
        players3d.append({"id": f"T{tid}", "team": {0: "A", 1: "B"}.get(team_of.get(tid, 2), "?"),
                          "t": [round(r[0], 2) for r in rows], "x": [round(r[1], 2) for r in rows], "y": [round(r[2], 2) for r in rows]})
    json.dump({"title": Path(video_path).stem, "duration": round(frames[-1]["t"] - t0, 2), "key": {},
               "events": [[0, ""]] + [[round(x["start_s"] - t0, 2), f"plan {x['shot']}"] for x in shot_info if x["analysed"]],
               "players": players3d,
               "ball": [{"t": round(f["t"] - t0, 2), "x": None if f["ball"] is None else round(f["ball"][0], 2),
                         "y": None if f["ball"] is None else round(f["ball"][1], 2), "obs": f["ball_obs"] is not None} for f in frames]},
              open(out / "scene3d.json", "w"), separators=(",", ":"))
    json.dump({"shots": shot_info, "anchors": [{"frame": a.frame, "image_points": [list(map(float, p)) for p in a.img],
                                                "pitch_points_m": [list(map(float, p)) for p in a.pitch]} for a in anchors],
               "pitch": [L, W]}, open(out / "calibration.json", "w"), indent=2)

    if render:
        from .render import render_dashboard  # import tardif
        render_dashboard(video_path, frames, snaps, team_of, colors, summary, s, eff_fps, str(out / "dashboard.mp4"),
                         lambda p: prog(0.7 + 0.29 * p, "Rendu de la vidéo…"))
    prog(1.0, "Terminé")
    return summary
