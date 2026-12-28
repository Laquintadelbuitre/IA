"""Découpe en plans (coupes de réalisation) et jugement de l'exploitabilité d'un plan.

Une séquence télé enchaîne des plans (large, gros plan, autre caméra). Chaque plan a sa propre
géométrie : suivi et calibration se font plan par plan.
"""
from __future__ import annotations

import cv2
import numpy as np

THUMB = (64, 36)


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)


def _hist(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1).ravel()


def cut_score(prev: np.ndarray, cur: np.ndarray, hp: np.ndarray, hc: np.ndarray) -> float:
    """Score de rupture 0..1 : combine l'écart d'histogramme couleur et l'écart de pixels.

    Un panoramique rapide change beaucoup les pixels mais peu la répartition des couleurs ;
    une coupe change presque toujours les deux."""
    d_hist = 0.5 * float(np.abs(hp - hc).sum())                   # distance en variation totale, 0..1
    d_pix = float(np.abs(prev - cur).mean()) / 255.0
    return min(1.0, d_hist * 1.6) * 0.6 + min(1.0, d_pix * 5.0) * 0.4


def _geometric_jump(prev_g: np.ndarray, cur_g: np.ndarray) -> bool:
    """Saut de caméra sans changement de couleurs (changement de zoom/cadrage d'une même caméra) :
    le déplacement estimé entre deux images consécutives est trop grand pour un mouvement réel."""
    pts = cv2.goodFeaturesToTrack(prev_g, 200, 0.01, 6)
    if pts is None or len(pts) < 15:
        return False
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.reshape(-1) == 1
    if ok.sum() < 12:
        return True
    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M is None:
        return True
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    shift = float(np.hypot(M[0, 2], M[1, 2])) / prev_g.shape[1]
    ratio = float(inl.sum()) / max(int(ok.sum()), 1)
    return not (0.92 <= scale <= 1.08) or shift > 0.18 or ratio < 0.5


def detect_cuts(video_path: str, start_frame: int = 0, end_frame: int | None = None, threshold: float = 0.38,
                min_gap: int = 6, geo_gap: int = 20) -> list[int]:
    """Indices (absolus) des premières images de chaque nouveau plan."""
    cap = cv2.VideoCapture(video_path)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cuts: list[int] = []
    prev = hprev = gprev = None
    i = start_frame - 1
    while True:
        ok, fr = cap.read()
        i += 1
        if not ok or (end_frame is not None and i >= end_frame):
            break
        t, h = _thumb(fr), _hist(fr)
        g = cv2.cvtColor(cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None and (not cuts or i - cuts[-1] >= min_gap):
            since = (i - cuts[-1]) if cuts else 10**9
            # un saut géométrique n'est cru qu'après ~1 s sans coupe (les gros plans agités l'imitent)
            if cut_score(prev, t, hprev, h) >= threshold or (since >= geo_gap and _geometric_jump(gprev, g)):
                cuts.append(i)
        prev, hprev, gprev = t, h, g
    cap.release()
    return cuts


def grass_fraction(frame: np.ndarray) -> float:
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 33) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 45) & (hsv[..., 2] > 40)
    return float(m.mean())


def shot_is_usable(grass: float, person_heights_rel: list[float], min_grass: float = 0.30, max_person_h: float = 0.28, min_persons: int = 3) -> tuple[bool, str]:
    """Plan exploitable = beaucoup de pelouse et joueurs petits (plan large). Sinon : gros plan / public / autre."""
    if grass < min_grass:
        return False, f"peu de pelouse ({grass:.0%}) : gros plan ou plan hors terrain"
    if len(person_heights_rel) < min_persons:
        return False, "trop peu de joueurs visibles : plan serré ou hors terrain"
    if person_heights_rel and float(np.median(person_heights_rel)) > max_person_h:
        return False, "joueurs trop grands dans l'image : gros plan"
    return True, "plan large exploitable"
