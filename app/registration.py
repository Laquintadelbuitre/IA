"""Mise en correspondance de deux images (même décor, caméra qui a tourné/zoomé) pour propager une calibration.

Valable si les deux plans viennent d'une caméra à la même position (cas de la caméra principale d'un match) :
l'homographie image -> image relie alors tout le décor. Un plan pris d'une autre position n'est pas
recalé automatiquement (il faut alors cliquer des repères) : on préfère refuser que se tromper.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Match:
    M: np.ndarray          # pixels de l'image source -> pixels de l'image cible
    inliers: int
    ratio: float


def register(src_gray, src_mask, dst_gray, dst_mask, min_inliers: int = 40, min_ratio: float = 0.30):
    sift = cv2.SIFT_create(nfeatures=2500)
    ks, ds = sift.detectAndCompute(src_gray, src_mask)
    kd, dd = sift.detectAndCompute(dst_gray, dst_mask)
    if ds is None or dd is None or len(ks) < 12 or len(kd) < 12:
        return None
    good = []
    for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(ds, dd, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < min_inliers:
        return None
    a = np.float32([ks[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    b = np.float32([kd[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inl = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
    if M is None or inl is None or not np.all(np.isfinite(M)):
        return None
    n = int(inl.sum())
    if n < min_inliers or n / len(good) < min_ratio:
        return None
    return Match(M, n, n / len(good))


def plausible_view(H_img2pitch, width: int, height: int, L: float = 105.0, W: float = 68.0) -> bool:
    """Les quatre coins de l'image, projetés sur le terrain, doivent former un quadrilatère convexe de taille raisonnable."""
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    try:
        p = cv2.perspectiveTransform(corners, np.asarray(H_img2pitch, np.float64)).reshape(-1, 2)
    except cv2.error:
        return False
    if not np.all(np.isfinite(p)) or np.abs(p).max() > 400:
        return False
    cross = []
    for k in range(4):
        a, b, c = p[k], p[(k + 1) % 4], p[(k + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        return False
    area = 0.5 * abs(sum(p[k][0] * p[(k + 1) % 4][1] - p[(k + 1) % 4][0] * p[k][1] for k in range(4)))
    return 80.0 < area < 4.0 * L * W
