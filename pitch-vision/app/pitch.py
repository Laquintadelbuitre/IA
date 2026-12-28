"""Géométrie du terrain : repères, lignes, homographie et dessin de la carte tactique.

Les coordonnées terrain sont en mètres, origine en haut à gauche du terrain
(x le long de la longueur, y le long de la largeur).
"""
from __future__ import annotations

import cv2
import numpy as np

# Dimensions réglementaires des surfaces (en mètres)
PENALTY_DEPTH, PENALTY_WIDTH = 16.5, 40.32
GOAL_DEPTH, GOAL_WIDTH = 5.5, 18.32
CIRCLE_R = 9.15
PENALTY_SPOT = 11.0


def landmarks(length: float = 105.0, width: float = 68.0) -> list[dict]:
    """Repères que l'utilisateur peut cliquer sur l'image pour calibrer."""
    L, W = length, width
    cx, cy = L / 2, W / 2
    pts: list[tuple[str, float, float]] = [
        ("Coin haut-gauche", 0, 0),
        ("Coin haut-droit", L, 0),
        ("Coin bas-droit", L, W),
        ("Coin bas-gauche", 0, W),
        ("Ligne médiane - haut", cx, 0),
        ("Ligne médiane - bas", cx, W),
        ("Centre du terrain", cx, cy),
        ("Rond central - gauche", cx - CIRCLE_R, cy),
        ("Rond central - droite", cx + CIRCLE_R, cy),
        ("Rond central - haut", cx, cy - CIRCLE_R),
        ("Rond central - bas", cx, cy + CIRCLE_R),
    ]
    for side, x0, s in (("gauche", 0.0, 1), ("droite", L, -1)):
        pts += [
            (f"Surface {side} - angle ext. haut", x0, cy - PENALTY_WIDTH / 2),
            (f"Surface {side} - angle int. haut", x0 + s * PENALTY_DEPTH, cy - PENALTY_WIDTH / 2),
            (f"Surface {side} - angle int. bas", x0 + s * PENALTY_DEPTH, cy + PENALTY_WIDTH / 2),
            (f"Surface {side} - angle ext. bas", x0, cy + PENALTY_WIDTH / 2),
            (f"Petite surface {side} - angle ext. haut", x0, cy - GOAL_WIDTH / 2),
            (f"Petite surface {side} - angle int. haut", x0 + s * GOAL_DEPTH, cy - GOAL_WIDTH / 2),
            (f"Petite surface {side} - angle int. bas", x0 + s * GOAL_DEPTH, cy + GOAL_WIDTH / 2),
            (f"Petite surface {side} - angle ext. bas", x0, cy + GOAL_WIDTH / 2),
            (f"Point de penalty {side}", x0 + s * PENALTY_SPOT, cy),
        ]
    return [{"name": n, "x": round(float(x), 3), "y": round(float(y), 3)} for n, x, y in pts]


def pitch_lines(length: float = 105.0, width: float = 68.0) -> list[np.ndarray]:
    """Polylignes (N×2, en mètres) qui dessinent les marquages du terrain."""
    L, W = length, width
    cx, cy = L / 2, W / 2
    lines: list[np.ndarray] = [
        np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),
        np.array([[cx, 0], [cx, W]], float),
    ]
    t = np.linspace(0, 2 * np.pi, 73)
    lines.append(np.c_[cx + CIRCLE_R * np.cos(t), cy + CIRCLE_R * np.sin(t)])
    for side in (0, 1):
        s = 1 if side == 0 else -1
        x0 = 0.0 if side == 0 else L
        for d, w in ((PENALTY_DEPTH, PENALTY_WIDTH), (GOAL_DEPTH, GOAL_WIDTH)):
            lines.append(np.array([[x0, cy - w / 2], [x0 + s * d, cy - w / 2],
                                   [x0 + s * d, cy + w / 2], [x0, cy + w / 2]], float))
        a = np.arccos((PENALTY_DEPTH - PENALTY_SPOT) / CIRCLE_R)
        ang = np.linspace(-a, a, 30)
        px = x0 + s * PENALTY_SPOT
        lines.append(np.c_[px + s * CIRCLE_R * np.cos(ang), cy + CIRCLE_R * np.sin(ang)])
    return lines


def _well_spread(pts: np.ndarray, quad: tuple[int, ...]) -> bool:
    """Vrai si aucun triplet du quadruplet n'est (quasi) aligné, relativement à l'étendue de l'ensemble."""
    diag2 = float(np.sum((pts.max(0) - pts.min(0)) ** 2)) or 1.0
    from itertools import combinations
    for a, b, c in combinations(quad, 3):
        cross = abs((pts[b, 0] - pts[a, 0]) * (pts[c, 1] - pts[a, 1]) - (pts[b, 1] - pts[a, 1]) * (pts[c, 0] - pts[a, 0]))
        if cross / 2 < 0.004 * diag2:
            return False
    return True


def has_general_position(src: np.ndarray, dst: np.ndarray) -> bool:
    """Il faut au moins 4 repères dont aucun triplet n'est aligné (côté image ET côté terrain)."""
    from itertools import combinations
    n = len(src)
    for quad in combinations(range(n), 4):
        if _well_spread(src, quad) and _well_spread(dst, quad):
            return True
    return False


def fit_homography(img_pts, pitch_pts) -> tuple[np.ndarray, np.ndarray]:
    """Homographie image -> terrain (moindres carrés). Renvoie (H, erreurs en mètres)."""
    src = np.asarray(img_pts, np.float32).reshape(-1, 2)
    dst = np.asarray(pitch_pts, np.float32).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Il faut au moins 4 points de calibration.")
    if len(src) <= 24 and not has_general_position(src, dst):
        raise ValueError("Repères mal répartis : il faut au moins 4 repères dont 3 quelconques ne sont pas alignés "
                         "(évitez par exemple centre + haut + bas du rond central, ou une seule ligne du terrain). "
                         "Ajoutez des repères éloignés les uns des autres.")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("Calibration impossible : points alignés ou dégénérés.")
    err = np.linalg.norm(project(H, src) - dst, axis=1)
    return H, err


def project(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(-1, 2)


def draw_pitch(length: float, width: float, scale: float = 8.0, margin: int = 20,
               bg=(46, 92, 46), fg=(220, 235, 220)) -> np.ndarray:
    w = int(length * scale + 2 * margin)
    h = int(width * scale + 2 * margin)
    img = np.full((h, w, 3), bg, np.uint8)
    for ln in pitch_lines(length, width):
        px = np.round(ln * scale + margin).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [px], False, fg, 2, cv2.LINE_AA)
    return img


class PitchCanvas:
    """Convertit des mètres en pixels sur l'image de la carte tactique."""

    def __init__(self, length: float, width: float, out_w: int):
        margin = 14
        self.scale = (out_w - 2 * margin) / length
        self.margin = margin
        self.length, self.width = length, width
        self.base = draw_pitch(length, width, self.scale, margin)

    def to_px(self, xy) -> tuple[int, int]:
        return int(round(xy[0] * self.scale + self.margin)), int(round(xy[1] * self.scale + self.margin))

    def new(self) -> np.ndarray:
        return self.base.copy()


def overlay_pitch_on_frame(frame: np.ndarray, H_img_to_pitch: np.ndarray, length: float, width: float) -> np.ndarray:
    """Dessine les lignes du terrain reprojetées sur l'image (contrôle visuel de la calibration)."""
    out = frame.copy()
    Hinv = np.linalg.inv(H_img_to_pitch)
    for ln in pitch_lines(length, width):
        p = project(Hinv, ln)
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e5:
            continue
        cv2.polylines(out, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)
    return out
