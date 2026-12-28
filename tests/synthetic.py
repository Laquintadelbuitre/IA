"""Scène synthétique : un terrain vu par une caméra qui panote, avec des joueurs et un ballon connus."""
from __future__ import annotations

import cv2
import numpy as np

from app.pitch import draw_pitch

SCALE, MARGIN = 10.0, 20
WIN_W, WIN_H = 640, 400
Y0 = 140            # fenêtre verticale fixe
X0 = 100            # départ de la fenêtre
PAN_PER_FRAME = 2   # pixels / image
FPS = 25.0

# joueurs : (équipe, x0, y0, vx, vy) en mètres / m·s⁻¹
PLAYERS = [
    (0, 30, 25, 1.0, 0.0), (0, 36, 32, 0.5, 0.2), (0, 42, 40, 0.0, 0.0), (0, 33, 45, 0.8, -0.3),
    (1, 34, 28, 0.9, 0.0), (1, 40, 36, 0.3, 0.1), (1, 45, 44, 0.0, 0.0), (1, 38, 22, 0.6, 0.4),
]
TEAM_BGR = {0: (40, 40, 220), 1: (235, 235, 235)}


def world() -> np.ndarray:
    img = draw_pitch(105, 68, SCALE, MARGIN)
    rng = np.random.default_rng(1)
    noise = rng.integers(-18, 18, img.shape[:2] + (1,)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def m2px(x, y):
    return x * SCALE + MARGIN, y * SCALE + MARGIN


def ball_pos(t):
    # le ballon passe du joueur 0 vers le joueur 1 de l'équipe A
    a = np.array(PLAYERS[0][1:3]) + np.array(PLAYERS[0][3:5]) * t
    b = np.array(PLAYERS[1][1:3]) + np.array(PLAYERS[1][3:5]) * t
    u = np.clip((t - 1.0) / 1.0, 0, 1)
    return (a * (1 - u) + b * u) + np.array([0.6, 0.0])


def render_frame(world_img: np.ndarray, k: int):
    t = k / FPS
    ox = X0 + PAN_PER_FRAME * k
    scene = world_img.copy()
    boxes, labels = [], []
    for team, x, y, vx, vy in PLAYERS:
        px, py = m2px(x + vx * t, y + vy * t)
        x1, x2, y1, y2 = int(px - 8), int(px + 8), int(py - 38), int(py)
        cv2.rectangle(scene, (x1, y1), (x2, y2), TEAM_BGR[team], -1)
        boxes.append([x1 - ox, y1 - Y0, x2 - ox, y2 - Y0])
        labels.append(team)
    bx, by = m2px(*ball_pos(t))
    cv2.circle(scene, (int(bx), int(by)), 5, (0, 255, 255), -1)
    frame = scene[Y0:Y0 + WIN_H, ox:ox + WIN_W].copy()
    ball_box = [bx - ox - 5, by - Y0 - 5, bx - ox + 5, by - Y0 + 5]
    return frame, np.array(boxes, float), np.array(ball_box, float)


def write_video(path: str, n_frames: int = 75) -> None:
    w = world()
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIN_W, WIN_H))
    for k in range(n_frames):
        vw.write(render_frame(w, k)[0])
    vw.release()


class StubDetector:
    """Renvoie les boîtes exactes de la scène synthétique (compte les appels pour connaître l'image)."""

    def __init__(self):
        self.k = 0
        self.w = world()

    def __call__(self, frame):
        _, boxes, ball = render_frame(self.w, self.k)
        self.k += 1
        return boxes, np.full(len(boxes), 0.9), ball.reshape(1, 4), np.array([0.8])


def calibration_pairs():
    """Paires (pixel image à l'image 0, mètres terrain)."""
    pitch = [(30, 20), (60, 20), (60, 50), (30, 50), (45, 35)]
    img = [(m2px(x, y)[0] - X0, m2px(x, y)[1] - Y0) for x, y in pitch]
    return img, pitch


def multi_shot_video(path: str, n_a: int = 30, n_b: int = 30, n_c: int = 12, zoom: float = 1.25):
    """3 plans : large (caméra A), même caméra zoomée après une coupe, puis gros plan. Renvoie les détections attendues."""
    w = world()
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIN_W, WIN_H))
    dets = []
    for k in range(n_a):
        f, boxes, ball = render_frame(w, k)
        vw.write(f)
        dets.append((boxes, np.full(len(boxes), 0.9), ball.reshape(1, 4), np.array([0.8])))
    cx, cy = WIN_W / 2, WIN_H / 2
    A = np.array([[zoom, 0, cx - zoom * cx], [0, zoom, cy - zoom * cy]], np.float32)
    for k in range(n_a, n_a + n_b):
        f, boxes, ball = render_frame(w, k)
        f = cv2.warpAffine(f, A, (WIN_W, WIN_H), borderMode=cv2.BORDER_REPLICATE)
        vw.write(f)

        def tb(b):
            b = np.asarray(b, float).reshape(-1, 4).copy()
            b[:, [0, 2]] = b[:, [0, 2]] * zoom + (cx - zoom * cx)
            b[:, [1, 3]] = b[:, [1, 3]] * zoom + (cy - zoom * cy)
            return b
        dets.append((tb(boxes), np.full(len(boxes), 0.9), tb(ball), np.array([0.8])))
    rng = np.random.default_rng(3)
    for k in range(n_c):                                   # gros plan : pas de pelouse, un joueur énorme
        f = np.full((WIN_H, WIN_W, 3), (60, 90, 150), np.uint8)
        f = np.clip(f.astype(np.int16) + rng.integers(-25, 25, f.shape), 0, 255).astype(np.uint8)
        vw.write(f)
        dets.append((np.array([[150.0, 20, 450, 390]]), np.array([0.95]), np.zeros((0, 4)), np.zeros(0)))
    vw.release()
    return dets


class ReplayDetector:
    def __init__(self, dets):
        self.dets, self.k = dets, 0

    def __call__(self, frame):
        d = self.dets[self.k]
        self.k += 1
        return d
