"""Rendu de la vidéo « tableau de bord » : image annotée + carte tactique + bandeau de statistiques."""
from __future__ import annotations

import subprocess

import cv2
import numpy as np

from .pitch import PitchCanvas, project

FONT = cv2.FONT_HERSHEY_SIMPLEX
CANVAS_W, CANVAS_H = 1920, 960
BG = (28, 22, 18)
TXT = (235, 235, 235)
DIM = (150, 150, 150)


def _text(img, s, org, scale=0.6, color=TXT, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _fit(img: np.ndarray, w: int, h: int) -> tuple[np.ndarray, float]:
    sc = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (int(img.shape[1] * sc), int(img.shape[0] * sc)), interpolation=cv2.INTER_AREA), sc


def _writer(path: str, w: int, h: int, fps: float):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _bar(img, x, y, w, h, frac, c0, c1):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    split = int(w * frac)
    cv2.rectangle(img, (x, y), (x + split, y + h), c0, -1)
    cv2.rectangle(img, (x + split, y), (x + w, y + h), c1, -1)


def render_dashboard(video_path, frames, snaps, team_of, colors, summary, settings, fps, out_path, progress=None):
    L, W = settings.pitch_length, settings.pitch_width
    map_w = 740
    pc = PitchCanvas(L, W, map_w)
    cap = cv2.VideoCapture(video_path)
    first_h, first_w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    proc = _writer(out_path, CANVAS_W, CANVAS_H, fps)
    wanted = {f["i"]: k for k, f in enumerate(frames)}
    last = frames[-1]["i"]
    name = {0: "Equipe A", 1: "Equipe B"}
    n_done, i = 0, frames[0]["i"] - 1
    if frames[0]["i"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]["i"])
    try:
        while True:
            ok, frame = cap.read()
            i += 1
            if not ok or i > last:
                break
            if i not in wanted:
                continue
            k = wanted[i]
            f, sn = frames[k], snaps[k]
            canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, np.uint8)

            # --- image annotée
            ann = frame.copy()
            for tid, tr in f["tracks"].items():
                x1, y1, x2, y2 = [int(v) for v in tr["box"]]
                col = colors.get(team_of.get(tid, 2), (200, 200, 200))
                cv2.ellipse(ann, ((x1 + x2) // 2, y2), (max((x2 - x1) // 2, 6), max((x2 - x1) // 5, 3)), 0, -20, 200, col, 3, cv2.LINE_AA)
                if tid == sn.owner:
                    cv2.drawMarker(ann, ((x1 + x2) // 2, y1 - 12), (0, 220, 255), cv2.MARKER_TRIANGLE_DOWN, 16, 3)
            if f.get("ball_px"):
                cv2.circle(ann, tuple(int(v) for v in f["ball_px"]), 9, (0, 220, 255), 2, cv2.LINE_AA)
            vid, sc = _fit(ann, 1120, 640)
            canvas[60:60 + vid.shape[0], 20:20 + vid.shape[1]] = vid

            # --- carte tactique
            m = pc.new()
            corners = np.array([[0, 0], [first_w, 0], [first_w, first_h], [0, first_h]], np.float32)
            poly = project(f["H"], corners)
            if np.all(np.isfinite(poly)) and np.abs(poly).max() < 500:
                ov = m.copy()
                cv2.fillPoly(ov, [np.array([pc.to_px(p) for p in poly], np.int32)], (255, 255, 255))
                m = cv2.addWeighted(ov, 0.12, m, 0.88, 0)
            for tid, tr in f["tracks"].items():
                col = colors.get(team_of.get(tid, 2), (200, 200, 200))
                c = pc.to_px(tr["xy"])
                cv2.circle(m, c, 7, col, -1, cv2.LINE_AA)
                cv2.circle(m, c, 7, (20, 20, 20), 1, cv2.LINE_AA)
                if tid == sn.owner:
                    cv2.circle(m, c, 11, (0, 220, 255), 2, cv2.LINE_AA)
            if f["ball"] is not None:
                cv2.circle(m, pc.to_px(f["ball"]), 5, (0, 220, 255), -1, cv2.LINE_AA)
            canvas[60:60 + m.shape[0], 1160:1160 + m.shape[1]] = m

            # --- en-tête
            _text(canvas, "PITCH VISION", (20, 36), 0.8, (120, 200, 120), 2)
            _text(canvas, f"{f['t']:05.1f}s / {summary['duration_s']:.1f}s", (1180, 36), 0.7)
            _text(canvas, "MAPA TACTICO - positions estimees", (1160, 60 + m.shape[0] + 24), 0.5, DIM)

            # --- bandeau de statistiques
            y0 = 720
            cv2.line(canvas, (20, y0 - 10), (CANVAS_W - 20, y0 - 10), (70, 70, 70), 1)
            tot = max(sum(sn.possession_frames), 1)
            pa = sn.possession_frames[0] / tot
            _text(canvas, "POSSESSION ESTIMEE", (30, y0 + 20), 0.55, DIM)
            _text(canvas, f"{100 * pa:.0f} %", (30, y0 + 70), 1.1, colors[0], 2)
            _text(canvas, f"{100 * (1 - pa):.0f} %", (330, y0 + 70), 1.1, colors[1], 2)
            _bar(canvas, 30, y0 + 90, 420, 14, pa if sum(sn.possession_frames) else .5, colors[0], colors[1])
            _text(canvas, name[0], (30, y0 + 130), 0.55, colors[0])
            _text(canvas, name[1], (330, y0 + 130), 0.55, colors[1])

            def stat_block(x, title, vals):
                _text(canvas, title, (x, y0 + 20), 0.55, DIM)
                _text(canvas, f"{name[0]}", (x, y0 + 60), 0.55, colors[0])
                _text(canvas, f"{vals[0]}", (x + 160, y0 + 60), 0.8)
                _text(canvas, f"{name[1]}", (x, y0 + 100), 0.55, colors[1])
                _text(canvas, f"{vals[1]}", (x + 160, y0 + 100), 0.8)

            stat_block(520, "PASSES (heuristique)", sn.passes)
            stat_block(800, "DUELS GAGNES", sn.duels_won)
            stat_block(1080, "PERTES DE BALLE", sn.turnovers)
            _text(canvas, "ETAT DU BALLON", (1400, y0 + 20), 0.55, DIM)
            if not sn.ball_visible:
                st, col = "Non detecte", DIM
            elif sn.owner_team in (0, 1):
                st, col = f"Possession {name[sn.owner_team]}", colors[sn.owner_team]
            else:
                st, col = "Libre", TXT
            _text(canvas, st, (1400, y0 + 65), 0.8, col, 2)
            if sn.in_duel:
                _text(canvas, "DUEL EN COURS", (1400, y0 + 105), 0.6, (80, 80, 255), 2)
            _text(canvas, "Estimations automatiques - extrait court, a interpreter avec prudence.", (30, CANVAS_H - 18), 0.5, DIM)

            proc.stdin.write(canvas.tobytes())
            n_done += 1
            if progress and n_done % 10 == 0:
                progress(n_done / len(frames))
    finally:
        cap.release()
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError("Échec de l'encodage vidéo (ffmpeg).")
