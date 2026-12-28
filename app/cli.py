"""Ligne de commande : analyser un extrait sans l'interface web.

    python -m app.cli video.mp4 --calib calibration.json --out sortie --start 12 --seconds 10 --stride 2

calibration.json : {"anchors": [{"at_s": 2.5, "points": [{"px": 312, "py": 357, "x": 0, "y": 30.34}, ...]}, ...]}
px, py = pixels de l'image à l'instant at_s ; x, y = mètres sur le terrain. Un jeu par plan de caméra
différent (les plans sans jeu sont recalés seuls s'ils viennent de la même caméra, sinon signalés).
Forme courte : {"points": [...]} = repères de la première image analysée.
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2

from .pipeline import Anchor, Settings, process_video


def load_calibration(path: str, fps: float = 25.0, start_s: float = 0.0):
    """-> liste d'ancres (Anchor). Formats acceptés :
    {"points": [...]}                                  repères de la 1re image analysée
    {"anchors": [{"at_s": 2.5, "points": [...]}, ...]} plusieurs jeux, à des instants (plans) différents"""
    data = json.load(open(path, encoding="utf-8"))
    out = []
    if "anchors" in data:
        for a in data["anchors"]:
            pts = a["points"]
            frame = int(round(a["at_s"] * fps)) if "at_s" in a else int(a["frame"])
            out.append(Anchor(frame, [(p["px"], p["py"]) for p in pts], [(p["x"], p["y"]) for p in pts]))
    elif "points" in data:
        pts = data["points"]
        out.append(Anchor(int(start_s * fps), [(p["px"], p["py"]) for p in pts], [(p["x"], p["y"]) for p in pts]))
    else:
        raise ValueError("Calibration illisible : attendu {'points': [...]} ou {'anchors': [{'at_s', 'points'}]}.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pitch Vision : analyse d'un extrait de match")
    ap.add_argument("video")
    ap.add_argument("--calib", required=True, help="fichier JSON de calibration")
    ap.add_argument("--out", default="sortie")
    ap.add_argument("--start", type=float, default=0.0, help="début de l'extrait (s)")
    ap.add_argument("--seconds", type=float, default=15.0, help="durée analysée (s)")
    ap.add_argument("--stride", type=int, default=2, help="une image sur N")
    ap.add_argument("--tiles", type=int, default=0, help="0 = aucune, 2 ou 3 = découpe en tuiles")
    ap.add_argument("--cache", default="", help="dossier de cache des détections (reprise possible)")
    ap.add_argument("--no-shots", action="store_true", help="ne pas découper en plans")
    ap.add_argument("--no-register", action="store_true", help="pas de recalage automatique des plans")
    ap.add_argument("--static-camera", action="store_true")
    ap.add_argument("--unknown-scale", action="store_true", help="repères non métriques : pas de distances")
    ap.add_argument("--no-render", action="store_true", help="ne pas produire la vidéo tableau de bord")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args(argv)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    anchors = load_calibration(a.calib, fps, a.start)
    s = Settings(start_seconds=a.start, max_seconds=a.seconds, stride=a.stride, tiles=a.tiles, cache_dir=a.cache,
                 static_camera=a.static_camera, scale_known=not a.unknown_scale,
                 auto_shots=not a.no_shots, auto_register=not a.no_register)
    if a.weights:
        s.weights = a.weights
    last = [0.0]

    def prog(p, m):
        if p - last[0] >= 0.05 or p >= 1:
            last[0] = p
            print(f"[{p * 100:5.1f}%] {m}", file=sys.stderr)

    summary = process_video(a.video, None, None, s, a.out, progress=prog, render=not a.no_render, anchors=anchors)
    print(json.dumps({k: summary[k] for k in ("possession_pct", "passes", "ball_visible_pct", "duration_s")} | {"plans": [(x["shot"], x["analysed"], x["reason"]) for x in summary["shots"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
