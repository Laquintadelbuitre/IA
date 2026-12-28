"""Ligne de commande : analyser un extrait sans l'interface web.

    python -m app.cli video.mp4 --calib calibration.json --out sortie --start 12 --seconds 10 --stride 2

calibration.json : {"points": [{"px": 312, "py": 357, "x": 0, "y": 30.34}, ...]}
(px, py = pixels de la PREMIÈRE image analysée ; x, y = mètres sur le terrain).
"""
from __future__ import annotations

import argparse
import json
import sys

from .pipeline import Settings, process_video


def load_calibration(path: str):
    data = json.load(open(path, encoding="utf-8"))
    if "points" in data:
        pts = data["points"]
        return [(p["px"], p["py"]) for p in pts], [(p["x"], p["y"]) for p in pts]
    if "image_points" in data:                       # format écrit par calibration.json en sortie
        return [tuple(p) for p in data["image_points"]], [tuple(p) for p in data["pitch_points_m"]]
    raise ValueError("Calibration illisible : attendu {'points': [{px, py, x, y}, ...]}.")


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
    ap.add_argument("--static-camera", action="store_true")
    ap.add_argument("--unknown-scale", action="store_true", help="repères non métriques : pas de distances")
    ap.add_argument("--no-render", action="store_true", help="ne pas produire la vidéo tableau de bord")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args(argv)

    img, pitch = load_calibration(a.calib)
    s = Settings(start_seconds=a.start, max_seconds=a.seconds, stride=a.stride, tiles=a.tiles, cache_dir=a.cache,
                 static_camera=a.static_camera, scale_known=not a.unknown_scale)
    if a.weights:
        s.weights = a.weights
    last = [0.0]

    def prog(p, m):
        if p - last[0] >= 0.05 or p >= 1:
            last[0] = p
            print(f"[{p * 100:5.1f}%] {m}", file=sys.stderr)

    summary = process_video(a.video, img, pitch, s, a.out, progress=prog, render=not a.no_render)
    print(json.dumps({k: summary[k] for k in ("possession_pct", "passes", "ball_visible_pct", "duration_s")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
