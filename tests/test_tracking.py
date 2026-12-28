import numpy as np

from app.tiling import TiledDetector, merge_boxes, tile_grid
from app.tracker import SimpleTracker


def _crossing(tracker, n=40):
    """Deux joueurs de couleurs différentes qui se croisent. Renvoie, par joueur, les identifiants vus."""
    seen = {0: [], 1: []}
    for k in range(n):
        a = np.array([100 + 8 * k, 200, 130 + 8 * k, 280], float)
        b = np.array([420 - 8 * k, 205, 450 - 8 * k, 285], float)
        out = tracker.update(np.array([a, b]), np.array([[200.0, 80, 80], [60, 120, 200]]))
        for tid, box, j in out:
            seen[j].append(tid)
    return seen


def test_crossing_never_swaps_identity():
    tr = SimpleTracker(12.5, ambiguity_margin=0.02, appearance_weight=1.0)
    seen = _crossing(tr)
    # un fragment ne doit jamais passer d'un joueur à l'autre : chaque id n'appartient qu'à un seul joueur
    ids0, ids1 = set(seen[0]), set(seen[1])
    assert not (ids0 & ids1), (ids0, ids1)


def test_tiles_cover_image_and_merge_duplicates():
    tiles = tile_grid(1280, 720, 3, 2, 0.2)
    assert len(tiles) == 6
    xs = [t[0] for t in tiles] + [t[2] for t in tiles]
    assert min(xs) == 0 and max(xs) == 1280
    boxes = np.array([[10, 10, 50, 100], [12, 11, 52, 101], [300, 10, 340, 100]], float)
    keep, _ = merge_boxes(boxes, np.array([0.9, 0.5, 0.8]))
    assert len(keep) == 2


def test_tiled_detector_offsets_boxes():
    calls = []

    def base(img):
        calls.append(img.shape[:2])
        h, w = img.shape[:2]
        return np.array([[w * 0.4, h * 0.4, w * 0.5, h * 0.7]]), np.array([0.9]), np.zeros((0, 4)), np.zeros(0)

    det = TiledDetector(base, tiles=(2, 1), overlap=0.2, include_full=False)
    P, C, B, Bc = det(np.zeros((100, 400, 3), np.uint8))
    assert len(calls) == 2 and len(P) == 2
    assert P[:, 0].max() > 200          # la boîte de la tuile de droite est replacée dans l'image entière
