import math

from app.ball import select_ball, interpolate_short_gaps


def test_follows_true_trajectory_and_rejects_isolated_false_positives():
    fps = 12.5
    cands = []
    for k in range(60):
        c = []
        if k not in range(25, 31):                       # ballon non détecté pendant 6 images
            c.append((10 + 0.5 * k, 20 + 0.2 * k, 0.7))  # vrai ballon
        if k in (10, 11):                                # faux positif isolé, loin de la trajectoire
            c.append((50.0, 5.0, 0.6))
        cands.append(c)
    sel = select_ball(cands, fps)
    for k in range(60):
        if k in range(25, 31):
            assert sel[k] is None
        else:
            x, y, _ = cands[k][sel[k]]
            assert math.hypot(x - (10 + 0.5 * k), y - (20 + 0.2 * k)) < 1e-6, k


def test_no_candidates_gives_no_ball():
    assert select_ball([[] for _ in range(20)], 12.5) == [None] * 20


def test_interpolation_is_display_only_and_short():
    pts = [(0, 0), None, None, (3, 3), None, None, None, None, None, None, (9, 9)]
    out = interpolate_short_gaps(pts, max_gap=3)
    assert out[1] == (1, 1) and out[4] is None
