"""Sélection du ballon par décodage de Viterbi avec un état « ballon absent ».

À chaque image le détecteur peut proposer plusieurs candidats (dont des faux positifs : tache blanche
immobile, autre ballon, reflet). On choisit la trajectoire la plus plausible dans le temps :
- coût d'émission faible pour un candidat confiant, coût fixe pour « absent » ;
- coût de transition croissant avec la vitesse implicite, très élevé au-delà d'une vitesse physique ;
- pénalité pour un candidat quasi immobile pendant très longtemps (tache blanche).
Mieux vaut déclarer le ballon absent qu'inventer une position.
"""
from __future__ import annotations

import math

import numpy as np

MISSING = -1


def _static_penalty(cands: list[list[tuple]], fps: float, radius: float = 0.5, window_s: float = 6.0,
                    frac: float = 0.9, penalty: float = 1.0) -> list[list[float]]:
    n = len(cands)
    half = max(2, int(round(window_s * fps / 2)))
    out: list[list[float]] = [[0.0] * len(c) for c in cands]
    for k in range(n):
        lo, hi = max(0, k - half), min(n, k + half + 1)
        if hi - lo < 2 * half:           # fenêtre incomplète (bords) : pas de verdict
            continue
        for ci, (x, y, _) in enumerate(cands[k]):
            seen = sum(1 for j in range(lo, hi) if any(math.hypot(x - a, y - b) <= radius for a, b, _ in cands[j]))
            if seen >= frac * (hi - lo):
                out[k][ci] = penalty
    return out


def select_ball(cands: list[list[tuple]], fps: float, vmax: float = 33.0, miss_cost: float = 1.4,
                start_cost: float = 4.0, max_skip_s: float = 0.7) -> list[int | None]:
    """cands[k] = [(x_m, y_m, confiance), ...]. Renvoie, par image, l'indice du candidat retenu ou None.

    Programmation dynamique exacte : chaque image est soit « ballon absent » (coût `miss_cost`), soit un
    candidat. Un candidat se rattache à un candidat des `max_skip_s` dernières secondes (images intermédiaires
    absentes, vitesse implicite plausible) ou ouvre un nouveau segment au coût `start_cost`. Un candidat isolé
    sur quelques images coûte donc plus cher qu'un ballon absent et n'est pas retenu.
    """
    n = len(cands)
    if n == 0:
        return []
    step = vmax / fps
    G = max(1, int(round(max_skip_s * fps)))
    static = _static_penalty(cands, fps)

    def emis(k: int, c: int) -> float:
        return -0.7 * math.log(max(cands[k][c][2], 0.05)) + static[k][c]

    def trans(a: tuple, b: tuple, g: int) -> float:
        r = math.hypot(a[0] - b[0], a[1] - b[1]) / (step * g)
        return 0.3 * r if r <= 1.0 else 3.0 + 2.0 * (r - 1.0)

    C: list[list[float]] = [[math.inf] * len(c) for c in cands]
    Cb: list[list[tuple | None]] = [[None] * len(c) for c in cands]   # None = nouveau segment
    best_any = [0.0] * n                    # meilleur coût pour expliquer les images 0..k
    best_kind: list[tuple | None] = [None] * n   # état optimal à k : ("M",) ou (k, c)
    for k in range(n):
        prev = best_any[k - 1] if k else 0.0
        for c in range(len(cands[k])):
            best, arg = prev + start_cost, None
            for g in range(1, min(G, k) + 1):
                for p in range(len(cands[k - g])):
                    v = C[k - g][p] + (g - 1) * miss_cost + trans(cands[k - g][p], cands[k][c], g)
                    if v < best:
                        best, arg = v, (k - g, p)
            C[k][c], Cb[k][c] = best + emis(k, c), arg
        m = prev + miss_cost
        best_any[k], best_kind[k] = m, ("M",)
        for c in range(len(cands[k])):
            if C[k][c] < best_any[k]:
                best_any[k], best_kind[k] = C[k][c], (k, c)

    out: list[int | None] = [None] * n
    k = n - 1
    while k >= 0:
        st = best_kind[k]
        if st == ("M",):
            k -= 1
            continue
        kk, c = st
        while True:                          # remonte le segment, les images sautées restent absentes
            out[kk] = c
            arg = Cb[kk][c]
            if arg is None:
                break
            kk, c = arg
        k = kk - 1
    return out


def interpolate_short_gaps(points: list, max_gap: int) -> list:
    """Interpolation d'affichage des trous courts. Ne doit JAMAIS servir de preuve (voir stats)."""
    out = list(points)
    known = [i for i, p in enumerate(points) if p is not None]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap + 1:
            for i in range(a + 1, b):
                u = (i - a) / (b - a)
                out[i] = (points[a][0] * (1 - u) + points[b][0] * u, points[a][1] * (1 - u) + points[b][1] * u)
    return out
