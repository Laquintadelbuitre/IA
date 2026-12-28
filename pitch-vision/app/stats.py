"""Statistiques estimées à partir des positions (heuristiques simples, pas des annotations d'événements)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

POSSESSION_RADIUS_M = 3.0   # joueur le plus proche du ballon, en dessous de ce rayon = possesseur
DUEL_RADIUS_M = 2.5         # adversaire à moins de ce rayon du ballon = duel
MIN_PASS_M = 3.0            # déplacement minimal du ballon pour compter une passe
MAX_SPEED_MS = 12.0         # vitesses supérieures ignorées (erreurs de suivi)


@dataclass
class Snapshot:
    """État cumulé à une image donnée."""
    possession_frames: list = field(default_factory=lambda: [0, 0])
    passes: list = field(default_factory=lambda: [0, 0])
    turnovers: list = field(default_factory=lambda: [0, 0])
    duels_won: list = field(default_factory=lambda: [0, 0])
    owner: int | None = None          # track id du possesseur
    owner_team: int | None = None
    in_duel: bool = False
    ball_visible: bool = False

    def copy(self) -> "Snapshot":
        return Snapshot(list(self.possession_frames), list(self.passes), list(self.turnovers),
                        list(self.duels_won), self.owner, self.owner_team, self.in_duel, self.ball_visible)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def analyse(frames: list[dict], team_of: dict[int, int], fps: float) -> tuple[list[Snapshot], dict]:
    """frames : [{"t", "tracks": {tid: {"xy": (x,y)}}, "ball": (x,y)|None}].  team_of : tid -> 0/1/2."""
    n = len(frames)
    need = max(1, round(0.2 * fps))        # persistance avant de changer de possesseur
    hold = max(1, round(0.5 * fps))        # ballon libre toléré avant de perdre le possesseur
    max_gap = max(1, round(1.5 * fps))

    # 1) candidat de possession image par image
    raw: list[int | None] = [None] * n
    for k, f in enumerate(frames):
        b = f["ball_obs"] if "ball_obs" in f else f.get("ball")
        if b is None:
            continue
        best = None
        for tid, tr in f["tracks"].items():
            if team_of.get(tid, 2) == 2:
                continue
            d = _dist(tr["xy"], b)
            if d <= POSSESSION_RADIUS_M and (best is None or d < best[0]):
                best = (d, tid)
        raw[k] = best[1] if best else None

    # 2) hystérésis
    owner: list[int | None] = [None] * n
    cur, pend, cnt, free = None, None, 0, 0
    for k in range(n):
        c = raw[k]
        if c is None:
            free += 1
            if free > hold:
                cur = None
            pend, cnt = None, 0
        else:
            free = 0
            if c == cur:
                pend, cnt = None, 0
            else:
                cnt = cnt + 1 if c == pend else 1
                pend = c
                if cnt >= need:
                    cur, pend, cnt = c, None, 0
        owner[k] = cur

    # 3) comptage cumulé
    snaps: list[Snapshot] = []
    s = Snapshot()
    last_owner, last_end, last_ball = None, -10**9, None
    duel_run, duel_gap = 0, 0
    for k, f in enumerate(frames):
        o = owner[k]
        ot = team_of.get(o, 2) if o is not None else None
        ball = f["ball_obs"] if "ball_obs" in f else f.get("ball")
        if o is not None:
            if o != last_owner and last_owner is not None:
                lt = team_of.get(last_owner, 2)
                gap_ok = (k - last_end) <= max_gap
                if lt == ot and lt in (0, 1) and gap_ok and last_ball is not None and ball is not None \
                        and _dist(last_ball, ball) >= MIN_PASS_M:
                    s.passes[lt] += 1
                elif lt != ot and lt in (0, 1) and gap_ok:
                    s.turnovers[lt] += 1
            last_owner, last_end = o, k
            if ball is not None and raw[k] == o:   # ballon réellement au pied du possesseur
                last_ball = ball
            if ot in (0, 1):
                s.possession_frames[ot] += 1

        # duels : possesseur + adversaire proche du ballon
        in_duel = False
        if o is not None and ot in (0, 1) and ball is not None:
            for tid, tr in f["tracks"].items():
                tt = team_of.get(tid, 2)
                if tt in (0, 1) and tt != ot and _dist(tr["xy"], ball) <= DUEL_RADIUS_M:
                    in_duel = True
                    break
        if in_duel:
            duel_run, duel_gap = duel_run + 1, 0
        else:
            duel_gap += 1
            if duel_run and duel_gap > max(1, round(1.0 * fps)):
                if ot in (0, 1):
                    s.duels_won[ot] += 1
                duel_run = 0
        s.owner, s.owner_team, s.in_duel, s.ball_visible = o, ot, in_duel, ball is not None
        snaps.append(s.copy())
    if duel_run and n:
        lt = snaps[-1].owner_team
        if lt in (0, 1):
            snaps[-1].duels_won[lt] += 1

    # 4) physique par joueur
    players: dict[int, dict] = {}
    series: dict[int, list] = {}
    for f in frames:
        for tid, tr in f["tracks"].items():
            series.setdefault(tid, []).append((f["t"], tr["xy"]))
    for tid, seq in series.items():
        if len(seq) < 2:
            continue
        xy = np.array([p for _, p in seq], float)
        k = min(5, len(xy))
        ker = np.ones(k) / k
        sm = np.c_[np.convolve(xy[:, 0], ker, "same"), np.convolve(xy[:, 1], ker, "same")] if k > 1 else xy
        dist, vmax = 0.0, 0.0
        for i in range(1, len(seq)):
            dt = seq[i][0] - seq[i - 1][0]
            if dt <= 0:
                continue
            d = float(np.linalg.norm(sm[i] - sm[i - 1]))
            v = d / dt
            if v <= MAX_SPEED_MS:
                dist += d
                vmax = max(vmax, v)
        players[tid] = {"team": team_of.get(tid, 2), "seconds_visible": round(seq[-1][0] - seq[0][0], 2),
                        "distance_m": round(dist, 1), "max_speed_kmh": round(vmax * 3.6, 1)}

    final = snaps[-1] if snaps else Snapshot()
    tot = sum(final.possession_frames) or 1
    summary = {
        "possession_pct": [round(100 * final.possession_frames[i] / tot, 1) for i in (0, 1)],
        "possession_frames": final.possession_frames,
        "passes": final.passes,
        "turnovers": final.turnovers,
        "duels_won": final.duels_won,
        "ball_visible_pct": round(100 * sum(1 for f in frames if (f["ball_obs"] if "ball_obs" in f else f.get("ball")) is not None) / max(n, 1), 1),
        "players": players,
        "caveats": [
            "Estimations sur un extrait court : possession, passes et duels reposent sur une heuristique de proximité du ballon.",
            "Les identifiants peuvent changer après une occultation ou une coupe.",
            "La précision dépend de la calibration du terrain et de la détection du ballon.",
        ],
    }
    return snaps, summary
