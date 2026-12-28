"""Suivi multi-objets minimal : association IoU + apparence (couleurs maillot/short) + prédiction à vitesse constante.

Principe de prudence : quand deux associations sont presque aussi plausibles l'une que l'autre
(croisement de joueurs), on **ferme** les fragments concernés au lieu de deviner. Un trou vaut mieux
qu'un échange d'identité : les fragments sont ensuite regroupés en joueurs par une revue humaine.

Sans dépendance externe pour ne pas dépendre de l'API d'une bibliothèque de suivi.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e6


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class _Track:
    def __init__(self, tid: int, box: np.ndarray, app: np.ndarray | None):
        self.id = tid
        self.box = box.astype(float)
        self.vel = np.zeros(4)
        self.app = None if app is None else app.astype(float)
        self.hits = 1
        self.lost = 0

    def predict(self) -> np.ndarray:
        return self.box + self.vel


class SimpleTracker:
    def __init__(self, fps: float, max_lost_s: float = 1.0, iou_min: float = 0.2, min_hits: int = 2,
                 appearance_weight: float = 0.5, app_scale: float = 40.0, ambiguity_margin: float = 0.12):
        self.max_lost = max(2, int(round(fps * max_lost_s)))
        self.iou_min = iou_min
        self.min_hits = min_hits
        self.w_app = appearance_weight
        self.app_scale = app_scale
        self.margin = ambiguity_margin      # 0 = désactive la rupture sur ambiguïté
        self.tracks: list[_Track] = []
        self._next = 1
        self.breaks = 0                     # nombre de fragments fermés pour ambiguïté

    def _cost(self, pred: np.ndarray, boxes: np.ndarray, feats: np.ndarray | None) -> np.ndarray:
        iou = iou_matrix(pred, boxes)
        cost = 1.0 - iou
        if feats is not None and self.w_app > 0:
            for i, t in enumerate(self.tracks):
                if t.app is not None:
                    d = np.linalg.norm(feats - t.app, axis=1) / self.app_scale
                    cost[i] += self.w_app * np.clip(d, 0, 1.5)
        cost[iou < self.iou_min] = BIG       # association implausible
        return cost

    def update(self, boxes: np.ndarray, feats: np.ndarray | None = None) -> list[tuple[int, np.ndarray, int]]:
        """boxes : N×4 (xyxy), feats : N×D (apparence) ou None.
        Renvoie [(id, box, indice_de_détection)] pour les détections rattachées à un fragment confirmé."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        feats = None if feats is None else np.asarray(feats, float).reshape(len(boxes), -1)
        n_t, n_d = len(self.tracks), len(boxes)
        matched: dict[int, _Track] = {}
        ambiguous_tracks: set[int] = set()
        ambiguous_dets: set[int] = set()

        if n_t and n_d:
            pred = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
            cost = self._cost(pred, boxes, feats)
            plausible = cost < BIG
            if self.margin > 0:
                for j in range(n_d):                      # une détection, deux fragments plausibles
                    idx = np.where(plausible[:, j])[0]
                    if len(idx) >= 2:
                        c = np.sort(cost[idx, j])
                        if c[1] - c[0] < self.margin:
                            ambiguous_dets.add(j)
                            ambiguous_tracks.update(int(i) for i in idx if cost[i, j] - c[0] < self.margin)
                for i in range(n_t):                      # un fragment, deux détections plausibles
                    idx = np.where(plausible[i])[0]
                    if len(idx) >= 2:
                        c = np.sort(cost[i, idx])
                        if c[1] - c[0] < self.margin:
                            ambiguous_tracks.add(i)
                            ambiguous_dets.update(int(j) for j in idx if cost[i, j] - c[0] < self.margin)
            rows = [i for i in range(n_t) if i not in ambiguous_tracks]
            cols = [j for j in range(n_d) if j not in ambiguous_dets]
            if rows and cols:
                sub = cost[np.ix_(rows, cols)]
                r, c = linear_sum_assignment(sub)
                for ri, ci in zip(r, c):
                    if sub[ri, ci] < BIG:
                        matched[cols[ci]] = self.tracks[rows[ri]]

        for j, t in matched.items():
            new = boxes[j]
            t.vel = 0.6 * t.vel + 0.4 * (new - t.box)
            t.box, t.hits, t.lost = new, t.hits + 1, 0
            if feats is not None:
                t.app = feats[j] if t.app is None else 0.8 * t.app + 0.2 * feats[j]
        used = {id(t) for t in matched.values()}
        survivors: list[_Track] = []
        for i, t in enumerate(self.tracks):
            if i in ambiguous_tracks:
                self.breaks += 1                          # fragment fermé : on ne devine pas
                continue
            if id(t) not in used:
                t.lost += 1
                t.box = t.predict()
            survivors.append(t)
        self.tracks = survivors
        for j in range(n_d):
            if j not in matched:
                t = _Track(self._next, boxes[j], None if feats is None else feats[j])
                self._next += 1
                self.tracks.append(t)
                matched[j] = t
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]
        return [(t.id, boxes[j], j) for j, t in sorted(matched.items()) if t.hits >= self.min_hits]
