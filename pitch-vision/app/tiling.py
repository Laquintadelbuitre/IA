"""Détection par tuiles : conserve le détail des joueurs lointains sur une image 4K.

Le détecteur de base est appliqué à l'image entière (joueurs proches, grands) et à des tuiles qui se
chevauchent (joueurs lointains, petits). Les résultats sont ramenés dans le repère de l'image complète
puis fusionnés : suppression des doublons (IoU) et des boîtes tronquées par le bord d'une tuile.
"""
from __future__ import annotations

import numpy as np

from .tracker import iou_matrix


def tile_grid(width: int, height: int, cols: int, rows: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Tuiles (x1, y1, x2, y2) couvrant l'image, avec le chevauchement demandé (fraction de la tuile)."""
    tw = width / (1 + (cols - 1) * (1 - overlap))
    th = height / (1 + (rows - 1) * (1 - overlap))
    out = []
    for r in range(rows):
        for c in range(cols):
            x1 = int(round(c * tw * (1 - overlap)))
            y1 = int(round(r * th * (1 - overlap)))
            out.append((x1, y1, min(width, int(round(x1 + tw))), min(height, int(round(y1 + th)))))
    return out


def merge_boxes(boxes: np.ndarray, conf: np.ndarray, iou_thr: float = 0.5, contain_thr: float = 0.9):
    """NMS glouton par confiance + suppression des boîtes (quasi) contenues dans une boîte plus grande."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4), conf
    order = np.argsort(-conf)
    boxes, conf = boxes[order], conf[order]
    keep: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    iou = iou_matrix(boxes, boxes)
    for i in range(len(boxes)):
        drop = False
        for k in keep:
            if iou[i, k] >= iou_thr:
                drop = True
                break
            ix = max(0.0, min(boxes[i, 2], boxes[k, 2]) - max(boxes[i, 0], boxes[k, 0]))
            iy = max(0.0, min(boxes[i, 3], boxes[k, 3]) - max(boxes[i, 1], boxes[k, 1]))
            small = min(area[i], area[k]) + 1e-9
            if ix * iy / small >= contain_thr and area[i] < area[k]:
                drop = True
                break
        if not drop:
            keep.append(i)
    return boxes[keep], conf[keep]


def merge_balls(boxes: np.ndarray, conf: np.ndarray, min_dist: float = 10.0):
    """Un ballon ne apparaît qu'une fois : on garde le plus confiant dans un petit rayon."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4), conf
    order = np.argsort(-conf)
    boxes, conf = boxes[order], conf[order]
    ctr = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    keep: list[int] = []
    for i in range(len(boxes)):
        if all(np.hypot(*(ctr[i] - ctr[k])) > min_dist for k in keep):
            keep.append(i)
    return boxes[keep], conf[keep]


class TiledDetector:
    def __init__(self, base, tiles: tuple[int, int] = (3, 2), overlap: float = 0.2, include_full: bool = True):
        self.base, self.tiles, self.overlap, self.include_full = base, tuple(tiles), overlap, include_full

    def __call__(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        regions = [(0, 0, w, h)] if self.include_full else []
        regions += tile_grid(w, h, self.tiles[0], self.tiles[1], self.overlap)
        pb, pc, bb, bc = [], [], [], []
        for x1, y1, x2, y2 in regions:
            a, b, c, d = self.base(frame[y1:y2, x1:x2])
            off = np.array([x1, y1, x1, y1], float)
            if len(a):
                pb.append(a + off); pc.append(b)
            if len(c):
                bb.append(c + off); bc.append(d)
        P, Pc = merge_boxes(np.concatenate(pb) if pb else np.zeros((0, 4)), np.concatenate(pc) if pc else np.zeros(0))
        B, Bc = merge_balls(np.concatenate(bb) if bb else np.zeros((0, 4)), np.concatenate(bc) if bc else np.zeros(0))
        return P, Pc, B, Bc
