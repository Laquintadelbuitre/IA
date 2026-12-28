"""Cache disque des détections par blocs : une analyse interrompue reprend sans refaire la détection."""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

BLOCK = 25


class DetectionCache:
    def __init__(self, root: str | Path, video_path: str, params: dict):
        st = os.stat(video_path)
        key = hashlib.sha1(repr((os.path.basename(video_path), st.st_size, sorted(params.items()))).encode()).hexdigest()[:16]
        self.dir = Path(root) / key
        self.dir.mkdir(parents=True, exist_ok=True)
        self._blocks: dict[int, dict] = {}
        self._dirty: set[int] = set()
        self.hits = 0
        self.misses = 0

    def _path(self, b: int) -> Path:
        return self.dir / f"block_{b:06d}.pkl"

    def _load(self, b: int) -> dict:
        if b not in self._blocks:
            p = self._path(b)
            self._blocks[b] = pickle.load(open(p, "rb")) if p.exists() else {}
        return self._blocks[b]

    def get(self, i: int):
        v = self._load(i // BLOCK).get(i)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, i: int, value) -> None:
        b = i // BLOCK
        self._load(b)[i] = value
        self._dirty.add(b)
        if i % BLOCK == BLOCK - 1:
            self.flush()

    def flush(self) -> None:
        for b in list(self._dirty):
            tmp = self._path(b).with_suffix(".tmp")
            pickle.dump(self._blocks[b], open(tmp, "wb"))
            os.replace(tmp, self._path(b))     # écriture atomique : un bloc est complet ou absent
        self._dirty.clear()
