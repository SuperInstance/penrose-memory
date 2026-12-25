"""
Penrose Memory — Aperiodic memory palace for AI agents.

A small in-memory store for AI agents that places each embedding on a 2D map.
``recall`` returns the memories nearest the query on that map. Two numbers cannot
keep the neighbourhoods of high-dimensional vectors, so this is not a substitute
for nearest-neighbour search over the embeddings. See the README.

Usage:
    from penrose_memory import PenroseMemory

    pm = PenroseMemory(embedding_dim=1536)
    tile_id = pm.store("hello world", [0.1, 0.2, ...])
    results = pm.recall([0.1, 0.2, ...], max_steps=5)
    for r in results:
        print(r["text"], r["confidence"], r["distance"])
"""

import math
from typing import Any, Dict, List, Optional

PHI = 1.618033988749895
INV_PHI = 0.618033988749895
GOLDEN_ANGLE = 2.399963229728653  # π(3 − √5)


def _wrapping_hash(qx: int, qy: int, a: int, b: int) -> int:
    """|qx*a + qy*b| in wrapping signed 64-bit arithmetic, as the Rust crate does."""
    h = (qx * a + qy * b) & 0xFFFFFFFFFFFFFFFF
    return (1 << 64) - h if h >= (1 << 63) else h


class PenroseMemory:
    """
    Memory store on a 2D map, navigated by distance and heading.
    """

    def __init__(self, embedding_dim: int = 1536):
        self._embedding_dim = embedding_dim
        self._tiles: List[Dict] = []
        self._next_id: int = 1

    def _project_to_2d(self, embedding: List[float]) -> tuple:
        """Linear projection: component i is laid along direction i * GOLDEN_ANGLE."""
        x = 0.0
        y = 0.0
        dim = min(self._embedding_dim, len(embedding))
        for i in range(dim):
            val = embedding[i] if i < len(embedding) else 0.0
            angle = i * GOLDEN_ANGLE
            x += val * math.cos(angle)
            y += val * math.sin(angle)
        scale = 1.0 / math.sqrt(dim) if dim > 0 else 1.0
        return (x * scale, y * scale)

    def _tile_bit(self, qx: int, qy: int) -> bool:
        """Fibonacci word bit at a lattice position via golden-ratio hashing."""
        h = _wrapping_hash(qx, qy, 0x9E3779B97F4A7C15, 0x517CC1B727220A95)
        idx = h % 10000
        current = int(idx * INV_PHI)
        nxt = int((idx + 1) * INV_PHI)
        return nxt != current

    def _three_color(self, qx: int, qy: int) -> int:
        """A hashed label in {0, 1, 2}; neighbours can share it."""
        return _wrapping_hash(qx, qy, 0x517CC1B727220A95, 0x9E3779B97F4A7C15) % 3

    def _quantize(self, x: float, y: float) -> tuple:
        """Quantize continuous 2D coordinates to lattice."""
        return (round(x / PHI), round(y / PHI))

    def _euclidean_distance(self, x1, y1, x2, y2) -> float:
        return math.hypot(x2 - x1, y2 - y1)

    def _heading_to(self, x1, y1, x2, y2) -> float:
        return math.atan2(y2 - y1, x2 - x1)

    def store(self, text: str, embedding: list) -> int:
        """
        Store text with its embedding.

        Projects the embedding to 2D Penrose coordinates and stores it.
        Returns the tile_id.
        """
        x, y = self._project_to_2d(embedding)
        qx, qy = self._quantize(x, y)
        color = self._three_color(qx, qy)
        tile_id = self._next_id
        self._next_id += 1
        self._tiles.append({
            "tile_id": tile_id,
            "text": text,
            "x": x,
            "y": y,
            "color": color,
            "level": 0,
        })
        return tile_id

    def recall(self, query_embedding: list, max_steps: int = 5) -> list:
        """
        Recall memories, nearest first in the 2D projection.

        ``max_steps`` is ignored and kept for compatibility.

        Returns a list of dicts with tile_id, text, confidence
        (exp(-distance**2 / 8)), distance and heading.
        """
        qx, qy = self._project_to_2d(query_embedding)
        results = []
        sigma = 2.0

        for tile in self._tiles:
            dist = self._euclidean_distance(qx, qy, tile["x"], tile["y"])
            results.append({
                "tile_id": tile["tile_id"],
                "text": tile["text"],
                "confidence": math.exp(-dist * dist / (2.0 * sigma * sigma)),
                "distance": dist,
                "heading": self._heading_to(qx, qy, tile["x"], tile["y"]),
            })

        results.sort(key=lambda r: r["distance"])
        return results

    def navigate(self, tile_id: int, distance: float, heading: float) -> list:
        """
        Navigate from a tile by distance and heading (dead reckoning).

        Returns list of tile IDs found within arrival radius.
        """
        start = None
        for tile in self._tiles:
            if tile["tile_id"] == tile_id:
                start = (tile["x"], tile["y"])
                break
        if start is None:
            return []

        dest_x = start[0] + distance * math.cos(heading)
        dest_y = start[1] + distance * math.sin(heading)
        arrival_radius = PHI * 0.5

        return [
            tile["tile_id"]
            for tile in self._tiles
            if self._euclidean_distance(dest_x, dest_y, tile["x"], tile["y"]) <= arrival_radius
        ]

    def consolidate(self) -> int:
        """
        Consolidate nearby memories using golden hierarchy.

        Tiles within φ distance are merged via XOR. Returns count removed.
        """
        if len(self._tiles) < 2:
            return 0

        merge_distance = PHI
        merged = [False] * len(self._tiles)
        new_tiles = []

        for i, tile in enumerate(self._tiles):
            if merged[i] or tile["level"] > 0:
                continue

            cluster_x = tile["x"]
            cluster_y = tile["y"]
            cluster_text = tile["text"]
            cluster_size = 1
            cluster_ids = [i]

            for j in range(i + 1, len(self._tiles)):
                if merged[j] or self._tiles[j]["level"] > 0:
                    continue
                d = self._euclidean_distance(cluster_x, cluster_y, self._tiles[j]["x"], self._tiles[j]["y"])
                if d < merge_distance:
                    cluster_x = (cluster_x * cluster_size + self._tiles[j]["x"]) / (cluster_size + 1)
                    cluster_y = (cluster_y * cluster_size + self._tiles[j]["y"]) / (cluster_size + 1)
                    cluster_text = f"{cluster_text} | {self._tiles[j]['text']}"
                    cluster_size += 1
                    cluster_ids.append(j)

            if cluster_size > 1:
                for idx in cluster_ids:
                    merged[idx] = True
                qx, qy = self._quantize(cluster_x, cluster_y)
                new_tiles.append({
                    "tile_id": self._next_id,
                    "text": cluster_text,
                    "x": cluster_x,
                    "y": cluster_y,
                    "color": self._three_color(qx, qy),
                    "level": 1,
                })
                self._next_id += 1

        before = len(self._tiles)
        self._tiles = [t for i, t in enumerate(self._tiles) if not merged[i]] + new_tiles
        return before - len(self._tiles)

    def __len__(self) -> int:
        return len(self._tiles)
