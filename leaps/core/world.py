"""세계: 2D 토러스 격자(가장자리가 반대편과 이어진다).

좌표 규약: ``x`` 는 열(0..W-1), ``y`` 는 행(0..H-1). 배열은 ``layer[y, x]``.
렌더링 이미지도 ``image[y, x]`` 이고, 화면 클릭 좌표 (x, y) 가 그대로 이 좌표다.

칸마다 자원 채널(먹이, 덤불, 나무, 장벽 등)을 둘 수 있고, 확산·재생·감쇠 규칙과
반경 안 이웃 검색을 제공한다. 개체는 실험이 위치 배열(px, py)로 따로 들고 있는다.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


class TorusGrid:
    def __init__(self, height: int, width: int):
        self.h = int(height)
        self.w = int(width)
        self.layers: dict[str, np.ndarray] = {}

    # --- 채널 ---
    @property
    def shape(self) -> tuple[int, int]:
        return (self.h, self.w)

    def add(self, name: str, value: float = 0.0, dtype=np.float32) -> np.ndarray:
        self.layers[name] = np.full((self.h, self.w), value, dtype=dtype)
        return self.layers[name]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.layers[name]

    def __setitem__(self, name: str, arr: np.ndarray) -> None:
        arr = np.asarray(arr)
        if arr.shape != (self.h, self.w):
            raise ValueError(f"채널 모양 {arr.shape} != {(self.h, self.w)}")
        self.layers[name] = arr

    def __contains__(self, name: str) -> bool:
        return name in self.layers

    # --- 좌표 ---
    def wrap(self, x, y):
        return np.mod(x, self.w), np.mod(y, self.h)

    def delta(self, x0, y0, x1, y1):
        """(x0,y0) → (x1,y1) 최단 변위 (토러스). 벡터화."""
        dx = np.mod(np.asarray(x1) - np.asarray(x0) + self.w // 2, self.w) - self.w // 2
        dy = np.mod(np.asarray(y1) - np.asarray(y0) + self.h // 2, self.h) - self.h // 2
        return dx, dy

    def dist2(self, x0, y0, x1, y1):
        dx, dy = self.delta(x0, y0, x1, y1)
        return dx * dx + dy * dy

    # --- 확산·재생·감쇠 ---
    def diffuse(self, name: str, rate: float) -> None:
        """4-이웃 확산. rate ∈ [0, 0.25]."""
        if rate <= 0:
            return
        a = self.layers[name]
        lap = (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)
        a += np.float32(min(rate, 0.25)) * lap

    def regrow(self, name: str, rate: float, cap: float = 1.0, mask: np.ndarray | None = None,
               rng: np.random.Generator | None = None) -> None:
        """재생. ``rng`` 가 있으면 칸마다 확률 rate 로 cap 까지 채우고(점 먹이),
        없으면 연속적으로 rate·(cap - a) 만큼 늘린다(로지스틱)."""
        a = self.layers[name]
        if rng is not None:
            hit = rng.random(a.shape) < rate
            if mask is not None:
                hit &= mask
            a[hit] = cap
        else:
            inc = np.float32(rate) * (cap - a)
            if mask is not None:
                inc = inc * mask
            a += inc

    def decay(self, name: str, rate: float) -> None:
        self.layers[name] *= np.float32(1.0 - rate)

    # --- 붓 (직접 개입) ---
    def paint(self, name: str, x: int, y: int, radius: int, value: float, mode: str = "set") -> int:
        """원 모양 붓. 칠한 칸 수를 돌려준다. mode: set | add | max."""
        dx, dy = disk_offsets(int(radius))
        xs, ys = self.wrap(x + dx, y + dy)
        a = self.layers[name]
        if mode == "set":
            a[ys, xs] = value
        elif mode == "add":
            np.add.at(a, (ys, xs), value)
        elif mode == "max":
            a[ys, xs] = np.maximum(a[ys, xs], value)
        else:
            raise ValueError(mode)
        return len(xs)

    def disk(self, x: int, y: int, radius: int):
        dx, dy = disk_offsets(int(radius))
        return self.wrap(x + dx, y + dy)

    # --- 감각 ---
    def sense(self, name: str, px, py, offsets: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """개체마다 주변 칸 값. 반환 [N, K] (K = len(offsets))."""
        dx, dy = offsets
        xs = np.mod(np.asarray(px)[:, None] + dx[None, :], self.w)
        ys = np.mod(np.asarray(py)[:, None] + dy[None, :], self.h)
        return self.layers[name][ys, xs]

    # --- 개체 위치 도우미 ---
    def count(self, px, py, weights=None) -> np.ndarray:
        """칸마다 개체 수(또는 가중합). [H, W]."""
        flat = np.asarray(py) * self.w + np.asarray(px)
        c = np.bincount(flat.ravel(), weights=None if weights is None else np.asarray(weights).ravel(),
                        minlength=self.h * self.w)
        return c.reshape(self.h, self.w)

    def index_grid(self, px, py, fill: int = -1) -> np.ndarray:
        """칸마다 그 칸에 있는 개체 번호(여럿이면 마지막). 클릭 → 개체 찾기, 충돌 판정에 쓴다."""
        g = np.full((self.h, self.w), fill, dtype=np.int64)
        if len(px):
            g[np.asarray(py), np.asarray(px)] = np.arange(len(px))
        return g

    def pairs_within(self, px, py, qx, qy, radius: float, chunk: int = 2048):
        """P 점들과 Q 점들 사이에서 거리 ≤ radius 인 쌍. 반환 (i, j, d2)."""
        px = np.asarray(px); py = np.asarray(py); qx = np.asarray(qx); qy = np.asarray(qy)
        r2 = radius * radius
        I, J, D = [], [], []
        for s in range(0, len(px), chunk):
            d2 = self.dist2(px[s:s + chunk, None], py[s:s + chunk, None], qx[None, :], qy[None, :])
            i, j = np.nonzero(d2 <= r2)
            I.append(i + s); J.append(j); D.append(d2[i, j])
        if not I:
            e = np.zeros(0, dtype=np.int64)
            return e, e, e
        return np.concatenate(I), np.concatenate(J), np.concatenate(D)

    def nearest(self, px, py, qx, qy, radius: float | None = None):
        """P 점마다 가장 가까운 Q 점. 반환 (j, dx, dy, d2); 반경 밖이거나 Q 가 없으면 j = -1."""
        n = len(px)
        j = np.full(n, -1, dtype=np.int64)
        dxo = np.zeros(n, dtype=np.int64); dyo = np.zeros(n, dtype=np.int64)
        d2o = np.full(n, np.inf)
        if n == 0 or len(qx) == 0:
            return j, dxo, dyo, d2o
        px = np.asarray(px); py = np.asarray(py); qx = np.asarray(qx); qy = np.asarray(qy)
        for s in range(0, n, 1024):
            dx, dy = self.delta(px[s:s + 1024, None], py[s:s + 1024, None], qx[None, :], qy[None, :])
            d2 = dx * dx + dy * dy
            k = np.argmin(d2, axis=1)
            rows = np.arange(len(k))
            j[s:s + 1024] = k
            dxo[s:s + 1024] = dx[rows, k]
            dyo[s:s + 1024] = dy[rows, k]
            d2o[s:s + 1024] = d2[rows, k]
        if radius is not None:
            far = d2o > radius * radius
            j[far] = -1
        return j, dxo, dyo, d2o


@lru_cache(maxsize=64)
def _disk(radius: int):
    r = int(radius)
    ys, xs = np.mgrid[-r:r + 1, -r:r + 1]
    m = xs * xs + ys * ys <= r * r + r * 0.5
    return xs[m].astype(np.int64), ys[m].astype(np.int64)


def disk_offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """반경 안 칸 변위 (dx, dy). 반경 0 이면 자기 칸만."""
    dx, dy = _disk(int(radius))
    return dx.copy(), dy.copy()


# 4방향 (북, 동, 남, 서) 과 제자리
DIRS4 = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], dtype=np.int64)
DIRS5 = np.array([[0, 0], [0, -1], [1, 0], [0, 1], [-1, 0]], dtype=np.int64)
MOORE8 = np.array([[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]], dtype=np.int64)
