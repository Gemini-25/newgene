"""실험 1·4 (작업 묶음 B) 공용 도우미. 코어를 고치지 않고 실험 파일 쪽에서 쓰는 작은 도구들.

- ``GenLineage``  : 세대형 실험용 가벼운 계통 기록 (최근 몇 세대의 부모만 들고 있다)
- ``box_sum``     : 토러스 격자에서 정사각형 창 합 (적분 영상, 채널 여러 개를 한 번에)
- ``colormap``    : 0..1 값을 색으로 (개체 색 = 학습률 등)
- ``blit_cells``  : 칸 단위로 키운 이미지에 칸 블록 그리기
- ``draw_glyphs`` : 신호 기호(말풍선) 그리기
- ``js_divergence``: 두 분포의 젠슨-섀넌 발산 (비트)
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------- 계통 (세대형)
class GenLineage:
    """세대형 실험의 계통. 개체 번호 = 세대 × stride + 세대 안 번호.

    매 세대 부모 번호 배열만 최근 ``depth`` 세대치 들고 있어서, 수천 세대를 돌려도 상태가 가볍다
    (코어 ``Lineage`` 는 태어난 모든 개체를 기록하므로 세대마다 수백~수천 개체가 태어나는 실험에는 무겁다).
    """

    def __init__(self, stride: int, depth: int = 32):
        self.stride = int(max(1, stride))
        self.depth = int(max(1, depth))
        self.gen = 0
        self.hist: list[np.ndarray] = []    # hist[-1][i] = 현재 세대 i 의 부모 (이전 세대 번호)

    def ident(self, gen: int, idx: int) -> int:
        return int(gen) * self.stride + int(idx)

    def split(self, ident) -> tuple[int, int]:
        ident = int(ident)
        return ident // self.stride, ident % self.stride

    def next_generation(self, parents: np.ndarray) -> None:
        self.hist.append(np.asarray(parents, dtype=np.int32).copy())
        if len(self.hist) > self.depth:
            self.hist = self.hist[-self.depth:]
        self.gen += 1

    def ancestors(self, ident, max_depth: int = 20) -> list[int]:
        gen, idx = self.split(ident)
        if gen != self.gen:
            return []
        out = []
        cur = idx
        g = gen
        for k in range(1, min(max_depth, len(self.hist)) + 1):
            par = self.hist[-k]
            if cur >= len(par):
                break
            cur = int(par[cur])
            g -= 1
            out.append(self.ident(g, cur))
        return out


# ---------------------------------------------------------------------- 격자 연산
def box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """토러스에서 (2r+1)×(2r+1) 창 합. ``a`` 는 [..., H, W]. 반환 float32 같은 모양."""
    a = np.asarray(a, dtype=np.float32)
    h, w = a.shape[-2:]
    r = int(max(0, min(r, (min(h, w) - 1) // 2)))
    if r == 0:
        return a.copy()
    lead = [(0, 0)] * (a.ndim - 2)
    p = np.pad(a, lead + [(r, r), (r, r)], mode="wrap")
    c = p.cumsum(-2, dtype=np.float64).cumsum(-1)
    c = np.pad(c, lead + [(1, 0), (1, 0)])
    k = 2 * r + 1
    s = c[..., k:k + h, k:k + w] - c[..., 0:h, k:k + w] - c[..., k:k + h, 0:w] + c[..., 0:h, 0:w]
    return s.astype(np.float32)


# ---------------------------------------------------------------------- 정보량
def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """젠슨-섀넌 발산 (비트, 0..1). 합이 0 인 분포가 있으면 0."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ---------------------------------------------------------------------- 그리기
_CMAP = np.array([
    [40, 60, 160],    # 낮음: 남색
    [40, 150, 200],
    [80, 200, 120],
    [230, 220, 60],
    [255, 255, 230],  # 높음: 밝은 노랑
], dtype=np.float32)


def colormap(v: np.ndarray) -> np.ndarray:
    """0..1 → RGB uint8 [..., 3]."""
    v = np.clip(np.nan_to_num(np.asarray(v, dtype=np.float32)), 0.0, 1.0) * (len(_CMAP) - 1)
    i = np.minimum(v.astype(np.int64), len(_CMAP) - 2)
    t = (v - i)[..., None]
    return ((1 - t) * _CMAP[i] + t * _CMAP[i + 1]).astype(np.uint8)


def upscale(img: np.ndarray, s: int) -> np.ndarray:
    """칸 이미지 [H, W, 3] → [H·s, W·s, 3]."""
    if s <= 1:
        return np.ascontiguousarray(img)
    return np.repeat(np.repeat(img, s, axis=0), s, axis=1)


def blit_cells(img: np.ndarray, xs, ys, s: int, colors, inset: int = 0, ox: int = 0, oy: int = 0) -> None:
    """키운 이미지에 칸 (xs, ys) 블록을 칠한다. ``colors`` 는 [3] 또는 [N, 3]. (ox, oy) 는 픽셀 원점."""
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    if xs.size == 0:
        return
    inset = int(max(0, min(inset, (s - 1) // 2)))
    rng_ = np.arange(inset, s - inset)
    gy, gx = np.meshgrid(rng_, rng_, indexing="ij")
    gy = gy.ravel()
    gx = gx.ravel()
    py = (oy + ys[:, None] * s + gy[None, :]).ravel()
    px = (ox + xs[:, None] * s + gx[None, :]).ravel()
    colors = np.asarray(colors, dtype=np.uint8)
    if colors.ndim == 2:
        colors = np.repeat(colors, len(gy), axis=0)
    img[py, px] = colors


# 신호 기호 (5×5 비트맵). 최대 8개.
_GLYPH_ROWS = [
    ["..#..", ".###.", "#####", ".....", "....."],   # ▲
    ["#####", "#...#", "#...#", "#...#", "#####"],   # ■ (테두리)
    ["..#..", "..#..", "#####", "..#..", "..#.."],   # ✚
    ["..#..", ".#.#.", "#...#", ".#.#.", "..#.."],   # ◆
    ["#...#", ".#.#.", "..#..", ".#.#.", "#...#"],   # ✖
    [".###.", "#####", "#####", "#####", ".###."],   # ●
    [".#.#.", ".#.#.", ".#.#.", ".#.#.", ".#.#."],   # ║
    [".....", "#####", ".....", "#####", "....."],   # ═
]
GLYPHS = np.array([[[c == "#" for c in row] for row in g] for g in _GLYPH_ROWS], dtype=bool)
GLYPH_NAMES = ("▲", "■", "✚", "◆", "✖", "●", "║", "═")
SIGNAL_COLORS = np.array([
    [255, 235, 59], [0, 229, 255], [255, 64, 129], [118, 255, 3],
    [213, 0, 249], [255, 255, 255], [255, 145, 0], [100, 181, 246],
], dtype=np.uint8)


def glyph_mask(k: int, s: int) -> np.ndarray:
    """신호 k (0부터) 의 기호를 s×s 로 줄이거나 키운 bool 마스크."""
    g = GLYPHS[k % len(GLYPHS)]
    if s <= 1:
        return np.ones((1, 1), dtype=bool)
    idx = (np.arange(s) * g.shape[0]) // s
    return g[idx][:, idx]


def draw_glyphs(img: np.ndarray, xs, ys, kinds, s: int) -> None:
    """칸 (xs, ys) 위치에 신호 기호를 그린다 (kinds = 0부터 신호 번호)."""
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    kinds = np.asarray(kinds, dtype=np.int64)
    for k in np.unique(kinds):
        sel = kinds == k
        m = glyph_mask(int(k), s)
        gy, gx = np.nonzero(m)
        py = (ys[sel, None] * s + gy[None, :]).ravel()
        px = (xs[sel, None] * s + gx[None, :]).ravel()
        img[py, px] = SIGNAL_COLORS[int(k) % len(SIGNAL_COLORS)]


# ---------------------------------------------------------------------- 표본 고리 버퍼
class SampleRing:
    """최근 표본 ``capacity`` 개를 열(column)별 정수 배열로 들고 있는 고리 버퍼 (상호정보량 측정 창).

        ring = SampleRing(3000, ("sig", "ctx", "isl"))
        ring.push(sig=s, ctx=c, isl=i)       # 같은 길이 배열들
        s, c, i = ring.view("sig", "ctx", "isl")
    """

    def __init__(self, capacity: int, columns: tuple[str, ...], dtype=np.int16):
        self.capacity = int(max(1, capacity))
        self.cols = {k: np.zeros(self.capacity, dtype=dtype) for k in columns}
        self.pos = 0
        self.size = 0
        self.total = 0

    def push(self, **cols: np.ndarray) -> None:
        n = len(next(iter(cols.values())))
        if n == 0:
            return
        self.total += n
        if n >= self.capacity:
            for k, v in cols.items():
                self.cols[k][:] = np.asarray(v)[-self.capacity:]
            self.pos, self.size = 0, self.capacity
            return
        idx = (self.pos + np.arange(n)) % self.capacity
        for k, v in cols.items():
            self.cols[k][idx] = v
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def view(self, *names: str) -> tuple[np.ndarray, ...]:
        if self.size < self.capacity:
            return tuple(self.cols[k][:self.size] for k in names)
        return tuple(np.roll(self.cols[k], -self.pos) for k in names)

    def __len__(self) -> int:
        return self.size
