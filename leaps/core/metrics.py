"""기록 도우미: 계통(누가 누구의 자손인지), 상호정보량, 분포.

지표 시계열 자체는 실행기(``Runner``)가 실험의 ``metrics()`` 를 매 스텝 받아 저장한다.
"""
from __future__ import annotations

import numpy as np


class Lineage:
    """개체 번호(정수, 0 부터 차례로)마다 부모 번호와 태어난 스텝을 기록한다.

    numpy 배열로 들고 있어서 수백만 번 태어나도 가볍고, 실험 상태에 그대로 넣을 수 있다.

        ids = lineage.new(parents=np.array([3, 3, 7]), step=120)   # 새 번호 3개
        lineage.ancestors(ids[0])                                  # [3, 부모의 부모, ...]
    """

    def __init__(self, capacity: int = 1024):
        self.parent = np.full(capacity, -1, dtype=np.int64)
        self.birth = np.zeros(capacity, dtype=np.int64)
        self.n = 0

    def _grow(self, need: int) -> None:
        cap = len(self.parent)
        if need <= cap:
            return
        new = max(need, cap * 2)
        p = np.full(new, -1, dtype=np.int64)
        b = np.zeros(new, dtype=np.int64)
        p[:cap] = self.parent
        b[:cap] = self.birth
        self.parent, self.birth = p, b

    def new(self, parents=None, step: int = 0, count: int | None = None) -> np.ndarray:
        """새 개체 번호들을 만든다. parents 가 None 이면 부모 없음(-1)."""
        if parents is None:
            k = int(count or 0)
            parents = np.full(k, -1, dtype=np.int64)
        parents = np.asarray(parents, dtype=np.int64)
        k = len(parents)
        self._grow(self.n + k)
        ids = np.arange(self.n, self.n + k, dtype=np.int64)
        self.parent[self.n:self.n + k] = parents
        self.birth[self.n:self.n + k] = step
        self.n += k
        return ids

    def ancestors(self, ident: int, max_depth: int = 50) -> list[int]:
        out = []
        cur = int(ident)
        for _ in range(max_depth):
            if cur < 0 or cur >= self.n:
                break
            cur = int(self.parent[cur])
            if cur < 0:
                break
            out.append(cur)
        return out

    def root(self, ident: int, max_depth: int = 100000) -> int:
        cur = int(ident)
        for _ in range(max_depth):
            p = int(self.parent[cur]) if 0 <= cur < self.n else -1
            if p < 0:
                return cur
            cur = p
        return cur

    def roots(self, ids: np.ndarray, max_depth: int = 64) -> np.ndarray:
        """여러 개체의 (최대 max_depth 단계 위) 조상 번호. 계통 색칠에 쓴다."""
        cur = np.asarray(ids, dtype=np.int64).copy()
        for _ in range(max_depth):
            ok = (cur >= 0) & (cur < self.n)
            p = np.where(ok, self.parent[np.clip(cur, 0, max(self.n - 1, 0))], -1)
            move = p >= 0
            if not move.any():
                break
            cur = np.where(move, p, cur)
        return cur


# ---------------------------------------------------------------------- 정보량
def entropy(x: np.ndarray, n: int | None = None) -> float:
    """이산값 x 의 섀넌 엔트로피 (비트)."""
    x = np.asarray(x, dtype=np.int64).ravel()
    if x.size == 0:
        return 0.0
    c = np.bincount(x, minlength=n or 0).astype(np.float64)
    p = c[c > 0] / x.size
    return float(-(p * np.log2(p)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray, na: int | None = None, nb: int | None = None) -> float:
    """이산값 두 배열의 상호정보량 I(A;B) (비트). 음이 아닌 정수여야 한다."""
    a = np.asarray(a, dtype=np.int64).ravel()
    b = np.asarray(b, dtype=np.int64).ravel()
    if a.size == 0:
        return 0.0
    na = na or int(a.max()) + 1
    nb = nb or int(b.max()) + 1
    joint = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(np.float64)
    joint /= joint.sum()
    pa = joint.sum(1, keepdims=True)
    pb = joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def shuffled_mi(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n: int = 10,
                na: int | None = None, nb: int | None = None) -> tuple[float, float]:
    """기준선: b 를 무작위로 섞었을 때 상호정보량의 (평균, 표준편차)."""
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.size == 0:
        return 0.0, 0.0
    vals = [mutual_information(a, rng.permutation(b), na, nb) for _ in range(max(1, n))]
    return float(np.mean(vals)), float(np.std(vals))


def contingency(a: np.ndarray, b: np.ndarray, na: int, nb: int, normalize: str | None = None) -> np.ndarray:
    """교차표 [na, nb]. normalize='row' 면 행 합이 1 (예: 신호 × 포식자 사전 표)."""
    a = np.asarray(a, dtype=np.int64).ravel()
    b = np.asarray(b, dtype=np.int64).ravel()
    t = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(np.float64)
    if normalize == "row":
        s = t.sum(1, keepdims=True)
        t = np.divide(t, s, out=np.zeros_like(t), where=s > 0)
    elif normalize == "all":
        s = t.sum()
        t = t / s if s > 0 else t
    return t


def histogram_row(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """시간×크기 히트맵 한 줄 (예: 덩어리 크기 분포)."""
    h, _ = np.histogram(np.asarray(values), bins=bins)
    return h.astype(np.float32)


class RingBuffer2D:
    """히트맵용 고정 길이 행 버퍼 (최근 rows 개 행). 실험 상태에 넣어도 가볍다."""

    def __init__(self, rows: int, cols: int):
        self.data = np.zeros((rows, cols), dtype=np.float32)
        self.count = 0

    def push(self, row: np.ndarray) -> None:
        self.data = np.roll(self.data, -1, axis=0)
        self.data[-1] = row
        self.count += 1

    def view(self) -> np.ndarray:
        k = min(self.count, len(self.data))
        return self.data[len(self.data) - k:]
