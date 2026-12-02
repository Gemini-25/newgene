"""유전자: 이름 붙은 구간으로 나뉜 실수 벡터.

개체군 유전자는 ``float32`` 배열 ``G[n, spec.size]`` 로 둔다. 구간은 ``spec.get(G, "이름")`` 으로 꺼낸다.
합체 실험은 ``spec_a.concat(spec_b)`` 로 구간을 이어 붙이기만 하면 된다(코어를 고치지 않는다).

구간마다 초기화 방식, 범위, 돌연변이 세기(``mut``)가 따로 있다.
``discrete`` 구간(예: Hinton·Nowlan 의 1/0/? 자리)은 값이 선택지 중 하나이고, 돌연변이는 다시 뽑기다.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Segment:
    name: str
    size: int
    init: str = "normal"          # "normal" | "uniform" | "const" | "choice"
    a: float = 0.0                # normal: 평균 / uniform: 하한 / const: 값
    b: float = 1.0                # normal: 표준편차 / uniform: 상한
    lo: float = -math.inf         # 자르기 하한
    hi: float = math.inf          # 자르기 상한
    mut: float = 1.0              # 구간별 돌연변이 세기 배수 (전체 sigma 에 곱함)
    discrete: tuple | None = None  # 이산 선택지 (예: (0.0, 1.0, 2.0))
    probs: tuple | None = None     # init="choice" 일 때 선택지 확률
    label: str = ""               # 화면 표시용 이름

    def __post_init__(self):
        if self.size < 0:
            raise ValueError("size < 0")
        if self.init == "choice" and not self.discrete:
            raise ValueError(f"{self.name}: init='choice' 는 discrete 가 필요하다")


class GenomeSpec:
    """구간 목록. 불변으로 취급한다."""

    def __init__(self, segments: Iterable[Segment]):
        self.segments: tuple[Segment, ...] = tuple(segments)
        names = [s.name for s in self.segments]
        if len(set(names)) != len(names):
            raise ValueError(f"구간 이름 중복: {names}")
        self.slices: dict[str, slice] = {}
        i = 0
        for s in self.segments:
            self.slices[s.name] = slice(i, i + s.size)
            i += s.size
        self.size = i
        self._by_name = {s.name: s for s in self.segments}

    # --- 정보 ---
    @property
    def names(self) -> list[str]:
        return [s.name for s in self.segments]

    def segment(self, name: str) -> Segment:
        return self._by_name[name]

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    def __repr__(self) -> str:
        return "GenomeSpec(" + ", ".join(f"{s.name}:{s.size}" for s in self.segments) + ")"

    def __eq__(self, other) -> bool:
        return isinstance(other, GenomeSpec) and self.segments == other.segments

    def __hash__(self) -> int:
        return hash(self.segments)

    # --- 접근 ---
    def get(self, G: np.ndarray, name: str) -> np.ndarray:
        """구간 보기(view). ``G`` 는 [n, size] 또는 [size]."""
        return G[..., self.slices[name]]

    def set(self, G: np.ndarray, name: str, value) -> None:
        G[..., self.slices[name]] = value

    def split(self, G: np.ndarray) -> dict[str, np.ndarray]:
        return {n: G[..., sl] for n, sl in self.slices.items()}

    def join(self, parts: dict[str, np.ndarray]) -> np.ndarray:
        """구간별 배열을 하나의 유전자 배열로."""
        first = next(iter(parts.values()))
        lead = first.shape[:-1]
        G = np.zeros(lead + (self.size,), dtype=np.float32)
        for n, sl in self.slices.items():
            G[..., sl] = parts[n]
        return G

    # --- 만들기 ---
    def random(self, n: int, rng: np.random.Generator) -> np.ndarray:
        G = np.zeros((n, self.size), dtype=np.float32)
        for s in self.segments:
            sl = self.slices[s.name]
            if s.size == 0:
                continue
            if s.init == "normal":
                v = rng.normal(s.a, s.b, size=(n, s.size))
            elif s.init == "uniform":
                v = rng.uniform(s.a, s.b, size=(n, s.size))
            elif s.init == "const":
                v = np.full((n, s.size), s.a)
            elif s.init == "choice":
                v = rng.choice(np.asarray(s.discrete, dtype=np.float32), size=(n, s.size), p=s.probs)
            else:
                raise ValueError(f"알 수 없는 init: {s.init}")
            G[:, sl] = np.clip(v, s.lo, s.hi)
        return G

    def clip(self, G: np.ndarray) -> np.ndarray:
        for s in self.segments:
            if math.isfinite(s.lo) or math.isfinite(s.hi):
                sl = self.slices[s.name]
                G[..., sl] = np.clip(G[..., sl], s.lo, s.hi)
        return G

    # --- 변이 ---
    def mutate(
        self,
        G: np.ndarray,
        rng: np.random.Generator,
        sigma: float,
        rate: float = 1.0,
        scales: dict[str, float] | None = None,
    ) -> np.ndarray:
        """새 배열을 돌려준다.

        연속 구간: 각 자리마다 확률 ``rate`` 로 N(0, sigma·mut·scale) 를 더한다.
        이산 구간: 각 자리마다 확률 ``min(1, sigma·mut·scale)`` 로 선택지에서 다시 뽑는다.
        ``scales`` 로 구간별 세기를 실행 중에 바꿀 수 있다(조정 슬라이더).
        """
        G = np.array(G, dtype=np.float32, copy=True)
        if sigma <= 0 or G.size == 0:
            return G
        lead = G.shape[:-1]
        for s in self.segments:
            if s.size == 0:
                continue
            sl = self.slices[s.name]
            scale = s.mut * (scales.get(s.name, 1.0) if scales else 1.0)
            if scale <= 0:
                continue
            shape = lead + (s.size,)
            if s.discrete:
                p = min(1.0, sigma * scale)
                hit = rng.random(shape) < p
                if hit.any():
                    vals = rng.choice(np.asarray(s.discrete, dtype=np.float32), size=int(hit.sum()))
                    sub = G[..., sl]
                    sub[hit] = vals
                    G[..., sl] = sub
            else:
                noise = rng.normal(0.0, sigma * scale, size=shape).astype(np.float32)
                if rate < 1.0:
                    noise *= rng.random(shape) < rate
                G[..., sl] += noise
        return self.clip(G)

    def crossover(
        self,
        A: np.ndarray,
        B: np.ndarray,
        rng: np.random.Generator,
        mode: str = "segment",
    ) -> np.ndarray:
        """자식 유전자. ``A``,``B`` 는 같은 모양 [n, size].

        - ``segment`` : 구간마다 부모 하나를 고른다(구간이 통째로 유전).
        - ``uniform`` : 자리마다 부모 하나.
        - ``onepoint``: 한 점 교차.
        """
        A = np.asarray(A, dtype=np.float32)
        B = np.asarray(B, dtype=np.float32)
        child = np.array(A, copy=True)
        lead = A.shape[:-1]
        if mode == "segment":
            for s in self.segments:
                sl = self.slices[s.name]
                pick = rng.random(lead + (1,)) < 0.5
                child[..., sl] = np.where(pick, B[..., sl], A[..., sl])
        elif mode == "uniform":
            pick = rng.random(A.shape) < 0.5
            child = np.where(pick, B, A)
        elif mode == "onepoint":
            cut = rng.integers(0, self.size + 1, size=lead + (1,))
            idx = np.arange(self.size)
            child = np.where(idx < cut, A, B)
        else:
            raise ValueError(f"알 수 없는 교차 방식: {mode}")
        return child.astype(np.float32)

    # --- 합체 ---
    def concat(self, other: "GenomeSpec", prefix_self: str = "", prefix_other: str = "") -> "GenomeSpec":
        """두 유전자 구간을 이어 붙인다. 이름이 겹치면 접두사로 구분한다."""
        segs = [_renamed(s, prefix_self + s.name) for s in self.segments]
        segs += [_renamed(s, prefix_other + s.name) for s in other.segments]
        return GenomeSpec(segs)

    def subset(self, names: Sequence[str]) -> "GenomeSpec":
        return GenomeSpec([self._by_name[n] for n in names])

    def extract(self, G: np.ndarray, sub: "GenomeSpec", prefix: str = "") -> np.ndarray:
        """합쳐진 유전자에서 ``sub`` 구간들만 뽑아 ``sub`` 형식 배열로."""
        return np.concatenate([G[..., self.slices[prefix + s.name]] for s in sub.segments], axis=-1)

    # --- 저장 ---
    def to_dict(self) -> dict:
        return {"segments": [_seg_to_dict(s) for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict) -> "GenomeSpec":
        return cls([_seg_from_dict(x) for x in d["segments"]])

    def save(self, path: str | Path, G: np.ndarray, **extra) -> None:
        path = Path(path)
        np.savez_compressed(path, genomes=np.asarray(G, dtype=np.float32), spec=json.dumps(self.to_dict()),
                            **{k: np.asarray(v) for k, v in extra.items()})

    @staticmethod
    def load(path: str | Path) -> tuple["GenomeSpec", np.ndarray]:
        with np.load(path, allow_pickle=False) as z:
            spec = GenomeSpec.from_dict(json.loads(str(z["spec"])))
            return spec, np.array(z["genomes"])


def _renamed(s: Segment, name: str) -> Segment:
    d = asdict(s)
    d["name"] = name
    return Segment(**d)


def _seg_to_dict(s: Segment) -> dict:
    d = asdict(s)
    for k in ("lo", "hi"):
        if not math.isfinite(d[k]):
            d[k] = None
    return d


def _seg_from_dict(d: dict) -> Segment:
    d = dict(d)
    d["lo"] = -math.inf if d.get("lo") is None else d["lo"]
    d["hi"] = math.inf if d.get("hi") is None else d["hi"]
    for k in ("discrete", "probs"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    return Segment(**d)
