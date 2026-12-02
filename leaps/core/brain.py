"""뇌: 고정 구조의 작은 신경망(전방향 또는 순환). 개체군 전체를 한 번에 계산한다.

가중치마다 가소성 여부와 학습률을 유전자가 정한다. 학습 규칙은 보상 조절 헤비안:

    Δw_ij = η_ij · r · x_i · y_j        (r = 보상 신호, η = 유전자가 정한 학습률)

구조 (은닉층이 있을 때):
    입력 x [n_in] (+ 이전 은닉 h [n_hidden], 순환일 때) + 편향 1 → W1 → 은닉 h
    은닉 h + 편향 1 → W2 → 출력 y
은닉층이 0 이면 입력 + 편향 → W → 출력.

유전자 연결: ``spec.weight_segment()`` / ``spec.plastic_segment()`` / ``spec.lr_segment()`` 로 구간을 만들어
GenomeSpec 에 넣고, ``Brains.from_genomes(spec, G, gspec)`` 로 개체군 뇌를 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .genome import GenomeSpec, Segment

_ACTS = {
    "tanh": np.tanh,
    "relu": lambda z: np.maximum(z, 0.0),
    "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "linear": lambda z: z,
}


@dataclass(frozen=True)
class BrainSpec:
    n_in: int
    n_hidden: int
    n_out: int
    recurrent: bool = False
    hidden_act: str = "tanh"
    out_act: str = "tanh"
    w_max: float = 4.0         # 학습으로 커질 수 있는 가중치 절댓값 상한

    def layer_shapes(self) -> list[tuple[str, tuple[int, int]]]:
        if self.n_hidden <= 0:
            return [("W", (self.n_in + 1, self.n_out))]
        rows1 = self.n_in + 1 + (self.n_hidden if self.recurrent else 0)
        return [("W1", (rows1, self.n_hidden)), ("W2", (self.n_hidden + 1, self.n_out))]

    @property
    def n_weights(self) -> int:
        return sum(r * c for _, (r, c) in self.layer_shapes())

    # --- 유전자 구간 만들기 ---
    def weight_segment(self, name: str = "brain_w", std: float = 0.5, mut: float = 1.0, label: str = "") -> Segment:
        return Segment(name, self.n_weights, init="normal", a=0.0, b=std, lo=-self.w_max, hi=self.w_max,
                       mut=mut, label=label or "본능 가중치")

    def plastic_segment(self, name: str = "brain_plastic", p_init: float = 0.0, mut: float = 1.0,
                        label: str = "") -> Segment:
        """가소성 마스크: 값 > 0 이면 그 가중치는 학습한다. 연속값으로 두고 0 을 기준으로 자른다."""
        return Segment(name, self.n_weights, init="normal", a=p_init, b=0.5, lo=-1.0, hi=1.0, mut=mut,
                       label=label or "가소성 마스크")

    def lr_segment(self, name: str = "brain_lr", init: float = 0.0, per_weight: bool = False,
                   hi: float = 1.0, mut: float = 0.5, label: str = "") -> Segment:
        return Segment(name, self.n_weights if per_weight else 1, init="const", a=init, lo=0.0, hi=hi,
                       mut=mut, label=label or "학습률")


class Brains:
    """개체군의 뇌 묶음. 모든 배열은 첫 축이 개체."""

    def __init__(self, spec: BrainSpec, weights: np.ndarray, plastic: np.ndarray | None = None,
                 eta: np.ndarray | None = None):
        self.spec = spec
        weights = np.asarray(weights, dtype=np.float32)
        if weights.ndim != 2 or weights.shape[1] != spec.n_weights:
            raise ValueError(f"weights 모양 {weights.shape}, 기대 [N, {spec.n_weights}]")
        self.n = weights.shape[0]
        self.innate = weights.copy()                       # 타고난 가중치 (학습 전)
        self.flat = weights.copy()                         # 현재 가중치 (학습 반영)
        if plastic is None:
            self.plastic = np.zeros_like(self.flat)
        else:
            self.plastic = (np.asarray(plastic) > 0).astype(np.float32)
        if eta is None:
            self.eta = np.zeros((self.n, 1), dtype=np.float32)
        else:
            eta = np.asarray(eta, dtype=np.float32)
            self.eta = eta.reshape(self.n, -1)              # [N,1] 또는 [N, n_weights]
        self.h = np.zeros((self.n, max(spec.n_hidden, 0)), dtype=np.float32)
        self.acts: list[np.ndarray] = []                    # 마지막 forward 의 층별 활성 (들여다보기·학습용)

    # --- 만들기 ---
    @classmethod
    def from_genomes(cls, spec: BrainSpec, G: np.ndarray, gspec: GenomeSpec, w: str = "brain_w",
                     plastic: str | None = None, lr: str | None = None) -> "Brains":
        W = gspec.get(G, w)
        P = gspec.get(G, plastic) if plastic else None
        E = gspec.get(G, lr) if lr else None
        return cls(spec, W, P, E)

    def _layers(self, flat: np.ndarray) -> list[np.ndarray]:
        out, i = [], 0
        for _, (r, c) in self.spec.layer_shapes():
            out.append(flat[:, i:i + r * c].reshape(-1, r, c))
            i += r * c
        return out

    # --- 계산 ---
    def forward(self, x: np.ndarray) -> np.ndarray:
        """x [N, n_in] → y [N, n_out]. 순환이면 은닉 상태를 이어 쓴다."""
        s = self.spec
        x = np.asarray(x, dtype=np.float32)
        ones = np.ones((self.n, 1), dtype=np.float32)
        layers = self._layers(self.flat)
        if s.n_hidden <= 0:
            xin = np.concatenate([x, ones], axis=1)
            y = _ACTS[s.out_act](np.einsum("ni,nio->no", xin, layers[0]))
            self.acts = [xin, y]
            return y
        parts = [x, ones] + ([self.h] if s.recurrent else [])
        xin = np.concatenate(parts, axis=1)
        h = _ACTS[s.hidden_act](np.einsum("ni,nio->no", xin, layers[0]))
        hin = np.concatenate([h, ones], axis=1)
        y = _ACTS[s.out_act](np.einsum("ni,nio->no", hin, layers[1]))
        self.h = h.astype(np.float32)
        self.acts = [xin, hin, y]
        return y

    def hebbian(self, reward: np.ndarray, post: np.ndarray | None = None, mask: np.ndarray | None = None) -> None:
        """보상 조절 헤비안. reward [N]. 마지막 forward 의 활성을 쓴다.

        ``post`` 로 출력층의 '실제로 한 행동'(예: 고른 행동 one-hot)을 넘기면 y 대신 그것을 쓴다.
        ``mask`` [N] bool 이면 그 개체만 학습한다.
        """
        if not self.acts:
            return
        r = np.asarray(reward, dtype=np.float32).reshape(self.n, 1, 1)
        if mask is not None:
            r = r * np.asarray(mask, dtype=np.float32).reshape(self.n, 1, 1)
        if not np.any(r):
            return
        pres = self.acts[:-1]
        posts = [a[:, :-1] if i + 1 < len(self.acts) - 1 else a for i, a in enumerate(self.acts[1:])]
        # 은닉층이 있으면 posts[0] 는 hin 에서 편향을 뺀 h, posts[1] 은 y
        if post is not None:
            posts[-1] = np.asarray(post, dtype=np.float32)
        dW = [np.einsum("ni,no->nio", pre, po) for pre, po in zip(pres, posts)]
        dflat = np.concatenate([d.reshape(self.n, -1) for d in dW], axis=1)
        self.flat += self.eta * self.plastic * r.reshape(self.n, 1) * dflat
        np.clip(self.flat, -self.spec.w_max, self.spec.w_max, out=self.flat)

    def reset_weights(self) -> None:
        """학습한 것을 버리고 타고난 가중치로."""
        self.flat[...] = self.innate

    def reset_state(self, idx=None) -> None:
        if idx is None:
            self.h[...] = 0
        else:
            self.h[idx] = 0

    # --- 개체군 변경 (생태형: 태어남·죽음) ---
    def select(self, idx) -> "Brains":
        """idx 순서로 개체를 고른 새 Brains (학습 상태와 은닉 상태 포함)."""
        idx = np.asarray(idx)
        b = Brains.__new__(Brains)
        b.spec = self.spec
        b.innate = self.innate[idx].copy()
        b.flat = self.flat[idx].copy()
        b.plastic = self.plastic[idx].copy()
        b.eta = self.eta[idx].copy()
        b.h = self.h[idx].copy()
        b.n = b.flat.shape[0]
        b.acts = []
        return b

    @staticmethod
    def concat(items: list["Brains"]) -> "Brains":
        items = [b for b in items if b is not None]
        b = Brains.__new__(Brains)
        b.spec = items[0].spec
        for k in ("innate", "flat", "plastic", "eta", "h"):
            setattr(b, k, np.concatenate([getattr(x, k) for x in items], axis=0))
        b.n = b.flat.shape[0]
        b.acts = []
        return b

    # --- 들여다보기 ---
    def activations(self, i: int) -> dict[str, np.ndarray]:
        """개체 i 의 층별 활성 (화면의 '뇌 활성 실시간 표시')."""
        out = {}
        names = ["입력", "은닉", "출력"] if len(self.acts) == 3 else ["입력", "출력"]
        for name, a in zip(names, self.acts):
            if i < len(a):
                out[name] = np.asarray(a[i]).copy()
        return out

    def weight_matrices(self, i: int) -> dict[str, np.ndarray]:
        return {name: L[i].copy() for (name, _), L in zip(self.spec.layer_shapes(), self._layers(self.flat))}
