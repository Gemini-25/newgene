"""진화 실행기.

- 세대형: 토너먼트/적합도 비례 GA (``GA``), sep-CMA-ES (``SepCMAES``), OpenAI-ES (``OpenAIES``)
- 생태형: 에너지 기반 번식·사망 도우미 (``ecology_*``). 번식할 때 돌연변이는 ``GenomeSpec.mutate``.

모든 무작위는 넘겨받은 ``np.random.Generator`` 로만 뽑는다(재현성). 진화기 객체 자체도
실험 상태에 그대로 넣을 수 있다(피클/깊은복사 가능).

적합도는 '클수록 좋다'(maximize) 로 통일한다.
"""
from __future__ import annotations

import math

import numpy as np

from .genome import GenomeSpec


# ---------------------------------------------------------------------- 선택
def tournament_select(fitness: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    fitness = np.asarray(fitness, dtype=np.float64)
    cand = rng.integers(0, len(fitness), size=(n, max(1, int(k))))
    best = np.argmax(fitness[cand], axis=1)
    return cand[np.arange(n), best]


def proportional_select(fitness: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """적합도 비례(룰렛) 선택. 음수 적합도는 최솟값을 0 으로 옮긴다."""
    f = np.asarray(fitness, dtype=np.float64)
    if f.min() < 0:
        f = f - f.min()
    tot = f.sum()
    if not np.isfinite(tot) or tot <= 0:
        return rng.integers(0, len(f), size=n)
    return rng.choice(len(f), size=n, p=f / tot)


def rank_weights(fitness: np.ndarray) -> np.ndarray:
    """중심화된 순위 [-0.5, 0.5] (ES 용)."""
    f = np.asarray(fitness)
    r = np.empty(len(f), dtype=np.float64)
    r[np.argsort(f)] = np.arange(len(f))
    return r / max(1, len(f) - 1) - 0.5


# ---------------------------------------------------------------------- GA
class GA:
    """세대형 유전 알고리즘. 상태가 없어서(설정만 있음) 언제든 다시 만들 수 있다."""

    def __init__(self, spec: GenomeSpec, selection: str = "tournament", tournament_k: int = 3, elite: int = 1,
                 crossover_rate: float = 0.5, crossover_mode: str = "segment"):
        self.spec = spec
        self.selection = selection
        self.tournament_k = tournament_k
        self.elite = elite
        self.crossover_rate = crossover_rate
        self.crossover_mode = crossover_mode

    def select(self, fitness, n, rng):
        if self.selection == "tournament":
            return tournament_select(fitness, n, self.tournament_k, rng)
        if self.selection == "proportional":
            return proportional_select(fitness, n, rng)
        raise ValueError(self.selection)

    def next_generation(self, G: np.ndarray, fitness: np.ndarray, rng: np.random.Generator, sigma: float,
                        n: int | None = None, mutation_rate: float = 1.0,
                        scales: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """다음 세대 유전자와 부모 번호 [n, 2] (계통 기록용; 교차 안 하면 두 칸이 같다)."""
        n = n or G.shape[0]
        n_elite = min(self.elite, n)
        p1 = self.select(fitness, n, rng)
        p2 = self.select(fitness, n, rng)
        do_x = rng.random(n) < self.crossover_rate
        p2 = np.where(do_x, p2, p1)
        child = self.spec.crossover(G[p1], G[p2], rng, self.crossover_mode)
        child = np.where(do_x[:, None], child, G[p1])
        child = self.spec.mutate(child, rng, sigma, rate=mutation_rate, scales=scales)
        if n_elite > 0:
            order = np.argsort(-np.asarray(fitness))[:n_elite]
            child[:n_elite] = G[order]
            p1[:n_elite] = order
            p2[:n_elite] = order
        return child.astype(np.float32), np.stack([p1, p2], axis=1)


# ---------------------------------------------------------------------- sep-CMA-ES
class SepCMAES:
    """대각 공분산 CMA-ES (Ros & Hansen 2008). 차원이 수천이어도 가볍다.

        es = SepCMAES(x0, sigma0, popsize)
        X = es.ask(rng)            # [λ, n]
        es.tell(X, fitness)        # 클수록 좋다
    """

    def __init__(self, x0: np.ndarray, sigma0: float, popsize: int | None = None):
        x0 = np.asarray(x0, dtype=np.float64)
        n = x0.size
        self.n = n
        self.mean = x0.copy()
        self.sigma = float(sigma0)
        self.lam = int(popsize or (4 + int(3 * math.log(max(n, 2)))))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.ds = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        cmu = min(1 - c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        scale = (n + 2) / 3.0  # sep-CMA 학습률 보정
        self.c1 = min(1.0, c1 * scale)
        self.cmu = min(1.0 - self.c1, cmu * scale)
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.C = np.ones(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.gen = 0
        self.best_x = self.mean.copy()
        self.best_f = -math.inf
        self._z = None

    def ask(self, rng: np.random.Generator) -> np.ndarray:
        self._z = rng.standard_normal((self.lam, self.n))
        return (self.mean + self.sigma * self._z * np.sqrt(self.C)).astype(np.float32)

    def tell(self, X: np.ndarray, fitness: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64)
        f = np.asarray(fitness, dtype=np.float64)
        f = np.where(np.isfinite(f), f, -np.inf)
        order = np.argsort(-f)
        if f[order[0]] > self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = X[order[0]].copy()
        Y = (X[order[:self.mu]] - self.mean) / self.sigma
        yw = self.w @ Y
        self.mean = self.mean + self.sigma * yw
        invsqrtC = 1.0 / np.sqrt(self.C)
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * yw * invsqrtC
        self.gen += 1
        hs = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen))
              < (1.4 + 2 / (self.n + 1)) * self.chin)
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (self.pc ** 2 + (1 - hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (self.w @ (Y ** 2)))
        self.C = np.clip(self.C, 1e-12, 1e6)
        self.sigma *= math.exp((self.cs / self.ds) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.sigma = float(np.clip(self.sigma, 1e-8, 1e3))


# ---------------------------------------------------------------------- OpenAI-ES
class OpenAIES:
    """OpenAI-ES (Salimans 등 2017): 대칭 표본 + 순위 적합도 + Adam."""

    def __init__(self, x0: np.ndarray, sigma: float = 0.05, lr: float = 0.02, popsize: int = 64,
                 weight_decay: float = 0.0):
        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.n = self.mean.size
        self.sigma = float(sigma)
        self.lr = float(lr)
        self.lam = int(popsize) + (int(popsize) % 2)
        self.weight_decay = weight_decay
        self.m = np.zeros(self.n)
        self.v = np.zeros(self.n)
        self.gen = 0
        self.best_x = self.mean.copy()
        self.best_f = -math.inf
        self._eps = None

    def ask(self, rng: np.random.Generator) -> np.ndarray:
        half = rng.standard_normal((self.lam // 2, self.n))
        self._eps = np.concatenate([half, -half], axis=0)
        return (self.mean + self.sigma * self._eps).astype(np.float32)

    def tell(self, X: np.ndarray, fitness: np.ndarray) -> None:
        f = np.asarray(fitness, dtype=np.float64)
        f = np.where(np.isfinite(f), f, np.nanmin(np.where(np.isfinite(f), f, np.nan)) if np.isfinite(f).any() else 0)
        i = int(np.argmax(f))
        if f[i] > self.best_f:
            self.best_f = float(f[i])
            self.best_x = np.asarray(X[i], dtype=np.float64).copy()
        eps = (np.asarray(X, dtype=np.float64) - self.mean) / self.sigma
        r = rank_weights(f)
        g = (r @ eps) / (len(f) * self.sigma) - self.weight_decay * self.mean
        self.gen += 1
        b1, b2 = 0.9, 0.999
        self.m = b1 * self.m + (1 - b1) * g
        self.v = b2 * self.v + (1 - b2) * g * g
        mh = self.m / (1 - b1 ** self.gen)
        vh = self.v / (1 - b2 ** self.gen)
        self.mean = self.mean + self.lr * mh / (np.sqrt(vh) + 1e-8)


# ---------------------------------------------------------------------- 생태형 도우미
def ecology_parents(energy: np.ndarray, threshold: float, max_births: int | None = None,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """에너지가 기준을 넘은 개체 번호(번식할 부모). max_births 가 있으면 무작위로 그만큼만."""
    idx = np.nonzero(np.asarray(energy) >= threshold)[0]
    if max_births is not None and len(idx) > max_births:
        if rng is None:
            idx = idx[:max_births]
        else:
            idx = np.sort(rng.choice(idx, size=max_births, replace=False))
    return idx


def ecology_offspring_positions(px: np.ndarray, py: np.ndarray, parents: np.ndarray, radius: int,
                                shape: tuple[int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """부모 근처(반경 radius 정사각형 안)에 자식 위치. 토러스로 감는다."""
    h, w = shape
    r = max(0, int(radius))
    dx = rng.integers(-r, r + 1, size=len(parents))
    dy = rng.integers(-r, r + 1, size=len(parents))
    return np.mod(px[parents] + dx, w), np.mod(py[parents] + dy, h)
