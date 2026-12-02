"""데모: 먹이 찾기 (참고 구현).

실험 계약의 모든 부분(조정값, 프리셋, 패널, 사건, 들여다보기, 개입, 계통, 뇌)을 가장 작게 보여주는 예제.
화면·실행기 개발과 새 실험 작성의 본보기로 쓴다.

개체는 작은 신경망으로 주변 먹이를 보고 움직인다. 먹으면 에너지가 차고, 기준을 넘으면 근처에 자식을 낳는다(생태형).
"""
from __future__ import annotations

import numpy as np

from leaps.core.brain import Brains, BrainSpec
from leaps.core.events import Event
from leaps.core.evolve import ecology_offspring_positions, ecology_parents
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec, Segment
from leaps.core.metrics import Lineage, RingBuffer2D
from leaps.core.params import Param
from leaps.core.world import DIRS5, TorusGrid

BRAIN = BrainSpec(n_in=6, n_hidden=0, n_out=5)
ENERGY_BINS = 16


class Demo(Experiment):
    id = "demo"
    name = "데모: 먹이 찾기"
    description = "작은 신경망 개체들이 먹이를 찾아 번식한다. 화면과 코어를 시험하는 참고 구현."
    kind = "ecological"
    base_rate = 30.0
    snapshot_every = 25
    params = [
        Param("size", "세계 크기", 64, 16, 256, 16, live=False, group="세계"),
        Param("n_init", "처음 개체 수", 60, 2, 2000, 1, live=False, group="세계"),
        Param("food_regrow", "먹이 재생 확률", 0.004, 0.0, 0.05, 0.001, group="세계"),
        Param("food_value", "먹이 에너지", 4.0, 0.5, 20.0, 0.5, group="세계"),
        Param("move_cost", "이동 비용", 0.12, 0.0, 2.0, 0.01, group="개체"),
        Param("birth_energy", "번식 에너지", 12.0, 2.0, 100.0, 1.0, group="개체"),
        Param("max_age", "최대 수명", 400, 10, 5000, 10, group="개체"),
        Param("max_pop", "최대 개체 수", 1500, 10, 10000, 10, group="개체"),
        Param("mutation", "돌연변이 세기", 0.1, 0.0, 1.0, 0.01, group="진화"),
        Param("predator_life", "포식자 수명(스텝)", 60, 1, 1000, 1, group="개입"),
        Param("ev_pop", "사건: 개체 수 기준", 200, 2, 10000, 1, group="사건"),
    ]
    presets = {
        "default": {},
        "quick": {"size": 48, "n_init": 40},
        "test": {"size": 32, "n_init": 30, "ev_pop": 35, "food_regrow": 0.02, "max_age": 200},
    }
    panels = [
        PanelSpec("pop", "개체 수", "line", series=("population",), labels=("개체 수",)),
        PanelSpec("energy", "평균 에너지 · 먹이 총량", "line", series=("mean_energy", "food_total"),
                  labels=("평균 에너지", "먹이 총량(÷10)")),
        PanelSpec("ehist", "시간 × 에너지 분포", "heatmap", source="energy_hist"),
    ]
    tools = ("food", "predator", "erase", "wall")
    event_kinds = {
        "first_birth": "첫 번식",
        "pop_threshold": "개체 수가 기준을 넘음",
    }

    # ------------------------------------------------------------------ 만들기
    def setup(self) -> None:
        c = self.config
        n = c["size"]
        self.grid = TorusGrid(n, n)
        self.grid.add("food")
        self.grid.add("wall", 0, dtype=np.uint8)
        self.grid.regrow("food", 0.15, rng=self.rng)
        self.gspec = GenomeSpec([
            BRAIN.weight_segment("brain_w", std=0.8),
            Segment("color", 3, init="uniform", a=0.2, b=1.0, lo=0.0, hi=1.0, mut=0.5, label="몸 색"),
        ])
        k = c["n_init"]
        self.G = self.gspec.random(k, self.rng)
        self.px = self.rng.integers(0, n, k)
        self.py = self.rng.integers(0, n, k)
        self.energy = np.full(k, c["birth_energy"] * 0.5, dtype=np.float32)
        self.age = np.zeros(k, dtype=np.int64)
        self.lineage = Lineage()
        self.ids = self.lineage.new(count=k, step=0)
        self.brains = Brains.from_genomes(BRAIN, self.G, self.gspec, "brain_w")
        self.predators = np.zeros((0, 3), dtype=np.int64)  # x, y, 남은 수명
        self.births = 0
        self.ehist = RingBuffer2D(200, ENERGY_BINS)

    # ------------------------------------------------------------------ 진행
    def _inputs(self) -> np.ndarray:
        f = self.grid.sense("food", self.px, self.py, (DIRS5[:, 0], DIRS5[:, 1]))  # [N, 5]
        e = (self.energy / self.config["birth_energy"])[:, None]
        return np.concatenate([f, e], axis=1).astype(np.float32)

    def advance(self) -> None:
        c = self.config
        g = self.grid
        n = len(self.px)
        if n:
            y = self.brains.forward(self._inputs())
            choice = np.argmax(y + self.rng.normal(0, 0.05, y.shape), axis=1)
            nx, ny = g.wrap(self.px + DIRS5[choice, 0], self.py + DIRS5[choice, 1])
            blocked = g["wall"][ny, nx] > 0
            self.px = np.where(blocked, self.px, nx)
            self.py = np.where(blocked, self.py, ny)
            moved = (choice != 0) & ~blocked
            # 먹기: 같은 칸에 여럿이면 먼저 온 하나만 (무작위 순서)
            order = self.rng.permutation(n)
            food = g["food"]
            here = food[self.py[order], self.px[order]] > 0
            cell = self.py[order] * g.w + self.px[order]
            _, first = np.unique(cell, return_index=True)
            eat = np.zeros(n, dtype=bool)
            eaters = order[first][here[first]]
            eat[eaters] = True
            food[self.py[eat], self.px[eat]] = 0.0
            self.energy += eat * np.float32(c["food_value"]) - moved * np.float32(c["move_cost"]) - np.float32(0.02)
            self.age += 1
        g.regrow("food", c["food_regrow"], rng=self.rng, mask=g["wall"] == 0)
        self._predators()
        self._reproduce()
        self._die()
        if self.step_count % 5 == 0:
            self.ehist.push(np.histogram(self.energy, bins=ENERGY_BINS, range=(0, c["birth_energy"]))[0])

    def _predators(self) -> None:
        if not len(self.predators):
            return
        P = self.predators
        step = DIRS5[self.rng.integers(0, 5, len(P))]
        P[:, 0], P[:, 1] = self.grid.wrap(P[:, 0] + step[:, 0], P[:, 1] + step[:, 1])
        P[:, 2] -= 1
        if len(self.px):
            i, _, _ = self.grid.pairs_within(self.px, self.py, P[:, 0], P[:, 1], 1.5)
            self.energy[np.unique(i)] = -1.0  # 잡아먹힘
        self.predators = P[P[:, 2] > 0]

    def _reproduce(self) -> None:
        c = self.config
        room = max(0, c["max_pop"] - len(self.px))
        par = ecology_parents(self.energy, c["birth_energy"], max_births=room, rng=self.rng)
        if not len(par):
            return
        self.energy[par] *= 0.5
        cx, cy = ecology_offspring_positions(self.px, self.py, par, 1, self.grid.shape, self.rng)
        G = self.gspec.mutate(self.G[par], self.rng, c["mutation"])
        self.G = np.concatenate([self.G, G])
        self.px = np.concatenate([self.px, cx])
        self.py = np.concatenate([self.py, cy])
        self.energy = np.concatenate([self.energy, self.energy[par]])
        self.age = np.concatenate([self.age, np.zeros(len(par), dtype=np.int64)])
        self.ids = np.concatenate([self.ids, self.lineage.new(self.ids[par], step=self.step_count)])
        self.brains = Brains.concat([self.brains, Brains.from_genomes(BRAIN, G, self.gspec, "brain_w")])
        self.births += len(par)

    def _die(self) -> None:
        alive = (self.energy > 0) & (self.age < self.config["max_age"])
        if alive.all():
            return
        idx = np.nonzero(alive)[0]
        for k in ("G", "px", "py", "energy", "age", "ids"):
            setattr(self, k, getattr(self, k)[idx])
        self.brains = self.brains.select(idx)

    # ------------------------------------------------------------------ 보기
    def render(self) -> np.ndarray:
        g = self.grid
        img = np.zeros((g.h, g.w, 3), dtype=np.uint8)
        img[..., 1] = (g["food"] * 90).astype(np.uint8)
        img[g["wall"] > 0] = (120, 120, 130)
        if len(self.px):
            col = (self.gspec.get(self.G, "color") * 255).astype(np.uint8)
            img[self.py, self.px] = col
        if len(self.predators):
            img[self.predators[:, 1], self.predators[:, 0]] = (255, 40, 40)
        return img

    def metrics(self) -> dict[str, float]:
        return {
            "population": float(len(self.px)),
            "mean_energy": float(self.energy.mean()) if len(self.px) else 0.0,
            "food_total": float(self.grid["food"].sum()) / 10.0,
        }

    def panel_data(self) -> dict:
        return {"energy_hist": {"data": self.ehist.view(), "xlabel": "에너지", "ylabel": "시간"}}

    def detect_events(self) -> list[Event]:
        out = []
        e = self.latch.once("first_birth", self.births > 0, "첫 번식이 일어났다")
        if e:
            out.append(e)
        e = self.latch.once("pop_threshold", len(self.px) >= self.config["ev_pop"],
                            f"개체 수가 {self.config['ev_pop']} 을 넘었다")
        if e:
            out.append(e)
        return out

    # ------------------------------------------------------------------ 들여다보기
    def _index_of(self, ent_id) -> int | None:
        hit = np.nonzero(self.ids == int(ent_id))[0]
        return int(hit[0]) if len(hit) else None

    def inspect(self, x: int, y: int) -> Inspection | None:
        if not len(self.px):
            return None
        d2 = self.grid.dist2(self.px, self.py, x, y)
        i = int(np.argmin(d2))
        if d2[i] > 4:
            return None
        return self.inspect_id(int(self.ids[i]))

    def inspect_id(self, ent_id) -> Inspection | None:
        i = self._index_of(ent_id)
        if i is None:
            return None
        if not self.brains.acts:
            self.brains.forward(self._inputs())
        return Inspection(
            id=int(self.ids[i]), title=f"개체 #{int(self.ids[i])}",
            pos=(int(self.px[i]), int(self.py[i])), age=float(self.age[i]), energy=float(self.energy[i]),
            genome={s.label or s.name: self.gspec.get(self.G[i], s.name).copy() for s in self.gspec.segments},
            brain=self.brains.activations(i),
            lineage=self.lineage.ancestors(int(self.ids[i]), 20),
            info={"태어난 스텝": int(self.lineage.birth[int(self.ids[i])])},
        )

    def locate(self, ent_id):
        i = self._index_of(ent_id)
        return None if i is None else (int(self.px[i]), int(self.py[i]))

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        g = self.grid
        if tool == "food":
            k = g.paint("food", x, y, radius, 1.0)
            return f"먹이 {k}칸"
        if tool == "predator":
            life = int(self.config["predator_life"])
            self.predators = np.concatenate([self.predators, np.array([[x % g.w, y % g.h, life]])])
            return "포식자 투입"
        if tool == "erase":
            g.paint("food", x, y, radius, 0.0)
            g.paint("wall", x, y, radius, 0)
            n0 = len(self.px)
            if n0:
                d2 = g.dist2(self.px, self.py, x, y)
                self.energy[d2 <= radius * radius] = -1.0
                self._die()
            return f"지우개 (개체 {n0 - len(self.px)} 제거)"
        if tool == "wall":
            k = g.paint("wall", x, y, max(0, radius - 1), 1)
            g.paint("food", x, y, max(0, radius - 1), 0.0)
            return f"장벽 {k}칸"
        return None

    @classmethod
    def targets(cls) -> list[Target]:
        def check(res):
            pops = [r.last("population", 0) for r in res["기본"]]
            ok = sum(p > 0 for p in pops) >= 0.8 * len(pops)
            return ok, f"살아남은 실행 {sum(p > 0 for p in pops)}/{len(pops)}"

        return [Target("survive", "기본 설정에서 개체군이 1000스텝 동안 살아남는다", check, preset="default",
                       seeds=4, steps=1000)]
