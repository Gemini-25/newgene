"""실험 1 · 2단계: 먹이 학습 (본 실험) — 환경이 빨리 바뀌면 학습 능력이 진화하고, 안정되면 본능으로 굳는가.

세계
    64×64 토러스 격자에 두 색(A, B)의 먹이. 하나는 영양, 하나는 독. 어느 쪽이 독인지는 주기 P(세대)마다
    뒤바뀐다 (P: 매 생애 / 10세대 / 100세대 / 안 바뀜). 뒤바뀜은 notify=False 사건 "swap" 으로 내고
    그래프에 세로선으로 표시한다. P 는 프리셋 p1 / p10 / p100 / pinf 로 고르고, 실행 중에 조정값으로 바꾸면
    바로 반영된다(세대 수가 새 P 의 배수가 되는 세대 끝에 뒤바뀜). 2×2 비교 모드에서는 P 조정값을 무시한다.

개체 (뇌 = 은닉층 없는 작은 신경망, 코어 ``Brains``)
    입력 11개: 제자리·북·동·남·서 5칸 × (A 먹이 있음, B 먹이 있음) = 10, 배고픔 1  (+ 편향)
    출력 6개: 이동 5개(제자리·북·동·남·서, 가장 큰 쪽으로) + 먹기 1개
      먹기: 제자리에 먹이가 있으면 확률 p = 탐색/2 + (1−탐색)·(1+y_먹기)/2 로 먹는다.
    유전자 구간: 본능 가중치(72), 가소성 마스크(72, 0 보다 크면 그 가중치가 학습), 학습률(1).

학습 (보상 조절 헤비안, 코어 ``Brains.hebbian``)
    먹은 순간 보상 r = +1(영양) / −1(독). post = '먹기' 출력만 1 인 행동 벡터(실제로 한 행동).
    Δw_i,먹기 = η · r · x_i · 1  → 독을 먹으면 그 색 입력 → 먹기 연결이 약해지고, 영양이면 강해진다.
    생애가 끝나면 학습한 가중치는 버린다(자식은 타고난 가중치로 태어난다 — 라마르크식 유전 없음).

비용·적합도
    틱마다 에너지 −(대사 비용 + 학습 비용 계수 × 학습률). 영양 +영양 에너지, 독 −독 피해.
    에너지가 0 이하가 되면 죽는다(세계에서 사라짐). 적합도 = 생애 끝 에너지(0 아래는 0).
    죽은 개체(굶어 죽음, 지우개로 제거)의 적합도는 0 이다.
    어린 시기에는 독을 먹어 봐야 배우므로(시행착오) 손해를 본다.

진화: 세대형 GA(개체 200, 토너먼트 선택, 교차, 엘리트). 1 스텝 = 생애의 1 틱, 생애 길이 틱마다 1 세대.

비교 화면: ``compare`` 를 켜면 P ∈ {1, 10, 100, ∞} 개체군 4개를 각자 세계에서 같이 돌리고,
화면은 2×2 (왼쪽 위 P=1, 오른쪽 위 P=10, 왼쪽 아래 P=100, 오른쪽 아래 P=∞), 지표는 조건별 선 4개.

측정
    - 평균 학습률: 개체군의 학습률 유전자 평균.
    - 본능 정답률: 학습 없이 *타고난* 가중치만으로, '제자리에 영양 먹이만 있는' 입력과 '제자리에 독 먹이만 있는'
      입력(배고픔 = PROBE_HUNGER, 주변 칸 비움)을 넣어 본 먹기 확률 p = (1+y)/2 로
      ½·[p(영양을 먹음) + (1 − p(독을 먹음))] 을 개체마다 구해 평균한 값. (탐색 확률은 빼고 잰다.)
    - 학습 후 정답률: 같은 측정을 생애 끝의 *학습한* 가중치로.
    - 실제 정답률: 그 생애 동안 실제로 먹은 먹이 중 영양 먹이 비율.
"""
from __future__ import annotations

import numpy as np

from leaps.core.brain import Brains, BrainSpec
from leaps.core.events import Event
from leaps.core.evolve import GA
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec
from leaps.core.params import Param
from leaps.core.world import DIRS5

from ._common import GenLineage, blit_cells, colormap, upscale

N_IN = 11            # 5칸 × 2색 + 배고픔
N_OUT = 6            # 이동 5 + 먹기 1
EAT = 5              # 출력에서 '먹기' 번호
HUNGER = 10          # 입력에서 '배고픔' 번호
BIAS = N_IN          # xin 에서 편향 번호
PROBE_HUNGER = 0.5   # 본능 정답률 측정에 쓰는 배고픔 값 (측정 정의)

COMPARE_PERIODS = (1, 10, 100, 0)                 # 2×2 비교의 조건 (0 = 안 바뀜)
PERIOD_LABELS = {1: "P1", 10: "P10", 100: "P100", 0: "Pinf"}
PERIOD_NAMES = {1: "P=1 (매 생애)", 10: "P=10", 100: "P=100", 0: "P=∞ (안 바뀜)"}

# 현상 목표 '본능화' 판정의 측정 정의 (조정값이 아니라 판정 기준)
ASSIM_HEAD = 5            # '처음' = 앞 5세대
ASSIM_TAIL = 0.1          # '끝' = 마지막 10% 세대 (RunResult.mean_last 와 같은 창)
ASSIM_INST_RISE = 0.1     # 본능 정답률이 처음보다 이만큼 넘게 올라야 '오른다'
ASSIM_LR_DROP_REL = 0.2   # 학습률 끝 평균이 최고점보다 (최고점 × 이 비율) 넘게 낮아야 '내려간다'
ASSIM_LR_DROP_ABS = 0.02  # ... 그리고 이 값보다 넘게 낮아야 한다 (잡음 수준의 차이는 하강이 아니다)

# 화면 색
BG = np.array([18, 18, 26], dtype=np.uint8)
FOOD_COL = {1: np.array([220, 90, 220], dtype=np.uint8), 2: np.array([70, 210, 220], dtype=np.uint8)}  # A, B
FLASH_GOOD = np.array([255, 255, 255], dtype=np.uint8)
FLASH_BAD = np.array([255, 30, 30], dtype=np.uint8)
TILE_GAP = 2         # 2×2 비교 화면 칸 사이 틈 (픽셀)
GAP_COL = np.array([90, 90, 100], dtype=np.uint8)


def period_label(p: int) -> str:
    return PERIOD_LABELS.get(int(p), f"P{int(p)}")


def lr_declined(lr) -> tuple[bool, float, float]:
    """학습률 시계열이 실제로 내려갔는가 → (판정, 최고점, 끝 평균).

    최고점이 끝 구간(마지막 ASSIM_TAIL)보다 앞에 있고, 끝 구간 평균이 최고점보다
    max(ASSIM_LR_DROP_ABS, ASSIM_LR_DROP_REL × 최고점) 넘게 낮아야 참이다. 계속 오르는 시계열(최고점이
    끝에 있음)이나 잡음만 있는 평탄한 시계열은 거짓이다.
    """
    lr = np.asarray(lr, dtype=np.float64)
    if not np.isfinite(lr).any():
        return False, float("nan"), float("nan")
    k = max(1, int(len(lr) * ASSIM_TAIL))
    peak_i = int(np.nanargmax(lr))
    peak = float(lr[peak_i])
    tail = float(np.nanmean(lr[-k:]))
    margin = max(ASSIM_LR_DROP_ABS, ASSIM_LR_DROP_REL * abs(peak))
    return bool(peak_i < len(lr) - k and tail < peak - margin), peak, tail


class FoodLearning(Experiment):
    id = "e1"
    name = "실험 1-2: 먹이 학습"
    description = ("두 색 먹이 중 하나는 영양, 하나는 독이고 주기 P 마다 뒤바뀐다. 환경이 빨리 바뀌면 학습 능력이 "
                   "진화하고, 안정되면 배운 행동이 본능으로 굳는지(본능화) 본다. 개체 색 = 학습률(남색 낮음 → 노랑 높음), "
                   "흰 반짝임 = 영양을 먹음, 빨강 = 독을 먹음. 밝은 먹이가 지금의 영양, 어두운 먹이가 독.")
    kind = "generational"
    base_rate = 120.0
    snapshot_every = 100
    params = [
        Param("compare", "2×2 비교 (P 4개를 나란히)", False, live=False, group="실험",
              help="켜면 P = 1, 10, 100, ∞ 개체군 4개를 같이 돌린다 (뒤바뀜 주기 조정값은 무시)"),
        Param("period", "뒤바뀜 주기 P", 10, choices=(1, 10, 100, 0),
              choice_labels=("매 생애", "10세대", "100세대", "안 바뀜"), group="환경",
              help="실행 중에 바꾸면 바로 반영된다: 세대 수가 새 P 의 배수가 되는 세대 끝에 먹이가 뒤바뀐다. "
                   "2×2 비교 모드에서는 무시한다 (P = 1, 10, 100, ∞ 고정). 프리셋 p1/p10/p100/pinf 로도 고른다."),
        Param("size", "세계 크기", 64, 16, 128, 8, live=False, group="환경"),
        Param("food_density", "먹이 밀도 (생애 시작)", 0.3, 0.0, 1.0, 0.01, group="환경"),
        Param("food_regrow", "먹이 재생 확률 (빈칸·틱당)", 0.01, 0.0, 0.2, 0.001, group="환경"),
        Param("food_value", "영양 먹이 에너지", 1.0, 0.0, 10.0, 0.1, group="환경"),
        Param("poison_value", "독 먹이 피해", 1.0, 0.0, 10.0, 0.1, group="환경"),
        Param("n_pop", "개체 수 (조건당)", 200, 4, 1000, 2, live=False, group="개체"),
        Param("lifetime", "생애 길이 (틱)", 60, 1, 500, 1, group="개체"),
        Param("energy0", "처음 에너지", 2.0, 0.1, 50.0, 0.1, group="개체"),
        Param("metabolism", "대사 비용 (틱당)", 0.01, 0.0, 1.0, 0.005, group="개체"),
        Param("move_noise", "이동 잡음", 0.3, 0.0, 3.0, 0.05, group="개체"),
        Param("learn_cost", "학습 비용 계수 (틱당 × 학습률)", 0.02, 0.0, 1.0, 0.005, group="학습"),
        Param("explore", "탐색 (무작위로 먹어 보기) 비율", 0.1, 0.0, 1.0, 0.01, group="학습"),
        Param("lr_init", "처음 학습률", 0.2, 0.0, 1.0, 0.01, live=False, group="학습"),
        Param("lr_max", "학습률 상한", 2.0, 0.05, 5.0, 0.05, live=False, group="학습"),
        Param("plastic_init", "처음 가소성 경향 (0 = 반쯤 가소)", 0.0, -1.0, 1.0, 0.05, live=False, group="학습"),
        Param("w_std", "처음 본능 가중치 크기", 0.3, 0.0, 3.0, 0.05, live=False, group="진화"),
        Param("mutation", "돌연변이 세기", 0.08, 0.0, 1.0, 0.01, group="진화"),
        Param("tournament", "토너먼트 크기", 3, 1, 20, 1, group="진화"),
        Param("crossover", "교차 확률", 0.5, 0.0, 1.0, 0.05, group="진화"),
        Param("crossover_mode", "교차 방식", "uniform", choices=("uniform", "segment", "onepoint"),
              choice_labels=("자리마다", "구간 통째로", "한 점"), group="진화"),
        Param("elite", "엘리트 수", 1, 0, 20, 1, group="진화"),
        Param("ev_lr", "사건: 학습률 기준선", 0.5, 0.0, 5.0, 0.01, group="사건"),
        Param("ev_instinct", "사건: 본능화 정답률", 0.9, 0.5, 1.0, 0.01, group="사건"),
        Param("cell_px", "화면: 칸 크기 (픽셀)", 4, 1, 12, 1, group="화면"),
    ]
    presets = {
        "default": {},
        "quick": {"size": 48, "n_pop": 150, "lifetime": 45},
        "compare": {"compare": True},
        # 조작 변수 P 를 고르는 프리셋 (명세: '화면의 프리셋 버튼으로 고른다')
        "p1": {"period": 1},
        "p10": {"period": 10},
        "p100": {"period": 100},
        "pinf": {"period": 0},
        "test": {"compare": True, "size": 24, "n_pop": 40, "lifetime": 15, "food_density": 0.2,
                 "food_regrow": 0.03, "lr_init": 0.05, "ev_lr": 0.08, "ev_instinct": 0.6, "mutation": 0.15},
    }
    panels = [
        PanelSpec("lr", "평균 학습률 · 가소성 비율 (비교 모드: 4조건 평균)", "line", series=("lr_mean", "plastic"),
                  labels=("평균 학습률", "가소성 비율(먹기 연결)"), x="generation", vlines=("swap",)),
        PanelSpec("acc", "본능 정답률 · 학습 후 · 실제 (비교 모드: 4조건 평균)", "line",
                  series=("instinct", "learned", "accuracy"), labels=("본능 정답률", "학습 후 정답률", "실제 먹은 정답률"),
                  x="generation", ylim=(0.0, 1.0), vlines=("swap",)),
        PanelSpec("cmp_lr", "조건별 평균 학습률 (2×2 비교)", "line",
                  series=tuple(f"lr_{period_label(p)}" for p in COMPARE_PERIODS),
                  labels=tuple(PERIOD_NAMES[p] for p in COMPARE_PERIODS), x="generation", vlines=("swap",)),
        PanelSpec("cmp_inst", "조건별 본능 정답률 (2×2 비교)", "line",
                  series=tuple(f"inst_{period_label(p)}" for p in COMPARE_PERIODS),
                  labels=tuple(PERIOD_NAMES[p] for p in COMPARE_PERIODS), x="generation", ylim=(0.0, 1.0),
                  vlines=("swap",)),
        PanelSpec("fit", "평균 적합도 (생애 끝 에너지)", "line", series=("fitness",), labels=("평균 적합도",),
                  x="generation"),
    ]
    tools = ("food", "erase", "swap")
    tool_labels = {"swap": "먹이 뒤바꾸기 (누른 세계)"}
    event_kinds = {
        "lr_rise": "학습률이 처음으로 기준선을 넘음",
        "instinct": "본능만으로 정답률 기준(90%) 도달 — 본능화",
    }

    # ------------------------------------------------------------------ 만들기
    def setup(self) -> None:
        c = self.config
        self.periods = list(COMPARE_PERIODS) if c["compare"] else [int(c["period"])]
        C = len(self.periods)
        N = int(c["n_pop"])
        self.n_cond, self.n_pop = C, N
        self.bspec = BrainSpec(N_IN, 0, N_OUT, out_act="tanh")
        self.gspec = self.build_genome_spec()
        self.G = self.gspec.random(C * N, self.rng)
        self.cond = np.repeat(np.arange(C), N)
        n = int(c["size"])
        self.h = self.w = n
        self.good = self.rng.integers(1, 3, size=C).astype(np.int8)   # 지금의 영양 색 (1 = A, 2 = B)
        self.lineage = GenLineage(stride=C * N)
        self.stats: dict[str, float] = {}
        self.cstats: list[dict[str, float]] = [{} for _ in range(C)]
        self.stats_at = -1
        self._new_life()

    def build_genome_spec(self) -> GenomeSpec:
        c = self.config
        return GenomeSpec([
            self.bspec.weight_segment("brain_w", std=float(c["w_std"]), label="본능 가중치"),
            self.bspec.plastic_segment("brain_plastic", p_init=float(c["plastic_init"]), label="가소성 마스크"),
            self.bspec.lr_segment("brain_lr", init=float(c["lr_init"]), hi=float(c["lr_max"]), label="학습률"),
        ])

    def build_brains(self, G: np.ndarray) -> Brains:
        return Brains.from_genomes(self.bspec, G, self.gspec, "brain_w", "brain_plastic", "brain_lr")

    def on_param_change(self, name: str, value) -> None:
        # 뒤바뀜 판정(_end_generation)은 self.periods 를 본다 — config 만 바꾸면 예전 P 로 계속 돈다.
        # self.periods 는 get_state 에 들어가고 되감기 재생도 set_param → 여기를 거치므로 결정적이다.
        if name == "period" and not self.config["compare"]:
            self.periods = [int(value)]

    def _new_life(self) -> None:
        """새 생애: 먹이를 새로 깔고, 개체를 흩뿌리고, 뇌를 타고난 가중치로."""
        c = self.config
        C, T = self.n_cond, len(self.G)
        dens = float(c["food_density"])
        has = self.rng.random((C, self.h, self.w)) < dens
        col = self.rng.integers(1, 3, size=(C, self.h, self.w)).astype(np.int8)
        self.food = np.where(has, col, 0).astype(np.int8)
        self.px = self.rng.integers(0, self.w, T)
        self.py = self.rng.integers(0, self.h, T)
        self.energy = np.full(T, float(c["energy0"]), dtype=np.float32)
        self.alive = np.ones(T, dtype=bool)
        self.n_good = np.zeros(T, dtype=np.int32)
        self.n_bad = np.zeros(T, dtype=np.int32)
        self.ate = np.zeros(T, dtype=np.int8)       # 이번 틱에 먹은 것 (0 없음, 1 영양, 2 독) — 반짝임
        self.brains = self.build_brains(self.G)
        self.tick = 0

    # ------------------------------------------------------------------ 진행
    def _inputs(self, idx=None) -> np.ndarray:
        px, py, cond = self.px, self.py, self.cond
        energy = self.energy
        if idx is not None:
            px, py, cond, energy = px[idx], py[idx], cond[idx], energy[idx]
        xs = np.mod(px[:, None] + DIRS5[None, :, 0], self.w)
        ys = np.mod(py[:, None] + DIRS5[None, :, 1], self.h)
        f = self.food[cond[:, None], ys, xs]                                  # [N, 5]
        x = np.zeros((len(px), N_IN), dtype=np.float32)
        x[:, 0:10:2] = f == 1
        x[:, 1:10:2] = f == 2
        x[:, HUNGER] = np.clip(1.0 - energy / max(float(self.config["energy0"]), 1e-6), 0.0, 1.0)
        return x

    def advance(self) -> None:
        c = self.config
        T = len(self.G)
        y = self.brains.forward(self._inputs())
        # --- 먹기 (제자리 먹이, 확률적; 같은 칸에 여럿이면 무작위 순서로 하나만)
        here = self.food[self.cond, self.py, self.px]
        ex = float(c["explore"])
        p_eat = 0.5 * ex + (1.0 - ex) * 0.5 * (1.0 + y[:, EAT])
        want = self.alive & (here > 0) & (self.rng.random(T) < p_eat)
        eat = np.zeros(T, dtype=bool)
        cand = np.nonzero(want)[0]
        if len(cand):
            cand = cand[self.rng.permutation(len(cand))]
            cell = (self.cond[cand] * self.h + self.py[cand]) * self.w + self.px[cand]
            _, first = np.unique(cell, return_index=True)
            eat[cand[first]] = True
        good = eat & (here == self.good[self.cond])
        bad = eat & ~good
        self.food[self.cond[eat], self.py[eat], self.px[eat]] = 0
        self.energy += good * np.float32(c["food_value"]) - bad * np.float32(c["poison_value"])
        self.n_good += good
        self.n_bad += bad
        self.ate = (good * 1 + bad * 2).astype(np.int8)
        # --- 학습: 보상 조절 헤비안 (먹은 개체만, post = '먹기' 행동)
        if eat.any():
            reward = np.where(good, 1.0, -1.0).astype(np.float32)
            post = np.zeros((T, N_OUT), dtype=np.float32)
            post[eat, EAT] = 1.0
            self.brains.hebbian(reward, post=post, mask=eat)
        # --- 이동
        mv = np.argmax(y[:, :5] + float(c["move_noise"]) * self.rng.standard_normal((T, 5)), axis=1)
        mv = np.where(self.alive, mv, 0)
        self.px = np.mod(self.px + DIRS5[mv, 0], self.w)
        self.py = np.mod(self.py + DIRS5[mv, 1], self.h)
        # --- 에너지 (대사 + 학습 비용) 와 죽음
        lr = self.brains.eta[:, 0]
        self.energy -= self.alive * np.float32(c["metabolism"]) + self.alive * np.float32(c["learn_cost"]) * lr
        self.alive &= self.energy > 0
        # --- 먹이 재생 (빈칸에 무작위 색)
        grow = (self.food == 0) & (self.rng.random(self.food.shape) < float(c["food_regrow"]))
        if grow.any():
            self.food[grow] = self.rng.integers(1, 3, size=int(grow.sum())).astype(np.int8)
        self.tick += 1
        if self.tick >= int(c["lifetime"]):
            self._end_generation()

    def _end_generation(self) -> None:
        c = self.config
        fit = np.where(self.alive, np.maximum(self.energy, 0.0), 0.0).astype(np.float64)   # 죽은 개체는 0
        self._record_stats(fit)
        ga = GA(self.gspec, selection="tournament", tournament_k=int(c["tournament"]),
                elite=min(int(c["elite"]), self.n_pop), crossover_rate=float(c["crossover"]),
                crossover_mode=str(c["crossover_mode"]))
        N = self.n_pop
        newG = np.empty_like(self.G)
        parents = np.empty(len(self.G), dtype=np.int64)
        for ci in range(self.n_cond):
            sl = slice(ci * N, (ci + 1) * N)
            g, par = ga.next_generation(self.G[sl], fit[sl], self.rng, float(c["mutation"]))
            newG[sl] = g
            parents[sl] = par[:, 0] + ci * N
        self.G = newG
        self.lineage.next_generation(parents)
        self.generation += 1
        # 뒤바뀜: 세대 수가 P 의 배수가 될 때마다 영양/독 색을 바꾼다
        for ci, P in enumerate(self.periods):
            if P > 0 and self.generation % P == 0:
                self.good[ci] = 3 - self.good[ci]
                # 비교 모드에서 P=1 은 매 세대 바뀌므로 세로선을 그리지 않는다 (그래프가 세로선으로 덮임)
                if self.n_cond == 1 or P != 1:
                    self.emit("swap", f"먹이 뒤바뀜 ({PERIOD_NAMES.get(P, P)}): 이제 "
                              f"{'A' if self.good[ci] == 1 else 'B'} 가 영양", notify=False, cond=PERIOD_NAMES.get(P, P))
        self._new_life()

    # ------------------------------------------------------------------ 측정
    def _probe(self, flat: np.ndarray, color: int) -> np.ndarray:
        """제자리에 color 먹이만 있을 때 먹기 확률 (1+y)/2. flat = [N, n_weights] (타고난 또는 학습한 가중치)."""
        W = flat.reshape(len(flat), N_IN + 1, N_OUT)[:, :, EAT]
        z = W[:, color - 1] + PROBE_HUNGER * W[:, HUNGER] + W[:, BIAS]
        return 0.5 * (1.0 + np.tanh(z))

    def accuracy_scores(self, flat: np.ndarray, good: np.ndarray) -> np.ndarray:
        """개체마다 정답률 ½·[p(영양을 먹음) + 1 − p(독을 먹음)]. good = 개체마다 지금의 영양 색."""
        pa = self._probe(flat, 1)
        pb = self._probe(flat, 2)
        p_good = np.where(good == 1, pa, pb)
        p_bad = np.where(good == 1, pb, pa)
        return 0.5 * (p_good + 1.0 - p_bad)

    def _record_stats(self, fit: np.ndarray) -> None:
        good = self.good[self.cond]
        inst = self.accuracy_scores(self.brains.innate, good)
        learned = self.accuracy_scores(self.brains.flat, good)
        lr = self.gspec.get(self.G, "brain_lr")[:, 0]
        pl = self.gspec.get(self.G, "brain_plastic").reshape(len(self.G), N_IN + 1, N_OUT)[:, :2, EAT] > 0
        N = self.n_pop
        self.cstats = []
        for ci in range(self.n_cond):
            sl = slice(ci * N, (ci + 1) * N)
            ng, nb = int(self.n_good[sl].sum()), int(self.n_bad[sl].sum())
            self.cstats.append({
                "lr": float(lr[sl].mean()), "instinct": float(inst[sl].mean()), "learned": float(learned[sl].mean()),
                "accuracy": ng / (ng + nb) if ng + nb else 0.5, "fitness": float(fit[sl].mean()),
                "plastic": float(pl[sl].mean()),
            })
        keys = ("lr", "instinct", "learned", "accuracy", "fitness", "plastic")
        mean = {k: float(np.mean([s[k] for s in self.cstats])) for k in keys}
        st = {"lr_mean": mean["lr"], "plastic": mean["plastic"], "instinct": mean["instinct"],
              "learned": mean["learned"], "accuracy": mean["accuracy"], "fitness": mean["fitness"]}
        for P, s in zip(self.periods, self.cstats):
            st[f"lr_{period_label(P)}"] = s["lr"]
            st[f"inst_{period_label(P)}"] = s["instinct"]
        self.stats = st
        self.stats_at = self.step_count + 1      # 이 스텝(세대 끝)에만 지표를 기록한다

    def metrics(self) -> dict[str, float]:
        return dict(self.stats) if self.step_count == self.stats_at else {}

    def detect_events(self) -> list[Event]:
        if self.step_count != self.stats_at:
            return []
        c = self.config
        out = []
        lrs = [s["lr"] for s in self.cstats]
        insts = [s["instinct"] for s in self.cstats]
        k = int(np.argmax(lrs))
        e = self.latch.once("lr_rise", lrs[k] > c["ev_lr"],
                            f"세대 {self.generation}: 평균 학습률이 처음으로 기준선 {c['ev_lr']:.2f} 을 넘었다 "
                            f"({lrs[k]:.3f}, {PERIOD_NAMES.get(self.periods[k], '')})")
        if e:
            out.append(e)
        k = int(np.argmax(insts))
        e = self.latch.once("instinct", insts[k] >= c["ev_instinct"],
                            f"세대 {self.generation}: 본능만으로 정답률 {c['ev_instinct']:.0%} 도달 — 본능화 "
                            f"({insts[k]:.1%}, {PERIOD_NAMES.get(self.periods[k], '')})")
        if e:
            out.append(e)
        return out

    # ------------------------------------------------------------------ 화면
    def _tile_origin(self, ci: int) -> tuple[int, int]:
        s = int(self.config["cell_px"])
        if self.n_cond == 1:
            return 0, 0
        r, col = divmod(ci, 2)
        return col * (self.w * s + TILE_GAP), r * (self.h * s + TILE_GAP)

    def _render_world(self, ci: int) -> np.ndarray:
        s = int(self.config["cell_px"])
        base = np.empty((self.h, self.w, 3), dtype=np.uint8)
        base[...] = BG
        img = upscale(base, s)
        f = self.food[ci]
        for color in (1, 2):
            ys, xs = np.nonzero(f == color)
            bright = FOOD_COL[color] if self.good[ci] == color else (FOOD_COL[color] // 3)
            blit_cells(img, xs, ys, s, bright, inset=s // 4)
        sel = np.nonzero(self.alive & (self.cond == ci))[0]
        if len(sel):
            lr = self.brains.eta[sel, 0] / max(float(self.config["lr_max"]), 1e-9)
            col = colormap(lr)
            col[self.ate[sel] == 1] = FLASH_GOOD
            col[self.ate[sel] == 2] = FLASH_BAD
            blit_cells(img, self.px[sel], self.py[sel], s, col, inset=0)
        return img

    def render(self) -> np.ndarray:
        if self.n_cond == 1:
            return self._render_world(0)
        s = int(self.config["cell_px"])
        th, tw = self.h * s, self.w * s
        img = np.empty((2 * th + TILE_GAP, 2 * tw + TILE_GAP, 3), dtype=np.uint8)
        img[...] = GAP_COL
        for ci in range(self.n_cond):
            x0, y0 = self._tile_origin(ci)
            img[y0:y0 + th, x0:x0 + tw] = self._render_world(ci)
        return img

    def _cell_of(self, x: int, y: int) -> tuple[int, int, int] | None:
        """화면 좌표 → (조건, 칸 x, 칸 y)."""
        s = int(self.config["cell_px"])
        for ci in range(self.n_cond):
            x0, y0 = self._tile_origin(ci)
            if x0 <= x < x0 + self.w * s and y0 <= y < y0 + self.h * s:
                return ci, (x - x0) // s, (y - y0) // s
        return None

    def _to_px(self, i: int) -> tuple[int, int]:
        s = int(self.config["cell_px"])
        x0, y0 = self._tile_origin(int(self.cond[i]))
        return x0 + int(self.px[i]) * s + s // 2, y0 + int(self.py[i]) * s + s // 2

    # ------------------------------------------------------------------ 들여다보기
    def inspect(self, x: int, y: int) -> Inspection | None:
        hit = self._cell_of(x, y)
        if hit is None:
            return None
        ci, cx, cy = hit
        sel = np.nonzero(self.alive & (self.cond == ci))[0]
        if not len(sel):
            return None
        dx = np.mod(self.px[sel] - cx + self.w // 2, self.w) - self.w // 2
        dy = np.mod(self.py[sel] - cy + self.h // 2, self.h) - self.h // 2
        d2 = dx * dx + dy * dy
        k = int(np.argmin(d2))
        if d2[k] > 4:
            return None
        return self.inspect_id(self.lineage.ident(self.generation, int(sel[k])))

    def inspect_id(self, ent_id) -> Inspection | None:
        gen, i = self.lineage.split(ent_id)
        if gen != self.generation or i >= len(self.G):
            return None
        tmp = self.brains.select([i])           # 사본으로 계산 (실제 뇌 상태를 건드리지 않는다)
        tmp.forward(self._inputs(np.array([i])))
        acts = tmp.activations(0)
        learned = (self.brains.flat[i] - self.brains.innate[i]).reshape(N_IN + 1, N_OUT)[:, EAT]
        g = self.good[self.cond[i]:self.cond[i] + 1]
        P = self.periods[int(self.cond[i])]
        return Inspection(
            id=int(ent_id), title=f"개체 {i % self.n_pop} ({PERIOD_NAMES.get(P, P)}, 세대 {gen})",
            pos=self._to_px(i), age=float(self.tick), energy=float(self.energy[i]),
            genome={s.label or s.name: self.gspec.get(self.G[i], s.name).copy() for s in self.gspec.segments},
            brain={**acts, "학습한 변화 (→먹기)": learned.astype(np.float32)},
            lineage=self.lineage.ancestors(ent_id),
            info={"학습률": round(float(self.brains.eta[i, 0]), 4),
                  "본능 정답률": round(float(self.accuracy_scores(self.brains.innate[i:i + 1], g)[0]), 3),
                  "지금 정답률(학습 반영)": round(float(self.accuracy_scores(self.brains.flat[i:i + 1], g)[0]), 3),
                  "먹은 영양/독": f"{int(self.n_good[i])} / {int(self.n_bad[i])}",
                  "살아 있음": bool(self.alive[i]),
                  "지금 영양 색": "A" if g[0] == 1 else "B"},
        )

    def locate(self, ent_id):
        gen, i = self.lineage.split(ent_id)
        if gen != self.generation or i >= len(self.G) or not self.alive[i]:
            return None
        return self._to_px(i)

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        hit = self._cell_of(x, y)
        if hit is None:
            return None
        ci, cx, cy = hit
        s = int(self.config["cell_px"])
        rc = int(max(0, np.ceil(radius / max(s, 1))))     # 반경(화면 픽셀) → 칸
        ys, xs = np.mgrid[-rc:rc + 1, -rc:rc + 1]
        m = xs * xs + ys * ys <= rc * rc + rc * 0.5
        bx = np.mod(cx + xs[m], self.w)
        by = np.mod(cy + ys[m], self.h)
        if tool == "food":
            self.food[ci, by, bx] = self.rng.integers(1, 3, size=len(bx)).astype(np.int8)
            return f"먹이 {len(bx)}칸 ({PERIOD_NAMES.get(self.periods[ci], '')})"
        if tool == "erase":
            self.food[ci, by, bx] = 0
            dx = np.mod(self.px - cx + self.w // 2, self.w) - self.w // 2
            dy = np.mod(self.py - cy + self.h // 2, self.h) - self.h // 2
            kill = self.alive & (self.cond == ci) & (dx * dx + dy * dy <= rc * rc + rc * 0.5)
            self.energy[kill] = 0.0             # 제거한 개체는 에너지(= 적합도)도 0 — 번식하지 못한다
            self.alive &= ~kill
            return f"지우개: 먹이 {len(bx)}칸, 개체 {int(kill.sum())} 제거"
        if tool == "swap":
            self.good[ci] = 3 - self.good[ci]
            return f"먹이 뒤바꿈 ({PERIOD_NAMES.get(self.periods[ci], '')}): 이제 {'A' if self.good[ci] == 1 else 'B'} 가 영양"
        return None

    # ------------------------------------------------------------------ 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        conds = {PERIOD_NAMES[p]: {"period": p, "compare": False} for p in COMPARE_PERIODS}

        def check_order(res):
            means = {k: float(np.nanmean([r.mean_last("lr_mean", 0.1) for r in v])) for k, v in res.items()}
            vals = [means[PERIOD_NAMES[p]] for p in COMPARE_PERIODS]
            ok = all(a > b for a, b in zip(vals, vals[1:]))
            return ok, "최종 평균 학습률 " + ", ".join(f"{k}: {v:.3f}" for k, v in means.items())

        def check_assim(res):
            runs = res["안 바뀜"]
            good = 0
            notes = []
            for r in runs:
                i0, i1 = float(np.nanmean(r.series["instinct"][:ASSIM_HEAD])), r.mean_last("instinct", ASSIM_TAIL)
                lr_down, l0, l1 = lr_declined(r.series["lr_mean"])
                good += bool((i1 > i0 + ASSIM_INST_RISE) and lr_down)
                notes.append(f"본능 {i0:.2f}→{i1:.2f}, 학습률 최고 {l0:.3f}→끝 {l1:.3f}"
                             f"{'' if lr_down else ' (하강 아님)'}")
            return good >= 0.8 * len(runs), f"{good}/{len(runs)} — " + "; ".join(notes[:3])

        return [
            Target("lr_by_period", "P 가 짧을수록 최종 평균 학습률이 높다 (4개 조건, 시드 10개 평균)", check_order,
                   conditions=conds, preset="default", seeds=10, generations=300),
            Target("assimilation", "P = 안 바뀜 조건에서 본능 정답률이 오르고 학습률이 내려간다", check_assim,
                   conditions={"안 바뀜": {"period": 0, "compare": False}}, preset="default", seeds=10,
                   generations=300),
        ]
