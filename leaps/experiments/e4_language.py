"""실험 4: 언어의 탄생 — 말 못 하는 개체들에게 신호 몇 개만 주면 신호에 뜻이 생기고, 섬마다 방언이 갈라지는가.

시나리오 (버빗원숭이 경보음)
    포식자는 하늘·땅 두 종류. 하늘 포식자는 덤불 칸에 숨어야, 땅 포식자는 나무 칸에 올라가야 피한다.
    포식자는 가까이(포식자 시야) 있는 개체만 본다. 개체는 포식자를 자기 시야(작다) 안에서만 보지만,
    신호는 더 먼 반경 R 안에서 들린다 → 먼저 본 개체의 경보가 이웃을 살린다.

개체 = 순환 신경망 (코어 ``BrainSpec(recurrent=True)``)
    입력 (``input_layout()``):
      포식자 칸마다 [보임, dx/시야, dy/시야]  — 칸 수 = max(포식자 종류 수, max_predator_types) (고정 크기)
      피난처 채널마다 [제자리가 피난처, 북·동·남·서 흐린 밀도 4]  — 포식자 칸이 아니라 피난처 격자 채널
        (덤불, 나무, …) 마다, 처음 나온 순서로 고정 (``refuge_channels``). 어느 포식자에게 어느 피난처가 맞는지는
        입력에 들어 있지 않다 — 뇌가 (진화나 학습으로) 알아야 한다. 채널 자리 수 = 처음 채널 수, 단
        ``reserve_refuge_channels`` 면 포식자 칸 수까지 빈 자리를 둔다 (실행 중 새 피난처를 가진 종류를 더할 수 있게).
      먹이 [북·동·남·서 흐린 밀도 4],  들은 신호 K개 [반경 R 안에 그 신호를 낸 개체가 있음],  에너지 1
    출력: 이동 5 (제자리·북·동·남·서) + 신호 K+1 (0 = 침묵, 1..K = 신호). 각각 가장 큰 쪽 (+잡음).
    신호는 다음 틱에 들린다. 신호를 내면 에너지가 들고(sig_cost), 그 틱에 포식자 눈에 띌 확률이 오른다.
    소리는 섬 경계 장벽을 넘지 않는다(같은 섬 안에서만 들림).

이해관계 일치도 (alignment, 0..1) — 설계
    먹이를 먹으면 그 에너지의 (일치도 × share_frac) 만큼을 듣는 반경 R 안 이웃들에게 똑같이 나눠 준다.
    일치도가 높으면 이웃이 살아 있어야 나에게도 먹이가 돌아오므로 이웃을 살리는 정직한 경보가 이롭다.
    일치도가 낮으면 이웃은 먹이 경쟁자일 뿐이다: 거짓 경보로 이웃을 피난처(먹이가 자라지 않음)로 쫓아 보내고
    먹이를 차지하는 전략이 이로울 수 있다 → '거짓 신호 비율'(포식자를 못 본 채 낸 신호 비율) 지표로 본다.
    친족 구조는 '자식이 태어나는 거리'(birth_radius)로 따로 조절한다(가까울수록 이웃이 친족).

진화: 생태형. 에너지가 기준을 넘으면 부모 근처(같은 섬)에 자식을 낳는다(돌연변이). 굶음·수명·포식으로 죽는다.

방언: 세계를 장벽으로 섬 1~4개로 나눈다. 틱마다 개체마다 확률 migrate 로 다른 섬의 무작위 칸으로 옮겨 간다.

측정 (``mi_every`` 스텝마다, 최근 표본 창 ``mi_window``)
    - 뜻 = I(신호; 포식자 종류): 신호를 낸 순간 그 개체에게 보이는 가장 가까운 포식자 종류 (포식자가 보일 때만).
    - 이해 = I(들은 신호; 듣는 쪽 행동): 신호를 들었고 스스로는 포식자를 못 본 개체가, 그 틱에 움직인 뒤
      어느 피난처 위에 있는가 (0 = 없음, k = k번째 피난처 채널 — 입력과 같은 고정 자리). 들은 신호는 가장 많이 들린 신호.
    - 기준선: 표본의 한쪽을 무작위로 섞은 상호정보량의 평균·표준편차 (``shuffled_mi``).
    - 소거 시험: ``signals_off`` 를 켜거나 ``ablate_at`` 스텝부터 신호를 끄고(모두 침묵·못 들음)
      포식자 근처 생존율 = 1 − (포식 사망 / 포식자 시야 안에 있었던 개체·틱) 을 비교한다.
    - 방언 = 섬 사이 사전 차이: 포식자 종류마다 섬별 P(신호 | 종류) 의 젠슨-섀넌 발산 평균.

합체 B (학습 + 언어) 훅 — ``LearningLanguage`` 가 이 클래스를 물려받아 쓴다
    - ``plastic`` (클래스 속성, 기본 False): True 면 ``build_genome_spec()`` 이 가소성 마스크·학습률 구간을 더하고
      ``build_brains()`` 가 그것을 뇌에 넣으며, 틱마다 ``learn(reward, info)`` 가 보상 조절 헤비안을 돌린다.
    - ``predator_types()`` / ``add_predator_type()`` / ``predator_spawn_weights()``: 포식자 종류는 데이터 표
      (``PredatorType``: 키, 이름, 피난처 채널, 색, 장벽 넘기). 시야 입력은 ``max_predator_types`` 칸,
      피난처 입력은 고정 채널 자리라 실행 중에 종류를 더해도 뇌 구조가 그대로다. 새 피난처 채널은 빈 채널 자리에
      들어가고, 자리가 없으면(``reserve_refuge_channels = False``) 그런 종류는 더할 수 없다.
    - ``compute_reward(info)``: 보상 신호를 한 곳에서 계산 (기본: 포식자를 피함 +, 다침·죽음 −).
      info 의 ``expo_type`` / ``killer_type`` = 노출(시야 안 가장 가까운 포식자)·죽음을 일으킨 포식자 종류 칸
      (-1 = 없음). 포식자는 사냥 수를 채우거나 머무는 시간이 끝나면 그 틱에 사라지므로 ``self.pred`` 로는 알 수 없다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from leaps.core.brain import Brains, BrainSpec
from leaps.core.events import Event
from leaps.core.evolve import ecology_offspring_positions, ecology_parents
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec
from leaps.core.metrics import Lineage, mutual_information, shuffled_mi
from leaps.core.params import Param
from leaps.core.world import DIRS5, TorusGrid

from ._common import GLYPH_NAMES, SampleRing, blit_cells, box_sum, draw_glyphs, js_divergence, upscale


@dataclass(frozen=True)
class PredatorType:
    """포식자 종류 (데이터 표 한 줄)."""

    key: str                          # 내부 이름 (도구 "pred_<key>")
    name: str                         # 화면 이름
    refuge: str                       # 피난처 격자 채널 이름 (그 칸 위에 있으면 이 포식자를 피한다)
    refuge_name: str                  # 피난처 화면 이름
    color: tuple[int, int, int]       # 포식자 색
    refuge_color: tuple[int, int, int]  # 피난처 칸 색
    flies: bool = False               # 장벽을 넘어 다니는가


DEFAULT_PREDATORS: tuple[PredatorType, ...] = (
    PredatorType("sky", "하늘 포식자", "bush", "덤불", (240, 70, 70), (28, 110, 48), flies=True),
    PredatorType("ground", "땅 포식자", "tree", "나무", (245, 165, 40), (120, 82, 44), flies=False),
)

# 합체 B 에서 params 에 더해 쓰는 보상 조정값 (E4 자체는 학습하지 않으므로 넣지 않는다)
REWARD_PARAMS: list[Param] = [
    Param("reward_escape", "보상: 포식자를 피함", 1.0, 0.0, 5.0, 0.1, group="학습"),
    Param("reward_hurt", "보상: 다침·죽음 (벌)", 1.0, 0.0, 5.0, 0.1, group="학습"),
]
_REWARD_DEFAULTS = {p.name: p.default for p in REWARD_PARAMS}

N_MOVES = 5
GRASS = np.array([30, 46, 30], dtype=np.uint8)
WALL_COL = np.array([125, 125, 135], dtype=np.uint8)
FOOD_COL = np.array([230, 215, 70], dtype=np.uint8)
PREY_COL = np.array([235, 228, 205], dtype=np.uint8)
PREY_HURT = np.array([255, 120, 160], dtype=np.uint8)


def island_layout(h: int, w: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """섬 번호 [h, w] 와 섬 경계 장벽 [h, w] bool. n = 1(장벽 없음), 2·3(세로 띠), 4(2×2)."""
    ys, xs = np.mgrid[0:h, 0:w]
    wall = np.zeros((h, w), dtype=bool)
    if n <= 1:
        return np.zeros((h, w), dtype=np.int8), wall
    if n == 4:
        wall[:, 0] = wall[:, w // 2] = True
        wall[0, :] = wall[h // 2, :] = True
        ids = (ys >= h // 2) * 2 + (xs >= w // 2)
        return ids.astype(np.int8), wall
    bounds = [(w * k) // n for k in range(n)]
    for b in bounds:
        wall[:, b] = True
    ids = np.searchsorted(np.asarray(bounds + [w]), xs, side="right") - 1
    return ids.astype(np.int8), wall


def clumps(rng: np.random.Generator, shape: tuple[int, int], density: float, allowed: np.ndarray,
           radius: int = 1) -> np.ndarray:
    """덩어리진 지형: 무작위 잡음을 흐려서 위쪽 density 비율만 남긴다."""
    noise = box_sum(rng.random(shape), radius)
    noise[~allowed] = -np.inf
    k = int(round(float(density) * allowed.sum()))
    out = np.zeros(shape, dtype=np.uint8)
    if k <= 0:
        return out
    flat = np.argsort(-noise, axis=None, kind="stable")[:k]
    out.flat[flat] = 1
    out[~allowed] = 0
    return out


class Language(Experiment):
    id = "e4"
    name = "실험 4: 언어의 탄생"
    description = ("하늘 포식자는 덤불(진초록)에, 땅 포식자는 나무(갈색)에 숨어야 피한다. 개체(크림색)는 신호 K개 중 "
                   "하나를 낼 수 있고, 말풍선 기호가 신호다. 경보 신호에 뜻이 생기고 섬(회색 장벽)마다 방언이 갈라지는지 본다.")
    kind = "ecological"
    base_rate = 30.0
    snapshot_every = 50

    # 합체 B 훅
    max_predator_types: ClassVar[int] = 2      # 시야 입력 칸 수 (실행 중 종류를 더하려면 합체에서 늘린다)
    plastic: ClassVar[bool] = False            # 가소성 마스크·학습률 유전자 구간 + 생애 학습
    reserve_refuge_channels: ClassVar[bool] = True  # 피난처 입력 채널 자리를 포식자 칸 수까지 마련 (실행 중 새 피난처)

    params = [
        Param("size", "세계 크기", 64, 24, 160, 8, live=False, group="세계"),
        Param("n_islands", "섬 개수", 2, 1, 4, 1, live=False, group="방언"),
        Param("migrate", "섬 사이 이동 확률 (틱당)", 0.0005, 0.0, 0.05, 0.0001, group="방언"),
        Param("food_init", "처음 먹이 밀도", 0.1, 0.0, 1.0, 0.01, live=False, group="세계"),
        Param("food_regrow", "먹이 재생 확률", 0.004, 0.0, 0.1, 0.001, group="세계"),
        Param("food_value", "먹이 에너지", 4.0, 0.5, 20.0, 0.5, group="세계"),
        Param("bush_density", "덤불 밀도", 0.06, 0.0, 0.5, 0.01, live=False, group="세계"),
        Param("tree_density", "나무 밀도", 0.06, 0.0, 0.5, 0.01, live=False, group="세계"),
        Param("sense_radius", "먹이·피난처 냄새 반경", 2, 0, 8, 1, group="개체"),
        Param("n_init", "처음 개체 수", 160, 2, 2000, 1, live=False, group="개체"),
        Param("birth_energy", "번식 에너지", 12.0, 2.0, 100.0, 1.0, group="개체"),
        Param("max_age", "최대 수명", 600, 10, 5000, 10, group="개체"),
        Param("max_pop", "최대 개체 수", 700, 10, 5000, 10, group="개체"),
        Param("metabolism", "대사 비용 (틱당)", 0.05, 0.0, 1.0, 0.01, group="개체"),
        Param("move_cost", "이동 비용", 0.03, 0.0, 1.0, 0.01, group="개체"),
        Param("vision", "개체 시야 (포식자를 보는 반경)", 3, 1, 15, 1, group="개체"),
        Param("act_noise", "행동 잡음", 0.2, 0.0, 2.0, 0.05, group="개체"),
        Param("hidden", "뇌 은닉(순환) 크기", 10, 0, 32, 1, live=False, group="개체"),
        Param("w_std", "처음 가중치 크기", 0.6, 0.0, 3.0, 0.05, live=False, group="진화"),
        Param("init_silence", "처음 침묵 경향 (침묵 출력 편향)", 2.0, 0.0, 5.0, 0.1, live=False, group="신호"),
        Param("n_signals", "신호 개수 K", 4, 1, 8, 1, live=False, group="신호"),
        Param("hear_radius", "들리는 반경 R", 7, 1, 20, 1, group="신호"),
        Param("sig_cost", "신호 에너지 비용", 0.05, 0.0, 2.0, 0.01, group="신호"),
        Param("sig_visibility", "신호를 내면 포식자 눈에 띌 확률 (더함)", 0.15, 0.0, 1.0, 0.01, group="신호"),
        Param("signals_off", "신호 끄기 (소거 시험)", False, group="신호"),
        Param("ablate_at", "이 스텝부터 신호 끄기 (0 = 안 끔)", 0, 0, 1000000, 100, group="신호"),
        Param("pred_rate", "포식자 출현 빈도 (틱당 기대 수)", 0.1, 0.0, 1.0, 0.005, group="포식자"),
        Param("sky_frac", "하늘 : 땅 비율 (하늘 쪽)", 0.5, 0.0, 1.0, 0.05, group="포식자"),
        Param("pred_life", "포식자 머무는 시간 (틱)", 80, 1, 1000, 1, group="포식자"),
        Param("pred_vision", "포식자 시야", 4, 1, 15, 1, group="포식자"),
        Param("pred_detect", "포식자가 알아챌 확률 (틱당)", 0.5, 0.0, 1.0, 0.05, group="포식자"),
        Param("pred_speed", "포식자 속도 (틱당 움직일 확률)", 0.8, 0.0, 1.0, 0.05, group="포식자"),
        Param("kill_prob", "공격이 죽일 확률 (아니면 다침)", 0.9, 0.0, 1.0, 0.05, group="포식자"),
        Param("injury", "다쳤을 때 에너지 손실", 3.0, 0.0, 50.0, 0.5, group="포식자"),
        Param("pred_meals", "포식자가 떠나기 전 사냥 수", 3, 1, 20, 1, group="포식자"),
        Param("alignment", "이해관계 일치도", 0.5, 0.0, 1.0, 0.05, group="사회",
              help="먹이 에너지 중 (일치도 × 나눔 비율)을 반경 R 안 이웃과 나눈다. 낮추면 이웃은 경쟁자 → 거짓 신호"),
        Param("share_frac", "나눔 비율 (일치도 1 일 때)", 0.5, 0.0, 1.0, 0.05, group="사회"),
        Param("birth_radius", "자식이 태어나는 거리", 2, 0, 10, 1, group="사회"),
        Param("mutation", "돌연변이 세기", 0.05, 0.0, 1.0, 0.01, group="진화"),
        Param("mi_every", "측정 간격 (스텝)", 20, 1, 500, 1, group="측정"),
        Param("mi_window", "측정 표본 창 (개수)", 3000, 100, 50000, 100, live=False, group="측정"),
        Param("mi_shuffles", "기준선 섞기 횟수", 10, 1, 100, 1, group="측정"),
        Param("surv_window", "생존율 측정 창 (틱)", 300, 10, 10000, 10, live=False, group="측정"),
        Param("dict_window", "사전 표 창 (틱, 감쇠)", 500, 10, 10000, 10, group="측정"),
        Param("ev_mi_z", "사건: 뜻 — 기준선 + 표준편차 배수", 3.0, 0.0, 10.0, 0.5, group="사건"),
        Param("ev_mi_margin", "사건: 뜻 — 기준선보다 최소 (비트)", 0.05, 0.0, 2.0, 0.01, group="사건"),
        Param("ev_min_samples", "사건: 최소 표본 수", 200, 2, 10000, 10, group="사건"),
        Param("ev_dialect", "사건: 방언 — 사전 차이 기준 (JS 발산)", 0.3, 0.0, 1.0, 0.01, group="사건"),
        Param("cell_px", "화면: 칸 크기 (픽셀)", 4, 1, 12, 1, group="화면"),
    ]
    presets = {
        "default": {},
        "quick": {"size": 48, "n_init": 120, "max_pop": 450},
        "isolated": {"migrate": 0.0},
        "mixing": {"migrate": 0.01},
        "selfish": {"alignment": 0.0},
        "test": {"size": 40, "n_init": 120, "max_pop": 400, "pred_rate": 0.15, "mi_every": 10,
                 "mi_window": 1500, "ev_min_samples": 30, "ev_mi_z": 1.0, "ev_mi_margin": 0.0, "ev_dialect": 0.05,
                 "food_regrow": 0.01},
    }
    panels = [
        PanelSpec("mi", "상호정보량: 뜻(신호–포식자) · 이해(신호–행동) vs 섞은 기준선", "line",
                  series=("mi_meaning", "mi_meaning_base", "mi_understand", "mi_understand_base"),
                  labels=("뜻 I(신호;포식자)", "뜻 기준선", "이해 I(신호;행동)", "이해 기준선"), vlines=("ablate",)),
        PanelSpec("dict", "실시간 사전: 섬별 신호 → P(포식자 종류 | 신호)", "heatmap", source="dictionary"),
        PanelSpec("dict_table", "사전 표 (섬별 신호의 뜻)", "table", source="dictionary_table"),
        PanelSpec("surv", "포식자 근처 생존율 · 거짓 신호 비율 · 신호 내는 비율", "line",
                  series=("survival", "false_rate", "signal_rate"), labels=("생존율", "거짓 신호 비율", "신호 비율"),
                  ylim=(0.0, 1.0), vlines=("ablate",)),
        PanelSpec("pop", "개체 수 · 포식자 수", "line", series=("population", "predators"),
                  labels=("개체 수", "포식자 수")),
        PanelSpec("dialect", "섬 사이 사전 차이 (방언)", "line", series=("dialect",), labels=("JS 발산",)),
    ]
    tools = ("predator", "pred_sky", "pred_ground", "food", "wall", "erase", "bush", "tree")
    tool_labels = {"pred_sky": "하늘 포식자 투입", "pred_ground": "땅 포식자 투입",
                   "bush": "덤불 심기", "tree": "나무 심기"}
    event_kinds = {
        "meaning": "신호에 처음으로 뜻이 생김 (신호–포식자 상호정보량이 기준선을 돌파)",
        "dialect": "섬 사이 사전이 갈라짐 (방언)",
    }

    # ------------------------------------------------------------------ 합체 훅 (오버라이드 가능)
    def predator_types(self) -> list[PredatorType]:
        """처음 포식자 종류 표. 합체 실험은 오버라이드하거나 실행 중 ``add_predator_type`` 으로 더한다."""
        return list(DEFAULT_PREDATORS)

    def refuge_density(self, channel: str) -> float:
        return float(self.config.get(f"{channel}_density", self.config["bush_density"]))

    def predator_spawn_weights(self) -> np.ndarray:
        """지금 종류들의 출현 비율. 기본: 첫째 = 하늘 비율, 둘째 = 나머지, 셋째부터는 평균 몫."""
        n = len(self.ptypes)
        sky = float(self.config["sky_frac"])
        w = np.full(n, 0.5)
        w[0] = sky
        if n > 1:
            w[1] = 1.0 - sky
        s = w.sum()
        return w / s if s > 0 else np.full(n, 1.0 / n)

    def add_predator_type(self, pt: PredatorType, density: float | None = None) -> int:
        """실행 중 새 포식자 종류를 더한다 (새 포식자 출현). 피난처 채널이 없으면 만든다. 종류 번호를 돌려준다."""
        if len(self.ptypes) >= self.n_slots:
            raise ValueError(f"포식자 종류 칸이 모자란다 (max_predator_types = {self.n_slots})")
        if pt.refuge not in self.refuge_channels:
            if len(self.refuge_channels) >= self.n_refuge_ch:
                raise ValueError(f"피난처 입력 채널 자리가 모자란다 ({self.refuge_channels}): '{pt.refuge}' 을(를) 더할 수 없다")
            self.refuge_channels.append(pt.refuge)
        if pt.refuge not in self.grid:
            free = ~self._blocked_terrain()
            dens = self.refuge_density(pt.refuge) if density is None else float(density)
            self.grid[pt.refuge] = clumps(self.rng, self.grid.shape, dens, free)
            self.grid["food"][self.grid[pt.refuge] > 0] = 0.0
        self.ptypes.append(pt)
        return len(self.ptypes) - 1

    def build_genome_spec(self) -> GenomeSpec:
        segs = [self.bspec.weight_segment("brain_w", std=float(self.config["w_std"]), label="뇌 가중치")]
        if self.plastic:
            # 합체 실험이 조정값 plastic_init / lr_init / lr_max 를 더하면 그 값을 쓴다
            c = self.config
            segs.append(self.bspec.plastic_segment("brain_plastic", p_init=float(c.get("plastic_init", -0.5)),
                                                   label="가소성 마스크"))
            segs.append(self.bspec.lr_segment("brain_lr", init=float(c.get("lr_init", 0.0)),
                                              hi=float(c.get("lr_max", 1.0)), label="학습률"))
        return GenomeSpec(segs)

    def build_brains(self, G: np.ndarray) -> Brains:
        if self.plastic and "brain_plastic" in self.gspec:
            return Brains.from_genomes(self.bspec, G, self.gspec, "brain_w", "brain_plastic", "brain_lr")
        return Brains.from_genomes(self.bspec, G, self.gspec, "brain_w")

    def compute_reward(self, info: dict[str, Any]) -> np.ndarray:
        """보상 신호 (개체마다). 기본: 포식자 공격 범위 안에서 피난처에 있어 피함 +, 다침·죽음 −.
        info: escaped / injured / killed / exposed [N] bool, expo_type / killer_type [N] int (노출·죽음을 일으킨
        포식자 종류 칸, -1 = 없음 — 그 포식자는 이미 사라졌을 수 있다), ate [N] bool, post [N, n_out] (그 틱에 한 행동)."""
        n = len(self.px)
        if n == 0 or "escaped" not in info:
            return np.zeros(n, dtype=np.float32)
        c = self.config
        r = (info["escaped"] * float(c.get("reward_escape", _REWARD_DEFAULTS["reward_escape"]))
             - (info["injured"] | info["killed"]) * float(c.get("reward_hurt", _REWARD_DEFAULTS["reward_hurt"])))
        return r.astype(np.float32)

    def learn(self, reward: np.ndarray, info: dict[str, Any]) -> None:
        """생애 학습 (가소성이 켜졌을 때만): 보상 조절 헤비안, post = 그 틱에 실제로 한 행동."""
        if not self.plastic or "post" not in info or not len(reward):
            return
        self.brains.hebbian(reward, post=info["post"])

    # ------------------------------------------------------------------ 만들기
    def setup(self) -> None:
        c = self.config
        n = int(c["size"])
        self.grid = TorusGrid(n, n)
        g = self.grid
        self.n_isl = int(c["n_islands"])
        self.island, iwall = island_layout(n, n, self.n_isl)
        g.add("wall", 0, dtype=np.uint8)
        g["wall"][iwall] = 1
        self.ptypes: list[PredatorType] = list(self.predator_types())
        self.n_slots = max(len(self.ptypes), int(self.max_predator_types))
        # 피난처 입력은 포식자 칸이 아니라 피난처 채널마다 (처음 나온 순서로 고정, 새 채널은 빈 자리에 덧붙는다)
        self.refuge_channels: list[str] = list(dict.fromkeys(pt.refuge for pt in self.ptypes))
        self.n_refuge_ch = max(len(self.refuge_channels), self.n_slots if self.reserve_refuge_channels else 0)
        g.add("food", 0.0)
        for pt in self.ptypes:
            if pt.refuge not in g:
                g[pt.refuge] = clumps(self.rng, g.shape, self.refuge_density(pt.refuge), ~self._blocked_terrain())
        g.regrow("food", float(c["food_init"]), rng=self.rng, mask=~self._blocked_terrain())
        free = np.flatnonzero(g["wall"] == 0)
        self.island_cells = [free[self.island.flat[free] == k] for k in range(max(self.n_isl, 1))]
        self.K = int(c["n_signals"])
        self.bspec = BrainSpec(self.input_size(), int(c["hidden"]), N_MOVES + self.K + 1, recurrent=True)
        self.gspec = self.build_genome_spec()
        k = int(c["n_init"])
        self.G = self.gspec.random(k, self.rng)
        self._bias_silence(self.G)
        cells = self.rng.choice(free, size=k) if len(free) else np.zeros(k, dtype=np.int64)
        self.px, self.py = (cells % n).astype(np.int64), (cells // n).astype(np.int64)
        self.energy = np.full(k, float(c["birth_energy"]) * 0.5, dtype=np.float32)
        self.age = np.zeros(k, dtype=np.int64)
        self.sig = np.zeros(k, dtype=np.int8)           # 이번 틱에 낸 신호 (0 = 침묵), 다음 틱에 들린다
        self.hurt = np.zeros(k, dtype=bool)             # 이번 틱에 다침 (화면 표시)
        self.reward = np.zeros(k, dtype=np.float32)     # 이번 틱 보상 (합체 학습·들여다보기)
        self.lineage = Lineage()
        self.ids = self.lineage.new(count=k, step=0)
        self.brains = self.build_brains(self.G)
        self.pred = np.zeros((0, 5), dtype=np.int64)    # x, y, 종류, 남은 시간, 사냥 수
        self.births = 0
        # 측정
        self.ms = SampleRing(int(c["mi_window"]), ("sig", "ctx", "isl"))   # 포식자를 보며 신호를 낸 순간 (신호, 종류+1, 섬)
        self.dict_counts = np.zeros((max(1, self.n_isl), self.K, self.n_slots + 1))  # 섬×신호×(종류.., 없음), 감쇠 누적
        self.mu = SampleRing(int(c["mi_window"]), ("heard", "beh"))        # 들은 순간 (들은 신호, 행동)
        w = int(c["surv_window"])
        self.kill_hist = np.zeros(w, dtype=np.int64)
        self.expo_hist = np.zeros(w, dtype=np.int64)
        self.kills_total = 0
        self.expo_total = 0
        self.n_signals_tick = 0
        self.mstat = {"mi_meaning": 0.0, "mi_meaning_base": 0.0, "mi_meaning_sd": 0.0, "mi_understand": 0.0,
                      "mi_understand_base": 0.0, "mi_understand_sd": 0.0, "dialect": 0.0, "false_rate": 0.0,
                      "n_meaning": 0.0}

    def _blocked_terrain(self) -> np.ndarray:
        """장벽이거나 이미 어떤 피난처인 칸."""
        g = self.grid
        m = g["wall"] > 0
        for pt in getattr(self, "ptypes", []):
            if pt.refuge in g:
                m |= g[pt.refuge] > 0
        return m

    def _bias_silence(self, G: np.ndarray) -> None:
        """처음 침묵 경향: 침묵 출력의 편향에 +init_silence, 신호 출력들의 편향에 −init_silence."""
        s = self.bspec
        n_out = s.n_out
        if s.n_hidden > 0:
            r1, c1 = s.layer_shapes()[0][1]
            base = r1 * c1 + s.n_hidden * n_out
        else:
            base = s.n_in * n_out
        w = self.gspec.get(G, "brain_w")
        v = float(self.config["init_silence"])
        w[:, base + N_MOVES] += v
        w[:, base + N_MOVES + 1:base + n_out] -= v
        self.gspec.clip(G)

    # ------------------------------------------------------------------ 입력
    def input_layout(self) -> dict[str, slice]:
        S, C, K = self.n_slots, self.n_refuge_ch, int(self.config["n_signals"])
        out, i = {}, 0
        for name, size in (("pred", 3 * S), ("refuge", 5 * C), ("food", 4), ("heard", K), ("energy", 1)):
            out[name] = slice(i, i + size)
            i += size
        return out

    def input_size(self) -> int:
        return self.input_layout()["energy"].stop

    def _refuge_stack(self) -> np.ndarray:
        """[칸 수, H, W] bool — 칸 k 포식자 종류의 피난처."""
        g = self.grid
        R = np.zeros((self.n_slots,) + g.shape, dtype=bool)
        for k, pt in enumerate(self.ptypes):
            R[k] = g[pt.refuge] > 0
        return R

    def _vision(self) -> dict[str, np.ndarray]:
        """종류(칸)마다 가장 가까운 보이는 포식자."""
        n = len(self.px)
        S = self.n_slots
        vr = int(self.config["vision"])
        seen = np.zeros((n, S), dtype=bool)
        dx = np.zeros((n, S), dtype=np.float32)
        dy = np.zeros((n, S), dtype=np.float32)
        d2 = np.full((n, S), np.inf)
        P = self.pred
        for k in range(len(self.ptypes)):
            q = P[P[:, 2] == k]
            if not len(q) or not n:
                continue
            j, ddx, ddy, dd = self.grid.nearest(self.px, self.py, q[:, 0], q[:, 1], radius=vr)
            ok = j >= 0
            seen[:, k] = ok
            dx[:, k] = np.where(ok, ddx / vr, 0.0)
            dy[:, k] = np.where(ok, ddy / vr, 0.0)
            d2[:, k] = np.where(ok, dd, np.inf)
        near = np.where(seen.any(1), np.argmin(d2, axis=1), -1) if S else np.full(n, -1)
        return {"seen": seen, "dx": dx, "dy": dy, "d2": d2, "near": near}

    def signals_muted(self) -> bool:
        a = int(self.config["ablate_at"])
        return bool(self.config["signals_off"]) or (a > 0 and self.step_count >= a)

    def _hearing(self) -> np.ndarray:
        """[N, K] 반경 R 안(체비쇼프 거리, 같은 섬)에서 신호 k 를 낸 다른 개체 수 (지난 틱 신호).

        신호마다·섬마다 개수 격자를 만들어 (2R+1)² 창 합을 한 번에 구한다 (개체 수와 무관하게 빠르다)."""
        n = len(self.px)
        src = np.nonzero(self.sig > 0)[0]
        if not len(src) or self.signals_muted():
            return np.zeros((n, self.K), dtype=np.float32)
        g = self.grid
        nI = max(1, self.n_isl)
        isl = self.island[self.py, self.px].astype(np.int64)
        k = self.sig[src].astype(np.int64) - 1
        cnt = np.zeros((nI, self.K) + g.shape, dtype=np.float32)
        np.add.at(cnt, (isl[src], k, self.py[src], self.px[src]), 1.0)
        B = box_sum(cnt.reshape(nI * self.K, g.h, g.w), int(self.config["hear_radius"])).reshape(cnt.shape)
        heard = B[isl, :, self.py, self.px]                  # [N, K]
        heard[src, k] -= 1.0                                  # 자기 신호는 빼고
        return np.maximum(heard, 0.0)

    def _blurred(self) -> dict[str, np.ndarray]:
        g = self.grid
        r = int(self.config["sense_radius"])
        area = float((2 * r + 1) ** 2)
        names = ["food"] + list(self.refuge_channels)
        B = box_sum(np.stack([g[nm] > 0 for nm in names]), r) / area
        return {nm: B[i] for i, nm in enumerate(names)}

    def _inputs(self, vis: dict, heard: np.ndarray) -> np.ndarray:
        n = len(self.px)
        lay = self.input_layout()
        x = np.zeros((n, self.input_size()), dtype=np.float32)
        if n == 0:
            return x
        S = self.n_slots
        pr = np.stack([vis["seen"].astype(np.float32), vis["dx"], vis["dy"]], axis=2).reshape(n, 3 * S)
        x[:, lay["pred"]] = pr
        blur = self._blurred()
        nx = np.mod(self.px[:, None] + DIRS5[None, 1:, 0], self.grid.w)
        ny = np.mod(self.py[:, None] + DIRS5[None, 1:, 1], self.grid.h)
        ref = np.zeros((n, self.n_refuge_ch, 5), dtype=np.float32)
        for k, ch in enumerate(self.refuge_channels):     # 피난처 채널마다 (포식자 종류와 무관한 고정 자리)
            ref[:, k, 0] = self.grid[ch][self.py, self.px] > 0
            ref[:, k, 1:] = blur[ch][ny, nx]
        x[:, lay["refuge"]] = ref.reshape(n, -1)
        x[:, lay["food"]] = blur["food"][ny, nx]
        x[:, lay["heard"]] = np.minimum(heard, 1.0)
        x[:, lay["energy"]] = (self.energy / float(self.config["birth_energy"]))[:, None]
        return x

    # ------------------------------------------------------------------ 진행
    def advance(self) -> None:
        c = self.config
        g = self.grid
        if int(c["ablate_at"]) > 0 and self.step_count >= int(c["ablate_at"]) and not self.latch.has("ablate"):
            self.latch.fired.add("ablate")
            self.emit("ablate", "소거 시험: 지금부터 신호를 끈다", notify=False)
        self._spawn_predators()
        n = len(self.px)
        info: dict[str, Any] = {}
        self.hurt = np.zeros(n, dtype=bool)
        if n:
            vis = self._vision()
            heard = self._hearing()
            y = self.brains.forward(self._inputs(vis, heard))
            noise = float(c["act_noise"])
            mv = np.argmax(y[:, :N_MOVES] + noise * self.rng.standard_normal((n, N_MOVES)), axis=1)
            sg = np.argmax(y[:, N_MOVES:] + noise * self.rng.standard_normal((n, self.K + 1)), axis=1)
            if self.signals_muted():
                sg[:] = 0
            nx, ny = g.wrap(self.px + DIRS5[mv, 0], self.py + DIRS5[mv, 1])
            blocked = g["wall"][ny, nx] > 0
            self.px = np.where(blocked, self.px, nx)
            self.py = np.where(blocked, self.py, ny)
            moved = (mv != 0) & ~blocked
            ate = self._eat()
            gain = self._share_food(ate)
            self.energy += (gain - np.float32(c["metabolism"]) - moved * np.float32(c["move_cost"])
                            - (sg > 0) * np.float32(c["sig_cost"])).astype(np.float32)
            self.sig = sg.astype(np.int8)
            self.n_signals_tick = int((sg > 0).sum())
            self._record_samples(vis, heard)
            post = np.zeros((n, self.bspec.n_out), dtype=np.float32)
            post[np.arange(n), mv] = 1.0
            post[np.arange(n), N_MOVES + sg] = 1.0
            info.update(post=post, ate=ate, vis=vis, heard=heard)
        else:
            self.n_signals_tick = 0
        info.update(self._predators_step())
        if n:
            self.energy[info["killed"]] = -1.0            # 잡아먹힌 개체는 이번 틱에 번식하지 못하고 죽는다
        self.reward = self.compute_reward(info)
        if n:
            self.learn(self.reward, info)
        self.age += 1
        self._migrate()
        self._reproduce()
        self._die(info.get("killed"))
        g.regrow("food", float(c["food_regrow"]), rng=self.rng, mask=~self._blocked_terrain())
        if (self.step_count + 1) % int(c["mi_every"]) == 0:
            self._measure()

    def _eat(self) -> np.ndarray:
        n = len(self.px)
        food = self.grid["food"]
        order = self.rng.permutation(n)
        here = food[self.py[order], self.px[order]] > 0
        cell = self.py[order] * self.grid.w + self.px[order]
        _, first = np.unique(cell, return_index=True)
        ate = np.zeros(n, dtype=bool)
        ate[order[first][here[first]]] = True
        food[self.py[ate], self.px[ate]] = 0.0
        return ate

    def _share_food(self, ate: np.ndarray) -> np.ndarray:
        """먹은 에너지를 이해관계 일치도만큼 반경 R 안 같은 섬 이웃과 나눈다. 반환: 개체별 에너지 증가."""
        c = self.config
        v = float(c["food_value"])
        gain = ate.astype(np.float32) * v
        frac = float(c["alignment"]) * float(c["share_frac"])
        E = np.nonzero(ate)[0]
        if frac <= 0 or not len(E):
            return gain
        i, j, _ = self.grid.pairs_within(self.px[E], self.py[E], self.px, self.py, float(c["hear_radius"]))
        e = E[i]
        ok = (e != j) & (self.island[self.py[e], self.px[e]] == self.island[self.py[j], self.px[j]])
        e, j = e[ok], j[ok]
        if not len(e):
            return gain
        cnt = np.bincount(e, minlength=len(ate))
        has = cnt > 0
        gain[has] -= np.float32(frac * v)
        np.add.at(gain, j, (frac * v / cnt[e]).astype(np.float32))
        return gain

    def _record_samples(self, vis: dict, heard: np.ndarray) -> None:
        sg = self.sig
        self.dict_counts *= 1.0 - 1.0 / float(self.config["dict_window"])
        s = np.nonzero(sg > 0)[0]
        if len(s):
            near = vis["near"][s]
            isl = self.island[self.py[s], self.px[s]]
            col = np.where(near >= 0, near, self.n_slots)
            np.add.at(self.dict_counts, (isl.astype(np.int64), sg[s].astype(np.int64) - 1, col), 1.0)
            p = near >= 0
            if p.any():
                self.ms.push(sig=sg[s][p] - 1, ctx=near[p] + 1, isl=isl[p])
        h = np.nonzero((heard.sum(1) > 0) & ~vis["seen"].any(1))[0]
        if len(h):
            g = self.grid
            # 행동 = 올라선 피난처 '채널' (입력과 같은 고정 자리: 0 = 없음, k = k번째 피난처 채널)
            on = np.stack([g[ch][self.py[h], self.px[h]] > 0 for ch in self.refuge_channels])   # [채널, len(h)]
            beh = np.where(on.any(0), np.argmax(on, axis=0) + 1, 0)
            self.mu.push(heard=np.argmax(heard[h], axis=1), beh=beh)

    # ------------------------------------------------------------------ 포식자
    def _spawn_predators(self) -> None:
        c = self.config
        k = int(self.rng.poisson(float(c["pred_rate"])))
        if k <= 0 or not self.ptypes:
            return
        free = np.flatnonzero(self.grid["wall"] == 0)
        if not len(free):
            return
        cells = self.rng.choice(free, size=k)
        types = self.rng.choice(len(self.ptypes), size=k, p=self.predator_spawn_weights())
        self._add_predators(cells % self.grid.w, cells // self.grid.w, types)

    def _add_predators(self, xs, ys, types) -> None:
        life = int(self.config["pred_life"])
        new = np.stack([np.asarray(xs), np.asarray(ys), np.asarray(types), np.full(len(types), life),
                        np.zeros(len(types))], axis=1).astype(np.int64)
        self.pred = np.concatenate([self.pred, new])

    def _predators_step(self) -> dict[str, np.ndarray]:
        c = self.config
        g = self.grid
        n = len(self.px)
        out = {k: np.zeros(n, dtype=bool) for k in ("escaped", "injured", "killed", "exposed")}
        # 노출·죽음을 일으킨 포식자 종류 칸 (-1 = 없음). 포식자는 이 함수 끝에서 사라질 수 있으므로 지우기 전에 남긴다
        out["expo_type"] = np.full(n, -1, dtype=np.int64)     # 시야 안 가장 가까운 포식자
        out["killer_type"] = np.full(n, -1, dtype=np.int64)   # 죽인 포식자
        P = self.pred
        m = len(P)
        if m == 0:
            self._push_survival(0, 0)
            return out
        R = self._refuge_stack()
        tgt = np.full(m, -1, dtype=np.int64)
        if n:
            i, j, d2 = g.pairs_within(self.px, self.py, P[:, 0], P[:, 1], float(c["pred_vision"]))
            out["exposed"][i] = True
            if len(i):
                o = np.lexsort((d2, i))
                near = np.r_[True, i[o][1:] != i[o][:-1]]
                out["expo_type"][i[o][near]] = P[j[o][near], 2]
            hid = R[P[j, 2], self.py[i], self.px[i]]
            p = float(c["pred_detect"]) + float(c["sig_visibility"]) * (self.sig[i] > 0)
            noticed = ~hid & (self.rng.random(len(i)) < p)
            if noticed.any():
                ii, jj, dd = i[noticed], j[noticed], d2[noticed]
                o = np.lexsort((dd, jj))
                jj, ii = jj[o], ii[o]
                first = np.r_[True, jj[1:] != jj[:-1]]
                tgt[jj[first]] = ii[first]
        # 움직임: 표적이 있으면 그쪽으로 (8방향), 없으면 무작위
        rnd = self.rng.integers(-1, 2, size=(m, 2))
        go = self.rng.random(m) < float(c["pred_speed"])
        has = tgt >= 0
        step = rnd.copy()
        if has.any():
            ddx, ddy = g.delta(P[has, 0], P[has, 1], self.px[tgt[has]], self.py[tgt[has]])
            step[has] = np.stack([np.sign(ddx), np.sign(ddy)], axis=1)
        step *= go[:, None]
        nx, ny = g.wrap(P[:, 0] + step[:, 0], P[:, 1] + step[:, 1])
        flies = np.array([self.ptypes[int(t)].flies for t in P[:, 2]], dtype=bool)
        stop = (g["wall"][ny, nx] > 0) & ~flies
        P[:, 0] = np.where(stop, P[:, 0], nx)
        P[:, 1] = np.where(stop, P[:, 1], ny)
        P[:, 3] -= 1
        # 공격: 붙어 있는(8이웃) 개체 중 피난처에 없는 가장 가까운 하나
        if n:
            i, j, d2 = g.pairs_within(self.px, self.py, P[:, 0], P[:, 1], 1.5)
            hid = R[P[j, 2], self.py[i], self.px[i]]
            out["escaped"][i[hid]] = True
            att = ~hid
            if att.any():
                ii, jj, dd = i[att], j[att], d2[att]
                o = np.lexsort((dd, jj))
                ii, jj = ii[o], jj[o]
                first = np.r_[True, jj[1:] != jj[:-1]]
                ii, jj = ii[first], jj[first]
                prey, k = np.unique(ii, return_index=True)
                jj = jj[k]
                kill = self.rng.random(len(prey)) < float(c["kill_prob"])
                out["killed"][prey[kill]] = True
                out["killer_type"][prey[kill]] = P[jj[kill], 2]
                out["injured"][prey[~kill]] = True
                self.energy[prey[~kill]] -= np.float32(c["injury"])
                self.hurt[prey[~kill]] = True
                np.add.at(P[:, 4], jj[kill], 1)
        self.pred = P[(P[:, 3] > 0) & (P[:, 4] < int(c["pred_meals"]))]
        kills, expo = int(out["killed"].sum()), int(out["exposed"].sum())
        self._push_survival(kills, expo)
        return out

    def _push_survival(self, kills: int, expo: int) -> None:
        w = len(self.kill_hist)
        k = self.step_count % w
        self.kill_hist[k] = kills
        self.expo_hist[k] = expo
        self.kills_total += kills
        self.expo_total += expo

    # ------------------------------------------------------------------ 상태 (되감기)
    # 뇌 가중치는 유전자 G 에서 다시 만들 수 있으므로 상태에는 순환 은닉 상태(와 학습한 가중치)만 넣는다
    _transient = frozenset({"brains"})

    def get_state(self) -> dict[str, Any]:
        st = super().get_state()
        st["_brain_h"] = self.brains.h.copy()
        if self.plastic:
            st["_brain_flat"] = self.brains.flat.copy()
        return st

    def set_state(self, state: dict[str, Any]) -> None:
        state = dict(state)
        h = state.pop("_brain_h", None)
        flat = state.pop("_brain_flat", None)
        super().set_state(state)
        self.brains = self.build_brains(self.G)
        if h is not None and h.shape == self.brains.h.shape:
            self.brains.h[...] = h
        if flat is not None and flat.shape == self.brains.flat.shape:
            self.brains.flat[...] = flat

    # ------------------------------------------------------------------ 이동·번식·죽음
    def _migrate(self) -> None:
        c = self.config
        n = len(self.px)
        if self.n_isl <= 1 or n == 0 or float(c["migrate"]) <= 0:
            return
        mig = np.nonzero(self.rng.random(n) < float(c["migrate"]))[0]
        if not len(mig):
            return
        own = self.island[self.py[mig], self.px[mig]].astype(np.int64)
        tgt = (own + self.rng.integers(1, self.n_isl, size=len(mig))) % self.n_isl
        pick = self.rng.random(len(mig))
        for k in range(self.n_isl):
            sel = tgt == k
            cells = self.island_cells[k]
            if not sel.any() or not len(cells):
                continue
            cell = cells[(pick[sel] * len(cells)).astype(np.int64)]
            cx, cy = cell % self.grid.w, cell // self.grid.w
            ok = self.grid["wall"][cy, cx] == 0
            idx = mig[sel][ok]
            self.px[idx], self.py[idx] = cx[ok], cy[ok]

    def _reproduce(self) -> None:
        c = self.config
        room = max(0, int(c["max_pop"]) - len(self.px))
        par = ecology_parents(self.energy, float(c["birth_energy"]), max_births=room, rng=self.rng)
        if not len(par):
            return
        self.energy[par] *= 0.5
        cx, cy = ecology_offspring_positions(self.px, self.py, par, int(c["birth_radius"]), self.grid.shape, self.rng)
        bad = (self.grid["wall"][cy, cx] > 0) | (self.island[cy, cx] != self.island[self.py[par], self.px[par]])
        cx = np.where(bad, self.px[par], cx)
        cy = np.where(bad, self.py[par], cy)
        G = self.gspec.mutate(self.G[par], self.rng, float(c["mutation"]))
        k = len(par)
        self.G = np.concatenate([self.G, G])
        self.px = np.concatenate([self.px, cx])
        self.py = np.concatenate([self.py, cy])
        self.energy = np.concatenate([self.energy, self.energy[par]])
        self.age = np.concatenate([self.age, np.zeros(k, dtype=np.int64)])
        self.sig = np.concatenate([self.sig, np.zeros(k, dtype=np.int8)])
        self.hurt = np.concatenate([self.hurt, np.zeros(k, dtype=bool)])
        self.reward = np.concatenate([self.reward, np.zeros(k, dtype=np.float32)])
        self.ids = np.concatenate([self.ids, self.lineage.new(self.ids[par], step=self.step_count)])
        self.brains = Brains.concat([self.brains, self.build_brains(G)])
        self.births += k

    def _die(self, killed: np.ndarray | None) -> None:
        n = len(self.px)
        alive = (self.energy > 0) & (self.age < int(self.config["max_age"]))
        if killed is not None and len(killed):
            alive[:len(killed)] &= ~killed
        if alive.all():
            return
        idx = np.nonzero(alive)[0]
        for k in ("G", "px", "py", "energy", "age", "ids", "sig", "hurt", "reward"):
            setattr(self, k, getattr(self, k)[idx])
        self.brains = self.brains.select(idx) if n else self.brains

    # ------------------------------------------------------------------ 측정
    def _measure(self) -> None:
        c = self.config
        K, S = self.K, self.n_slots
        nsh = int(c["mi_shuffles"])
        st = self.mstat
        sig, ctx, isl = self.ms.view("sig", "ctx", "isl")
        tot = self.dict_counts.sum()
        st["false_rate"] = float(self.dict_counts[..., -1].sum() / tot) if tot > 0 else 0.0
        pres = ctx > 0
        st["n_meaning"] = float(pres.sum())
        if pres.sum() >= 2:
            a, b = sig[pres], ctx[pres] - 1
            st["mi_meaning"] = mutual_information(a, b, K, S)
            st["mi_meaning_base"], st["mi_meaning_sd"] = shuffled_mi(a, b, self.rng, nsh, K, S)
        else:
            st["mi_meaning"] = st["mi_meaning_base"] = st["mi_meaning_sd"] = 0.0
        hs, beh = self.mu.view("heard", "beh")
        if len(hs) >= 2:
            nb = self.n_refuge_ch + 1
            st["mi_understand"] = mutual_information(hs, beh, K, nb)
            st["mi_understand_base"], st["mi_understand_sd"] = shuffled_mi(hs, beh, self.rng, nsh, K, nb)
        else:
            st["mi_understand"] = st["mi_understand_base"] = st["mi_understand_sd"] = 0.0
        st["dialect"] = self._dialect(sig[pres], ctx[pres] - 1, isl[pres])

    def _dialect(self, sig: np.ndarray, typ: np.ndarray, isl: np.ndarray) -> float:
        """섬 사이 사전 차이: 포식자 종류마다 섬별 P(신호 | 종류) 의 JS 발산, 섬 쌍·종류 평균."""
        if self.n_isl <= 1 or not len(sig):
            return 0.0
        need = max(2, int(self.config["ev_min_samples"]) // max(1, self.n_isl * len(self.ptypes)))
        vals = []
        for t in range(len(self.ptypes)):
            hists = []
            for k in range(self.n_isl):
                sel = (typ == t) & (isl == k)
                if sel.sum() >= need:
                    hists.append(np.bincount(sig[sel], minlength=self.K))
            for a in range(len(hists)):
                for b in range(a + 1, len(hists)):
                    vals.append(js_divergence(hists[a], hists[b]))
        return float(np.mean(vals)) if vals else 0.0

    def survival(self) -> float:
        e = self.expo_hist.sum()
        return float(1.0 - self.kill_hist.sum() / e) if e > 0 else 1.0

    def metrics(self) -> dict[str, float]:
        st = self.mstat
        n = len(self.px)
        return {
            "population": float(n),
            "predators": float(len(self.pred)),
            "mi_meaning": st["mi_meaning"], "mi_meaning_base": st["mi_meaning_base"],
            "mi_meaning_sd": st["mi_meaning_sd"],
            "mi_understand": st["mi_understand"], "mi_understand_base": st["mi_understand_base"],
            "dialect": st["dialect"], "false_rate": st["false_rate"],
            "signal_rate": self.n_signals_tick / n if n else 0.0,
            "survival": self.survival(),
            "pred_kills": float(self.kills_total), "pred_expo": float(self.expo_total),
            "meaning_samples": st["n_meaning"],
        }

    def meaning_reached(self) -> bool:
        c = self.config
        st = self.mstat
        return (st["n_meaning"] >= int(c["ev_min_samples"])
                and st["mi_meaning"] > st["mi_meaning_base"] + float(c["ev_mi_z"]) * st["mi_meaning_sd"]
                and st["mi_meaning"] - st["mi_meaning_base"] > float(c["ev_mi_margin"]))

    def detect_events(self) -> list[Event]:
        out = []
        st = self.mstat
        e = self.latch.once("meaning", self.meaning_reached(),
                            f"신호에 뜻이 생겼다: I(신호;포식자) = {st['mi_meaning']:.3f} 비트 "
                            f"(섞은 기준선 {st['mi_meaning_base']:.3f} ± {st['mi_meaning_sd']:.3f})")
        if e:
            out.append(e)
        e = self.latch.once("dialect", self.n_isl > 1 and self.latch.has("meaning")
                            and st["dialect"] >= float(self.config["ev_dialect"]),
                            f"섬 사이 사전이 갈라졌다: 사전 차이(JS 발산) {st['dialect']:.3f}")
        if e:
            out.append(e)
        return out

    # ------------------------------------------------------------------ 사전 (패널)
    def dictionary(self) -> tuple[np.ndarray, list[str], list[str], np.ndarray]:
        """섬별 신호 × (포식자 종류 + 없음) 표 (최근 dict_window 틱, 감쇠 누적).
        반환 (행 정규화 = P(본 것 | 신호), 행 이름, 열 이름, 원래 개수)."""
        T = len(self.ptypes)
        cols = [pt.name for pt in self.ptypes] + ["포식자 없음 (거짓·잡담)"]
        nI = max(1, self.n_isl)
        D = self.dict_counts
        raw = np.concatenate([D[:, :, :T], D[:, :, -1:]], axis=2).reshape(nI * self.K, T + 1)
        rows = [f"섬{k + 1} {GLYPH_NAMES[s % len(GLYPH_NAMES)]}{s + 1}" for k in range(nI) for s in range(self.K)]
        s = raw.sum(1, keepdims=True)
        norm = np.divide(raw, s, out=np.zeros_like(raw), where=s > 0)
        return norm, rows, cols, raw

    def panel_data(self) -> dict:
        norm, rows, cols, raw = self.dictionary()
        T = len(self.ptypes)
        nI = max(1, self.n_isl)
        cells = []
        for s in range(self.K):
            line = []
            for k in range(nI):
                r = raw[k * self.K + s]
                tot = r[:T].sum()
                if tot < 3:
                    line.append("–")
                else:
                    t = int(np.argmax(r[:T]))
                    line.append(f"{self.ptypes[t].name.split()[0]} {r[t] / tot:.0%} (거짓 {r[T] / max(r.sum(), 1e-9):.0%})")
            cells.append(line)
        return {
            "dictionary": {"data": norm, "rows": rows, "cols": cols, "levels": (0.0, 1.0),
                           "xlabel": "포식자 종류", "ylabel": "섬 · 신호"},
            "dictionary_table": {"rows": [f"{GLYPH_NAMES[s % len(GLYPH_NAMES)]} 신호 {s + 1}" for s in range(self.K)],
                                 "cols": [f"섬 {k + 1}" for k in range(nI)], "cells": cells},
        }

    # ------------------------------------------------------------------ 화면
    def render(self) -> np.ndarray:
        g = self.grid
        s = int(self.config["cell_px"])
        base = np.empty(g.shape + (3,), dtype=np.uint8)
        base[...] = GRASS
        for pt in self.ptypes:
            base[g[pt.refuge] > 0] = pt.refuge_color
        base[g["wall"] > 0] = WALL_COL
        img = upscale(base, s)
        fy, fx = np.nonzero(g["food"] > 0)
        blit_cells(img, fx, fy, s, FOOD_COL, inset=max(1, s // 3) if s >= 3 else 0)
        if len(self.px):
            col = np.where(self.hurt[:, None], PREY_HURT, PREY_COL).astype(np.uint8)
            blit_cells(img, self.px, self.py, s, col, inset=1 if s >= 4 else 0)
        if len(self.pred):
            pc = np.array([self.ptypes[int(t)].color for t in self.pred[:, 2]], dtype=np.uint8)
            blit_cells(img, self.pred[:, 0], self.pred[:, 1], s, pc, inset=0)
        sp = np.nonzero(self.sig > 0)[0]
        if len(sp):
            # 말풍선: 신호를 낸 개체 바로 위 칸에 신호 기호 (색·모양 = 신호 번호)
            draw_glyphs(img, self.px[sp], np.mod(self.py[sp] - 1, g.h), self.sig[sp].astype(np.int64) - 1, s)
        return img

    def _cell(self, x: int, y: int) -> tuple[int, int]:
        s = int(self.config["cell_px"])
        return int(x) // s, int(y) // s

    def _radius_cells(self, radius: int) -> int:
        return int(max(0, np.ceil(radius / max(int(self.config["cell_px"]), 1))))

    def _to_px(self, cx: int, cy: int) -> tuple[int, int]:
        s = int(self.config["cell_px"])
        return int(cx) * s + s // 2, int(cy) * s + s // 2

    # ------------------------------------------------------------------ 들여다보기
    def _index_of(self, ent_id) -> int | None:
        hit = np.nonzero(self.ids == int(ent_id))[0]
        return int(hit[0]) if len(hit) else None

    def inspect(self, x: int, y: int) -> Inspection | None:
        if not len(self.px):
            return None
        cx, cy = self._cell(x, y)
        d2 = self.grid.dist2(self.px, self.py, cx, cy)
        i = int(np.argmin(d2))
        if d2[i] > 4:
            return None
        return self.inspect_id(int(self.ids[i]))

    def inspect_id(self, ent_id) -> Inspection | None:
        i = self._index_of(ent_id)
        if i is None:
            return None
        vis = self._vision()
        heard = self._hearing()
        x = self._inputs(vis, heard)
        tmp = self.brains.select([i])                # 사본으로 계산 (실제 은닉 상태를 건드리지 않는다)
        tmp.forward(x[i:i + 1])
        acts = tmp.activations(0)
        lay = self.input_layout()
        brain = {f"입력: {name}": x[i, sl] for name, sl in
                 (("포식자", lay["pred"]), ("피난처", lay["refuge"]), ("먹이", lay["food"]),
                  ("들은 신호", lay["heard"]), ("에너지", lay["energy"]))}
        if "은닉" in acts:
            brain["은닉 (순환)"] = acts["은닉"]
        out = acts.get("출력")
        if out is not None:
            brain["출력: 이동"] = out[:N_MOVES]
            brain["출력: 신호 (침묵, 1..K)"] = out[N_MOVES:]
        ident = int(self.ids[i])
        seen = [self.ptypes[k].name for k in range(len(self.ptypes)) if vis["seen"][i, k]]
        return Inspection(
            id=ident, title=f"개체 #{ident}", pos=self._to_px(self.px[i], self.py[i]), age=float(self.age[i]),
            energy=float(self.energy[i]),
            genome={sg.label or sg.name: self.gspec.get(self.G[i], sg.name).copy() for sg in self.gspec.segments},
            brain=brain, lineage=self.lineage.ancestors(ident, 20),
            info={"섬": int(self.island[self.py[i], self.px[i]]) + 1,
                  "지금 신호": "침묵" if self.sig[i] == 0 else f"{GLYPH_NAMES[(int(self.sig[i]) - 1) % 8]} {int(self.sig[i])}",
                  "보이는 포식자": ", ".join(seen) or "없음",
                  "들은 신호": [int(v) for v in heard[i]],
                  "태어난 스텝": int(self.lineage.birth[ident])},
        )

    def locate(self, ent_id):
        i = self._index_of(ent_id)
        return None if i is None else self._to_px(self.px[i], self.py[i])

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        g = self.grid
        cx, cy = self._cell(x, y)
        cx, cy = cx % g.w, cy % g.h
        rc = self._radius_cells(radius)
        if tool == "predator" or tool.startswith("pred_"):
            keys = [pt.key for pt in self.ptypes]
            if tool.startswith("pred_") and tool[5:] in keys:
                t = keys.index(tool[5:])
            elif isinstance(value, str) and value in keys:
                t = keys.index(value)
            elif isinstance(value, (int, np.integer)) and 0 <= int(value) < len(keys):
                t = int(value)
            elif self.ptypes:
                t = int(self.rng.choice(len(keys), p=self.predator_spawn_weights()))
            else:
                return None
            self._add_predators([cx], [cy], [t])
            return f"{self.ptypes[t].name} 투입"
        if tool == "food":
            xs, ys = g.disk(cx, cy, rc)
            ok = ~self._blocked_terrain()[ys, xs]
            g["food"][ys[ok], xs[ok]] = 1.0
            return f"먹이 {int(ok.sum())}칸"
        if tool == "wall":
            xs, ys = g.disk(cx, cy, max(0, rc - 1))
            g["wall"][ys, xs] = 1
            g["food"][ys, xs] = 0.0
            for pt in self.ptypes:
                g[pt.refuge][ys, xs] = 0
            # 장벽에 갇힌 개체는 지운다
            if len(self.px):
                trapped = g["wall"][self.py, self.px] > 0
                if trapped.any():
                    self.energy[trapped] = -1.0
                    self._die(None)
            return f"장벽 {len(xs)}칸"
        if tool in ("bush", "tree"):
            if tool not in g:
                return None
            xs, ys = g.disk(cx, cy, rc)
            ok = g["wall"][ys, xs] == 0
            for pt in self.ptypes:
                g[pt.refuge][ys[ok], xs[ok]] = 0
            g[tool][ys[ok], xs[ok]] = 1
            g["food"][ys[ok], xs[ok]] = 0.0
            return f"{'덤불' if tool == 'bush' else '나무'} {int(ok.sum())}칸"
        if tool == "erase":
            xs, ys = g.disk(cx, cy, rc)
            g["wall"][ys, xs] = 0
            g["food"][ys, xs] = 0.0
            r2 = rc * rc + rc * 0.5
            npred = 0
            if len(self.pred):
                keep = g.dist2(self.pred[:, 0], self.pred[:, 1], cx, cy) > r2
                npred = int((~keep).sum())
                self.pred = self.pred[keep]
            n0 = len(self.px)
            if n0:
                self.energy[g.dist2(self.px, self.py, cx, cy) <= r2] = -1.0
                self._die(None)
            return f"지우개 (개체 {n0 - len(self.px)}, 포식자 {npred} 제거)"
        return None

    # ------------------------------------------------------------------ 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        def check_meaning(res):
            runs = res["기본"]
            good = 0
            for r in runs:
                mi = r.mean_last("mi_meaning", 0.2)
                base = r.mean_last("mi_meaning_base", 0.2)
                sd = r.mean_last("mi_meaning_sd", 0.2)
                good += mi > base + 3 * sd + 0.02
            return good >= 8 * len(runs) / 10, f"기준선보다 확실히 높은 시드 {good}/{len(runs)}"

        ablate_step = 15000
        steps = ablate_step + 3000

        def window_rate(r, start):
            st = r.steps["pred_kills"]
            k, e = r.series["pred_kills"], r.series["pred_expo"]
            i0 = int(np.searchsorted(st, start))
            dk, de = k[-1] - k[i0], e[-1] - e[i0]
            return 1.0 - dk / de if de > 0 else float("nan")

        def check_ablation(res):
            on = [window_rate(r, ablate_step) for r in res["신호 켬"]]
            off = [window_rate(r, ablate_step) for r in res["신호 끔"]]
            pairs = [(a, b) for a, b in zip(on, off) if np.isfinite(a) and np.isfinite(b)]
            drop = sum(a > b for a, b in pairs)
            return (len(pairs) > 0 and drop >= 0.8 * len(pairs),
                    f"신호를 끈 뒤 생존율이 떨어진 시드 {drop}/{len(pairs)} "
                    f"(켬 평균 {np.nanmean(on):.3f}, 끔 평균 {np.nanmean(off):.3f})")

        def check_dialect(res):
            iso = [r.mean_last("dialect", 0.2) for r in res["고립"]]
            mix = [r.mean_last("dialect", 0.2) for r in res["섞임"]]
            ok = np.nanmean(iso) > np.nanmean(mix) + 0.05
            return ok, f"사전 차이 — 고립 {np.nanmean(iso):.3f}, 섞임 {np.nanmean(mix):.3f}"

        def check_fast(res):
            runs = res["기본"]
            hit = sum(r.fired("meaning") is not None for r in runs)
            return hit >= 0.8 * len(runs), f"5분 안에 '뜻 생김' {hit}/{len(runs)}"

        return [
            Target("meaning_vs_shuffle", "신호–포식자 상호정보량이 섞은 기준선보다 확실히 높다 (시드 10개 중 8개 이상)",
                   check_meaning, preset="default", seeds=10, steps=20000),
            Target("ablation", "신호를 끄면 포식자 근처 생존율이 확실히 떨어진다 (같은 시드, 신호 끈 뒤 비교)",
                   check_ablation, conditions={"신호 켬": {}, "신호 끔": {"ablate_at": ablate_step}},
                   preset="default", seeds=10, steps=steps),
            Target("dialects", "섬 사이 이동이 거의 없으면 섬별 사전이 서로 다르게 굳는다", check_dialect,
                   conditions={"고립": {"migrate": 0.0}, "섞임": {"migrate": 0.01}}, preset="default", seeds=10,
                   steps=20000),
            Target("meaning_5min", "기본 프리셋에서 첫 '뜻 생김' 사건이 5분 안에 일어난다", check_fast,
                   preset="default", seeds=10, max_seconds=300.0),
        ]
