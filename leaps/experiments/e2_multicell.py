"""실험 2: 다세포 생물의 탄생 (e2, 생태형).

어떤 압력(포식·침강·공공재)이 있을 때 단세포가 군체가 되고, 군체 안에서 번식 세포(생식 세포)와
일하는 세포(체세포)의 분업이 생기는지 본다.

설계 요약
---------
단위
    유전자는 세포가 갖고, 이동·포식·침강 판정은 덩어리(군체) 단위다. 세포 하나짜리 덩어리가 단세포다.
    세포는 토러스 격자 칸 하나씩 차지한다(한 칸에 세포 하나).

표현 (전부 numpy 배열, 파이썬 루프는 덩어리/세포마다 돌지 않는다)
    세포 배열  ``c_*`` : c_clump(덩어리 번호), c_ox/c_oy(덩어리 기준점에 대한 상대 좌표), c_G(유전자),
                         c_type(GERM=1 생식 / SOMA=0 체세포), c_u(분화 문턱 난수), c_age
    덩어리 배열 ``k_*`` : k_x/k_y(기준점), k_E(공유 에너지), k_age, k_id(계통 번호), k_root(계통 뿌리)
    세포 절대 위치 = (기준점 + 상대 좌표) mod 세계 크기. 그룹 연산은 ``np.bincount(c_clump, ...)``.
    덩어리 번호(배열 위치)는 스텝마다 바뀔 수 있고, 바깥에 보이는 id 는 계통 번호 ``k_id`` 다.

이동과 충돌 — 강체, 한 번에 판정(벡터화)
    덩어리마다 이동 확률(기본 + 체세포 비율 × 효과)로 움직일지 정하고, 방향은 먹이 쫓기(4방향 중 옮겨 간
    자리의 먹이 합이 가장 큰 쪽) 또는 무작위다. 움직이는 덩어리의 모든 세포가 옮겨 갈 칸이
    (a) 비었거나 자기 덩어리 칸이고 (b) 장벽이 아니고 (c) 다른 움직이는 덩어리가 노리지 않을 때만 통째로 움직인다.
    이 보수적 규칙(남이 비우는 칸으로 따라 들어가기 금지)은 순서 없이 한 번에 판정해도 겹침이 절대 생기지 않아서,
    덩어리를 하나씩 차례로 옮기는 정확한 강체 충돌보다 훨씬 빠르다. 막히면 그 스텝은 제자리.

에너지와 분열
    덩어리가 에너지를 공유한다(``k_E``). 세포마다 자기 칸의 먹이를 먹어 덩어리 몫으로 보태고, 세포 수만큼 유지비를 낸다.
    세포당 에너지(k_E / 세포 수)가 '분열 에너지'를 넘으면 분열할 수 있는 세포(맞교환을 켜면 생식 세포만)가
    확률적으로 한 번씩 분열한다(공유 에너지는 그대로, 세포 수가 늘어 세포당 몫이 준다).
    딸세포는 부모의 빈 4-이웃 칸에 놓이고, 이웃이 다 차 있으면 덩어리 둘레의 빈 칸 아무 데나 놓인다(안쪽 세포가
    바깥으로 밀어내는 효과의 근사). 부착 확률(부모 유전자)로 붙으면 같은 덩어리, 아니면 새 덩어리(새 개체,
    계통 기록)가 되어 세포 한 몫의 에너지를 가져간다. 분열할 때 유전자에 돌연변이가 생긴다.

분화
    매 스텝 끝에 모든 세포의 종류를 다시 정한다: 생식 세포 확률 p = σ(편향 + w_크기·log2(덩어리 크기) + w_바깥·바깥)
    ('바깥' = 4-이웃 중 자기 덩어리가 아닌 칸이 있음). 세포마다 태어날 때 뽑은 문턱 c_u 를 두고 c_u < p 면 생식 세포.
    문턱이 고정이라 입력이 그대로면 종류도 그대로다(깜빡이지 않음). 덩어리가 자라거나 쪼개지면 다시 분화할 수 있다.

분업 (볼복스: 움직이는 세포는 분열 못 함)
    체세포는 분열하지 못하는 대신 덩어리에 이동(이동 확률↑)·방어(포식 회피 확률↑)·소화(먹이 에너지 배율↑)를 준다.
    '이동-분열 맞교환' 스위치를 끄면 체세포도 분열한다(대조 실험용).

쪼개짐
    덩어리 크기가 쪼개짐 크기(세포들의 쪼개짐 유전자 평균, log2 단위, '쪼개짐 최대 크기'로 상한)에 닿으면
    무작위 방향의 직선으로 반 갈라 두 덩어리가 된다. 한쪽은 원래 id 를 지키고, 다른 쪽은 새 개체(새 id, 부모 = 원래 id)다.
    한 스텝 안에서 모든 덩어리가 쪼개짐 크기 아래가 될 때까지 되풀이한다.
    덩어리 = 4-이웃으로 이어진 세포 집합. 늙어 죽은 세포·지우개·직선 가르기로 끊어지면 조각마다 새 개체가 된다
    (가장 큰 조각이 id 를 지킴. 눈송이 효모에서 세포 죽음이 가지를 끊는 것과 같다).
    세포마다 수명은 (1 ± 흩어짐) × 세포 수명.

압력 스위치 (모두 끄면 대조군)
    포식  : 포식자(정해진 수, 먹이 쫓기/무작위 걸음)가 반경 안의 크기 K 이하 덩어리를 삼킨다(체세포 방어만큼 피함).
    침강  : '침강 주기'마다 큰 덩어리부터(동점·잡음은 무작위) 세포 비율 '살아남는 비율'만큼만 남긴다.
    공공재: 먹이를 세포 밖에서 소화한다(공공재 유전자 × 효소 세기만큼, 생산 비용을 냄). 소화물 중 세포가 붙잡는 비율은
            단세포 기본값 + 같은 덩어리 이웃 수 × 공유 비율로 늘고, 나머지는 주변으로 퍼져(확산·감쇠) 누구나 흡수한다.

합체 A(다세포 + 배아) 대비 훅 — 하위 클래스가 덮어쓴다
    ``build_genome_spec()``                                   유전자 구간 정의
    ``daughter_placement(parents, cx, cy, occ)``              딸세포를 어디에 놓고 붙일지
    ``assign_cell_types()``                                   세포 종류(생식/체세포) 정하기
    ``differentiation_inputs()`` / ``germ_probability(X, G)`` 기본 분화 규칙의 입력·출력
    ``can_divide()`` / ``clump_traits()``                     세포 종류 → 분열 가능 / 덩어리 기능(이동·방어·소화)
    ``cell_field_specs()`` / ``clump_field_specs()``          세포·덩어리마다 들고 다닐 배열 (예: NCA 상태 채널)
    ``on_cells_born(parents, new_cells, attached)``           새 세포가 생긴 뒤 불림
    ``mutation_scales()``                                     구간별 돌연변이 배수
    접근: ``clump_shape(k)``, ``clump_grids(size)``(모든 덩어리 모양을 [M, size, size] 로), ``cells_of(k)``,
          ``clump_sizes()``, ``cell_positions()``, ``occupancy()``, ``clump_index(id)``, ``place_clump(...)``,
          배열 ``c_type`` / ``c_ox`` / ``c_oy`` / ``c_clump`` / ``c_G``
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from leaps.core.events import Event
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec, Segment
from leaps.core.metrics import Lineage, RingBuffer2D, histogram_row
from leaps.core.params import Param
from leaps.core.world import DIRS4, TorusGrid, disk_offsets

GERM = 1   # 생식 세포 (분열한다)
SOMA = 0   # 체세포 (분열 못 함, 이동·방어·소화)

# ---- 표현 상수 (조정값이 아니라 표현·화면 자체의 한계) ----
# 시간×덩어리 크기 히트맵 칸 (세포 수 기준 log2 구간)
SIZE_BIN_EDGES = np.array([0.5, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5, 64.5, 128.5, 256.5, np.inf])
SIZE_BIN_LABELS = ("1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", "257+")
DIFF_W_LIMIT = 12.0             # 분화 로지스틱 편향·가중치 자르기 (σ 가 이미 포화되는 범위)
SPLIT_LOG2_RANGE = (1.0, 9.0)   # 쪼개짐 크기 유전자 범위 (2 ~ 512 세포)
FRAGMENT_PASSES = 12            # 한 스텝에 반 가르기를 되풀이하는 최대 횟수 (2^12 세포까지 한 번에 내려감)
INSPECT_RADIUS = 2              # 클릭 지점에서 세포를 찾는 반경
SHAPE_IMAGE_PX = 120            # 들여다보기 덩어리 모양 그림의 대략적 크기(픽셀)
# 화면 색
FOOD_SHADE = 70.0
SUGAR_SHADE = 160.0
WALL_COLOR = (110.0, 110.0, 120.0)
PRED_COLOR = (255.0, 30.0, 30.0)      # 포식자 몸 (+ 모양, 세포 위에 그림)
PRED_CORE = (255.0, 225.0, 225.0)     # 포식자 가운데
PRED_HALO = (90.0, 10.0, 10.0)        # 삼키는 반경 (빈 칸에만 보임)
SOMA_PALE = 0.6                 # 체세포는 흰색 쪽으로 이만큼 옅게
HUE_LO, HUE_HI = 0.13, 0.87     # 계통 색상 범위 (빨강·주황은 포식자 색이라 피함)
GOLDEN = 0.6180339887498949


@lru_cache(maxsize=64)
def _sorted_disk(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """반경 안 변위를 가까운 순서로 (가까운 먹잇감 찾기, 클릭 지점 근처 찾기)."""
    dx, dy = disk_offsets(max(0, int(radius)))
    order = np.lexsort((np.arctan2(dy, dx), dx * dx + dy * dy))
    return dx[order], dy[order]


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h = np.mod(h, 1.0) * 6.0
    i = np.floor(h).astype(np.int64) % 6
    f = h - np.floor(h)
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


class Multicell(Experiment):
    id = "e2"
    name = "실험 2: 다세포 생물의 탄생"
    description = ("단세포가 어떤 압력(포식·침강·공공재)에서 군체가 되고, 군체 안에서 생식 세포와 체세포의 "
                   "분업이 생기는지 본다.")
    kind = "ecological"
    base_rate = 30.0
    snapshot_every = 50

    params = [
        # ---- 세계 ----
        Param("size", "세계 크기", 128, 16, 256, 16, live=False, group="세계"),
        Param("n_init", "처음 세포 수", 600, 1, 5000, 1, live=False, group="세계"),
        Param("food_init", "처음 먹이 양", 0.6, 0.0, 1.0, 0.05, live=False, group="세계"),
        Param("food_regrow", "먹이 재생 속도", 0.01, 0.0, 0.2, 0.001, group="세계",
              help="칸마다 (1 - 먹이) × 이 값만큼 다시 자란다"),
        Param("food_value", "먹이 에너지", 2.0, 0.1, 20.0, 0.1, group="세계"),
        Param("food_diffuse", "먹이 확산", 0.1, 0.0, 0.25, 0.01, group="세계",
              help="먹이가 이웃 칸으로 퍼지는 속도 (가만히 있는 덩어리도 주변에서 먹이를 받는다)"),
        Param("eat_frac", "한 번에 먹는 비율", 0.5, 0.0, 1.0, 0.05, group="세계",
              help="세포가 자기 칸 먹이에서 한 스텝에 가져가는 비율"),
        Param("max_cells", "최대 세포 수", 12000, 100, 60000, 100, group="세계",
              help="이보다 많으면 분열을 멈춘다 (속도 보호)"),
        # ---- 공통: 세포·덩어리 ----
        Param("div_energy", "분열 에너지", 4.0, 0.5, 50.0, 0.5, group="공통",
              help="세포당 공유 에너지가 이 값을 넘으면 생식 세포가 분열한다"),
        Param("div_prob", "분열 확률", 0.5, 0.0, 1.0, 0.05, group="공통",
              help="분열할 수 있을 때 한 스텝에 실제로 분열할 확률"),
        Param("max_split", "쪼개짐 최대 크기", 64, 2, 256, 1, group="공통",
              help="쪼개짐 크기 유전자가 아무리 커도 이 크기에서 쪼개진다"),
        Param("soma_effect", "체세포 기능의 효과 크기", 1.0, 0.0, 5.0, 0.05, group="공통",
              help="체세포 비율 × 이 값 × 기능별 비중만큼 이동 확률·방어(포식 회피)·소화 배율이 오른다"),
        Param("soma_move_w", "체세포 기여: 이동", 1.0, 0.0, 2.0, 0.05, group="공통",
              help="효과 크기에 곱하는 기능별 비중"),
        Param("soma_defense_w", "체세포 기여: 방어", 0.3, 0.0, 2.0, 0.05, group="공통"),
        Param("soma_digest_w", "체세포 기여: 소화", 0.5, 0.0, 2.0, 0.05, group="공통"),
        Param("soma_tradeoff", "이동-분열 맞교환 (체세포는 분열 못 함)", True, group="공통"),
        Param("cell_cost", "세포 유지 비용", 0.03, 0.0, 1.0, 0.005, group="공통"),
        Param("move_base", "기본 이동 확률", 0.3, 0.0, 1.0, 0.05, group="공통",
              help="체세포가 없는 덩어리(단세포 포함)가 한 스텝에 움직일 확률"),
        Param("move_cost", "이동 비용(세포당)", 0.0, 0.0, 0.5, 0.005, group="공통"),
        Param("taxis", "먹이 쫓기 확률", 0.5, 0.0, 1.0, 0.05, group="공통",
              help="움직일 때 먹이가 가장 많은 쪽으로 갈 확률 (나머지는 무작위 방향)"),
        Param("cell_life", "세포 수명", 800, 10, 20000, 10, group="공통"),
        Param("life_jitter", "세포 수명 흩어짐", 0.5, 0.0, 1.0, 0.05, group="공통",
              help="세포마다 수명이 (1 ± 이 값) × 세포 수명 사이에서 정해진다 (한꺼번에 죽는 물결 방지)"),
        Param("init_energy", "처음 에너지 (분열 에너지 배수)", 0.5, 0.0, 2.0, 0.05, live=False, group="공통"),
        # ---- 진화 ----
        Param("mutation", "돌연변이 세기", 0.1, 0.0, 1.0, 0.01, group="진화"),
        Param("mut_rate", "자리별 돌연변이 확률", 0.3, 0.0, 1.0, 0.05, group="진화"),
        Param("mut_attach", "부착 확률 돌연변이 배수", 1.0, 0.0, 10.0, 0.1, group="진화"),
        Param("mut_diff", "분화 규칙 돌연변이 배수", 10.0, 0.0, 50.0, 0.5, group="진화"),
        Param("mut_public", "공공재 돌연변이 배수", 1.0, 0.0, 10.0, 0.1, group="진화"),
        Param("mut_split", "쪼개짐 크기 돌연변이 배수", 6.0, 0.0, 30.0, 0.5, group="진화"),
        Param("init_attach", "처음 부착 확률", 0.05, 0.0, 1.0, 0.01, live=False, group="진화"),
        Param("init_germ_bias", "처음 생식 성향 (분화 편향)", 8.0, -DIFF_W_LIMIT, DIFF_W_LIMIT, 0.5, live=False,
              group="진화", help="클수록 처음 세포가 거의 다 생식 세포"),
        Param("init_public", "처음 공공재 생산량", 0.3, 0.0, 1.0, 0.05, live=False, group="진화"),
        Param("init_split_log2", "처음 쪼개짐 크기 (log2)", 3.0, SPLIT_LOG2_RANGE[0], SPLIT_LOG2_RANGE[1], 0.25,
              live=False, group="진화"),
        Param("init_noise", "처음 유전자 흩어짐", 0.02, 0.0, 0.5, 0.01, live=False, group="진화",
              help="구간별 돌연변이 배수를 곱한 표준편차로 처음 유전자를 흩는다"),
        # ---- 포식 ----
        Param("predation", "포식 압력", False, group="포식"),
        Param("n_predators", "포식자 수", 80, 0, 300, 1, group="포식"),
        Param("pred_k", "삼킬 수 있는 최대 크기 K", 4, 1, 256, 1, group="포식"),
        Param("pred_speed", "포식자 속도(칸/스텝)", 2, 0, 10, 1, group="포식"),
        Param("pred_radius", "포식자 삼키는 반경", 1, 0, 5, 1, group="포식"),
        Param("pred_sense", "포식자 감지 반경", 6, 0, 20, 1, group="포식"),
        Param("pred_chase", "포식자 쫓기 확률", 0.7, 0.0, 1.0, 0.05, group="포식"),
        Param("pred_drop", "투입 포식자 수 (도구)", 6, 1, 50, 1, group="포식"),
        Param("predator_life", "투입 포식자 수명(스텝)", 300, 1, 5000, 10, group="포식"),
        # ---- 침강 ----
        Param("settling", "침강 압력", False, group="침강"),
        Param("settle_period", "침강 주기(스텝)", 200, 10, 5000, 10, group="침강"),
        Param("settle_survive", "살아남는 비율 (세포 기준)", 0.25, 0.01, 1.0, 0.01, group="침강"),
        Param("settle_noise", "침강 무작위성", 0.5, 0.0, 20.0, 0.1, group="침강",
              help="크기에 더하는 잡음 폭 (0 이면 정확히 큰 순서)"),
        Param("settle_refill", "침강 후 먹이 채우기 (새 배지)", True, group="침강"),
        # ---- 공공재 ----
        Param("public_goods", "공공재 압력 (세포 밖 소화)", False, group="공공재"),
        Param("pg_share", "소화물 공유 비율", 0.8, 0.0, 1.0, 0.05, group="공공재",
              help="같은 덩어리 이웃 하나당 (÷4) 더 붙잡는 소화물 비율"),
        Param("pg_cost", "생산 비용", 0.04, 0.0, 1.0, 0.005, group="공공재",
              help="공공재 생산량 1 당 스텝마다 내는 에너지"),
        Param("pg_keep_single", "단세포가 붙잡는 소화물 비율", 0.2, 0.0, 1.0, 0.05, group="공공재"),
        Param("pg_digest", "효소 소화 세기", 1.5, 0.0, 5.0, 0.1, group="공공재",
              help="소화되는 먹이 비율 = 한 번에 먹는 비율 × min(1, 생산량 × 이 값)"),
        Param("sugar_absorb", "퍼진 소화물 흡수율", 0.3, 0.0, 1.0, 0.05, group="공공재"),
        Param("sugar_diffuse", "소화물 확산", 0.15, 0.0, 0.25, 0.01, group="공공재"),
        Param("sugar_decay", "소화물 감쇠", 0.05, 0.0, 1.0, 0.01, group="공공재"),
        # ---- 사건 ----
        Param("ev_colony_size", "사건: 군체 기준 세포 수", 4, 2, 64, 1, group="사건"),
        Param("ev_majority", "사건: 군체 과반 기준 (세포 비율)", 0.5, 0.0, 1.0, 0.05, group="사건"),
        Param("ev_soma_frac", "사건: 체세포 분화 기준 (군체 세포 중 비율)", 0.02, 0.0, 1.0, 0.005, group="사건"),
        Param("ev_soma_min", "사건: 체세포 분화 최소 체세포 수 (군체 안)", 20, 1, 1000, 1, group="사건",
              help="우연히 생긴 체세포 몇 개로 사건이 나지 않게"),
        # ---- 화면 ----
        Param("hist_every", "히트맵 기록 간격(스텝)", 5, 1, 100, 1, group="화면"),
        Param("hue_drift", "계통 색 흐름", 0.03, 0.0, 0.5, 0.01, group="화면",
              help="새 개체가 생길 때마다 계통 색이 이만큼까지 바뀐다 (가까운 친척일수록 비슷한 색)"),
        Param("hist_rows", "히트맵 길이(줄)", 200, 10, 2000, 10, live=False, group="화면"),
    ]

    presets = {
        # 기본: 포식 압력 (가장 눈에 잘 보이는 압력)
        "default": {"predation": True},
        # 빠른 보기: 세계 넓이가 1/4 이라 포식자 80마리를 그대로 두면 밀도가 4배여서 몇십 스텝 안에 전멸한다.
        # 같은 밀도(20)로 맞춰도 개체군이 작아 우연한 전멸이 생기므로(1000스텝, 시드 30개 중 2개) 조금 낮춘 18
        # (시드 30개 모두 생존, 대부분 군체가 생김).
        "quick": {"_base": "default", "size": 64, "n_init": 200, "n_predators": 18},
        "test": {"size": 40, "n_init": 200, "init_attach": 0.6, "init_germ_bias": 2.0, "init_noise": 0.1,
                 "init_energy": 1.0, "predation": True, "settling": True, "public_goods": True, "n_predators": 2,
                 "settle_period": 120, "settle_survive": 0.5, "pg_cost": 0.01,
                 "ev_colony_size": 3, "ev_majority": 0.3, "ev_soma_frac": 0.01, "ev_soma_min": 2, "hist_every": 2},
        # 압력별 (나머지는 끈다) — 모두 끈 것이 대조군
        "control": {"predation": False, "settling": False, "public_goods": False},
        "predation": {"predation": True, "settling": False, "public_goods": False},
        "settling": {"predation": False, "settling": True, "public_goods": False},
        "public_goods": {"predation": False, "settling": False, "public_goods": True},
        # 압력 3개를 모두 켜면 공공재 비용·침강 손실 위에 기본 포식자 80마리가 겹쳐 초기 단세포가 몇백 스텝 안에
        # 전멸하기 쉽다(시드 0·2 가 220스텝 무렵). 포식자 수를 줄여 세 압력이 함께 작용하는 걸 볼 수 있게 한다.
        "all": {"predation": True, "settling": True, "public_goods": True, "n_predators": 30},
    }

    panels = [
        PanelSpec("sizeheat", "시간 × 덩어리 크기 (세포 비율)", "heatmap", source="size_hist"),
        PanelSpec("soma", "체세포 비율 · 군체에 속한 세포 비율", "line", series=("soma_frac", "colony_frac"),
                  labels=("체세포 비율", "군체 세포 비율"), ylim=(0.0, 1.0), vlines=("settle",)),
        PanelSpec("size", "덩어리 크기", "line", series=("mean_size", "cell_mean_size", "mean_split", "pred_k"),
                  labels=("평균 덩어리 크기", "세포 기준 평균 크기", "평균 쪼개짐 크기", "포식 한계 K"),
                  vlines=("settle",)),
        PanelSpec("pop", "덩어리 수 · 세포 수", "line", series=("n_clumps", "n_cells"),
                  labels=("덩어리 수", "세포 수"), vlines=("settle",)),
        PanelSpec("genes", "평균 유전자", "line", series=("mean_attach", "mean_public"),
                  labels=("부착 확률", "공공재 생산량"), ylim=(0.0, 1.0)),
    ]
    tools = ("food", "predator", "erase", "wall")
    event_kinds = {
        "first_colony": "첫 군체(기준 세포 수 이상) 등장",
        "colony_majority": "군체가 개체군(세포)의 과반 차지",
        "first_soma": "첫 체세포 분화 (군체 세포 중 체세포 비율이 기준을 넘음)",
    }

    # ================================================================== 훅: 유전자·배열 정의
    def build_genome_spec(self) -> GenomeSpec:
        """세포 유전자 구간. 합체 실험은 ``super().build_genome_spec().concat(다른 구간)`` 처럼 이어 붙인다.

        기본 메서드들은 구간을 이름으로 꺼내므로(attach, germ_bias, germ_w, public, split) 이름을 지키면 된다.
        """
        c = self.config
        sd = float(c["init_noise"])
        return GenomeSpec([
            Segment("attach", 1, init="normal", a=float(c["init_attach"]), b=sd * float(c["mut_attach"]),
                    lo=0.0, hi=1.0, label="부착 확률"),
            Segment("germ_bias", 1, init="normal", a=float(c["init_germ_bias"]), b=sd * float(c["mut_diff"]),
                    lo=-DIFF_W_LIMIT, hi=DIFF_W_LIMIT, label="분화: 생식 성향(편향)"),
            Segment("germ_w", 2, init="normal", a=0.0, b=sd * float(c["mut_diff"]),
                    lo=-DIFF_W_LIMIT, hi=DIFF_W_LIMIT, label="분화: 가중치(log2 크기, 바깥)"),
            Segment("public", 1, init="normal", a=float(c["init_public"]), b=sd * float(c["mut_public"]),
                    lo=0.0, hi=1.0, label="공공재 생산량"),
            Segment("split", 1, init="normal", a=float(c["init_split_log2"]), b=sd * float(c["mut_split"]),
                    lo=SPLIT_LOG2_RANGE[0], hi=SPLIT_LOG2_RANGE[1], label="쪼개짐 크기(log2)"),
        ])

    def mutation_scales(self) -> dict[str, float]:
        """구간별 돌연변이 배수 (조정값). 합체 실험은 자기 구간을 더한다."""
        c = self.config
        return {"attach": c["mut_attach"], "germ_bias": c["mut_diff"], "germ_w": c["mut_diff"],
                "public": c["mut_public"], "split": c["mut_split"]}

    def cell_field_specs(self) -> dict[str, tuple[Any, tuple[int, ...]]]:
        """세포마다 들고 다니는 배열 (이름 → (dtype, 뒤쪽 모양)). 하위 클래스가 칸을 더할 수 있다
        (예: NCA 상태 채널 ``"c_nca": (np.float32, (C,))``). 더한 칸은 세포가 지워지면 같이 지워지고,
        분열하면 부모 값이 복사된다(바꾸려면 ``on_cells_born``)."""
        return {
            "c_clump": (np.int64, ()), "c_ox": (np.int64, ()), "c_oy": (np.int64, ()),
            "c_G": (np.float32, (self.gspec.size,)), "c_type": (np.int8, ()), "c_u": (np.float64, ()),
            "c_age": (np.int64, ()), "c_life": (np.float64, ()),
        }

    def clump_field_specs(self) -> dict[str, tuple[Any, tuple[int, ...]]]:
        """덩어리마다 들고 다니는 배열. 새 덩어리(떨어진 딸세포, 쪼개진 조각)는 부모 덩어리 값을 복사한다."""
        return {
            "k_x": (np.int64, ()), "k_y": (np.int64, ()), "k_E": (np.float64, ()), "k_age": (np.int64, ()),
            "k_id": (np.int64, ()), "k_root": (np.int64, ()), "k_hue": (np.float64, ()),
        }

    def on_cells_born(self, parents: np.ndarray, new_cells: np.ndarray, attached: np.ndarray) -> None:
        """분열로 새 세포가 생긴 뒤 불린다. parents[i] 세포가 new_cells[i] 세포를 낳았다(attached[i] = 붙음)."""

    # ================================================================== 만들기
    def setup(self) -> None:
        c = self.config
        n = int(c["size"])
        self.grid = TorusGrid(n, n)
        self.grid.add("food", float(c["food_init"]))
        self.grid.add("sugar", 0.0)
        self.grid.add("wall", 0, dtype=np.uint8)
        self.gspec = self.build_genome_spec()
        self.lineage = Lineage()
        self._init_arrays()
        k = min(int(c["n_init"]), n * n)
        flat = self.rng.choice(n * n, size=k, replace=False) if k else np.zeros(0, dtype=np.int64)
        G = self.gspec.random(k, self.rng)
        e0 = float(c["init_energy"]) * float(c["div_energy"])
        ids = self.lineage.new(count=k, step=0)
        self._append_clumps(None, {"k_x": flat % n, "k_y": flat // n, "k_E": e0, "k_age": 0, "k_id": ids,
                                   "k_root": ids, "k_hue": np.mod(ids * GOLDEN, 1.0)}, count=k)
        self._append_cells(None, {"c_clump": np.arange(k), "c_ox": 0, "c_oy": 0, "c_G": G, "c_type": GERM,
                                  "c_u": self.rng.random(k), "c_age": 0, "c_life": self._lifespans(k)}, count=k)
        self.predators = np.zeros((0, 3), dtype=np.int64)   # x, y, 남은 수명 (-1 = 압력 스위치가 유지하는 포식자)
        self.size_hist = RingBuffer2D(int(c["hist_rows"]), len(SIZE_BIN_LABELS))
        self.births = 0
        self.splits = 0
        self.breaks = 0
        self.eaten = 0
        self.settle_rounds = 0
        self.c_type = self.assign_cell_types()

    def _init_arrays(self) -> None:
        for name, (dt, tail) in self.cell_field_specs().items():
            setattr(self, name, np.zeros((0,) + tuple(tail), dtype=dt))
        for name, (dt, tail) in self.clump_field_specs().items():
            setattr(self, name, np.zeros((0,) + tuple(tail), dtype=dt))

    # ------------------------------------------------------------------ 배열 도우미
    def _append(self, specs: dict, src: np.ndarray | None, values: dict[str, Any], k: int) -> None:
        if k == 0:
            return
        for name, (dt, tail) in specs.items():
            cur = getattr(self, name)
            if name in values:
                new = np.broadcast_to(np.asarray(values[name], dtype=dt), (k,) + tuple(tail))
            elif src is None:
                new = np.zeros((k,) + tuple(tail), dtype=dt)
            else:
                new = cur[src]
            setattr(self, name, np.concatenate([cur, new]))

    def _append_cells(self, src: np.ndarray | None, values: dict[str, Any], count: int | None = None) -> None:
        """세포를 붙인다. ``values`` 에 없는 칸은 ``src``(부모 세포 번호) 값을 복사한다(src=None 이면 0)."""
        self._append(self.cell_field_specs(), src, values, len(src) if src is not None else int(count or 0))

    def _append_clumps(self, src: np.ndarray | None, values: dict[str, Any], count: int | None = None) -> None:
        """덩어리를 붙인다. ``values`` 에 없는 칸은 ``src``(부모 덩어리 번호) 값을 복사한다(src=None 이면 0)."""
        self._append(self.clump_field_specs(), src, values, len(src) if src is not None else int(count or 0))

    def _remove_cells(self, dead: np.ndarray) -> int:
        """세포를 지운다(덩어리 에너지는 그 세포 몫만큼 준다). 끊어진 덩어리는 조각마다 새 개체가 되고,
        세포가 0개가 된 덩어리는 지운다. 지운 세포 수를 돌려준다."""
        dead = np.asarray(dead, dtype=bool)
        if not dead.any():
            return 0
        n = self.clump_sizes()
        dk = np.bincount(self.c_clump[dead], minlength=len(n))
        self.k_E = self.k_E - self.k_E * dk / np.maximum(n, 1)
        for name in self.cell_field_specs():
            setattr(self, name, getattr(self, name)[~dead])
        self._split_disconnected(dk > 0)
        sizes = self.clump_sizes()
        if len(sizes) and (sizes == 0).any():
            self._keep_clumps(sizes > 0)
        return int(dead.sum())

    def _lifespans(self, k: int) -> np.ndarray:
        """새 세포의 수명 배수 (1 ± 흩어짐)."""
        j = float(self.config["life_jitter"])
        return 1.0 + j * (2.0 * self.rng.random(k) - 1.0)

    def _child_hue(self, parent_k: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """새 개체의 계통 색 = 부모 색 + (id 로 정한) 작은 흐름. 난수를 쓰지 않는다(화면 전용 값이 진행에 영향 없게)."""
        drift = float(self.config["hue_drift"])
        return self.k_hue[parent_k] + drift * (2.0 * np.mod(np.asarray(ids, dtype=np.float64) * 0.7548776662466927,
                                                            1.0) - 1.0)

    def _split_disconnected(self, affected: np.ndarray) -> np.ndarray:
        """affected [M] 덩어리 중 4-이웃으로 이어지지 않은 조각을 새 덩어리(새 개체, 계통 기록)로 나눈다.
        가장 큰 조각이 원래 id 를 지킨다. 에너지는 세포 수 비율로 나눈다. 새 계통 번호를 돌려준다.

        연결 성분은 벡터화된 최소 번호 전파 + 포인터 점프로 구한다 (덩어리마다 파이썬 루프 없음)."""
        empty = np.zeros(0, dtype=np.int64)
        M = self.n_clumps
        if M == 0 or self.n_cells == 0:
            return empty
        n = self.clump_sizes()
        affected = np.asarray(affected, dtype=bool)[:M] & (n >= 2)
        if not affected.any():
            return empty
        g = self.grid
        W, H = g.w, g.h
        I = np.nonzero(affected[self.c_clump])[0]
        nI = len(I)
        cx, cy = self.cell_positions()
        local = np.full(H * W, -1, dtype=np.int64)
        local[cy[I] * W + cx[I]] = np.arange(nI)
        nb = local[np.mod(cy[I, None] + DIRS4[None, :, 1], H) * W + np.mod(cx[I, None] + DIRS4[None, :, 0], W)]
        ck = self.c_clump[I]
        ok = nb >= 0
        ok &= ck[np.maximum(nb, 0)] == ck[:, None]
        nb = np.where(ok, nb, np.arange(nI)[:, None])
        label = np.arange(nI)
        while True:
            new = np.minimum(label, label[nb].min(axis=1))
            new = new[new]
            if np.array_equal(new, label):
                break
            label = new
        cnt = np.bincount(label, minlength=nI)
        roots = np.nonzero(cnt)[0]
        rk = ck[roots]
        order = np.lexsort((roots, -cnt[roots], rk))
        rks = rk[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = rks[1:] != rks[:-1]
        extra = roots[order[~first]]
        if not len(extra):
            return empty
        parent_k = ck[extra]
        newk = np.full(nI, -1, dtype=np.int64)
        newk[extra] = M + np.arange(len(extra))
        share = self.k_E[parent_k] * cnt[extra] / n[parent_k]
        self.k_E = self.k_E - np.bincount(parent_k, weights=share, minlength=M)
        ids = self.lineage.new(self.k_id[parent_k], step=self.step_count)
        self._append_clumps(parent_k, {"k_E": share, "k_age": 0, "k_id": ids,
                                       "k_hue": self._child_hue(parent_k, ids)})
        moved = newk[label]
        sel = moved >= 0
        self.c_clump[I[sel]] = moved[sel]
        self.breaks += len(extra)
        return ids

    def _keep_clumps(self, keep: np.ndarray) -> None:
        """덩어리를 고른다(불리언). 지워진 덩어리의 세포도 지우고 덩어리 번호를 다시 매긴다."""
        keep = np.asarray(keep, dtype=bool)
        if keep.all():
            return
        remap = np.cumsum(keep) - 1
        cell_keep = keep[self.c_clump]
        for name in self.cell_field_specs():
            setattr(self, name, getattr(self, name)[cell_keep])
        self.c_clump = remap[self.c_clump]
        for name in self.clump_field_specs():
            setattr(self, name, getattr(self, name)[keep])

    # ------------------------------------------------------------------ 접근 (훅과 들여다보기용)
    @property
    def n_cells(self) -> int:
        return len(self.c_clump)

    @property
    def n_clumps(self) -> int:
        return len(self.k_x)

    def clump_sizes(self) -> np.ndarray:
        """덩어리마다 세포 수 [M]."""
        return np.bincount(self.c_clump, minlength=len(self.k_x))

    def cell_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """세포 절대 위치 (cx, cy) [N]."""
        g = self.grid
        return (np.mod(self.k_x[self.c_clump] + self.c_ox, g.w), np.mod(self.k_y[self.c_clump] + self.c_oy, g.h))

    def occupancy(self, cx: np.ndarray | None = None, cy: np.ndarray | None = None) -> np.ndarray:
        """칸마다 그 칸을 차지한 덩어리 번호 (평탄화 [H·W], 빈 칸 -1). 칸 번호 = y·W + x."""
        g = self.grid
        if cx is None:
            cx, cy = self.cell_positions()
        occ = np.full(g.h * g.w, -1, dtype=np.int64)
        occ[cy * g.w + cx] = self.c_clump
        return occ

    def cells_of(self, k: int) -> np.ndarray:
        """덩어리 번호 k 의 세포 번호들."""
        return np.nonzero(self.c_clump == int(k))[0]

    def clump_shape(self, k: int) -> dict[str, np.ndarray]:
        """덩어리 모양: 세포 번호, 상대 좌표(최솟값이 0 이 되게 옮김), 세포 종류."""
        cells = self.cells_of(k)
        ox, oy = self.c_ox[cells], self.c_oy[cells]
        if len(cells):
            ox = ox - ox.min()
            oy = oy - oy.min()
        return {"cells": cells, "ox": ox, "oy": oy, "type": self.c_type[cells].copy()}

    def clump_grids(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """모든 덩어리 모양을 한 번에: (grids [M, size, size] int8 — 빈 칸 -1, 아니면 세포 종류,
        x0 [M], y0 [M] — 각 덩어리 상대 좌표의 최솟값). 창 밖으로 나가는 세포는 빠진다.
        합체 A 에서 덩어리들을 배치(B = M)로 발생 엔진에 넣을 때 쓴다. 세포 (ox, oy) → grids[k, oy - y0[k], ox - x0[k]]."""
        M = self.n_clumps
        size = max(1, int(size))
        grids = np.full((M, size, size), -1, dtype=np.int8)
        x0 = np.zeros(M, dtype=np.int64)
        y0 = np.zeros(M, dtype=np.int64)
        if M == 0 or self.n_cells == 0:
            return grids, x0, y0
        big = np.iinfo(np.int64).max
        x0[:] = big
        y0[:] = big
        np.minimum.at(x0, self.c_clump, self.c_ox)
        np.minimum.at(y0, self.c_clump, self.c_oy)
        gx = self.c_ox - x0[self.c_clump]
        gy = self.c_oy - y0[self.c_clump]
        ok = (gx < size) & (gy < size)
        grids[self.c_clump[ok], gy[ok], gx[ok]] = self.c_type[ok]
        return grids, x0, y0

    def clump_index(self, ent_id: Any) -> int | None:
        """계통 번호(id) → 지금의 덩어리 번호."""
        try:
            hit = np.nonzero(self.k_id == int(ent_id))[0]
        except (TypeError, ValueError):
            return None
        return int(hit[0]) if len(hit) else None

    def place_clump(self, x: int, y: int, offsets: np.ndarray, types: np.ndarray | None = None,
                    energy: float | None = None, genomes: np.ndarray | None = None) -> int | None:
        """덩어리 하나를 직접 놓는다 (시험·합체 실험·개입용). offsets [n, 2] 상대 좌표.
        자리가 차 있거나 장벽이면 놓지 않고 None. 돌려주는 값은 덩어리 번호."""
        g = self.grid
        off = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
        n = len(off)
        if n == 0:
            return None
        xs, ys = np.mod(x + off[:, 0], g.w), np.mod(y + off[:, 1], g.h)
        flat = ys * g.w + xs
        if len(np.unique(flat)) != n or (self.occupancy()[flat] >= 0).any() or (g["wall"].ravel()[flat] > 0).any():
            return None
        k = self.n_clumps
        ids = self.lineage.new(count=1, step=self.step_count)
        e = float(self.config["init_energy"] * self.config["div_energy"] * n) if energy is None else float(energy)
        self._append_clumps(None, {"k_x": x % g.w, "k_y": y % g.h, "k_E": e, "k_age": 0, "k_id": ids,
                                   "k_root": ids, "k_hue": np.mod(ids * GOLDEN, 1.0)}, count=1)
        G = self.gspec.random(n, self.rng) if genomes is None else np.asarray(genomes, dtype=np.float32).reshape(n, -1)
        t = np.full(n, GERM, dtype=np.int8) if types is None else np.asarray(types, dtype=np.int8)
        self._append_cells(None, {"c_clump": k, "c_ox": off[:, 0], "c_oy": off[:, 1], "c_G": G, "c_type": t,
                                  "c_u": self.rng.random(n), "c_age": 0, "c_life": self._lifespans(n)}, count=n)
        return k

    def clear_cells(self) -> None:
        """세포·덩어리를 모두 지운다 (시험용)."""
        self._init_arrays()

    # ================================================================== 훅: 분화·기능·딸세포
    def differentiation_inputs(self, occ: np.ndarray | None = None) -> np.ndarray:
        """기본 분화 규칙의 입력 [N, 2]: (log2 덩어리 크기, 바깥 여부 0/1)."""
        N = self.n_cells
        if N == 0:
            return np.zeros((0, 2), dtype=np.float32)
        cx, cy = self.cell_positions()
        if occ is None:
            occ = self.occupancy(cx, cy)
        same = self._same_clump_neighbours(occ, cx, cy)
        size = self.clump_sizes()[self.c_clump]
        return np.stack([np.log2(size), (same < 4).astype(np.float64)], axis=1).astype(np.float32)

    def germ_probability(self, X: np.ndarray, G: np.ndarray) -> np.ndarray:
        """생식 세포가 될 확률 = σ(편향 + w_크기·X[:,0] + w_바깥·X[:,1])."""
        b = self.gspec.get(G, "germ_bias")[..., 0].astype(np.float64)
        w = self.gspec.get(G, "germ_w").astype(np.float64)
        z = b + w[..., 0] * X[..., 0] + w[..., 1] * X[..., 1]
        return 1.0 / (1.0 + np.exp(-z))

    def assign_cell_types(self) -> np.ndarray:
        """모든 세포의 종류 (int8, GERM=1 / SOMA=0). 매 스텝 끝(구조가 바뀐 뒤)에 불린다.

        기본: 세포마다 고정 문턱 c_u 와 생식 세포 확률을 비교. 합체 A 는 발생 규칙(NCA 상태)으로 덮어쓴다.
        """
        if self.n_cells == 0:
            return np.zeros(0, dtype=np.int8)
        p = self.germ_probability(self.differentiation_inputs(), self.c_G)
        return np.where(self.c_u < p, GERM, SOMA).astype(np.int8)

    def can_divide(self) -> np.ndarray:
        """세포마다 분열할 수 있는지 [N]. 맞교환을 켜면 생식 세포만."""
        if self.config["soma_tradeoff"]:
            return self.c_type == GERM
        return np.ones(self.n_cells, dtype=bool)

    def clump_traits(self) -> dict[str, np.ndarray]:
        """덩어리 기능 [M]: move(이동 확률), defense(포식 회피 확률), digest(소화 배율), soma_frac.
        기본: 체세포 비율 × 효과 크기. 합체 A 는 세포 종류·배치에 따라 다르게 줄 수 있다."""
        c = self.config
        n = self.clump_sizes()
        ns = np.bincount(self.c_clump, weights=(self.c_type == SOMA), minlength=len(n))
        frac = ns / np.maximum(n, 1)
        eff = float(c["soma_effect"])
        return {
            "move": np.clip(float(c["move_base"]) + eff * float(c["soma_move_w"]) * frac, 0.0, 1.0),
            "defense": np.clip(eff * float(c["soma_defense_w"]) * frac, 0.0, 1.0),
            "digest": 1.0 + eff * float(c["soma_digest_w"]) * frac,
            "soma_frac": frac,
        }

    def clump_split_size(self) -> np.ndarray:
        """덩어리마다 쪼개짐 크기 [M] = 2^(세포 쪼개짐 유전자 평균), [2, 쪼개짐 최대 크기]."""
        n = self.clump_sizes()
        g = np.bincount(self.c_clump, weights=self.gspec.get(self.c_G, "split")[:, 0], minlength=len(n))
        mean = g / np.maximum(n, 1)
        return np.clip(np.round(np.exp2(mean)), 2, max(2, int(self.config["max_split"]))).astype(np.int64)

    def daughter_placement(self, parents: np.ndarray, cx: np.ndarray, cy: np.ndarray,
                           occ: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """분열하는 세포(parents)마다 딸세포를 어디에 놓고 붙일지 정한다.

        입력: parents [m] 세포 번호, cx/cy [N] 세포 절대 위치, occ [H·W] 칸별 덩어리 번호(빈 칸 -1).
        반환: (valid [m] bool, tx [m], ty [m] 절대 위치, attach [m] bool).
        같은 칸을 둘이 노리면 호출한 쪽이 무작위로 하나만 살린다. 유효한 칸은 비어 있고 장벽이 아니어야 한다.
        붙는 딸세포는 그 덩어리 세포의 4-이웃 칸에 놓아야 한다(아니면 다음 연결 검사 때 떨어져 나간다).

        기본: 부모의 빈 4-이웃 중 무작위 하나. 없으면 덩어리 둘레의 빈 칸 중 무작위 하나(안쪽 세포가 밀어내기).
        붙을지는 부모의 부착 확률 유전자로 정한다.
        """
        g = self.grid
        W, H = g.w, g.h
        m = len(parents)
        blocked = (occ >= 0) | (g["wall"].ravel() > 0)
        order = np.argsort(self.rng.random((m, 4)), axis=1)
        dirs = DIRS4[order]                                     # [m, 4, 2]
        nx = np.mod(cx[parents, None] + dirs[..., 0], W)
        ny = np.mod(cy[parents, None] + dirs[..., 1], H)
        free = ~blocked[ny * W + nx]
        valid = free.any(axis=1)
        first = np.argmax(free, axis=1)
        rows = np.arange(m)
        tx = nx[rows, first]
        ty = ny[rows, first]
        stuck = np.nonzero(~valid)[0]
        if len(stuck):
            # 덩어리 둘레의 빈 칸 목록 (덩어리별로 정렬) → 무작위 하나
            kstuck = self.c_clump[parents[stuck]]
            want = np.zeros(self.n_clumps, dtype=bool)
            want[kstuck] = True
            cells = np.nonzero(want[self.c_clump])[0]
            px = np.mod(cx[cells, None] + DIRS4[None, :, 0], W).ravel()
            py = np.mod(cy[cells, None] + DIRS4[None, :, 1], H).ravel()
            pk = np.repeat(self.c_clump[cells], 4)
            pf = py * W + px
            ok = ~blocked[pf]
            key = np.unique(pk[ok] * (W * H) + pf[ok])           # 덩어리별로 정렬된 (덩어리, 칸) 쌍
            ck = key // (W * H)
            cf = key % (W * H)
            start = np.searchsorted(ck, kstuck, side="left")
            cnt = np.searchsorted(ck, kstuck, side="right") - start
            u = self.rng.random(len(stuck))
            has = cnt > 0
            pick = start + np.minimum((u * cnt).astype(np.int64), np.maximum(cnt - 1, 0))
            sel = stuck[has]
            tx[sel] = cf[pick[has]] % W
            ty[sel] = cf[pick[has]] // W
            valid[sel] = True
        attach = self.rng.random(m) < self.gspec.get(self.c_G[parents], "attach")[:, 0]
        return valid, tx, ty, attach

    # ================================================================== 진행
    def advance(self) -> None:
        c = self.config
        self._maintain_predators()
        self._move()
        self._feed()
        self._pay_costs()
        self._predation()
        self._divide()
        self._fragment()
        self._death()
        if c["settling"] and (self.step_count + 1) % int(c["settle_period"]) == 0:
            self._settle()
        g = self.grid
        g.regrow("food", float(c["food_regrow"]), cap=1.0, mask=g["wall"] == 0)
        if c["food_diffuse"] > 0:
            g.diffuse("food", float(c["food_diffuse"]))
            g["food"][g["wall"] > 0] = 0.0
        self.c_type = self.assign_cell_types()
        if (self.step_count + 1) % int(c["hist_every"]) == 0:
            self._push_hist()

    # ------------------------------------------------------------------ 이동 (강체, 한 번에 판정)
    def _move(self) -> np.ndarray:
        """덩어리를 움직인다. 움직인 덩어리 마스크 [M] 를 돌려준다."""
        c = self.config
        M = self.n_clumps
        if M == 0:
            return np.zeros(0, dtype=bool)
        g = self.grid
        W, H = g.w, g.h
        traits = self.clump_traits()
        movers = self.rng.random(M) < traits["move"]
        if not movers.any():
            return movers
        cx, cy = self.cell_positions()
        dir_idx = self.rng.integers(0, 4, M)
        taxis = float(c["taxis"])
        if taxis > 0:
            food = g["food"].ravel()
            if c["public_goods"]:
                food = food + g["sugar"].ravel()
            sx = np.mod(cx[:, None] + DIRS4[None, :, 0], W)
            sy = np.mod(cy[:, None] + DIRS4[None, :, 1], H)
            f4 = food[sy * W + sx]                                         # [N, 4]
            gain = np.bincount((self.c_clump[:, None] * 4 + np.arange(4)[None, :]).ravel(),
                               weights=f4.ravel(), minlength=M * 4).reshape(M, 4)
            best = np.argmax(gain + self.rng.random((M, 4)) * 1e-6, axis=1)
            dir_idx = np.where(self.rng.random(M) < taxis, best, dir_idx)
        occ = self.occupancy(cx, cy)
        wall = g["wall"].ravel()
        mc = np.nonzero(movers[self.c_clump])[0]
        kk = self.c_clump[mc]
        d = DIRS4[dir_idx[kk]]
        t = np.mod(cy[mc] + d[:, 1], H) * W + np.mod(cx[mc] + d[:, 0], W)
        o = occ[t]
        bad = ((o >= 0) & (o != kk)) | (wall[t] > 0)
        claims = np.bincount(t, minlength=W * H)
        bad |= claims[t] > 1
        bad_clump = np.bincount(kk, weights=bad, minlength=M) > 0
        ok = movers & ~bad_clump
        step = DIRS4[dir_idx]
        self.k_x = np.where(ok, np.mod(self.k_x + step[:, 0], W), self.k_x)
        self.k_y = np.where(ok, np.mod(self.k_y + step[:, 1], H), self.k_y)
        mcost = float(c["move_cost"])
        if mcost > 0:
            self.k_E = self.k_E - ok * self.clump_sizes() * mcost
        return ok

    # ------------------------------------------------------------------ 먹기 (개인 소화 / 공공재)
    def _feed(self) -> None:
        c = self.config
        g = self.grid
        W, H = g.w, g.h
        for name in ("food", "sugar"):      # 아래에서 ravel() 보기로 고치므로 연속 배열이어야 한다
            if not g[name].flags.c_contiguous:
                g[name] = np.ascontiguousarray(g[name])
        sugar = g["sugar"]
        if not c["public_goods"]:
            if sugar.any():
                sugar[:] = 0.0
        N, M = self.n_cells, self.n_clumps
        if N == 0:
            if c["public_goods"]:
                self._sugar_physics()
            return
        cx, cy = self.cell_positions()
        flat = cy * W + cx
        food = g["food"].ravel()          # 보기(view): 고치면 격자도 바뀐다
        digest = self.clump_traits()["digest"][self.c_clump]
        fv = float(c["food_value"])
        eat = float(c["eat_frac"])
        if not c["public_goods"]:
            take = food[flat] * np.float32(eat)
            food[flat] -= take
            gain = take.astype(np.float64) * fv * digest
            self.k_E = self.k_E + np.bincount(self.c_clump, weights=gain, minlength=M)
            return
        # 공공재: 세포 밖 소화 → 붙잡는 몫은 덩어리로, 나머지는 주변으로 퍼진다
        gpub = np.clip(self.gspec.get(self.c_G, "public")[:, 0].astype(np.float64), 0.0, 1.0)
        rate = eat * np.clip(gpub * float(c["pg_digest"]), 0.0, 1.0)
        take = food[flat].astype(np.float64) * rate
        food[flat] -= take.astype(np.float32)
        product = take * fv * digest
        same = self._same_clump_neighbours(self.occupancy(cx, cy), cx, cy)
        k0 = float(c["pg_keep_single"])
        keep = np.clip(k0 + (1.0 - k0) * float(c["pg_share"]) * same / 4.0, 0.0, 1.0)
        self.k_E = self.k_E + np.bincount(self.c_clump, weights=product * keep - gpub * float(c["pg_cost"]),
                                          minlength=M)
        sflat = sugar.ravel()
        sflat += np.bincount(flat, weights=product * (1.0 - keep), minlength=W * H).astype(np.float32)
        self._sugar_physics()
        absorb = sflat[flat] * np.float32(c["sugar_absorb"])
        sflat[flat] -= absorb
        self.k_E = self.k_E + np.bincount(self.c_clump, weights=absorb.astype(np.float64), minlength=M)

    def _sugar_physics(self) -> None:
        c = self.config
        g = self.grid
        g.diffuse("sugar", float(c["sugar_diffuse"]))
        g.decay("sugar", float(c["sugar_decay"]))
        g["sugar"][g["wall"] > 0] = 0.0

    def _pay_costs(self) -> None:
        if self.n_clumps == 0:
            return
        self.k_E = self.k_E - self.clump_sizes() * float(self.config["cell_cost"])
        self.c_age += 1
        self.k_age += 1

    # ------------------------------------------------------------------ 포식
    def _maintain_predators(self) -> None:
        """포식 압력이 켜져 있으면 '포식자 수'만큼 유지한다(투입 포식자는 따로 센다)."""
        c = self.config
        P = self.predators
        perm = np.nonzero(P[:, 2] < 0)[0]
        want = int(c["n_predators"]) if c["predation"] else 0
        if len(perm) > want:
            P = np.delete(P, perm[want:], axis=0)
        elif len(perm) < want:
            k = want - len(perm)
            g = self.grid
            new = np.stack([self.rng.integers(0, g.w, k), self.rng.integers(0, g.h, k),
                            np.full(k, -1, dtype=np.int64)], axis=1)
            P = np.concatenate([P, new.astype(np.int64)])
        self.predators = P

    def _predation(self) -> np.ndarray:
        """포식자가 움직이며 반경 안의 크기 K 이하 덩어리를 삼킨다. 삼킨 덩어리의 계통 번호를 돌려준다."""
        P = self.predators
        if not len(P):
            return np.zeros(0, dtype=np.int64)
        c = self.config
        g = self.grid
        W, H = g.w, g.h
        M = self.n_clumps
        alive = np.ones(M, dtype=bool)
        if M:
            n = self.clump_sizes()
            edible = n <= int(c["pred_k"])
            defense = self.clump_traits()["defense"]
            occ = self.occupancy()
        sdx, sdy = _sorted_disk(int(c["pred_sense"]))
        edx, edy = disk_offsets(int(c["pred_radius"]))
        speed = int(c["pred_speed"])
        chase = float(c["pred_chase"])
        for _ in range(max(1, speed)):
            if speed > 0:
                d = DIRS4[self.rng.integers(0, 4, len(P))]
                mx, my = d[:, 0].copy(), d[:, 1].copy()
                if M and chase > 0 and len(sdx) > 1:
                    ids = occ[np.mod(P[:, 1, None] + sdy[None, :], H) * W + np.mod(P[:, 0, None] + sdx[None, :], W)]
                    okc = ids >= 0
                    okc[okc] = alive[ids[okc]] & edible[ids[okc]]
                    has = okc.any(axis=1)
                    first = np.argmax(okc, axis=1)
                    tdx, tdy = sdx[first], sdy[first]
                    along_x = np.abs(tdx) >= np.abs(tdy)
                    cmx = np.where(along_x, np.sign(tdx), 0)
                    cmy = np.where(along_x, 0, np.sign(tdy))
                    use = has & (self.rng.random(len(P)) < chase)
                    mx = np.where(use, cmx, mx)
                    my = np.where(use, cmy, my)
                P[:, 0] = np.mod(P[:, 0] + mx, W)
                P[:, 1] = np.mod(P[:, 1] + my, H)
            if M:
                ids = occ[np.mod(P[:, 1, None] + edy[None, :], H) * W + np.mod(P[:, 0, None] + edx[None, :], W)].ravel()
                ids = ids[ids >= 0]
                ids = np.unique(ids[alive[ids] & edible[ids]])
                if len(ids):
                    caught = self.rng.random(len(ids)) >= defense[ids]
                    alive[ids[caught]] = False
        tool = P[:, 2] > 0
        P[tool, 2] -= 1
        self.predators = P[P[:, 2] != 0]
        if M and not alive.all():
            gone = self.k_id[~alive].copy()
            self.eaten += int((~alive).sum())
            self._keep_clumps(alive)
            return gone
        return np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ 분열
    def _divide(self) -> np.ndarray:
        """생식 세포(맞교환을 끄면 모든 세포) 분열. 실제로 분열한 부모 세포 번호(분열 전 번호)를 돌려준다."""
        c = self.config
        N, M = self.n_cells, self.n_clumps
        if N == 0:
            return np.zeros(0, dtype=np.int64)
        g = self.grid
        W = g.w
        n = self.clump_sizes()
        rich = (self.k_E / np.maximum(n, 1)) >= float(c["div_energy"])
        ready = rich[self.c_clump] & self.can_divide() & (self.rng.random(N) < float(c["div_prob"]))
        parents = np.nonzero(ready)[0]
        room = max(0, int(c["max_cells"]) - N)
        if len(parents) > room:
            parents = np.sort(self.rng.choice(parents, size=room, replace=False))
        if not len(parents):
            return np.zeros(0, dtype=np.int64)
        cx, cy = self.cell_positions()
        occ = self.occupancy(cx, cy)
        valid, tx, ty, attach = self.daughter_placement(parents, cx, cy, occ)
        valid = np.asarray(valid, dtype=bool).copy()
        tflat = np.asarray(ty, dtype=np.int64) * W + np.asarray(tx, dtype=np.int64)
        vi = np.nonzero(valid)[0]
        vi = vi[(occ[tflat[vi]] < 0) & (g["wall"].ravel()[tflat[vi]] == 0)]
        if not len(vi):
            return np.zeros(0, dtype=np.int64)
        order = self.rng.permutation(len(vi))
        _, first = np.unique(tflat[vi][order], return_index=True)
        win = np.sort(vi[order[first]])
        p = parents[win]
        tx = np.asarray(tx, dtype=np.int64)[win]
        ty = np.asarray(ty, dtype=np.int64)[win]
        att = np.asarray(attach, dtype=bool)[win]
        pk = self.c_clump[p]
        Gnew = self.gspec.mutate(self.c_G[p], self.rng, float(c["mutation"]), rate=float(c["mut_rate"]),
                                 scales=self.mutation_scales())
        a_k = np.bincount(pk[att], minlength=M)
        d_k = np.bincount(pk[~att], minlength=M)
        share = self.k_E / np.maximum(n + a_k + d_k, 1)
        kd = pk[~att]
        e_d = share[kd]
        self.k_E = self.k_E - d_k * share
        n0 = N
        # 붙은 딸세포: 같은 덩어리, 상대 좌표 = 목표 칸에 맞닿은 같은 덩어리 세포 좌표 + 한 칸
        pa = p[att]
        oxa, oya = self._attached_offsets(pa, tx[att], ty[att], cx, cy)
        na = len(pa)
        self._append_cells(pa, {"c_ox": oxa, "c_oy": oya, "c_G": Gnew[att],
                                "c_type": GERM, "c_u": self.rng.random(na), "c_age": 0,
                                "c_life": self._lifespans(na)})
        # 떨어진 딸세포: 새 덩어리(새 개체) — 계통 기록
        pd = p[~att]
        nd = len(pd)
        if nd:
            m0 = self.n_clumps
            ids = self.lineage.new(self.k_id[kd], step=self.step_count)
            self._append_clumps(kd, {"k_x": tx[~att], "k_y": ty[~att], "k_E": e_d, "k_age": 0, "k_id": ids,
                                     "k_hue": self._child_hue(kd, ids)})
            self._append_cells(pd, {"c_clump": m0 + np.arange(nd), "c_ox": 0, "c_oy": 0, "c_G": Gnew[~att],
                                    "c_type": GERM, "c_u": self.rng.random(nd), "c_age": 0,
                                    "c_life": self._lifespans(nd)})
        self.births += len(p)
        new_cells = np.concatenate([n0 + np.arange(na), n0 + na + np.arange(nd)])
        self.on_cells_born(np.concatenate([pa, pd]), new_cells,
                           np.concatenate([np.ones(na, dtype=bool), np.zeros(nd, dtype=bool)]))
        return p

    def _attached_offsets(self, parents: np.ndarray, tx: np.ndarray, ty: np.ndarray,
                          cx: np.ndarray, cy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """붙는 딸세포의 상대 좌표 (ox [m], oy [m]). cx/cy 는 분열 전 세포 절대 위치.

        목표 칸 (tx, ty) 의 4-이웃 중 같은 덩어리 세포 하나(부모가 이웃이면 부모, 아니면 DIRS4 순서로 첫 이웃)를
        기준으로 정확히 한 칸 옮긴 좌표다. 둘레 대체 경로는 부모에게서 먼 칸을 고를 수 있는데, 부모에서 토러스
        최단 변위로 재면 덩어리(또는 합체 A 설계도)가 세계 폭의 절반을 넘을 때 반대쪽으로 감겨 좌표가 ±W 어긋난다.
        맞닿은 세포에서 한 칸만 재면 감김이 없다. 그런 이웃이 없으면(훅이 계약을 어김) 부모 기준 최단 변위로 둔다.
        난수를 쓰지 않는다."""
        g = self.grid
        W, H = g.w, g.h
        parents = np.asarray(parents, dtype=np.int64)
        tx = np.asarray(tx, dtype=np.int64)
        ty = np.asarray(ty, dtype=np.int64)
        m = len(parents)
        if m == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        cidx = np.full(H * W, -1, dtype=np.int64)                     # 칸 → 세포 번호
        cidx[cy * W + cx] = np.arange(len(cx))
        # 이웃 j = 목표 - d  →  목표 = j + d
        j = cidx[np.mod(ty[:, None] - DIRS4[None, :, 1], H) * W + np.mod(tx[:, None] - DIRS4[None, :, 0], W)]
        pk = self.c_clump[parents]
        same = (j >= 0) & (self.c_clump[np.maximum(j, 0)] == pk[:, None])
        is_par = j == parents[:, None]
        col = np.where(is_par.any(axis=1), np.argmax(is_par, axis=1), np.argmax(same, axis=1))
        has = same.any(axis=1)
        rows = np.arange(m)
        anchor = np.where(has, j[rows, col], parents)
        dx0, dy0 = g.delta(cx[parents], cy[parents], tx, ty)
        dx = np.where(has, DIRS4[col, 0], dx0)
        dy = np.where(has, DIRS4[col, 1], dy0)
        return self.c_ox[anchor] + dx, self.c_oy[anchor] + dy

    # ------------------------------------------------------------------ 쪼개짐
    def _fragment(self) -> np.ndarray:
        """쪼개짐 크기에 닿은 덩어리를 무작위 직선으로 반 가른다(이어지지 않은 조각은 따로 나뉜다).
        새로 생긴 조각의 계통 번호를 돌려준다."""
        made = []
        for _ in range(FRAGMENT_PASSES):
            M = self.n_clumps
            if M == 0:
                break
            n = self.clump_sizes()
            S = n >= self.clump_split_size()
            if not S.any():
                break
            sidx = np.nonzero(S)[0]
            I = np.nonzero(S[self.c_clump])[0]
            theta = np.zeros(M)
            theta[sidx] = self.rng.uniform(0.0, 2.0 * math.pi, len(sidx))
            ck = self.c_clump[I]
            proj = self.c_ox[I] * np.cos(theta[ck]) + self.c_oy[I] * np.sin(theta[ck])
            order = np.lexsort((I, proj, ck))
            sk = ck[order]
            rank = np.arange(len(sk)) - np.searchsorted(sk, sk, side="left")
            nb = n[sk] // 2
            to_b = I[order][rank >= n[sk] - nb]
            newk = np.full(M, -1, dtype=np.int64)
            newk[sidx] = M + np.arange(len(sidx))
            e_b = self.k_E[sidx] * (n[sidx] // 2) / n[sidx]
            self.k_E[sidx] -= e_b
            ids = self.lineage.new(self.k_id[sidx], step=self.step_count)
            self._append_clumps(sidx, {"k_E": e_b, "k_age": 0, "k_id": ids, "k_hue": self._child_hue(sidx, ids)})
            self.c_clump[to_b] = newk[self.c_clump[to_b]]
            self.splits += len(sidx)
            made.append(ids)
            # 직선으로 가른 반쪽이 이어져 있지 않으면 조각마다 새 개체
            involved = np.zeros(self.n_clumps, dtype=bool)
            involved[sidx] = True
            involved[M:] = True
            made.append(self._split_disconnected(involved))
        return np.concatenate(made) if made else np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ 죽음
    def _death(self) -> None:
        if self.n_cells == 0:
            return
        # 늙은 세포 (덩어리가 끊기면 조각마다 새 개체)
        self._remove_cells(self.c_age >= float(self.config["cell_life"]) * self.c_life)
        if self.n_clumps:
            starving = self.k_E <= 0
            if starving.any():
                self._keep_clumps(~starving)

    # ------------------------------------------------------------------ 침강
    def _settle(self) -> int:
        """큰 덩어리부터 세포 비율 '살아남는 비율'만큼만 남긴다. 남은 덩어리 수를 돌려준다."""
        c = self.config
        M = self.n_clumps
        if M == 0:
            return 0
        n = self.clump_sizes()
        key = n + float(c["settle_noise"]) * self.rng.random(M)
        order = np.argsort(-key, kind="stable")
        cum = np.cumsum(n[order])
        kcount = min(M, int(np.searchsorted(cum, float(c["settle_survive"]) * cum[-1] - 1e-9, side="left")) + 1)
        keep = np.zeros(M, dtype=bool)
        keep[order[:kcount]] = True
        smallest = int(n[order[kcount - 1]])
        self._keep_clumps(keep)
        if c["settle_refill"]:
            g = self.grid
            g["food"][g["wall"] == 0] = 1.0
            g["sugar"][:] = 0.0
        self.settle_rounds += 1
        self.emit("settle", f"침강 {self.settle_rounds}회: 덩어리 {M}개 중 {kcount}개 남음 (크기 {smallest} 이상)",
                  notify=False, kept=kcount, total=M)
        return kcount

    # ------------------------------------------------------------------ 도우미
    def _same_clump_neighbours(self, occ: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        """세포마다 4-이웃 중 같은 덩어리 세포 수 [N]."""
        g = self.grid
        nb = occ[np.mod(cy[:, None] + DIRS4[None, :, 1], g.h) * g.w + np.mod(cx[:, None] + DIRS4[None, :, 0], g.w)]
        return (nb == self.c_clump[:, None]).sum(axis=1)

    def _push_hist(self) -> None:
        N = self.n_cells
        if N:
            row = histogram_row(self.clump_sizes()[self.c_clump], SIZE_BIN_EDGES) / N
        else:
            row = np.zeros(len(SIZE_BIN_LABELS), dtype=np.float32)
        self.size_hist.push(row)

    # ================================================================== 보기
    def _clump_colors(self) -> np.ndarray:
        """덩어리별 색 [M, 3] (0..255): 색상 = 계통 색(친척일수록 비슷, 포식자의 빨강은 피함),
        밝기 = 덩어리마다 조금씩 달라 옆 덩어리와 구별된다."""
        h = HUE_LO + (HUE_HI - HUE_LO) * np.mod(self.k_hue, 1.0)
        v = 0.6 + 0.4 * np.mod(self.k_id.astype(np.float64) * 0.7548776662466927, 1.0)
        return _hsv_to_rgb(h, np.full_like(h, 0.9), v) * 255.0

    def render(self) -> np.ndarray:
        g = self.grid
        img = np.zeros((g.h, g.w, 3), dtype=np.float32)
        img[..., 1] = g["food"] * FOOD_SHADE
        img[..., 2] = np.minimum(g["sugar"] * SUGAR_SHADE, 160.0)
        img[g["wall"] > 0] = WALL_COLOR
        P = self.predators
        if len(P):
            dx, dy = disk_offsets(int(self.config["pred_radius"]))
            hx = np.mod(P[:, 0, None] + dx[None, :], g.w).ravel()
            hy = np.mod(P[:, 1, None] + dy[None, :], g.h).ravel()
            img[hy, hx] = PRED_HALO
        if self.n_cells:
            cx, cy = self.cell_positions()
            col = self._clump_colors()[self.c_clump]
            soma = self.c_type == SOMA
            col[soma] = col[soma] * (1.0 - SOMA_PALE) + 255.0 * SOMA_PALE
            img[cy, cx] = col
        if len(P):
            px = np.mod(P[:, 0, None] + np.array([0, 1, -1, 0, 0])[None, :], g.w).ravel()
            py = np.mod(P[:, 1, None] + np.array([0, 0, 0, 1, -1])[None, :], g.h).ravel()
            img[py, px] = PRED_COLOR
            img[P[:, 1], P[:, 0]] = PRED_CORE
        return np.clip(img, 0, 255).astype(np.uint8)

    def metrics(self) -> dict[str, float]:
        c = self.config
        N, M = self.n_cells, self.n_clumps
        out = {"n_clumps": float(M), "n_cells": float(N), "mean_size": 0.0, "cell_mean_size": 0.0,
               "max_size": 0.0, "soma_frac": 0.0, "colony_frac": 0.0, "mean_attach": 0.0, "mean_public": 0.0,
               "mean_split": 0.0, "energy_per_cell": 0.0}
        if N:
            n = self.clump_sizes()
            nf = n.astype(np.float64)
            colony = n >= int(c["ev_colony_size"])
            out.update({
                "mean_size": N / M,
                "cell_mean_size": float((nf * nf).sum() / N),
                "max_size": float(n.max()),
                "soma_frac": float((self.c_type == SOMA).mean()),
                "colony_frac": float(n[colony].sum() / N),
                "mean_attach": float(self.gspec.get(self.c_G, "attach").mean()),
                "mean_public": float(self.gspec.get(self.c_G, "public").mean()),
                "mean_split": float(self.clump_split_size().mean()),
                "energy_per_cell": float(self.k_E.sum() / N),
            })
        out["pred_k"] = float(c["pred_k"]) if c["predation"] else 0.0
        out["n_predators"] = float(len(self.predators))
        out["food_mean"] = float(self.grid["food"].mean())
        out["births"] = float(self.births)
        out["eaten"] = float(self.eaten)
        out["breaks"] = float(self.breaks)
        return out

    def panel_data(self) -> dict:
        return {"size_hist": {"data": self.size_hist.view(), "rows": None, "cols": list(SIZE_BIN_LABELS),
                              "levels": (0.0, 1.0), "xlabel": "덩어리 크기 (세포 수)", "ylabel": "시간"}}

    def detect_events(self) -> list[Event]:
        out: list[Event] = []
        if self.n_cells == 0:
            return out
        c = self.config
        n = self.clump_sizes()
        thr = int(c["ev_colony_size"])
        colony = n >= thr
        if not colony.any():
            return out
        big = int(np.argmax(n))
        pos = self._clump_pos(big)
        e = self.latch.once("first_colony", True, f"첫 군체 등장 (세포 {int(n[big])}개)", pos=pos,
                            data={"size": int(n[big])})
        if e:
            out.append(e)
        frac = float(n[colony].sum()) / self.n_cells
        e = self.latch.once("colony_majority", frac >= float(c["ev_majority"]),
                            f"군체(세포 {thr}개 이상)가 개체군의 {frac:.0%} 를 차지", pos=pos)
        if e:
            out.append(e)
        in_col = colony[self.c_clump]
        soma = (self.c_type == SOMA) & in_col
        ns = int(soma.sum())
        if ns and ns >= int(c["ev_soma_min"]):
            sfrac = ns / max(1, int(in_col.sum()))
            if sfrac >= float(c["ev_soma_frac"]):
                k = int(self.c_clump[np.argmax(soma)])
                e = self.latch.once("first_soma", True, f"첫 체세포 분화 (군체 세포 중 체세포 {sfrac:.1%})",
                                    pos=self._clump_pos(k))
                if e:
                    out.append(e)
        return out

    def _clump_pos(self, k: int) -> tuple[int, int]:
        cells = self.cells_of(k)
        g = self.grid
        i = cells[0]
        k = self.c_clump[i]
        return (int((self.k_x[k] + self.c_ox[i]) % g.w), int((self.k_y[k] + self.c_oy[i]) % g.h))

    # ------------------------------------------------------------------ 들여다보기
    def inspect(self, x: int, y: int) -> Inspection | None:
        if self.n_cells == 0:
            return None
        g = self.grid
        cx, cy = self.cell_positions()
        cell_at = np.full(g.h * g.w, -1, dtype=np.int64)
        cell_at[cy * g.w + cx] = np.arange(self.n_cells)
        dx, dy = _sorted_disk(INSPECT_RADIUS)
        hits = cell_at[np.mod(int(y) + dy, g.h) * g.w + np.mod(int(x) + dx, g.w)]
        hits = hits[hits >= 0]
        if not len(hits):
            return None
        i = int(hits[0])
        k = int(self.c_clump[i])
        self._v_focus = (int(self.k_id[k]), int(self.c_ox[i]), int(self.c_oy[i]))
        return self._inspection(k, i)

    def _focus_cell(self, k: int, ent_id: int) -> int:
        cells = self.cells_of(k)
        focus = getattr(self, "_v_focus", None)
        if focus is not None and focus[0] == ent_id:
            hit = cells[(self.c_ox[cells] == focus[1]) & (self.c_oy[cells] == focus[2])]
            if len(hit):
                return int(hit[0])
        return int(cells[0])

    def inspect_id(self, ent_id) -> Inspection | None:
        k = self.clump_index(ent_id)
        if k is None:
            return None
        return self._inspection(k, self._focus_cell(k, int(ent_id)))

    def locate(self, ent_id):
        k = self.clump_index(ent_id)
        if k is None:
            return None
        i = self._focus_cell(k, int(ent_id))
        g = self.grid
        return (int((self.k_x[k] + self.c_ox[i]) % g.w), int((self.k_y[k] + self.c_oy[i]) % g.h))

    def _inspection(self, k: int, i: int) -> Inspection:
        c = self.config
        ent = int(self.k_id[k])
        shape = self.clump_shape(k)
        cells = shape["cells"]
        X = self.differentiation_inputs()
        p_all = self.germ_probability(X[cells], self.c_G[cells])
        j = int(np.nonzero(cells == i)[0][0])
        h = int(shape["oy"].max()) + 1
        w = int(shape["ox"].max()) + 1
        pmap = np.zeros((h, w), dtype=np.float32)
        pmap[shape["oy"], shape["ox"]] = p_all
        n = len(cells)
        ng = int((shape["type"] == GERM).sum())
        traits = self.clump_traits()
        g = self.grid
        pos = (int((self.k_x[k] + self.c_ox[i]) % g.w), int((self.k_y[k] + self.c_oy[i]) % g.h))
        genome = {s.label or s.name: np.asarray(self.gspec.get(self.c_G[i], s.name), dtype=np.float32).copy()
                  for s in self.gspec.segments}
        brain = {
            "입력: log2 크기 · 바깥": X[i].astype(np.float32),
            "출력: 생식 세포 확률": np.array([p_all[j]], dtype=np.float32),
            "결정: 종류 (생식=1, 체세포=0)": np.array([float(self.c_type[i])], dtype=np.float32),
            "덩어리 세포별 생식 확률 (모양)": pmap,
        }
        info = {
            "세포 수": n, "생식 세포": ng, "체세포": n - ng,
            "세포당 에너지": round(float(self.k_E[k]) / max(1, n), 3),
            "쪼개짐 크기": int(self.clump_split_size()[k]),
            "이동 확률": round(float(traits["move"][k]), 3),
            "방어(포식 회피)": round(float(traits["defense"][k]), 3),
            "소화 배율": round(float(traits["digest"][k]), 3),
            "포식 대상": bool(c["predation"] or len(self.predators)) and n <= int(c["pred_k"]),
            "계통 뿌리": int(self.k_root[k]),
            "부모 개체": int(self.lineage.parent[ent]) if ent < self.lineage.n else -1,
            "태어난 스텝": int(self.lineage.birth[ent]) if ent < self.lineage.n else -1,
            "클릭한 세포": "생식 세포" if self.c_type[i] == GERM else "체세포",
            "클릭한 세포 나이": int(self.c_age[i]),
            "클릭한 세포 수명": int(round(float(c["cell_life"]) * float(self.c_life[i]))),
        }
        return Inspection(
            id=ent, title=f"덩어리 #{ent} (세포 {n}개)", pos=pos, age=float(self.k_age[k]),
            energy=float(self.k_E[k]), genome=genome, brain=brain,
            lineage=self.lineage.ancestors(ent, 20), info=info, image=self.clump_image(k, highlight=i),
        )

    def clump_image(self, k: int, highlight: int | None = None) -> np.ndarray:
        """덩어리 모양 그림 [h, w, 3] uint8: 생식 세포는 진하게, 체세포는 옅게, 클릭한 세포는 흰 테두리."""
        shape = self.clump_shape(k)
        h = int(shape["oy"].max()) + 1
        w = int(shape["ox"].max()) + 1
        s = max(2, SHAPE_IMAGE_PX // max(h, w))
        img = np.full((h * s, w * s, 3), 24, dtype=np.uint8)
        base = self._clump_colors()[k]
        for ci, ox, oy, t in zip(shape["cells"], shape["ox"], shape["oy"], shape["type"]):
            col = base if t == GERM else base * (1.0 - SOMA_PALE) + 255.0 * SOMA_PALE
            y0, x0 = int(oy) * s, int(ox) * s
            img[y0:y0 + s, x0:x0 + s] = 0
            img[y0 + 1:y0 + s - (s > 3), x0 + 1:x0 + s - (s > 3)] = col.astype(np.uint8)
            if highlight is not None and ci == highlight:
                img[y0:y0 + s, x0] = 255
                img[y0:y0 + s, x0 + s - 1] = 255
                img[y0, x0:x0 + s] = 255
                img[y0 + s - 1, x0:x0 + s] = 255
        return img

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        c = self.config
        g = self.grid
        if tool == "food":
            k = g.paint("food", x, y, radius, 1.0)
            return f"먹이 {k}칸"
        if tool == "predator":
            k = int(value) if isinstance(value, (int, float)) and value and value > 0 else int(c["pred_drop"])
            life = int(c["predator_life"])
            dx, dy = _sorted_disk(max(1, int(radius)))
            sel = np.arange(k) % len(dx)
            new = np.stack([np.mod(int(x) + dx[sel], g.w), np.mod(int(y) + dy[sel], g.h),
                            np.full(k, life, dtype=np.int64)], axis=1).astype(np.int64)
            self.predators = np.concatenate([self.predators, new])
            return f"포식자 {k}마리 투입 (K={int(c['pred_k'])} 이하 덩어리를 삼킨다, 수명 {life})"
        if tool == "erase":
            removed = self._remove_cells_in_disk(x, y, radius)
            g.paint("wall", x, y, radius, 0)
            P = self.predators
            if len(P):
                far = g.dist2(P[:, 0], P[:, 1], x, y) > radius * radius
                self.predators = P[far]
            return f"지우개 (세포 {removed}개 제거)"
        if tool == "wall":
            r = max(0, int(radius) - 1)
            k = g.paint("wall", x, y, r, 1)
            g.paint("food", x, y, r, 0.0)
            g.paint("sugar", x, y, r, 0.0)
            removed = self._remove_cells_in_disk(x, y, r)
            return f"장벽 {k}칸" + (f" (세포 {removed}개 깔림)" if removed else "")
        return None

    def _remove_cells_in_disk(self, x: int, y: int, radius: int) -> int:
        if self.n_cells == 0:
            return 0
        g = self.grid
        mask = np.zeros(g.h * g.w, dtype=bool)
        xs, ys = g.disk(int(x), int(y), int(radius))
        mask[ys * g.w + xs] = True
        cx, cy = self.cell_positions()
        hit = mask[cy * g.w + cx]
        if not hit.any():
            return 0
        return self._remove_cells(hit)

    # ================================================================== 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        off = {"predation": False, "settling": False, "public_goods": False}

        def size_check(res):
            pred = res["포식"]
            ctrl = res["대조군"]
            ok_p = [r.mean_last("cell_mean_size", 0.3, 0.0) > r.config.get("pred_k", 4) for r in pred]
            ok_c = [r.mean_last("cell_mean_size", 0.3, 99.0) < 2.0 for r in ctrl]
            ok = sum(ok_p) >= 0.8 * len(pred) and sum(ok_c) >= 0.8 * len(ctrl)
            mp = np.mean([r.mean_last("cell_mean_size", 0.3, 0.0) for r in pred])
            mc = np.mean([r.mean_last("cell_mean_size", 0.3, 0.0) for r in ctrl])
            return ok, (f"포식: 크기>K {sum(ok_p)}/{len(pred)} (평균 {mp:.1f}), "
                        f"대조군: 단세포 {sum(ok_c)}/{len(ctrl)} (평균 {mc:.1f})")

        def soma_check(res):
            runs = res["맞교환"]
            oks = []
            vals = []
            for r in runs:
                v = r.series.get("soma_frac")
                if v is None or not len(v):
                    oks.append(False)
                    vals.append(0.0)
                    continue
                tail = v[-max(1, int(len(v) * 0.3)):]
                vals.append(float(np.mean(tail)))
                oks.append(bool(tail.min() > 0.0 and tail.mean() > 0.01))
            return sum(oks) >= 0.8 * len(runs), f"체세포 비율 > 0 유지 {sum(oks)}/{len(runs)} (평균 {np.mean(vals):.3f})"

        def colony_check(res):
            runs = res["기본"]
            hits = [r.fired("first_colony") for r in runs]
            n = sum(e is not None for e in hits)
            steps = [e.step for e in hits if e is not None]
            return n >= 0.8 * len(runs), f"첫 군체 {n}/{len(runs)} (스텝 {steps})"

        return [
            Target("predation_size", "포식 조건에서 세포 기준 평균 덩어리 크기가 K 를 넘어 유지되고, 대조군은 단세포로 남는다",
                   size_check, conditions={"포식": {**off, "predation": True}, "대조군": dict(off)},
                   preset="default", seeds=5, steps=6000),
            Target("soma_stable", "이동-분열 맞교환을 켠 조건에서 체세포 비율이 0 보다 큰 상태로 안정된다",
                   soma_check, conditions={"맞교환": {"soma_tradeoff": True, "predation": True}},
                   preset="default", seeds=5, steps=8000),
            Target("first_colony_5min", "기본 프리셋에서 첫 군체가 5분 안에 나타난다 (1배속 9000스텝)",
                   colony_check, conditions={"기본": {}}, preset="default", seeds=5, steps=9000, max_seconds=300),
        ]
