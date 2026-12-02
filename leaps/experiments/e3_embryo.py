"""실험 3: 인공 배아 발생.

세포 하나에서 시작해 모든 세포가 같은 규칙(작은 신경망)만 따르는데도 목표 모양이 자라고,
다치면 다시 자라는지 본다. 같은 구조를 경사하강으로 학습한 것이 Neural Cellular Automata
(Mordvintsev 등 2020) 이고, 여기서는 진화(sep-CMA-ES 기본, OpenAI-ES 선택)로 찾는다.
그래서 격자와 신경망을 작게 두고, 목표가 안 나오면 격자부터 줄인다(격자·은닉·채널 수 = 조정값).

발생 (leaps.core.develop.NCAEngine)
    격자 [H, W], 세포마다 상태 채널 C = 4 + 신호 물질 수 (생존 1, 보이는 색 3, 신호 물질 8 이 기본).
    규칙 = 모든 세포가 공유하는 신경망: 입력 = 자기 상태 + 3×3 이웃 (소벨 기울기·이웃 평균, 신호 기울기 포함),
    출력 = 상태 변화량. 빈 이웃 칸의 생존 채널이 오르면 그 칸에 세포가 생긴다(분열).
    유전자 = 그 신경망의 가중치 전부 (NCASpec.n_weights, 기본 약 2천 개).

진화 (1 스텝 = ES 1 세대)
    ES 가 개체 λ 개를 뽑고(self.rng), 모두를 한 번에(배치) 키워(GPU 가 있으면 GPU, 없으면 CPU) 적합도를 잰다.
    '최고 개체'(챔피언)는 지금까지 가장 좋았던 유전자이고, 매 세대 개체군과 같은 배치로 다시 잰다
    (조정값·목표가 바뀌어도 같은 기준으로 비교되고, 재생 손상도 같은 자르기로 비교된다).
    표준 조정값 "mutation" = ES 탐색 폭 배율 m: 평가하는 유전자 = 평균 + m·(ES 가 뽑은 표본 − 평균).
    ES 에는 원래 표본을 알려 주므로 ES 내부 통계(σ 적응 등)는 그대로 맞다.

적합도 (클수록 좋다)
    적합도 = w_match·일치도(T) + w_keep·평균 일치도(T<t≤2T 의 keep_samples 시점) − 과성장 벌점·과성장(2T)
             [+ 재생 옵션: w_regen·재생 일치도]
    픽셀 일치도(= '색까지 맞춘 겹침 비율', 색 가중 IoU):
        A_e = 배아의 산 세포 칸 (생존 채널 > 0.1),  A_t = 목표 모양 칸
        s(칸) = clip(1 − mean_k |배아 색_k − 목표 색_k| / 색 허용 오차, 0, 1)   (색은 -1..1 RGB 세 채널)
        일치도 = Σ_{A_e ∩ A_t} s / |A_e ∪ A_t|      (둘 다 비면 1)
        → 빈 배아는 0, 목표 밖으로 넘친 세포와 목표 안의 빈 칸은 분모만 키우고, 목표 안 세포는 색 유사도만큼만
          분자에 들어간다(기본 허용 오차 1.3 ≈ 서로 다른 기준 색 사이 거리 4/3 → 다른 기준 색이면 0, 회색은 약 0.23).
    과성장 = |A_e − A_t| / |A_t|  (목표 밖 산 세포 수를 목표 크기로 나눔, 2T 에서)
    재생: T 에서 상태를 복제해, 복제본은 무작위 방향의 직선으로 몸의 damage_frac(기본 절반)을 잘라 낸 뒤
          R = regen_time·T 스텝 회복시킨다(develop.grow 의 damage_at=0 / damage_masks).
          재생 일치도 = 그때의 일치도, 회복률 = 재생 일치도 / (자르지 않은 쌍둥이의 같은 시점 T+R 일치도), 최대 1.
          (T 에서 아직 자라는 중인 배아가 R 스텝 더 자라 '회복'한 것처럼 보이지 않게, 같은 시점끼리 비교한다.)
          자르는 방향은 세대마다 하나(공통 난수).

화면
    세계 화면 = 배아 하나 (1 칸 = 1 픽셀, 목표 모양은 흐린 그림자로 뒤에 깔린다).
    - 시간 슬라이더 view_time = -1: '관찰용 배아'(아래)를 보여준다. 세포 하나에서 자라는 모습을 실시간으로 본다.
    - view_time = t ≥ 0: 최고 개체의 성장 기록 t 번째 프레임 (기록은 크고 다시 만들 수 있으므로 상태에서 빼고,
      필요할 때 최고 개체 유전자로 다시 키워 `_v_hist` 에 둔다 — 결정적이라 복원 후에도 같은 그림).
    - 패널: 성장 애니메이션(최고 개체 기록을 `_v_anim` 카운터로 돌려 보여줌, 화면 전용), 신호 물질 히트맵,
      세대별 최고 개체 갤러리, 목표 모양, 적합도·일치도 그래프, 최고 개체 적합도 구성 막대.

관찰용 배아 (지우개 재생)
    진화와 별개로 배아 하나(obs_state, 규칙 obs_w)를 상태에 들고 있으며, 매 스텝 obs_speed 발생 스텝씩 키운다.
    수명(obs_life·T)이 다하면 그때의 최고 개체 유전자로 세포 하나부터 다시 자란다(최신 최고 개체를 계속 보여줌).
    지우개(erase)를 쓰면 '지금 화면에 보이는 배아'(관찰 배아 또는 기록 프레임)를 가져와 칸을 지우고,
    그 상태에서 같은 규칙으로 이어 자라게 한다(편집 모드: 시간 슬라이더와 상관없이 이것을 보여줌,
    max(T, R) 스텝 뒤 보통 순환으로 돌아감). 잘려서 잃은 일치도 중 ev_regen_ratio 이상을 되찾으면 '재생 성공'
    (잃은 일치도가 잘리기 전의 ev_regen_loss 배보다 작으면 판정하지 않는다 — 조금 긁은 것은 재생이 아니다).

빈 목표
    '그린 모양' 목표인데 그림판이 비어 있으면 세대를 진행하지 않고 사건도 판정하지 않는다
    (빈 목표에서는 세포가 없는 배아가 일치도 100% 가 되기 때문).
    '진화 진행'을 끄면 스텝마다 관찰 배아만 자라므로 재생을 빠르게 지켜볼 수 있다(세대는 늘지 않음).

연산 장치
    조정값 compute: 자동(LEAPS_BACKEND 환경 변수, 없으면 CUDA > PyTorch CPU > NumPy) / PyTorch / NumPy.
    4코어 CPU 에서 PyTorch CPU 가 NumPy 보다 기본 크기에서 수 배 빨라 자동의 기본이다(같은 백엔드 안에서는 결정적).

목표 그리기
    'draw'(목표 그리기) 도구로 칠한 칸이 '그린 모양' 목표가 된다(그리기 색 조정값의 색). 'undraw'(목표 지우기)로 지운다.
    그림판은 상태에 들어가므로 되감기에 남지만, 재시작(구조 조정값 적용)하면 비워진다.

합체 A 용 공개 함수: ``make_target``, ``pixel_match``, ``overgrowth``, ``cut_masks``,
그리고 leaps.core.develop 의 ``classify_cells`` / ``cell_type_counts`` / ``channel_cell_types``.
"""
from __future__ import annotations

import math

import numpy as np

from leaps.core.backend import NUMPY, get_backend
from leaps.core.develop import (
    ALIVE_THRESHOLD,
    PALETTE,
    PALETTE_LABELS,
    NCAEngine,
    NCASpec,
    alive_mask,
    cell_activations,
    classify_cells,
    state_to_rgb,
)
from leaps.core.events import Event
from leaps.core.evolve import OpenAIES, SepCMAES
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.params import Param

# ---------------------------------------------------------------------- 목표 모양
TARGETS = ("flag", "circle", "ring", "cross", "drawn")
TARGET_LABELS = ("프랑스 국기", "원", "고리", "십자", "그린 모양")
COLOR_NAMES = tuple(PALETTE)                      # 그림판 값 k(1..) = COLOR_NAMES[k-1]
# 모양의 정의 (조정값이 아니라 목표 자체의 정의)
FLAG_ASPECT = 2.0 / 3.0                           # 국기 세로/가로
FLAG_COLORS = ("blue", "white", "red")            # 왼쪽부터 세 줄무늬 (Wolpert 의 프랑스 국기)
RING_INNER = 0.5                                  # 고리 안쪽 반지름 / 바깥 반지름
CROSS_ARM = 0.3                                   # 십자 팔 반폭 / 팔 길이
SHAPE_COLOR = {"circle": "yellow", "ring": "cyan", "cross": "magenta"}
BACKGROUND = np.array([16, 16, 20], dtype=np.float32)


def make_target(kind: str, height: int, width: int, scale: float = 0.6,
                canvas: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """목표 모양 → (mask [H, W] bool, rgb [3, H, W] float32 (-1..1)). 가운데(씨앗 세포 자리)를 중심으로 만든다.

    kind: "flag" | "circle" | "ring" | "cross" | "drawn".  scale = 모양 크기 / 격자 짧은 변.
    canvas: "drawn" 일 때 그림판 [H, W] int (0 = 빈 칸, k = COLOR_NAMES[k-1] 색).
    """
    H, W = int(height), int(width)
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    dx, dy = xx - cx, yy - cy
    mask = np.zeros((H, W), dtype=bool)
    rgb = np.zeros((3, H, W), dtype=np.float32)
    R = max(1.0, float(scale) * min(H, W) / 2.0)
    if kind == "flag":
        w = int(np.clip(round(float(scale) * W), 3, W))
        h = int(np.clip(round(w * FLAG_ASPECT), 2, H))
        x0, y0 = cx - w // 2, cy - h // 2
        for name, cols in zip(FLAG_COLORS, np.array_split(np.arange(x0, x0 + w), 3)):
            sl = (slice(max(0, y0), max(0, y0 + h)), slice(int(cols[0]), int(cols[-1]) + 1))
            mask[sl] = True
            rgb[(slice(None),) + sl] = np.asarray(PALETTE[name], dtype=np.float32)[:, None, None]
        return mask, rgb
    if kind == "drawn":
        cv = np.zeros((H, W), dtype=np.int64) if canvas is None else np.asarray(canvas, dtype=np.int64)
        mask = cv > 0
        pal = np.asarray([PALETTE[n] for n in COLOR_NAMES], dtype=np.float32)   # [K, 3]
        idx = np.clip(cv - 1, 0, len(COLOR_NAMES) - 1)
        rgb = np.where(mask[None], pal[idx].transpose(2, 0, 1), 0.0).astype(np.float32)
        return mask, rgb
    d2 = dx * dx + dy * dy
    if kind == "circle":
        mask = d2 <= R * R
    elif kind == "ring":
        mask = (d2 <= R * R) & (d2 > (RING_INNER * R) ** 2)
    elif kind == "cross":
        L = int(round(R))
        a = max(1, int(round(CROSS_ARM * L)))
        mask = ((np.abs(dx) <= a) & (np.abs(dy) <= L)) | ((np.abs(dy) <= a) & (np.abs(dx) <= L))
    else:
        raise ValueError(f"알 수 없는 목표 모양: {kind}")
    rgb[:, mask] = np.asarray(PALETTE[SHAPE_COLOR[kind]], dtype=np.float32)[:, None]
    return mask, rgb


# ---------------------------------------------------------------------- 적합도 부품
def pixel_match(states: np.ndarray, t_mask: np.ndarray, t_rgb: np.ndarray, color_tol: float = 1.0) -> np.ndarray:
    """픽셀 일치도 (색 가중 IoU). states [B, C, H, W] 또는 [C, H, W] → [B] 또는 스칼라.

    일치도 = Σ_{산 세포 ∩ 목표} 색 유사도 / |산 세포 ∪ 목표|,  색 유사도 = clip(1 − 평균|색 차| / color_tol, 0, 1).
    둘 다 비었으면 1.
    """
    st = np.asarray(states, dtype=np.float32)
    single = st.ndim == 3
    if single:
        st = st[None]
    alive = st[:, 0] > ALIVE_THRESHOLD
    diff = np.abs(st[:, 1:4] - t_rgb[None]).mean(axis=1)
    sim = np.clip(1.0 - diff / max(float(color_tol), 1e-6), 0.0, 1.0)
    inter = ((alive & t_mask[None]) * sim).sum(axis=(1, 2))
    union = (alive | t_mask[None]).sum(axis=(1, 2))
    m = np.where(union > 0, inter / np.maximum(union, 1), 1.0).astype(np.float64)
    return float(m[0]) if single else m


def overgrowth(states: np.ndarray, t_mask: np.ndarray) -> np.ndarray:
    """과성장 = 목표 밖 산 세포 수 / 목표 칸 수. [B, C, H, W] → [B]."""
    alive = np.asarray(states)[:, 0] > ALIVE_THRESHOLD
    return ((alive & ~t_mask[None]).sum(axis=(1, 2)) / max(1, int(t_mask.sum()))).astype(np.float64)


def cut_masks(states: np.ndarray, frac: float, angle: float) -> np.ndarray:
    """몸 자르기 마스크 [B, H, W] bool. 방향 angle 의 직선으로 각 배아의 산 세포 중 frac 만큼을 잘라 낸다
    (직선 너머의 칸 전부). 산 세포가 없으면 격자 가운데를 지나는 직선의 반쪽."""
    st = np.asarray(states)
    B, _, H, W = st.shape
    yy, xx = np.mgrid[0:H, 0:W]
    proj = (xx - W // 2) * math.cos(angle) + (yy - H // 2) * math.sin(angle)
    alive = st[:, 0] > ALIVE_THRESHOLD
    out = np.zeros((B, H, W), dtype=bool)
    for b in range(B):
        a = alive[b]
        q = float(np.quantile(proj[a], 1.0 - float(frac))) if a.any() else 0.0
        out[b] = proj > q
    return out


def _disk(H: int, W: int, x: int, y: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    return (xx - int(x)) ** 2 + (yy - int(y)) ** 2 <= int(r) ** 2


CHANNEL_NAMES = ("생존", "빨강", "초록", "파랑")


def channel_name(c: int) -> str:
    return CHANNEL_NAMES[c] if c < 4 else f"신호 {c - 3}"


class Embryo(Experiment):
    id = "e3"
    name = "실험 3: 인공 배아 발생"
    description = ("세포 하나에서 시작해 모든 세포가 같은 작은 신경망 규칙만 따르는데도 목표 모양(프랑스 국기 등)이 "
                   "자라고, 다치면 다시 자라는지 진화(sep-CMA-ES / OpenAI-ES)로 찾는다.")
    kind = "generational"
    base_rate = 4.0
    snapshot_every = 5
    params = [
        # 발생
        Param("grid", "격자 크기 (한 변)", 40, 8, 64, 2, live=False, group="발생",
              help="목표가 안 나오면 격자부터 줄인다"),
        Param("T", "성장 시간 T (발생 스텝)", 40, 4, 96, 1, group="발생",
              help="T 에서 모양을 재고, T~2T 동안 유지를 잰다"),
        Param("n_signals", "신호 물질 채널 수", 8, 0, 16, 1, live=False, group="발생"),
        Param("hidden", "규칙 신경망 은닉 크기", 32, 4, 64, 1, live=False, group="발생"),
        Param("update_scale", "상태 변화량 배율", 0.1, 0.01, 1.0, 0.01, live=False, group="발생"),
        Param("fire_rate", "세포 갱신 확률 (1 = 결정적)", 1.0, 0.1, 1.0, 0.05, live=False, group="발생"),
        # 목표
        Param("target", "목표 모양", "flag", choices=TARGETS, choice_labels=TARGET_LABELS, group="목표"),
        Param("target_scale", "목표 크기 (격자 대비)", 0.6, 0.2, 0.95, 0.05, group="목표"),
        Param("draw_color", "그리기 색", "white", choices=COLOR_NAMES,
              choice_labels=tuple(PALETTE_LABELS[n] for n in COLOR_NAMES), group="목표"),
        # 적합도
        Param("w_match", "T 일치도 가중치", 1.0, 0.0, 5.0, 0.1, group="적합도"),
        Param("w_keep", "모양 유지 가중치 (T~2T)", 1.0, 0.0, 5.0, 0.1, group="적합도"),
        Param("keep_samples", "유지 측정 횟수", 4, 1, 16, 1, group="적합도"),
        Param("overgrow", "과성장 벌점", 0.5, 0.0, 5.0, 0.05, group="적합도"),
        Param("color_tol", "색 허용 오차", 1.3, 0.1, 2.0, 0.05, group="적합도",
              help="1.3 ≈ 서로 다른 기준 색 사이 거리(4/3): 틀린 색은 0점, 회색은 부분 점수"),
        Param("regen", "재생 옵션 (T 에서 몸을 잘라 회복을 잰다)", False, group="적합도"),
        Param("w_regen", "재생 가중치", 1.0, 0.0, 5.0, 0.1, group="적합도"),
        Param("regen_time", "회복 시간 (T 의 배수)", 1.0, 0.25, 2.0, 0.05, group="적합도"),
        Param("damage_frac", "자르는 비율", 0.5, 0.1, 0.9, 0.05, group="적합도"),
        # 진화
        Param("es", "진화 방식", "sepcma", choices=("sepcma", "openai"),
              choice_labels=("sep-CMA-ES", "OpenAI-ES"), live=False, group="진화"),
        Param("popsize", "ES 개체 수", 64, 4, 256, 2, live=False, group="진화"),
        Param("sigma0", "초기 탐색 폭 σ₀", 0.1, 0.005, 1.0, 0.005, live=False, group="진화", log=True),
        Param("cma_lr", "CMA 평균 학습률 c_m", 1.0, 0.1, 2.0, 0.05, group="진화"),
        Param("oai_lr", "OpenAI-ES 학습률", 0.03, 0.001, 0.3, 0.001, group="진화", log=True),
        Param("mutation", "돌연변이 세기 (ES 탐색 폭 배율)", 1.0, 0.0, 3.0, 0.05, group="진화"),
        Param("evolve", "진화 진행 (끄면 관찰 배아만 자란다)", True, group="진화"),
        # 화면
        Param("view_time", "시간 슬라이더 (-1 = 관찰 배아 자동)", -1, -1, 192, 1, group="화면",
              help="0 이상이면 최고 개체 성장 기록의 그 시점"),
        Param("heat_channel", "히트맵 채널 (0 생존, 1~3 색, 4~ 신호)", 4, 0, 19, 1, group="화면"),
        Param("ghost", "목표 그림자 밝기", 0.25, 0.0, 1.0, 0.05, group="화면"),
        Param("gallery_every", "갤러리 간격 (세대)", 5, 1, 100, 1, group="화면"),
        Param("gallery_size", "갤러리 칸 수", 12, 2, 40, 1, group="화면"),
        Param("anim_cycle", "성장 애니메이션 한 바퀴 (패널 갱신 수)", 24, 2, 400, 1, group="화면",
              help="패널은 상태가 바뀔 때 갱신되므로, 한 번 갱신에 기록 몇 프레임씩 건너뛸지 정한다"),
        # 관찰 배아
        Param("obs_speed", "관찰 배아 속도 (스텝당 발생 스텝)", 4, 1, 32, 1, group="관찰 배아"),
        Param("obs_life", "관찰 배아 수명 (T 의 배수)", 2.0, 1.0, 4.0, 0.25, group="관찰 배아"),
        # 사건
        Param("ev_match1", "사건: 일치도 기준 ①", 0.5, 0.0, 1.0, 0.01, group="사건"),
        Param("ev_match2", "사건: 일치도 기준 ②", 0.9, 0.0, 1.0, 0.01, group="사건"),
        Param("ev_regen_ratio", "사건: 재생 성공 회복률", 0.8, 0.0, 1.0, 0.01, group="사건",
              help="최고 개체: 잘린 뒤 회복한 일치도 / 자르지 않은 쌍둥이 일치도. 지우개: 잃은 일치도 중 되찾은 비율"),
        Param("ev_regen_min", "사건: 재생 판정 최소 일치도", 0.5, 0.0, 1.0, 0.01, group="사건",
              help="잘리기 전 일치도가 이보다 낮으면 재생으로 치지 않는다"),
        Param("ev_regen_loss", "사건: 지우개 재생 판정 최소 손실", 0.05, 0.0, 1.0, 0.01, group="사건",
              help="지우개로 잃은 일치도가 잘리기 전 일치도의 이 비율보다 작으면 재생으로 판정하지 않는다"),
        # 장치
        Param("compute", "연산 장치", "auto", choices=("auto", "torch", "numpy"),
              choice_labels=("자동 (GPU > CPU)", "PyTorch (GPU 있으면 GPU)", "NumPy (CPU)"), live=False,
              group="장치", help="자동 = LEAPS_BACKEND 환경 변수, 없으면 CUDA > PyTorch CPU > NumPy"),
    ]
    presets = {
        # 기본: 명세의 40×40 은 CPU 5분 안에 T 시점 일치도가 0.3 정도라(모양은 T~2T 에 0.65 로 나옴),
        # 명세대로 '격자부터 줄여' 32×32 로 둔다 (측정: 4코어·부하 있음, 0.41초/세대, 50% 돌파 164초, 5분에 0.58).
        "default": {"grid": 32, "T": 32},
        "spec40": {},                                         # 명세 그대로 (40×40, T 40, 신호 8, 은닉 32, 개체 64)
        # 격자를 줄이면 세대가 빨라 몇십 초 안에 모양이 보인다 (측정: 16×16 국기 800세대·29초에 90% 돌파)
        "quick": {"grid": 16, "T": 16, "hidden": 16, "popsize": 32},
        "test": {"grid": 16, "T": 12, "n_signals": 4, "hidden": 8, "popsize": 12, "regen": True,
                 "regen_time": 1.0, "ev_match1": 0.04, "ev_match2": 0.08, "ev_regen_ratio": 0.3,
                 "ev_regen_min": 0.02, "gallery_every": 2, "obs_speed": 3},
        "flag": {"_base": "default", "target": "flag"},
        "circle": {"_base": "default", "target": "circle"},
        "ring": {"_base": "default", "target": "ring"},
        "cross": {"_base": "default", "target": "cross"},
        "draw": {"_base": "default", "target": "drawn"},
        "regen": {"_base": "quick", "target": "circle", "regen": True},
        "small": {"grid": 24, "T": 24, "hidden": 24, "popsize": 48},   # 측정: 24×24 국기 300초에 0.99
    }
    panels = [
        PanelSpec("fit", "적합도 (최고 · 세대 최고 · 평균)", "line",
                  series=("best_fitness", "gen_best_fitness", "mean_fitness"),
                  labels=("최고 개체", "세대 최고", "개체군 평균"), x="generation"),
        PanelSpec("match", "목표 일치도", "line",
                  series=("best_match", "mean_match", "best_keep", "best_regen", "best_recovery"),
                  labels=("최고 (T)", "평균 (T)", "최고 유지 (T~2T)", "최고 재생 일치도", "최고 회복률"),
                  x="generation", ylim=(0.0, 1.0), vlines=("match_half", "match_high", "first_regen")),
        PanelSpec("sigma", "ES 탐색 폭 σ (돌연변이 배율 포함)", "line", series=("sigma",), labels=("σ",),
                  x="generation", log_y=True),
        PanelSpec("anim", "성장 애니메이션 (최고 개체, 세포 하나부터)", "image", source="anim"),
        PanelSpec("signal", "상태 채널 히트맵 (화면의 배아)", "heatmap", source="signal"),
        PanelSpec("gallery", "세대별 최고 개체 (T 시점)", "gallery", source="gallery"),
        PanelSpec("target", "목표 모양", "image", source="target"),
        PanelSpec("parts", "최고 개체 적합도 구성", "bars", source="parts"),
    ]
    tools = ("erase", "draw", "undraw")
    tool_labels = {"erase": "지우개 (배아 자르기)", "draw": "목표 그리기", "undraw": "목표 지우기"}
    event_kinds = {
        "match_half": "목표 일치도가 기준 ①(기본 50%)을 넘음",
        "match_high": "목표 일치도가 기준 ②(기본 90%)을 넘음",
        "first_regen": "첫 재생 성공 (잘린 몸이 다시 자람)",
    }
    _transient = frozenset({"_engine"})

    # ------------------------------------------------------------------ 만들기
    def setup(self) -> None:
        c = self.config
        g = int(c["grid"])
        self.spec = NCASpec(height=g, width=g, n_channels=4 + int(c["n_signals"]), hidden=int(c["hidden"]),
                            update_scale=float(c["update_scale"]), fire_rate=float(c["fire_rate"]))
        self._engine = None
        n = self.spec.n_weights
        x0 = np.zeros(n)
        if c["es"] == "openai":
            self.es = OpenAIES(x0, sigma=c["sigma0"], lr=c["oai_lr"], popsize=c["popsize"])
        else:
            self.es = SepCMAES(x0, c["sigma0"], popsize=c["popsize"])
        self.canvas = np.zeros((g, g), dtype=np.int8)
        self._rebuild_target()
        # 최고 개체
        self.champ_w: np.ndarray | None = None
        self.champ: dict | None = None            # 적합도 구성 (fitness, match, keep, over, regen, recovery, cells)
        self.champ_gen = 0
        self.champ_img: np.ndarray | None = None  # T 시점 그림
        self.champ_seed = 0                       # 기록 다시 키울 때 쓰는 씨앗 (fire_rate < 1 일 때)
        self.champ_history: list[int] = []        # 최고 개체가 바뀐 세대들
        # 기록
        self.gallery: list[tuple[int, np.ndarray, float]] = []
        self.gallery_mult = 1
        self.gen_done = False
        self.last: dict[str, float] = {}
        # 관찰용 배아
        self.obs_w: np.ndarray | None = None
        self.obs_state = self._seed()
        self.obs_age = 0
        self.obs_edited = False
        self.obs_cut_age = 0
        self.obs_pre_match = 0.0
        self.obs_post_match = 0.0
        self.obs_regen_ok = False

    @property
    def engine(self) -> NCAEngine:
        if getattr(self, "_engine", None) is None:
            mode = self.config["compute"]
            if mode == "numpy":
                be = NUMPY
            elif mode == "torch":
                be = get_backend("cuda")       # CUDA 가 없으면 PyTorch CPU (torch 가 없으면 NumPy)
            else:
                be = self.backend              # LEAPS_BACKEND → CUDA > PyTorch CPU > NumPy
            self._v_backend = be               # 화면의 '연산 장치' 표시가 실제 장치를 보이게
            self._engine = NCAEngine(self.spec, be)
        return self._engine

    def _seed(self) -> np.ndarray:
        return NCAEngine(self.spec).seed_state(1)[0]

    def _rebuild_target(self) -> None:
        c = self.config
        self.t_mask, self.t_rgb = make_target(c["target"], self.spec.height, self.spec.width,
                                              c["target_scale"], self.canvas)

    def on_param_change(self, name, value) -> None:
        if name in ("target", "target_scale"):
            self._rebuild_target()

    # ------------------------------------------------------------------ 적합도
    def target_ok(self) -> bool:
        """목표가 비어 있지 않은가 (빈 '그린 모양' 목표에서는 진화·사건 판정을 멈춘다)."""
        return bool(self.t_mask.any())

    def _match(self, states) -> np.ndarray:
        return pixel_match(states, self.t_mask, self.t_rgb, self.config["color_tol"])

    def _evaluate(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """배아 B 개를 세포 하나부터 키워 적합도와 구성 요소를 잰다 (맨 위 docstring 의 정의)."""
        c = self.config
        eng = self.engine
        B = len(X)
        T = int(c["T"])
        K = int(c["keep_samples"])
        keep_t = sorted({max(1, int(round(k * T / K))) for k in range(1, K + 1)})   # T 이후 상대 시점, 끝 = T
        g1 = eng.grow(X, T, rng=self.rng)
        sT = g1["final"]
        m_T = self._match(sT)
        regen = np.zeros(B)
        intact = np.zeros(B)
        if c["regen"]:
            R = max(1, int(round(c["regen_time"] * T)))
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            dm = np.concatenate([np.zeros((B,) + sT.shape[2:], dtype=bool), cut_masks(sT, c["damage_frac"], angle)])
            g2 = eng.grow(np.concatenate([X, X]), max(T, R), state=np.concatenate([sT, sT]),
                          capture=tuple(sorted(set(keep_t) | {R})), damage_at=0, damage_masks=dm, rng=self.rng)
            keep_states = [g2["capture"][t][:B] for t in keep_t]
            regen = self._match(g2["capture"][R][B:])
            intact = self._match(g2["capture"][R][:B])      # 자르지 않은 쌍둥이의 같은 시점 일치도
        else:
            g2 = eng.grow(X, T, state=sT, capture=tuple(keep_t), rng=self.rng)
            keep_states = [g2["capture"][t] for t in keep_t]
        keep = np.mean([self._match(s) for s in keep_states], axis=0)
        over = overgrowth(keep_states[-1], self.t_mask)
        fit = c["w_match"] * m_T + c["w_keep"] * keep - c["overgrow"] * over
        if c["regen"]:
            fit = fit + c["w_regen"] * regen
        recovery = np.where(intact > 1e-9, np.minimum(regen / np.maximum(intact, 1e-9), 1.0), 0.0) if c["regen"] \
            else np.zeros(B)
        return {"fitness": fit.astype(np.float64), "match": m_T, "keep": keep, "over": over, "regen": regen,
                "recovery": recovery, "cells": alive_mask(sT).sum(axis=(1, 2)).astype(np.float64), "state_T": sT}

    # ------------------------------------------------------------------ 진행
    def advance(self) -> None:
        self.gen_done = False
        if self.config["evolve"] and self.target_ok():
            self._generation()
            self.gen_done = True
        self._advance_obs()

    def _generation(self) -> None:
        c = self.config
        es = self.es
        if isinstance(es, OpenAIES):
            es.lr = float(c["oai_lr"])
        Xraw = es.ask(self.rng)
        mean = es.mean.astype(np.float32)
        Xev = (mean + np.float32(c["mutation"]) * (Xraw - mean)).astype(np.float32)
        lam = len(Xev)
        batch = Xev if self.champ_w is None else np.concatenate([Xev, self.champ_w[None]])
        ev = self._evaluate(batch)
        fit = ev["fitness"]
        old_mean = es.mean.copy()
        # 정보가 없는 세대(탐색 폭 0 이거나 적합도가 모두 같음)에는 ES 를 갱신하지 않는다
        # (동점 순서만으로 평균이 무작위로 걷는 것을 막는다)
        if float(c["mutation"]) > 0 and np.ptp(fit[:lam]) > 0:
            es.tell(Xraw, fit[:lam])
            if isinstance(es, SepCMAES):
                es.mean = old_mean + float(c["cma_lr"]) * (es.mean - old_mean)
        if isinstance(es, SepCMAES):
            es._z = None          # 다음 ask 가 다시 뽑는다 (상태를 가볍게)
        else:
            es._eps = None
        self.generation += 1
        i = int(np.argmax(fit[:lam]))
        parts = ("fitness", "match", "keep", "over", "regen", "recovery", "cells")
        if self.champ_w is None or fit[i] > fit[lam]:
            if self.champ_w is not None:
                self.champ_history.append(self.champ_gen)
            self.champ_w = Xev[i].copy()
            self.champ_gen = self.generation
            self.champ_seed = int(self.rng.integers(0, 2 ** 31 - 1))
            j = i
        else:
            j = lam
        self.champ = {k: float(ev[k][j]) for k in parts}
        self.champ_img = state_to_rgb(ev["state_T"][j])
        sig = es.sigma * float(c["mutation"])
        if isinstance(es, SepCMAES):
            sig *= float(np.sqrt(es.C).mean())
        self.last = {
            "best_fitness": self.champ["fitness"], "gen_best_fitness": float(fit[i]),
            "mean_fitness": float(np.mean(fit[:lam])),
            "best_match": self.champ["match"], "mean_match": float(np.mean(ev["match"][:lam])),
            "best_keep": self.champ["keep"], "best_regen": self.champ["regen"],
            "best_recovery": self.champ["recovery"], "sigma": float(sig), "cells": self.champ["cells"],
        }
        self._gallery_add(ev["state_T"][i], float(ev["match"][i]))

    def _gallery_add(self, state: np.ndarray, match: float) -> None:
        c = self.config
        g = self.generation
        stride = int(c["gallery_every"]) * self.gallery_mult
        if g != 1 and g % stride:
            return
        self.gallery.append((g, self._compose(state), match))
        while len(self.gallery) > int(c["gallery_size"]):
            self.gallery = self.gallery[::2]
            self.gallery_mult *= 2

    def _obs_restart(self) -> None:
        self.obs_w = None if self.champ_w is None else self.champ_w.copy()
        self.obs_state = self._seed()
        self.obs_age = 0
        self.obs_edited = False

    def _advance_obs(self) -> None:
        c = self.config
        T = int(c["T"])
        if self.obs_w is None:
            if self.champ_w is not None:
                self._obs_restart()
            return
        k = int(c["obs_speed"])
        out = self.engine.grow(self.obs_w[None], k, state=self.obs_state[None], rng=self.rng)
        self.obs_state = out["final"][0]
        self.obs_age += k
        if self.obs_edited:
            pre, post = self.obs_pre_match, self.obs_post_match
            lost = pre - post
            if (self.target_ok() and pre >= c["ev_regen_min"] and lost > 0 and lost >= c["ev_regen_loss"] * pre
                    and float(self._match(self.obs_state)) - post >= c["ev_regen_ratio"] * lost):
                self.obs_regen_ok = True
            R = max(1, int(round(c["regen_time"] * T)))
            if self.obs_age >= self.obs_cut_age + max(T, R):
                self._obs_restart()
        elif self.obs_age >= int(round(c["obs_life"] * T)):
            self._obs_restart()

    # ------------------------------------------------------------------ 보기
    def _history(self) -> list[np.ndarray] | None:
        """최고 개체의 성장 기록 (0..2T 프레임). 크고 다시 만들 수 있어 상태에서 빼고 `_v_hist` 에 둔다."""
        if self.champ_w is None:
            return None
        T = int(self.config["T"])
        key = (hash(self.champ_w.tobytes()), T, self.champ_seed)
        cache = getattr(self, "_v_hist", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        out = self.engine.grow(self.champ_w[None], 2 * T, record_every=1,
                               rng=np.random.default_rng(self.champ_seed))
        frames = [h[0] for h in out["history"]]
        self._v_hist = (key, frames)
        return frames

    def _display(self) -> tuple[np.ndarray, str, int]:
        """지금 화면에 보이는 배아 (상태 [C, H, W], 설명, 나이)."""
        vt = int(self.config["view_time"])
        if vt < 0 or self.obs_edited:
            what = "관찰 배아 (잘린 뒤 이어 자라는 중)" if self.obs_edited else "관찰 배아"
            return self.obs_state, what, self.obs_age
        frames = self._history()
        if frames is None:
            return self.obs_state, "관찰 배아", self.obs_age
        t = min(vt, len(frames) - 1)
        return frames[t], f"최고 개체 성장 기록 t={t}", t

    def _compose(self, state: np.ndarray) -> np.ndarray:
        """배아 그림 + 목표 그림자."""
        a = float(self.config["ghost"])
        tcol = (self.t_rgb.transpose(1, 2, 0) + 1.0) * 127.5
        bg = np.broadcast_to(BACKGROUND, tcol.shape)
        base = np.where(self.t_mask[..., None], bg * (1 - a) + tcol * a, bg)
        img = base.astype(np.uint8)
        alive = alive_mask(state)
        img[alive] = state_to_rgb(state)[alive]
        return img

    def render(self) -> np.ndarray:
        return self._compose(self._display()[0])

    def metrics(self) -> dict[str, float]:
        return dict(self.last) if self.gen_done else {}

    def panel_data(self) -> dict:
        c = self.config
        st, what, age = self._display()
        ch = int(min(c["heat_channel"], self.spec.n_channels - 1))
        out = {
            "signal": {"data": np.asarray(st[ch], dtype=np.float32), "rows": None, "cols": None,
                       "levels": (0.0, 1.0) if ch == 0 else (-1.0, 1.0),
                       "xlabel": f"x — 채널 {ch} ({channel_name(ch)}), {what}", "ylabel": "y"},
            "gallery": {"images": [im for _, im, _ in self.gallery],
                        "captions": [f"세대 {g} · {m:.0%}" for g, _, m in self.gallery]},
            "target": {"image": make_target_image(self.t_mask, self.t_rgb),
                       "caption": f"{self.param('target').choice_label(c['target'])} ({int(self.t_mask.sum())}칸)"},
        }
        frames = self._history()
        if frames:
            k = getattr(self, "_v_anim", 0)
            self._v_anim = k + 1                     # 화면 전용 애니메이션 카운터
            stride = max(1, int(math.ceil(len(frames) / max(1, int(c["anim_cycle"])))))
            t = (k * stride) % len(frames)
            out["anim"] = {"image": self._compose(frames[t]),
                           "caption": f"최고 개체 (세대 {self.champ_gen}) · t = {t}/{len(frames) - 1}"}
        else:
            out["anim"] = {"image": self._compose(self.obs_state), "caption": "아직 진화 전 (세포 하나)"}
        ch_ = self.champ or {}
        out["parts"] = {"labels": ["T 일치도", "유지 (T~2T)", "과성장", "재생 일치도", "회복률"],
                        "values": [float(ch_.get(k, 0.0)) for k in ("match", "keep", "over", "regen", "recovery")]}
        return out

    def detect_events(self) -> list[Event]:
        c = self.config
        out = []
        ch = self.champ
        if ch is not None and self.gen_done and self.target_ok():
            e = self.latch.once("match_half", ch["match"] >= c["ev_match1"],
                                f"목표 일치도 {c['ev_match1']:.0%} 돌파 (최고 개체 {ch['match']:.0%})")
            if e:
                out.append(e)
            e = self.latch.once("match_high", ch["match"] >= c["ev_match2"],
                                f"목표 일치도 {c['ev_match2']:.0%} 돌파 (최고 개체 {ch['match']:.0%})")
            if e:
                out.append(e)
            ok = c["regen"] and ch["match"] >= c["ev_regen_min"] and ch["recovery"] >= c["ev_regen_ratio"]
            e = self.latch.once("first_regen", bool(ok),
                                f"첫 재생 성공: 몸의 {c['damage_frac']:.0%} 를 잘라도 {ch['recovery']:.0%} 회복")
            if e:
                out.append(e)
        if self.obs_regen_ok:
            self.obs_regen_ok = False
            e = self.latch.once("first_regen", True, "첫 재생 성공: 지우개로 자른 관찰 배아가 다시 자랐다")
            if e:
                out.append(e)
        return out

    # ------------------------------------------------------------------ 들여다보기
    def inspect(self, x: int, y: int) -> Inspection | None:
        H, W = self.spec.height, self.spec.width
        if not (0 <= x < W and 0 <= y < H):
            return None
        st, what, age = self._display()
        use_obs = (int(self.config["view_time"]) < 0 or self.obs_edited) and self.obs_w is not None
        w = self.obs_w if use_obs else self.champ_w
        if w is None:
            w = self.es.mean.astype(np.float32)
        s = self.spec
        C, h = s.n_channels, s.hidden
        W1 = w[:(4 * C + 1) * h].reshape(4 * C + 1, h)
        W2 = w[(4 * C + 1) * h:].reshape(h, C)
        act = cell_activations(s, w, st, x, y)
        alive = bool(st[0, y, x] > ALIVE_THRESHOLD)
        kind = int(classify_cells(st)[y, x])
        ch = self.champ or {}
        genome = {
            "세포 상태 채널 (0 생존 · 1~3 색 · 4~ 신호)": st[:, y, x].astype(np.float32).copy(),
            "W1 자기 상태 → 은닉 (입력 채널별 크기)": np.linalg.norm(W1[0:C], axis=1),
            "W1 소벨 x 기울기 (채널별)": np.linalg.norm(W1[C:2 * C], axis=1),
            "W1 소벨 y 기울기 (채널별)": np.linalg.norm(W1[2 * C:3 * C], axis=1),
            "W1 이웃 평균 (채널별)": np.linalg.norm(W1[3 * C:4 * C], axis=1),
            "W1 편향 (은닉별)": W1[4 * C].copy(),
            "W2 은닉 → 변화량 (출력 채널별 크기)": np.linalg.norm(W2, axis=0),
            "유전자 원값 (앞 64개)": w[:64].copy(),
        }
        info = {
            "보는 배아": what,
            "위치": (int(x), int(y)),
            "살아 있음": alive,
            "세포 종류(가장 가까운 색)": PALETTE_LABELS[COLOR_NAMES[kind]] if kind >= 0 else "빈 칸",
            "최고 개체가 나온 세대": int(self.champ_gen),
            "적합도": round(ch.get("fitness", float("nan")), 4),
            "일치도(T)": round(ch.get("match", float("nan")), 4),
            "유지(T~2T)": round(ch.get("keep", float("nan")), 4),
            "과성장": round(ch.get("over", float("nan")), 4),
            "재생 일치도": round(ch.get("regen", float("nan")), 4),
            "유전자 수": int(s.n_weights),
            "연산 장치": self.engine.backend.describe(),
        }
        return Inspection(
            id=int(y * W + x), title=f"세포 ({x}, {y})" + ("" if alive else " — 빈 칸"),
            pos=(int(x), int(y)), age=float(age), energy=None, genome=genome,
            brain={"입력 특징 (자기 C · 소벨x C · 소벨y C · 이웃 평균 C)": act["features"].reshape(-1),
                   "은닉층 활성 (ReLU)": act["hidden"], "출력: 상태 변화량": act["delta"]},
            lineage=list(reversed(self.champ_history)), info=info,
            image=None if self.champ_img is None else self.champ_img.copy(),
        )

    def inspect_id(self, ent_id) -> Inspection | None:
        W = self.spec.width
        i = int(ent_id)
        return self.inspect(i % W, i // W)

    def locate(self, ent_id):
        W = self.spec.width
        i = int(ent_id)
        if not 0 <= i < W * self.spec.height:
            return None
        return (i % W, i // W)

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        H, W = self.spec.height, self.spec.width
        disk = _disk(H, W, x, y, max(0, int(radius)))
        if not disk.any():
            return None
        if tool == "erase":
            st, what, age = self._display()
            n = int((alive_mask(st) & disk).sum())
            if n == 0:
                return None
            if not self.obs_edited:
                self.obs_pre_match = float(self._match(st))
            if not what.startswith("관찰"):
                self.obs_w = None if self.champ_w is None else self.champ_w.copy()
            elif self.obs_w is None and self.champ_w is not None:
                self.obs_w = self.champ_w.copy()
            st = st.copy()
            st[:, disk] = 0.0
            self.obs_post_match = float(self._match(st))
            self.obs_state = st
            self.obs_age = int(age)
            self.obs_cut_age = int(age)
            self.obs_edited = True
            return f"지우개: 배아 {n}칸 잘라냄 — 관찰 배아가 이 상태에서 이어 자란다"
        if tool in ("draw", "undraw"):
            if tool == "draw":
                k = int(disk.sum())
                self.canvas[disk] = COLOR_NAMES.index(self.config["draw_color"]) + 1
                msg = f"목표 그리기: {k}칸 ({PALETTE_LABELS[self.config['draw_color']]})"
            else:
                k = int((self.canvas[disk] > 0).sum())
                if k == 0:
                    return None
                self.canvas[disk] = 0
                msg = f"목표 지우기: {k}칸"
            if self.config["target"] == "drawn":
                self._rebuild_target()
            else:
                msg += " (목표 모양을 '그린 모양'으로 바꾸면 목표가 된다)"
            return msg
        return None

    # ------------------------------------------------------------------ 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        def frac_ok(runs, pred) -> tuple[int, int]:
            good = sum(1 for r in runs if not r.error and pred(r))
            return good, len(runs)

        def flag_check(res):
            g, n = frac_ok(res["국기"], lambda r: r.last("best_match", 0) >= 0.9 and r.last("best_keep", 0) >= 0.9)
            return g >= math.ceil(0.8 * n), f"일치도·유지 90% 이상 {g}/{n}"

        def regen_check(res):
            g, n = frac_ok(res["재생"], lambda r: r.last("best_recovery", 0) >= 0.8 and r.last("best_match", 0) >= 0.5)
            return g >= math.ceil(0.8 * n), f"절반 잘라도 80% 이상 회복 {g}/{n}"

        def rough_check(res):
            def best(r):
                v = r.series.get("best_match")
                return float(np.nanmax(v)) if v is not None and len(v) else 0.0
            g, n = frac_ok(res["기본"], lambda r: best(r) >= 0.5)
            return g >= math.ceil(0.8 * n), f"5분 안에 일치도 50% 이상 {g}/{n}"

        return [
            Target("flag90", "프랑스 국기를 세포 하나에서 픽셀 일치도 90% 이상으로 키우고 2T 까지 유지한다",
                   flag_check, conditions={"국기": {"target": "flag"}}, preset="quick", seeds=3, generations=2000),
            Target("regen80", "재생 옵션으로 진화시킨 개체는 몸의 절반을 지워도 80% 이상 회복한다",
                   regen_check, conditions={"재생": {"regen": True}}, preset="regen", seeds=3, generations=3000),
            Target("rough5min", "기본 프리셋에서 대략적인 모양(일치도 50%)이 5분 안에 보인다",
                   rough_check, conditions={"기본": {}}, preset="default", seeds=3, max_seconds=300),
        ]


def make_target_image(t_mask: np.ndarray, t_rgb: np.ndarray) -> np.ndarray:
    """목표 모양 그림 [H, W, 3] uint8."""
    img = np.empty(t_mask.shape + (3,), dtype=np.uint8)
    img[...] = BACKGROUND.astype(np.uint8)
    img[t_mask] = ((t_rgb.transpose(1, 2, 0)[t_mask] + 1.0) * 127.5).astype(np.uint8)
    return img
