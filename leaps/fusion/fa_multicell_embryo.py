"""합체 A: 다세포 + 배아.

군체가 단순 부착 대신 **발생 규칙**으로 자란다. 배아 실험의 세포 종류가 다세포 실험의 생식 세포·체세포 기능에 대응한다.
질문: 포식 압력 아래에서 발생 규칙이 더 나은 몸 구조(예: 방어 세포를 바깥에 배치)를 만드는가?

합체 방식 (코어를 고치지 않고 유전자 구간을 이어 붙인다)
    유전자 = 실험 2 세포 유전자(attach, germ_bias, germ_w, public, split) + 발생 규칙 가중치 구간 ``dev_w``
    (core.develop 의 NCA — 실험 3 과 같은 엔진, 작은 격자).

몸 설계도
    새 개체(떨어진 딸세포·직접 놓은 덩어리)가 생기면, 창시 세포의 ``dev_w`` 로 S×S 격자에서 세포 하나부터
    ``dev_steps`` 스텝 NCA 를 돌린다. 끝 상태의 생존 마스크 = 몸 모양, 색 채널(R)이 문턱보다 크면 체세포, 아니면 생식 세포.
    → 덩어리마다 설계도(``k_plan`` [S, S]: 0 빈칸 / 1 체세포 / 2 생식 세포)와 원점(``k_bx``, ``k_by``)을 들고 다닌다.

자라기 (``daughter_placement`` 덮어쓰기)
    생식 세포가 분열하면 딸세포는 설계도 안의 빈 칸(부모 4-이웃 우선, 없으면 덩어리 둘레)에만 붙는다.
    설계도가 다 차면(붙을 칸이 없으면) 딸세포는 떨어져 나가 새 개체가 된다(번식). 설계도가 세포 하나뿐이면 단세포 생활.
    쪼개진 조각은 부모의 설계도를 물려받아 빈 곳을 다시 채운다(재생).

세포 종류 (``assign_cell_types`` 덮어쓰기): 세포 자리의 설계도 값. 설계도 밖 세포는 생식 세포.

방어 (``clump_traits`` 덮어쓰기, '방어는 바깥 체세포만 셈' 을 켜면)
    포식 회피 = 효과 크기 × 방어 비중 × (바깥 세포 중 체세포 비율). 그래서 체세포를 바깥에 두는 몸 구조가 유리하다.
    두 모드(발생 규칙 / 단순 부착)에 똑같이 적용해 비교가 공정하다.

포식 한계 K (실험 2 기본 4 → 합체 A 기본 12)
    포식자는 명세대로 크기 K 이하 덩어리만 삼킨다. 안쪽 세포(같은 덩어리 4-이웃이 4개)는 자기를 포함해 세포가
    5개 이상(십자 모양)이어야 생기므로, K ≤ 4 면 삼켜질 수 있는 덩어리는 모든 세포가 바깥이고 '바깥 체세포 비율'
    이 '전체 체세포 비율'과 늘 같다 → 방어 규칙을 켜든 끄든 포식 회피가 똑같아 체세포 배치에 선택이 걸릴 수 없다.
    K ≥ 5 여야 먹힐 수 있는 덩어리 안에서 배치가 방어를 바꾼다. 기본 12 는 3×3(안쪽 1)·3×4(안쪽 2) 같은 작은
    몸을 모두 포함해, 세포 하나에서 K 를 넘을 때까지 자라는 동안(어린 몸) 체세포를 바깥에 둔 설계도가 덜 먹힌다.
    그래서 ``pred_k`` 조정값의 기본값만 바꾸고 포식 규칙(크기 K 이하만 삼킴)은 실험 2 그대로 둔다.

비교: 조정값 '자라는 방식'(재시작)을 '단순 부착(대조)' 으로 두면 실험 2 와 같은 부착·로지스틱 분화 규칙으로 돈다.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from leaps.core.backend import NUMPY
from leaps.core.develop import ALIVE, NCAEngine, NCASpec
from leaps.core.events import Event
from leaps.core.experiment import Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec
from leaps.core.params import Param
from leaps.core.world import DIRS4
from leaps.experiments.e2_multicell import GERM, SOMA, Multicell

PLAN_EMPTY, PLAN_SOMA, PLAN_GERM = 0, 1, 2
TYPE_CHANNEL = 1          # 세포 종류를 읽는 NCA 채널 (보이는 색 R)
GALLERY_N = 6             # 흔한 몸 설계도 갤러리 칸 수
PLAN_IMAGE_PX = 96        # 설계도 그림 대략 크기


def _base_params() -> list[Param]:
    """실험 2 조정값 그대로, 포식 한계 K 의 기본값만 합체 A 에 맞게 바꾼다 (근거: 모듈 설명 '포식 한계 K')."""
    return [dataclasses.replace(
        p, default=12,
        help=("합체 A 기본 12 (실험 2 는 4). 안쪽 세포는 세포 5개 이상부터 생기므로 K ≤ 4 면 먹히는 덩어리는 "
              "모두 바깥 세포뿐이라 '방어는 바깥 체세포만 셈' 이 포식 회피를 바꾸지 못한다"))
        if p.name == "pred_k" else p for p in Multicell.params]


class MulticellEmbryo(Multicell):
    id = "fa"
    name = "합체 A: 다세포 + 배아"
    description = ("군체가 단순 부착 대신 발생 규칙(NCA)으로 자란다. 배아의 세포 종류가 생식 세포·체세포에 대응한다. "
                   "포식 압력 아래에서 발생 규칙이 방어 세포를 바깥에 두는 몸 구조를 만드는지 본다.")

    params = _base_params() + [
        Param("dev_mode", "자라는 방식", "dev", choices=("dev", "attach"),
              choice_labels=("발생 규칙 (NCA 설계도)", "단순 부착 (대조, 실험 2)"), live=False, group="발생",
              help="단순 부착이면 실험 2 와 같은 부착 확률·로지스틱 분화 규칙으로 자란다"),
        Param("dev_size", "설계도 격자 크기", 9, 3, 15, 1, live=False, group="발생",
              help="몸 설계도를 그리는 NCA 격자 한 변 (몸 최대 크기 = 이 값²)"),
        Param("dev_channels", "발생 상태 채널 수", 6, 4, 12, 1, live=False, group="발생",
              help="생존 1 + 색 3 + 신호 물질 (채널 수 - 4)"),
        Param("dev_hidden", "발생 신경망 은닉 크기", 8, 1, 32, 1, live=False, group="발생"),
        Param("dev_steps", "발생 스텝 수", 12, 1, 40, 1, group="발생",
              help="설계도를 그릴 때 NCA 를 돌리는 스텝 수 (새로 생기는 개체부터 적용)"),
        Param("dev_update", "발생 변화량 배율", 0.15, 0.01, 1.0, 0.01, group="발생",
              help="NCA 한 스텝 상태 변화량 배율 (새로 생기는 개체부터 적용)"),
        Param("dev_soma_threshold", "체세포 판정 문턱 (R 채널)", 0.0, -1.0, 1.0, 0.05, group="발생",
              help="설계도 세포의 R 채널이 이 값보다 크면 체세포"),
        Param("dev_init_std", "처음 발생 가중치 흩어짐", 0.15, 0.0, 2.0, 0.01, live=False, group="발생",
              help="작으면 처음 개체 대부분이 단세포 설계도"),
        Param("mut_dev", "발생 규칙 돌연변이 배수", 1.0, 0.0, 10.0, 0.1, group="진화"),
        Param("defense_outside", "방어는 바깥 체세포만 셈", True, group="공통",
              help="켜면 포식 회피 = 효과 × 방어 비중 × 바깥 세포 중 체세포 비율 (끄면 실험 2 처럼 전체 체세포 비율)"),
        Param("ev_plan_cells", "사건: 몸 완성 기준 설계도 세포 수", 6, 2, 225, 1, group="사건"),
        Param("ev_plan_fill", "사건: 몸 완성 기준 채움 비율", 1.0, 0.1, 1.0, 0.05, group="사건"),
        Param("ev_outside", "사건: 바깥 체세포 지수 기준", 0.3, -1.0, 1.0, 0.05, group="사건",
              help="지수 = P(체세포 | 바깥) − P(체세포 | 안쪽), 군체 세포 전체에서"),
        Param("ev_outside_min", "사건: 바깥 체세포 지수 최소 안쪽 세포 수", 30, 1, 5000, 1, group="사건"),
    ]

    presets = {
        "default": {"predation": True, "max_split": 256},
        # 넓이 1/4: 포식자 80마리를 그대로 두면 밀도가 4배라 몇십 스텝 안에 전멸한다. 같은 밀도(20)여도 K=12 라
        # 먹히는 크기 폭이 넓고 개체군이 작아 우연한 전멸이 생기므로 16 (800스텝, 시드 15개 모두 생존).
        "quick": {"_base": "default", "size": 64, "n_init": 200, "n_predators": 16},
        "attach": {"_base": "default", "dev_mode": "attach"},
        "control": {"dev_mode": "dev", "predation": False, "settling": False, "public_goods": False,
                    "max_split": 256},
        "test": {**Multicell.presets["test"], "max_split": 256, "dev_init_std": 0.8, "dev_steps": 10,
                 "ev_plan_cells": 3, "ev_plan_fill": 0.6, "ev_outside": -0.2, "ev_outside_min": 3},
    }

    panels = list(Multicell.panels) + [
        PanelSpec("body", "몸 구조: 바깥 체세포 지수 · 평균 방어", "line", series=("soma_outside", "mean_defense"),
                  labels=("바깥 체세포 지수", "평균 방어(세포 기준)"), ylim=(-1.0, 1.0)),
        PanelSpec("plan", "몸 설계도", "line", series=("plan_size", "plan_fill"),
                  labels=("평균 설계도 세포 수", "평균 채움 비율")),
        PanelSpec("plans", "큰 덩어리들의 몸 설계도 (진하게 = 채워진 칸)", "gallery", source="plans"),
    ]
    event_kinds = {
        **Multicell.event_kinds,
        "first_body_plan": "발생 규칙으로 다세포 몸을 처음 완성",
        "outer_defense": "체세포가 바깥에 모이는 몸 구조 (바깥 체세포 지수가 기준을 넘음)",
    }

    # ================================================================== 훅: 유전자·배열
    def nca_spec(self) -> NCASpec:
        c = self.config
        s = int(c["dev_size"])
        return NCASpec(height=s, width=s, n_channels=int(c["dev_channels"]), hidden=int(c["dev_hidden"]),
                       update_scale=float(c["dev_update"]))

    def build_genome_spec(self) -> GenomeSpec:
        base = super().build_genome_spec()
        dev = GenomeSpec([self.nca_spec().weight_segment("dev_w", std=float(self.config["dev_init_std"]))])
        return base.concat(dev)

    def mutation_scales(self) -> dict[str, float]:
        return {**super().mutation_scales(), "dev_w": float(self.config["mut_dev"])}

    def clump_field_specs(self) -> dict[str, tuple[Any, tuple[int, ...]]]:
        s = int(self.config["dev_size"])
        return {**super().clump_field_specs(), "k_plan": (np.int8, (s, s)), "k_bx": (np.int64, ()),
                "k_by": (np.int64, ()), "k_planned": (np.int8, ())}

    @property
    def dev_on(self) -> bool:
        return self.config["dev_mode"] == "dev"

    def on_cells_born(self, parents: np.ndarray, new_cells: np.ndarray, attached: np.ndarray) -> None:
        # 떨어진 딸세포 = 새 개체: 자기(돌연변이된) 유전자로 설계도를 새로 그린다 (부모 덩어리 값이 복사돼 있으므로 표시만)
        det = np.asarray(new_cells)[~np.asarray(attached, dtype=bool)]
        if len(det):
            self.k_planned[self.c_clump[det]] = 0

    # ================================================================== 몸 설계도
    def _founders(self, ks: np.ndarray) -> np.ndarray:
        """덩어리마다 창시 세포(가장 작은 세포 번호)."""
        first = np.full(self.n_clumps, -1, dtype=np.int64)
        if self.n_cells:
            u, idx = np.unique(self.c_clump, return_index=True)
            first[u] = idx
        return first[ks]

    def grow_plans(self, G: np.ndarray) -> np.ndarray:
        """유전자 [B, size] → 몸 설계도 [B, S, S] int8 (0 빈칸 / 1 체세포 / 2 생식 세포)."""
        spec = self.nca_spec()
        B = len(G)
        if B == 0:
            return np.zeros((0, spec.height, spec.width), dtype=np.int8)
        W = self.gspec.get(np.asarray(G, dtype=np.float32), "dev_w")
        out = NCAEngine(spec, NUMPY).grow(W, int(self.config["dev_steps"]))
        final = out["final"]
        alive = final[:, ALIVE] > 0.1
        soma = final[:, TYPE_CHANNEL] > float(self.config["dev_soma_threshold"])
        return np.where(alive, np.where(soma, PLAN_SOMA, PLAN_GERM), PLAN_EMPTY).astype(np.int8)

    def _compute_plans(self) -> None:
        if not self.n_clumps:
            return
        need = np.nonzero(self.k_planned == 0)[0]
        if not len(need):
            return
        f = self._founders(need)
        ok = f >= 0
        need, f = need[ok], f[ok]
        half = int(self.config["dev_size"]) // 2
        self.k_plan[need] = self.grow_plans(self.c_G[f])
        self.k_bx[need] = self.c_ox[f] - half
        self.k_by[need] = self.c_oy[f] - half
        self.k_planned[need] = 1

    def _plan_value(self, k: np.ndarray, rox: np.ndarray, roy: np.ndarray) -> np.ndarray:
        """덩어리 k 의 설계도에서 (설계도 좌표) 값. 격자 밖이면 0."""
        s = int(self.config["dev_size"])
        k, rox, roy = np.broadcast_arrays(np.asarray(k), np.asarray(rox), np.asarray(roy))
        inside = (rox >= 0) & (rox < s) & (roy >= 0) & (roy < s)
        out = np.zeros(k.shape, dtype=np.int8)
        if inside.any():
            out[inside] = self.k_plan[k[inside], roy[inside], rox[inside]]
        return out

    def plan_counts(self) -> np.ndarray:
        """덩어리마다 설계도 세포 수 [M]."""
        if not self.n_clumps:
            return np.zeros(0, dtype=np.int64)
        return (self.k_plan > 0).reshape(self.n_clumps, -1).sum(axis=1)

    def cell_plan_values(self) -> np.ndarray:
        """세포마다 자기 자리의 설계도 값 [N]."""
        k = self.c_clump
        return self._plan_value(k, self.c_ox - self.k_bx[k], self.c_oy - self.k_by[k])

    # ================================================================== 훅: 종류·자라기·기능
    def assign_cell_types(self) -> np.ndarray:
        if not self.dev_on:
            return super().assign_cell_types()
        self._compute_plans()
        if self.n_cells == 0:
            return np.zeros(0, dtype=np.int8)
        return np.where(self.cell_plan_values() == PLAN_SOMA, SOMA, GERM).astype(np.int8)

    def clump_split_size(self) -> np.ndarray:
        if not self.dev_on:
            return super().clump_split_size()
        # 쪼개짐 크기는 쓰지 않는다: 설계도가 다 차면 딸세포가 떨어져 나간다. 붙는 딸세포는 설계도 빈 칸에만
        # 놓이므로 덩어리 크기 ≤ (설계도 세포 수) + (설계도 밖 세포 수) 이고, 그보다 하나 크게 두면 직선 가르기에
        # 닿지 않는다. 설계도 밖 세포(NCA 끝 상태에서 가운데 칸이 죽어 창시 세포가 설계도 밖에 남은 경우, 직접 놓은
        # 덩어리)를 세지 않으면 설계도를 다 채운 몸이 쪼개짐 크기에 닿아 반으로 잘린다.
        if not self.n_clumps:
            return np.zeros(0, np.int64)
        off = np.bincount(self.c_clump, weights=(self.cell_plan_values() == PLAN_EMPTY),
                          minlength=self.n_clumps).astype(np.int64)
        return np.maximum(self.plan_counts() + off + 1, 2).astype(np.int64)

    def daughter_placement(self, parents, cx, cy, occ):
        if not self.dev_on:
            return super().daughter_placement(parents, cx, cy, occ)
        g = self.grid
        W, H = g.w, g.h
        m = len(parents)
        blocked = (occ >= 0) | (g["wall"].ravel() > 0)
        k = self.c_clump[parents]
        order = np.argsort(self.rng.random((m, 4)), axis=1)
        dirs = DIRS4[order]                                            # [m, 4, 2]
        nx = np.mod(cx[parents, None] + dirs[..., 0], W)
        ny = np.mod(cy[parents, None] + dirs[..., 1], H)
        free = ~blocked[ny * W + nx]
        rox = self.c_ox[parents, None] + dirs[..., 0] - self.k_bx[k, None]
        roy = self.c_oy[parents, None] + dirs[..., 1] - self.k_by[k, None]
        good = free & (self._plan_value(k[:, None], rox, roy) > 0)
        rows = np.arange(m)
        valid = good.any(axis=1)
        attach = valid.copy()
        f1 = np.argmax(good, axis=1)
        tx = nx[rows, f1].copy()
        ty = ny[rows, f1].copy()
        # 1) 부모 옆에 설계도 빈 칸이 없으면 덩어리 둘레의 설계도 빈 칸 (안쪽 세포가 밀어내기)
        rest = np.nonzero(~valid)[0]
        if len(rest):
            has, px, py = self._perimeter_slot(k[rest], cx, cy, blocked, need_plan=True)
            sel = rest[has]
            tx[sel], ty[sel] = px[has], py[has]
            valid[sel] = True
            attach[sel] = True
        # 2) 설계도가 다 찼다 → 딸세포는 떨어져 나가 새 개체 (부모 옆 빈 칸, 없으면 덩어리 둘레)
        rest = np.nonzero(~valid)[0]
        if len(rest):
            fr = free[rest]
            ok = fr.any(axis=1)
            f2 = np.argmax(fr, axis=1)
            sel = rest[ok]
            tx[sel] = nx[sel, f2[ok]]
            ty[sel] = ny[sel, f2[ok]]
            valid[sel] = True
        rest = np.nonzero(~valid)[0]
        if len(rest):
            has, px, py = self._perimeter_slot(k[rest], cx, cy, blocked, need_plan=False)
            sel = rest[has]
            tx[sel], ty[sel] = px[has], py[has]
            valid[sel] = True
        return valid, tx, ty, attach

    def _perimeter_slot(self, kk: np.ndarray, cx: np.ndarray, cy: np.ndarray, blocked: np.ndarray,
                        need_plan: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """덩어리 kk[j] 마다 둘레(세포의 4-이웃)의 빈 칸 하나를 무작위로. need_plan 이면 설계도 칸만.
        반환 (찾음 [j] bool, x [j], y [j])."""
        g = self.grid
        W, H = g.w, g.h
        n = len(kk)
        has = np.zeros(n, dtype=bool)
        tx = np.zeros(n, dtype=np.int64)
        ty = np.zeros(n, dtype=np.int64)
        want = np.zeros(self.n_clumps, dtype=bool)
        want[kk] = True
        cells = np.nonzero(want[self.c_clump])[0]
        if not len(cells):
            return has, tx, ty
        px = np.mod(cx[cells, None] + DIRS4[None, :, 0], W).ravel()
        py = np.mod(cy[cells, None] + DIRS4[None, :, 1], H).ravel()
        pk = np.repeat(self.c_clump[cells], 4)
        pf = py * W + px
        ok = ~blocked[pf]
        if need_plan:
            rox = (self.c_ox[cells, None] + DIRS4[None, :, 0]).ravel() - self.k_bx[pk]
            roy = (self.c_oy[cells, None] + DIRS4[None, :, 1]).ravel() - self.k_by[pk]
            ok &= self._plan_value(pk, rox, roy) > 0
        if not ok.any():
            return has, tx, ty
        key = np.unique(pk[ok] * (W * H) + pf[ok])
        ck = key // (W * H)
        cf = key % (W * H)
        start = np.searchsorted(ck, kk, side="left")
        cnt = np.searchsorted(ck, kk, side="right") - start
        u = self.rng.random(n)
        has = cnt > 0
        pick = np.where(has, start + np.minimum((u * cnt).astype(np.int64), np.maximum(cnt - 1, 0)), 0)
        tx = np.where(has, cf[pick] % W, 0)
        ty = np.where(has, cf[pick] // W, 0)
        return has, tx, ty

    def _boundary(self) -> np.ndarray:
        """세포마다 바깥(같은 덩어리 4-이웃이 4개 미만) 여부 [N].

        한 스텝에 여러 번 불리므로, 세포 배치가 정확히 같을 때만 지난 결과를 다시 쓴다
        (키 = 배치 배열들의 바이트 그대로 → 결과가 언제나 새로 계산한 것과 같다)."""
        if self.n_cells == 0:
            return np.zeros(0, dtype=bool)
        key = b"".join(a.tobytes() for a in (self.c_clump, self.c_ox, self.c_oy, self.k_x, self.k_y))
        cache = getattr(self, "_v_boundary", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        cx, cy = self.cell_positions()
        b = self._same_clump_neighbours(self.occupancy(cx, cy), cx, cy) < 4
        self._v_boundary = (key, b)
        return b

    def clump_traits(self) -> dict[str, np.ndarray]:
        t = super().clump_traits()
        c = self.config
        if not c["defense_outside"] or self.n_cells == 0:
            return t
        M = self.n_clumps
        b = self._boundary()
        nb = np.bincount(self.c_clump, weights=b, minlength=M)
        nbs = np.bincount(self.c_clump, weights=b & (self.c_type == SOMA), minlength=M)
        frac_b = nbs / np.maximum(nb, 1)
        t["defense"] = np.clip(float(c["soma_effect"]) * float(c["soma_defense_w"]) * frac_b, 0.0, 1.0)
        t["outer_soma_frac"] = frac_b
        return t

    # ================================================================== 기록
    def _outside_index(self) -> tuple[float, int]:
        """바깥 체세포 지수 = P(체세포 | 바깥) − P(체세포 | 안쪽) (군체 세포만), 안쪽 세포 수."""
        if self.n_cells == 0:
            return 0.0, 0
        n = self.clump_sizes()
        col = (n >= int(self.config["ev_colony_size"]))[self.c_clump]
        b = self._boundary()
        soma = self.c_type == SOMA
        out_c = col & b
        in_c = col & ~b
        n_in = int(in_c.sum())
        if n_in == 0 or not out_c.any():
            return 0.0, n_in
        return float(soma[out_c].mean() - soma[in_c].mean()), n_in

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        idx, n_in = self._outside_index()
        out["soma_outside"] = idx
        out["interior_cells"] = float(n_in)
        if self.n_cells:
            t = self.clump_traits()
            out["mean_defense"] = float(t["defense"][self.c_clump].mean())
        else:
            out["mean_defense"] = 0.0
        if self.dev_on and self.n_clumps:
            pc = self.plan_counts()
            n = self.clump_sizes()
            out["plan_size"] = float(pc.mean())
            out["plan_fill"] = float(np.mean(np.minimum(n, np.maximum(pc, 1)) / np.maximum(pc, 1)))
        else:
            out["plan_size"] = 0.0
            out["plan_fill"] = 0.0
        return out

    def panel_data(self) -> dict:
        d = super().panel_data()
        images, captions = [], []
        if self.n_clumps:
            n = self.clump_sizes()
            for k in np.argsort(-n, kind="stable")[:GALLERY_N]:
                k = int(k)
                if self.dev_on:
                    images.append(self.plan_image(k))
                    captions.append(f"#{int(self.k_id[k])} 세포 {int(n[k])}/{int(self.plan_counts()[k])}")
                else:
                    images.append(self.clump_image(k))
                    captions.append(f"#{int(self.k_id[k])} 세포 {int(n[k])}")
        d["plans"] = {"images": images, "captions": captions}
        return d

    def detect_events(self) -> list[Event]:
        out = super().detect_events()
        c = self.config
        if self.n_cells == 0:
            return out
        if self.dev_on and not self.latch.has("first_body_plan"):
            pc = self.plan_counts()
            v = self.cell_plan_values() > 0
            filled = np.bincount(self.c_clump, weights=v, minlength=self.n_clumps)
            done = (pc >= int(c["ev_plan_cells"])) & (filled >= float(c["ev_plan_fill"]) * pc)
            if done.any():
                k = int(np.nonzero(done)[0][np.argmax(pc[done])])
                e = self.latch.once("first_body_plan", True,
                                    f"발생 규칙으로 다세포 몸 완성 (설계도 세포 {int(pc[k])}개)", pos=self._clump_pos(k))
                if e:
                    out.append(e)
        if not self.latch.has("outer_defense"):
            idx, n_in = self._outside_index()
            if n_in >= int(c["ev_outside_min"]) and idx >= float(c["ev_outside"]):
                e = self.latch.once("outer_defense", True,
                                    f"체세포가 바깥에 모인다 (바깥 체세포 지수 {idx:+.2f}, 안쪽 세포 {n_in}개)")
                if e:
                    out.append(e)
        return out

    # ================================================================== 들여다보기
    def plan_image(self, k: int) -> np.ndarray:
        """몸 설계도 그림: 생식 세포 칸은 계통 색, 체세포 칸은 옅게, 아직 안 채워진 칸은 어둡게."""
        s = int(self.config["dev_size"])
        px_ = max(3, PLAN_IMAGE_PX // s)
        plan = self.k_plan[k]
        filled = np.zeros((s, s), dtype=bool)
        cells = self.cells_of(k)
        rx = self.c_ox[cells] - self.k_bx[k]
        ry = self.c_oy[cells] - self.k_by[k]
        ok = (rx >= 0) & (rx < s) & (ry >= 0) & (ry < s)
        filled[ry[ok], rx[ok]] = True
        base = self._clump_colors()[k]
        pale = base * 0.4 + 255.0 * 0.6
        img = np.full((s * px_, s * px_, 3), 20, dtype=np.uint8)
        for yy in range(s):
            for xx in range(s):
                v = plan[yy, xx]
                if v == PLAN_EMPTY:
                    continue
                col = pale if v == PLAN_SOMA else base
                if not filled[yy, xx]:
                    col = col * 0.3
                y0, x0 = yy * px_, xx * px_
                img[y0 + 1:y0 + px_ - 1, x0 + 1:x0 + px_ - 1] = np.clip(col, 0, 255).astype(np.uint8)
        c = s // 2  # 창시 세포 자리 표시
        img[c * px_ + px_ // 2, c * px_ + 1:c * px_ + px_ - 1] = 255
        return img

    def _inspection(self, k: int, i: int) -> Inspection:
        ins = super()._inspection(k, i)
        if not self.dev_on:
            return ins
        s = int(self.config["dev_size"])
        pv = int(self.cell_plan_values()[i])
        plan = self.k_plan[k].astype(np.float32)
        brain = {"몸 설계도 (생식=2, 체세포=1, 빈칸=0)": plan,
                 "클릭한 세포 자리의 설계도 값": np.array([float(pv)], dtype=np.float32),
                 "결정: 종류 (생식=1, 체세포=0)": np.array([float(self.c_type[i])], dtype=np.float32)}
        ins.brain = brain
        pc = int(self.plan_counts()[k])
        ins.info.update({"설계도 세포 수": pc, "설계도 체세포 칸": int((self.k_plan[k] == PLAN_SOMA).sum()),
                         "설계도 채움": f"{len(self.cells_of(k))}/{pc}",
                         "바깥 세포 중 체세포": round(float(self.clump_traits().get("outer_soma_frac",
                                                                              np.zeros(self.n_clumps))[k]), 3),
                         "설계도 격자": f"{s}×{s}"})
        a = ins.image
        b = self.plan_image(k)
        h = max(a.shape[0], b.shape[0])
        pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=20)  # noqa: E731
        gap = np.full((h, 6, 3), 60, dtype=np.uint8)
        ins.image = np.concatenate([pad(a), gap, pad(b)], axis=1)
        ins.title = ins.title + " — 왼쪽: 지금 몸, 오른쪽: 설계도"
        return ins

    # ================================================================== 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        def compare(res):
            dv = [r.mean_last("soma_outside", 0.2, 0.0) for r in res["발생 규칙"]]
            at = [r.mean_last("soma_outside", 0.2, 0.0) for r in res["단순 부착"]]
            dsz = [r.mean_last("cell_mean_size", 0.2, 0.0) for r in res["발생 규칙"]]
            asz = [r.mean_last("cell_mean_size", 0.2, 0.0) for r in res["단순 부착"]]
            md, ma = float(np.mean(dv)), float(np.mean(at))
            return md > ma, (f"바깥 체세포 지수: 발생 규칙 {md:+.3f} vs 단순 부착 {ma:+.3f} / "
                             f"세포 기준 평균 크기: {np.mean(dsz):.1f} vs {np.mean(asz):.1f}")

        def multicell(res):
            k = res["발생 규칙"][0].config["pred_k"]
            sizes = [r.mean_last("cell_mean_size", 0.2, 0.0) for r in res["발생 규칙"]]
            ok = sum(s > k for s in sizes) >= 0.8 * len(sizes)
            return ok, f"세포 기준 평균 크기 {np.round(sizes, 1).tolist()} (K={k})"

        return [
            Target("outer_defense_vs_attach",
                   "포식 압력 아래에서 발생 규칙이 단순 부착보다 체세포를 바깥에 더 잘 배치한다",
                   compare, conditions={"발생 규칙": {"dev_mode": "dev"}, "단순 부착": {"dev_mode": "attach"}},
                   preset="default", seeds=5, steps=6000),
            Target("dev_multicell", "발생 규칙 모드에서 포식 압력이면 덩어리 크기가 K 를 넘어 유지된다",
                   multicell, conditions={"발생 규칙": {}}, preset="default", seeds=5, steps=4000),
        ]
