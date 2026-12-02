"""합체 B: 학습 + 언어.

신호의 뜻 일부는 타고나고 일부는 생애 동안 배운다. 새 포식자 종류가 나타나는 속도를 조작해서,
타고난 경보음과 배운 어휘 중 무엇이 이기는지 본다.

합체 방식 (코어를 고치지 않고 유전자 구간을 이어 붙인다)
    유전자 = 실험 4 뇌 가중치(brain_w) + 실험 1 식 가소성 마스크(brain_plastic) + 학습률(brain_lr).
    ``Language.plastic = True`` 훅이 구간을 붙이고, 틱마다 보상 조절 헤비안(Δw = η·r·x·y)으로 배운다.
    보상 = 포식자를 피함(피난처에 있어 공격을 막음) +, 다침·죽음 − (``compute_reward``)
         + 포식자 시야 안에 있을 때 그 포식자의 피난처 위에 있음 + / 드러나 있음 −.
           '그 포식자' = 죽었으면 죽인 포식자, 아니면 시야 안 가장 가까운 포식자 (``_cause_types``).
           포식자는 사냥 수를 채우거나 머무는 시간이 끝나면 그 틱에 사라지므로, 지우기 전에
           ``_predators_step`` 이 info 에 남긴 종류(``killer_type`` / ``expo_type``)를 쓴다.
    (공격 순간에만 보상을 주면 너무 드물어 '경보를 듣고 → 맞는 피난처로' 를 배울 수 없다.)
    배운 가중치는 자식에게 물려주지 않는다(라마르크 아님) — 자식은 유전자의 타고난 가중치로 태어난다.

새 포식자 출현 (조작 변수: '새 포식자 출현 주기')
    포식자 칸은 3개: 하늘(덤불), 땅(나무), 그리고 '새 포식자' 칸. 주기마다 새 칸에 새 종이 나타나는데,
    숨어야 할 피난처가 바로 전 새 종과 반대다. 피난처 입력은 포식자 칸이 아니라 [덤불, 나무] 두 채널로 고정돼
    있어서(``reserve_refuge_channels = False``) 새 종이 바뀌어도 입력의 뜻은 그대로다 — 어느 피난처가 맞는지는
    입력에 없다. 그래서 새 칸에 대한 타고난 반응(그 칸 포식자나 그 경보를 들으면 덤불·나무 중 어디로 가고
    무슨 신호를 낼지)은 주기마다 틀려지고, 배워야 맞출 수 있다 (실험 1 의 먹이 뒤바뀜과 같은 구조).
    하늘·땅 포식자의 대응은 늘 같아서 타고난 경보음으로 충분하다.
    → 주기가 짧으면 학습(가소성)이, 길거나 없으면 타고난 경보음이 이길 것으로 기대한다.

학습 비용: 틱마다 (학습 비용 × 학습률 × 가소성 비율) 에너지를 쓴다 (없으면 학습이 공짜라 늘 이긴다).

지표
    실효 학습률 = 학습률 유전자 × 가소성 가중치 비율 (개체 평균)
    신호 경로 가소성 = '들은 신호' 입력과 '신호' 출력에 닿는 가중치 중 가소성 비율
    배운 변화량 = 신호 경로 가중치가 타고난 값에서 배워서 바뀐 평균 크기
    원래/새 포식자 생존율 = 1 − (그 종류에게 죽음 / 그 종류 시야 노출), 최근 창(감쇠 누적).
        죽음은 죽인 포식자 종류로, 노출은 시야 안 가장 가까운 포식자 종류로 나눈다 (죽은 개체는 죽인 종류로).
"""
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from leaps.core.events import Event
from leaps.core.experiment import Inspection, PanelSpec, Target
from leaps.core.params import Param
from leaps.experiments.e4_language import N_MOVES, REWARD_PARAMS, Language, PredatorType

NOVEL_SLOT = 2
NOVEL_COLORS = ((175, 95, 235), (60, 205, 225), (235, 95, 185), (140, 220, 90))


class LearningLanguage(Language):
    id = "fb"
    name = "합체 B: 학습 + 언어"
    description = ("신호의 뜻 일부는 타고나고 일부는 생애 동안 배운다. 새 포식자 종(보라·하늘색 등)이 나타나는 속도를 "
                   "조절해서, 타고난 경보음과 배운 어휘 중 무엇이 이기는지 본다.")
    plastic: ClassVar[bool] = True
    max_predator_types: ClassVar[int] = 3
    reserve_refuge_channels: ClassVar[bool] = False   # 새 종은 덤불·나무만 쓴다 → 피난처 입력은 [덤불, 나무] 고정

    params = list(Language.params) + list(REWARD_PARAMS) + [
        Param("plastic_init", "처음 가소성 성향 (마스크 평균)", -0.5, -1.0, 1.0, 0.05, live=False, group="학습",
              help="가소성 마스크 유전자 > 0 인 가중치만 배운다. 처음 평균이 낮으면 대부분 타고난 가중치"),
        Param("lr_init", "처음 학습률", 0.05, 0.0, 1.0, 0.01, live=False, group="학습"),
        Param("lr_max", "학습률 상한", 0.5, 0.01, 2.0, 0.01, live=False, group="학습"),
        Param("learn_cost", "학습 비용 (학습률 × 가소성 비율당, 틱당)", 0.1, 0.0, 2.0, 0.01, group="학습"),
        Param("reward_safe", "보상: 포식자 근처에서 맞는 피난처에 있음", 0.3, 0.0, 5.0, 0.05, group="학습",
              help="포식자 시야 안에 있을 때 가장 가까운 포식자의 피난처 위면 + (경보를 듣고 숨는 것을 배울 수 있게)"),
        Param("reward_exposed", "보상: 포식자 근처에서 드러나 있음 (벌)", 0.1, 0.0, 5.0, 0.05, group="학습",
              help="포식자 시야 안에 있는데 그 포식자의 피난처 위가 아니면 −"),
        Param("novel_period", "새 포식자 출현 주기 (스텝, 0 = 안 나타남)", 2000, 0, 100000, 100, group="새 포식자"),
        Param("novel_frac", "새 포식자 출현 비율", 0.34, 0.0, 1.0, 0.01, group="새 포식자",
              help="포식자가 나타날 때 새 포식자 종일 확률 (나머지는 하늘·땅이 하늘:땅 비율로 나눔)"),
        Param("ev_learn", "사건: 학습 진화 — 실효 학습률 기준", 0.05, 0.0, 2.0, 0.005, group="사건"),
        Param("ev_novel_escape", "사건: 새 포식자 생존율 기준", 0.95, 0.0, 1.0, 0.01, group="사건"),
        Param("ev_novel_min", "사건: 새 포식자 최소 노출 수 (창 안)", 200, 1, 100000, 10, group="사건"),
    ]
    presets = {
        "default": {},
        "quick": {"size": 48, "n_init": 120, "max_pop": 450},
        "fast": {"novel_period": 300},
        "slow": {"novel_period": 6000},
        "stable": {"novel_period": 0},
        "test": {**Language.presets["test"], "novel_period": 150, "ev_learn": 0.002, "ev_novel_escape": 0.3,
                 "ev_novel_min": 5, "plastic_init": 0.0, "lr_init": 0.1},
    }
    panels = list(Language.panels) + [
        PanelSpec("learn", "학습 vs 본능: 실효 학습률 · 신호 경로 가소성 · 학습률", "line",
                  series=("lr_eff", "plastic_signal", "lr_mean"), labels=("실효 학습률", "신호 경로 가소성 비율", "학습률 유전자"),
                  vlines=("novel",)),
        PanelSpec("learned", "배운 변화량 (신호 경로 가중치)", "line", series=("learned_change",),
                  labels=("|배운 가중치 − 타고난 가중치|",), vlines=("novel",)),
        PanelSpec("surv_type", "생존율: 원래 포식자(하늘·땅) vs 새 포식자", "line",
                  series=("survival_orig", "survival_novel"), labels=("원래 포식자", "새 포식자"), ylim=(0.0, 1.0),
                  vlines=("novel",)),
    ]
    tools = tuple(Language.tools) + ("pred_new", "novel_now")
    tool_labels = {**Language.tool_labels, "pred_new": "새 포식자 투입", "novel_now": "새 포식자 종 출현"}
    event_kinds = {
        **Language.event_kinds,
        "learning_evolves": "학습이 진화한다 (실효 학습률이 기준을 넘음)",
        "novel_escape": "새 포식자를 피하게 됐다 (새 포식자 생존율이 기준을 넘음)",
    }

    # ================================================================== 만들기
    def setup(self) -> None:
        super().setup()
        self.novel_count = 0
        self.novel_refuge: str | None = None
        w = 1.0 - 1.0 / float(self.config["surv_window"])
        self.surv_decay = w
        self.expo_type = np.zeros(2)   # [원래, 새] 감쇠 누적 노출
        self.kill_type = np.zeros(2)
        self.sig_idx = self._signal_pathway()

    def _signal_pathway(self) -> np.ndarray:
        """'들은 신호' 입력 행과 '신호' 출력 열에 닿는 가중치의 평탄 번호."""
        s = self.bspec
        heard = self.input_layout()["heard"]
        shapes = s.layer_shapes()
        idx = []
        if s.n_hidden <= 0:
            r, c = shapes[0][1]
            g = np.arange(r * c).reshape(r, c)
            idx += [g[heard].ravel(), g[:, N_MOVES + 1:].ravel()]
        else:
            r1, c1 = shapes[0][1]
            r2, c2 = shapes[1][1]
            g1 = np.arange(r1 * c1).reshape(r1, c1)
            g2 = r1 * c1 + np.arange(r2 * c2).reshape(r2, c2)
            idx += [g1[heard].ravel(), g2[:, N_MOVES + 1:].ravel()]
        return np.unique(np.concatenate(idx)).astype(np.int64)

    # ================================================================== 새 포식자
    def predator_spawn_weights(self) -> np.ndarray:
        base = super().predator_spawn_weights()
        if len(self.ptypes) <= NOVEL_SLOT:
            return base
        nf = float(self.config["novel_frac"])
        w = np.zeros(len(self.ptypes))
        w[:NOVEL_SLOT] = base[:NOVEL_SLOT] / max(base[:NOVEL_SLOT].sum(), 1e-12) * (1.0 - nf)
        w[NOVEL_SLOT] = nf
        s = w.sum()
        return w / s if s > 0 else np.full(len(w), 1.0 / len(w))

    def new_species(self) -> PredatorType:
        """새 포식자 칸에 새 종을 들인다. 피난처는 바로 전 새 종과 반대 (처음은 무작위)."""
        originals = list(self.predator_types())[:NOVEL_SLOT]
        refuges = [(pt.refuge, pt.refuge_name, pt.refuge_color) for pt in originals]
        if self.novel_refuge is None:
            pick = refuges[int(self.rng.integers(0, len(refuges)))]
        else:
            others = [r for r in refuges if r[0] != self.novel_refuge]
            pick = others[0] if others else refuges[0]
        self.novel_count += 1
        n = self.novel_count
        pt = PredatorType(f"novel{n}", f"새 포식자 {n}", pick[0], pick[1],
                          NOVEL_COLORS[(n - 1) % len(NOVEL_COLORS)], pick[2], flies=False)
        self.novel_refuge = pick[0]
        if len(self.ptypes) > NOVEL_SLOT:
            self.ptypes[NOVEL_SLOT] = pt
            self.pred = self.pred[self.pred[:, 2] != NOVEL_SLOT]     # 옛 새 종은 사라진다
        else:
            self.add_predator_type(pt)
        self.emit("novel", f"새 포식자 {n} 출현: {pick[1]}에 숨어야 피한다", notify=False, refuge=pick[0])
        return pt

    def advance(self) -> None:
        p = int(self.config["novel_period"])
        if p > 0 and (self.step_count + 1) % p == 0:
            self.new_species()
        super().advance()

    # ================================================================== 학습
    def learn(self, reward: np.ndarray, info: dict[str, Any]) -> None:
        super().learn(reward, info)
        cost = float(self.config["learn_cost"])
        if cost > 0 and len(self.px):
            self.energy -= (cost * self.lr_eff_each()).astype(np.float32)

    def lr_eff_each(self) -> np.ndarray:
        """개체마다 실효 학습률 = 학습률 × 가소성 가중치 비율."""
        b = self.brains
        if b.n == 0:
            return np.zeros(0, dtype=np.float32)
        return (b.eta.mean(axis=1) * b.plastic.mean(axis=1)).astype(np.float32)

    def compute_reward(self, info: dict[str, Any]) -> np.ndarray:
        r = super().compute_reward(info)
        near_t, idx = self._cause_types(info)
        self._count_by_type(info, near_t, idx)
        c = self.config
        if len(idx) and (float(c["reward_safe"]) > 0 or float(c["reward_exposed"]) > 0):
            ex = info["exposed"][idx]
            ok = ex & (near_t >= 0)
            if ok.any():
                ii, tt = idx[ok], near_t[ok]
                hidden = self._refuge_stack()[tt, self.py[ii], self.px[ii]]
                r[ii] += np.where(hidden, float(c["reward_safe"]), -float(c["reward_exposed"])).astype(np.float32)
        return r

    def _cause_types(self, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """(그 노출·죽음을 일으킨 포식자 종류 칸 (-1 = 없음), 노출되거나 죽은 개체 번호).

        죽은 개체 = 죽인 포식자, 노출만 된 개체 = 시야 안 가장 가까운 포식자. 그 포식자는 이 틱에 사냥 수를
        채우거나 머무는 시간이 끝나 이미 ``self.pred`` 에서 지워졌을 수 있으므로, 지우기 전에
        ``_predators_step`` 이 info 에 남긴 ``killer_type`` / ``expo_type`` 을 쓴다."""
        n = len(self.px)
        empty = np.zeros(0, dtype=np.int64)
        if n == 0 or "exposed" not in info:
            return empty, empty
        idx = np.nonzero(info["exposed"] | info["killed"])[0]
        if not len(idx):
            return empty, empty
        t = np.where(info["killed"][idx], info["killer_type"][idx], info["expo_type"][idx])
        return t.astype(np.int64), idx

    def _count_by_type(self, info: dict[str, Any], near_t: np.ndarray, idx: np.ndarray) -> None:
        """노출·죽음을 일으킨 포식자(``_cause_types``)가 원래 종인지 새 종인지로 나눠 센다 (감쇠 누적)."""
        self.expo_type *= self.surv_decay
        self.kill_type *= self.surv_decay
        if not len(idx):
            return
        novel = near_t == NOVEL_SLOT
        ex = info["exposed"][idx]
        kl = info["killed"][idx]
        self.expo_type += [float((ex & ~novel).sum()), float((ex & novel).sum())]
        self.kill_type += [float((kl & ~novel).sum()), float((kl & novel).sum())]

    def type_survival(self) -> tuple[float, float]:
        s = [1.0 - self.kill_type[i] / self.expo_type[i] if self.expo_type[i] > 0 else 1.0 for i in range(2)]
        return float(np.clip(s[0], 0, 1)), float(np.clip(s[1], 0, 1))

    # ================================================================== 기록
    def learning_stats(self) -> dict[str, float]:
        b = self.brains
        if b.n == 0:
            return {"lr_eff": 0.0, "plastic_signal": 0.0, "lr_mean": 0.0, "learned_change": 0.0}
        si = self.sig_idx
        return {
            "lr_eff": float(self.lr_eff_each().mean()),
            "plastic_signal": float(b.plastic[:, si].mean()) if len(si) else 0.0,
            "lr_mean": float(b.eta.mean()),
            "learned_change": float(np.abs(b.flat[:, si] - b.innate[:, si]).mean()) if len(si) else 0.0,
        }

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        out.update(self.learning_stats())
        so, sn = self.type_survival()
        out["survival_orig"] = so
        out["survival_novel"] = sn
        out["novel_count"] = float(self.novel_count)
        return out

    def detect_events(self) -> list[Event]:
        out = super().detect_events()
        c = self.config
        if not self.latch.has("learning_evolves"):
            v = float(self.lr_eff_each().mean()) if self.brains.n else 0.0
            e = self.latch.once("learning_evolves", v >= float(c["ev_learn"]),
                                f"학습이 진화한다: 실효 학습률 {v:.3f}")
            if e:
                out.append(e)
        if self.novel_count and not self.latch.has("novel_escape"):
            _, sn = self.type_survival()
            ok = self.expo_type[1] >= float(c["ev_novel_min"]) and sn >= float(c["ev_novel_escape"])
            e = self.latch.once("novel_escape", ok,
                                f"새 포식자 {self.novel_count} 을(를) 피하게 됐다: 생존율 {sn:.0%}")
            if e:
                out.append(e)
        return out

    # ================================================================== 들여다보기·개입
    def inspect_id(self, ent_id) -> Inspection | None:
        ins = super().inspect_id(ent_id)
        if ins is None:
            return None
        i = self._index_of(ent_id)
        if i is not None and self.brains.n > i:
            b = self.brains
            si = self.sig_idx
            ins.info.update({
                "학습률": round(float(b.eta[i].mean()), 4),
                "가소성 가중치 비율": round(float(b.plastic[i].mean()), 3),
                "신호 경로 가소성": round(float(b.plastic[i, si].mean()), 3) if len(si) else 0.0,
                "배운 변화량 (신호 경로)": round(float(np.abs(b.flat[i, si] - b.innate[i, si]).mean()), 4)
                if len(si) else 0.0,
                "이번 틱 보상": round(float(self.reward[i]), 3) if i < len(self.reward) else 0.0,
            })
        return ins

    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        if tool == "novel_now":
            pt = self.new_species()
            return f"{pt.name} 출현 ({pt.refuge_name}에 숨어야 피함)"
        if tool == "pred_new":
            cx, cy = self._cell(x, y)
            cx, cy = cx % self.grid.w, cy % self.grid.h
            if self.grid["wall"][cy, cx] > 0:
                return None              # 아무것도 바꾸지 않고 끝낸다 (None 은 개입으로 기록되지 않는다)
            if len(self.ptypes) <= NOVEL_SLOT:
                self.new_species()
            self._add_predators([cx], [cy], [NOVEL_SLOT])
            return f"{self.ptypes[NOVEL_SLOT].name} 투입"
        return super().intervene(tool, x, y, radius, value)

    # ================================================================== 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        def by_novelty(res):
            m = {k: float(np.mean([r.mean_last("lr_eff", 0.2, 0.0) for r in v])) for k, v in res.items()}
            ok = m["빠름 (300)"] > m["느림 (6000)"] >= m["없음"]
            return ok, " / ".join(f"{k}: 실효 학습률 {v:.4f}" for k, v in m.items())

        def innate_when_stable(res):
            rs = res["없음"]
            lc = float(np.mean([r.mean_last("learned_change", 0.2, 0.0) for r in rs]))
            mi = [r.mean_last("mi_meaning", 0.2, 0.0) - r.mean_last("mi_meaning_base", 0.2, 0.0) for r in rs]
            ok = sum(d > 0 for d in mi) >= 0.8 * len(mi)
            return ok, f"새 포식자 없음: 뜻 MI − 기준선 {np.round(mi, 3).tolist()}, 배운 변화량 {lc:.4f}"

        return [
            Target("learning_by_novelty", "새 포식자가 빨리 나타날수록 학습(실효 학습률)이 더 진화한다",
                   by_novelty, conditions={"빠름 (300)": {"novel_period": 300}, "느림 (6000)": {"novel_period": 6000},
                                           "없음": {"novel_period": 0}},
                   preset="default", seeds=5, steps=20000),
            Target("innate_when_stable", "새 포식자가 없으면 타고난 경보음만으로 신호에 뜻이 생긴다",
                   innate_when_stable, conditions={"없음": {"novel_period": 0}}, preset="default", seeds=5,
                   steps=12000),
        ]
