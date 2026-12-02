"""실험 1 · 1단계: Hinton·Nowlan(1987) 재현 — '학습이 진화를 이끈다'(볼드윈 효과).

설정 (원 논문 그대로가 기본값)
    - 유전자 20자리, 자리마다 1 / 0 / ? 중 하나. 처음 비율 25% / 25% / 50%. 정답은 20자리 모두 1.
    - 일생 동안 ? 자리를 무작위로 채워 보는 시도를 1000번 한다. 정답(모두 1)을 찾으면 남은 시도 수 n 으로
      적합도 f = 1 + 19·n/1000, 못 찾으면 f = 1. 0 자리가 하나라도 있으면 절대 정답을 못 찾는다.
    - 개체 1000, 적합도 비례 선택, 한 점 교차. 1 스텝 = 1 세대.

계산 지름길: ? 자리가 q 개면 한 번 시도가 성공할 확률은 2^-q 이고 시도는 서로 독립이므로,
첫 성공 시도 번호 T 는 기하분포 Geometric(2^-q) 를 따른다. 시도 1000번을 하나하나 흉내 낼 필요 없이
T 를 한 번 뽑아 T ≤ 시도 횟수면 성공(남은 시도 n = 시도 횟수 − T).

기대 결과: 세대가 지나며 1 비율이 오르고 ? 비율이 내려간다. ? 는 완전히 사라지지 않는다
(정답에 가까워질수록 학습으로 금방 찾으므로 남은 ? 를 없앨 선택압이 약해진다).
"""
from __future__ import annotations

import numpy as np

from leaps.core.events import Event
from leaps.core.evolve import GA
from leaps.core.experiment import Experiment, Inspection, PanelSpec, Target
from leaps.core.genome import GenomeSpec, Segment
from leaps.core.metrics import RingBuffer2D
from leaps.core.params import Param

from ._common import GenLineage

# 자리 값 (이산 유전자 구간의 선택지)
ONE, ZERO, Q = 1.0, 0.0, 2.0
ALLELES = (ONE, ZERO, Q)

# 화면 색
COL_ONE = np.array([70, 200, 100], dtype=np.uint8)
COL_ZERO = np.array([220, 60, 60], dtype=np.uint8)
COL_Q = np.array([85, 90, 120], dtype=np.uint8)
FIT_BAR_PX = 3      # 행 오른쪽 적합도 막대 폭 (화면 구조)
BLOCK_GAP_PX = 2    # 블록 사이 틈
MIN_IMG_PX = 120    # 개체가 적을 때 이미지 최소 높이
HIST_ROWS = 200     # 자리별 ? 비율 히트맵 행 수 (최근 세대)


def hn_fitness(alleles: np.ndarray, trials: int, gain: float, rng: np.random.Generator):
    """Hinton·Nowlan 적합도.

    alleles [n, L] (ONE/ZERO/Q). 반환 (f [n], 첫 성공 시도 T [n] — 실패면 0).
    f = 1 + gain·n/trials, n = trials − T (정답을 찾은 뒤 남은 시도 수). 못 찾으면 f = 1.
    """
    alleles = np.asarray(alleles)
    trials = int(max(1, trials))
    has_zero = (alleles == ZERO).any(axis=1)
    q = (alleles == Q).sum(axis=1)
    p = np.power(0.5, q.astype(np.float64))
    T = rng.geometric(p)                      # 첫 성공 시도 (1부터). 0 자리가 있어도 뽑는다(난수열 일정하게)
    ok = (~has_zero) & (T <= trials)
    n = np.where(ok, trials - T, 0)
    f = 1.0 + float(gain) * n / trials
    return f.astype(np.float64), np.where(ok, T, 0).astype(np.int64)


class HintonNowlan(Experiment):
    id = "e1hn"
    name = "실험 1-1: Hinton·Nowlan 재현"
    description = ("유전자 20자리(1/0/?) 개체들이 일생 동안 ? 자리를 무작위로 채워 정답을 찾는다. "
                   "학습이 진화를 이끌어 1 비율이 오르고 ? 비율이 내려간다(볼드윈 효과). 1 스텝 = 1 세대.")
    kind = "generational"
    base_rate = 5.0
    snapshot_every = 20
    params = [
        Param("n_pop", "개체 수", 1000, 10, 5000, 10, live=False, group="개체군"),
        Param("length", "유전자 길이", 20, 2, 40, 1, live=False, group="유전자"),
        Param("p_q", "? 초기 비율 (나머지는 1과 0이 반반)", 0.5, 0.0, 1.0, 0.05, live=False, group="유전자"),
        Param("trials", "생애 시도 횟수", 1000, 1, 20000, 10, group="학습"),
        Param("fit_gain", "적합도 배수 (f = 1 + 배수·남은 시도/시도 횟수)", 19.0, 0.0, 100.0, 1.0, group="학습"),
        Param("crossover", "교차 확률 (한 점 교차)", 1.0, 0.0, 1.0, 0.05, group="진화"),
        Param("mutation", "돌연변이 세기 (자리마다 다시 뽑을 확률)", 0.0, 0.0, 0.05, 0.001, group="진화",
              help="원 논문은 돌연변이 없음(0)"),
        Param("ev_ones", "사건: 1 비율 기준", 0.5, 0.0, 1.0, 0.01, group="사건"),
        Param("ev_q", "사건: ? 비율 기준 (이 아래로)", 0.4, 0.0, 1.0, 0.01, group="사건"),
        Param("cell_px", "화면: 자리 폭(픽셀)", 4, 1, 12, 1, group="화면"),
    ]
    presets = {
        "default": {},
        "quick": {"n_pop": 500},
        "test": {"n_pop": 600, "length": 16, "ev_ones": 0.35, "ev_q": 0.46},
    }
    panels = [
        PanelSpec("alleles", "세대별 1 · 0 · ? 비율", "line", series=("frac_one", "frac_zero", "frac_q"),
                  labels=("1 (정답)", "0 (오답)", "? (학습)"), x="generation", ylim=(0.0, 1.0)),
        PanelSpec("fitness", "평균 적합도 · 정답 찾은 비율", "line", series=("mean_fitness", "success"),
                  labels=("평균 적합도", "정답 찾은 비율"), x="generation"),
        PanelSpec("qmap", "자리별 ? 비율 (세대 × 자리)", "heatmap", source="q_by_locus"),
    ]
    tools = ("erase", "inject")
    tool_labels = {"erase": "지우개 (무작위 유전자로)", "inject": "정답 개체 심기 (모두 1)"}
    event_kinds = {
        "first_success": "처음으로 일생 동안 정답을 찾은 개체가 나옴",
        "ones_rise": "1 비율이 기준을 넘음",
        "q_drop": "? 비율이 기준 아래로 내려감",
    }

    # ------------------------------------------------------------------ 만들기
    def setup(self) -> None:
        c = self.config
        pq = float(c["p_q"])
        p1 = (1.0 - pq) / 2.0
        self.gspec = GenomeSpec([
            Segment("alleles", int(c["length"]), init="choice", discrete=ALLELES,
                    probs=(p1, 1.0 - pq - p1, pq), label="유전자 (1/0/?)"),
        ])
        n = int(c["n_pop"])
        self.G = self.gspec.random(n, self.rng)
        self.lineage = GenLineage(stride=n)
        self.ever_success = 0
        self.qhist = RingBuffer2D(HIST_ROWS, int(c["length"]))
        self._evaluate()

    def _evaluate(self) -> None:
        c = self.config
        a = self.gspec.get(self.G, "alleles")
        self.fitness, self.found = hn_fitness(a, c["trials"], c["fit_gain"], self.rng)
        self.ever_success += int((self.found > 0).sum())
        self.qhist.push((a == Q).mean(axis=0))

    # ------------------------------------------------------------------ 진행
    def advance(self) -> None:
        c = self.config
        ga = GA(self.gspec, selection="proportional", elite=0, crossover_rate=float(c["crossover"]),
                crossover_mode="onepoint")
        self.G, parents = ga.next_generation(self.G, self.fitness, self.rng, float(c["mutation"]))
        self.lineage.next_generation(parents[:, 0])
        self.generation += 1
        self._evaluate()

    # ------------------------------------------------------------------ 지표
    def _fractions(self) -> tuple[float, float, float]:
        a = self.gspec.get(self.G, "alleles")
        if a.size == 0:
            return 0.0, 0.0, 0.0
        return float((a == ONE).mean()), float((a == ZERO).mean()), float((a == Q).mean())

    def metrics(self) -> dict[str, float]:
        f1, f0, fq = self._fractions()
        return {
            "frac_one": f1, "frac_zero": f0, "frac_q": fq,
            "mean_fitness": float(self.fitness.mean()) if len(self.fitness) else 0.0,
            "success": float((self.found > 0).mean()) if len(self.found) else 0.0,
        }

    def panel_data(self) -> dict:
        L = self.gspec.size
        return {"q_by_locus": {"data": self.qhist.view(), "cols": [str(i + 1) for i in range(L)],
                               "levels": (0.0, 1.0), "xlabel": "자리", "ylabel": "세대"}}

    def detect_events(self) -> list[Event]:
        c = self.config
        f1, _, fq = self._fractions()
        out = []
        for e in (
            self.latch.once("first_success", self.ever_success > 0,
                            f"세대 {self.generation}: 처음으로 일생 동안 정답을 찾은 개체가 나왔다"),
            self.latch.once("ones_rise", f1 > c["ev_ones"],
                            f"세대 {self.generation}: 1 비율이 {c['ev_ones']:.0%} 를 넘었다 ({f1:.1%})"),
            self.latch.once("q_drop", fq < c["ev_q"],
                            f"세대 {self.generation}: ? 비율이 {c['ev_q']:.0%} 아래로 내려갔다 ({fq:.1%})"),
        ):
            if e:
                out.append(e)
        return out

    # ------------------------------------------------------------------ 화면 (행 = 개체, 열 = 자리)
    def _layout(self) -> dict:
        n = len(self.G)
        L = self.gspec.size
        cw = int(self.config["cell_px"])
        block_w = L * cw + FIT_BAR_PX + BLOCK_GAP_PX
        blocks = int(np.clip(round(np.sqrt(max(n, 1) / block_w)), 1, 16))
        rows = int(np.ceil(max(n, 1) / blocks))
        row_px = int(max(1, np.ceil(MIN_IMG_PX / rows)))
        return {"n": n, "L": L, "cw": cw, "block_w": block_w, "blocks": blocks, "rows": rows, "row_px": row_px}

    def _order(self) -> np.ndarray:
        """화면 행 순서: 1 많은 개체가 위, 같으면 0 적은 개체가 위."""
        a = self.gspec.get(self.G, "alleles")
        return np.lexsort(((a == ZERO).sum(1), -(a == ONE).sum(1)))

    def render(self) -> np.ndarray:
        lay = self._layout()
        n, L, cw, bw, B, R, rp = (lay[k] for k in ("n", "L", "cw", "block_w", "blocks", "rows", "row_px"))
        img = np.zeros((R * rp, B * bw, 3), dtype=np.uint8)
        if n == 0:
            return img
        a = self.gspec.get(self.G, "alleles")[self._order()]
        col = np.where((a == ONE)[..., None], COL_ONE, np.where((a == ZERO)[..., None], COL_ZERO, COL_Q))
        fmax = 1.0 + max(float(self.config["fit_gain"]), 1e-9)
        fit = self.fitness[self._order()]
        bar = (np.clip((fit - 1.0) / (fmax - 1.0), 0, 1) * 255).astype(np.uint8)
        for b in range(B):
            sl = slice(b * R, min((b + 1) * R, n))
            k = sl.stop - sl.start
            if k <= 0:
                break
            cells = np.repeat(np.repeat(col[sl], rp, axis=0), cw, axis=1)       # [k·rp, L·cw, 3]
            x0 = b * bw
            img[:k * rp, x0:x0 + L * cw] = cells
            img[:k * rp, x0 + L * cw:x0 + L * cw + FIT_BAR_PX] = np.repeat(bar[sl], rp)[:, None, None]
        return img

    def _pick(self, x: int, y: int, radius: int = 0) -> np.ndarray:
        """화면 좌표 → 개체 번호들 (반경 = 위아래 행 픽셀)."""
        lay = self._layout()
        b = x // lay["block_w"]
        if x < 0 or y < 0 or b >= lay["blocks"] or (x % lay["block_w"]) >= lay["L"] * lay["cw"] + FIT_BAR_PX:
            return np.zeros(0, dtype=np.int64)
        row = y // lay["row_px"]
        dr = int(radius) // lay["row_px"]
        rows = np.arange(row - dr, row + dr + 1)
        rows = rows[(rows >= 0) & (rows < lay["rows"])]
        disp = b * lay["rows"] + rows
        disp = disp[disp < lay["n"]]
        return self._order()[disp]

    # ------------------------------------------------------------------ 들여다보기
    def inspect(self, x: int, y: int) -> Inspection | None:
        hit = self._pick(x, y)
        if not len(hit):
            return None
        return self.inspect_id(self.lineage.ident(self.generation, int(hit[0])))

    def inspect_id(self, ent_id) -> Inspection | None:
        gen, i = self.lineage.split(ent_id)
        if gen != self.generation or i >= len(self.G):
            return None
        a = self.gspec.get(self.G[i], "alleles")
        shown = np.where(a == ONE, 1.0, np.where(a == ZERO, -1.0, 0.0)).astype(np.float32)
        T = int(self.found[i])
        return Inspection(
            id=int(ent_id), title=f"개체 {i} (세대 {gen})", pos=self.locate(ent_id),
            age=None, energy=float(self.fitness[i]),
            genome={"유전자 (1=+1, 0=−1, ?=0)": shown},
            lineage=self.lineage.ancestors(ent_id),
            info={"1 개수": int((a == ONE).sum()), "0 개수": int((a == ZERO).sum()), "? 개수": int((a == Q).sum()),
                  "적합도": round(float(self.fitness[i]), 3),
                  "정답 찾은 시도": T if T > 0 else "못 찾음"},
        )

    def locate(self, ent_id):
        gen, i = self.lineage.split(ent_id)
        if gen != self.generation or i >= len(self.G):
            return None
        lay = self._layout()
        disp = int(np.nonzero(self._order() == i)[0][0])
        b, row = divmod(disp, lay["rows"])
        return (b * lay["block_w"] + lay["L"] * lay["cw"] // 2, row * lay["row_px"] + lay["row_px"] // 2)

    # ------------------------------------------------------------------ 개입
    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value=None) -> str | None:
        idx = self._pick(x, y, radius)
        if not len(idx):
            return None
        a = self.gspec.get(self.G, "alleles")
        if tool == "erase":
            self.G[idx] = self.gspec.random(len(idx), self.rng)
            what = "무작위 유전자로 바꿈"
        elif tool == "inject":
            a[idx] = ONE
            what = "정답(모두 1)으로 바꿈"
        else:
            return None
        f, T = hn_fitness(self.gspec.get(self.G[idx], "alleles"), self.config["trials"],
                          self.config["fit_gain"], self.rng)
        self.fitness[idx] = f
        self.found[idx] = T
        return f"개체 {len(idx)}마리를 {what}"

    # ------------------------------------------------------------------ 현상 목표
    @classmethod
    def targets(cls) -> list[Target]:
        def check(res):
            ok = 0
            notes = []
            for r in res["기본"]:
                one0, one1 = r.series["frac_one"][0], r.mean_last("frac_one", 0.1)
                q0, q1 = r.series["frac_q"][0], r.mean_last("frac_q", 0.1)
                good = (one1 > one0 + 0.1) and (q1 < q0 - 0.05) and q1 > 0.0
                ok += good
                notes.append(f"1 {one0:.2f}→{one1:.2f}, ? {q0:.2f}→{q1:.2f}")
            n = len(res["기본"])
            return ok >= 0.8 * n, f"재현 {ok}/{n} — " + "; ".join(notes[:4])

        return [Target("hn_baldwin", "1 비율 증가와 ? 비율 감소가 재현된다 (?는 완전히 사라지지 않는다)", check,
                       preset="default", seeds=10, generations=50)]
