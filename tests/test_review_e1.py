"""실험 1-2 (먹이 학습) 검토 회귀 테스트: [6] 뒤바뀜 주기 실시간 반영·P 프리셋, [7] 본능화 판정, [8] 지우개 적합도."""
import numpy as np
import pytest

from leaps.core.batch import RunResult
from leaps.core.params import build_config
from leaps.core.runner import Runner
from leaps.experiments.e1_learning import COMPARE_PERIODS, FoodLearning

SMALL = {"n_pop": 4, "size": 16, "lifetime": 1, "compare": False}


def _swaps(exp, n):
    out = []
    for _ in range(n):
        out += [e for e in exp.step() if e.kind == "swap"]
    return out


# ---------------------------------------------------------------------- [6] period 실시간 반영
def test_period_live_change_applies_to_simulation():
    """period 를 10 → 1 로 바꾸면 다음 세대부터 매 세대 뒤바뀐다 (예전 P 로 계속 돌지 않는다)."""
    exp = FoodLearning({**SMALL, "period": 10}, seed=0)
    assert not _swaps(exp, 3)                      # P=10: 3세대 안에는 안 바뀜
    exp.set_param("period", 1)
    assert exp.periods == [1]
    seen = []
    for _ in range(4):
        exp.step()
        seen.append(int(exp.good[0]))
    assert all(a != b for a, b in zip(seen, seen[1:]))


def test_period_live_change_to_never_stops_swaps():
    exp = FoodLearning({**SMALL, "period": 1}, seed=0)
    assert len(_swaps(exp, 2)) == 2
    exp.set_param("period", 0)
    g = int(exp.good[0])
    assert not _swaps(exp, 25)
    assert int(exp.good[0]) == g


def test_period_ignored_in_compare_mode():
    exp = FoodLearning({"compare": True, "n_pop": 4, "size": 16, "lifetime": 1, "cell_px": 2}, seed=0)
    exp.set_param("period", 1)
    assert exp.periods == list(COMPARE_PERIODS)
    help_text = FoodLearning.param("period").help
    assert "비교" in help_text and "무시" in help_text


def test_period_change_is_reproduced_by_rewind_replay():
    """실행 중 period 변경은 기록되고, 되감았다 다시 가도 같은 결과 (상태·재생 결정성)."""
    r = Runner("e1", preset="default", seed=2, overrides={**SMALL, "n_pop": 6, "lifetime": 3},
               snapshot_every=5)
    r.run(generations=3)
    r.set_param("period", 1)
    r.run(generations=6)
    end = r.step_count
    good, G, periods = r.exp.good.copy(), r.exp.G.copy(), list(r.exp.periods)
    assert periods == [1]
    r.seek(r.base_step + 1)
    assert r.exp.periods == [10]                   # 바꾸기 전 시점은 예전 P
    r.seek(end)
    assert r.exp.periods == [1]
    assert np.array_equal(r.exp.good, good) and np.array_equal(r.exp.G, G)


@pytest.mark.parametrize("name,period", [("p1", 1), ("p10", 10), ("p100", 100), ("pinf", 0)])
def test_period_presets(name, period):
    """명세 4쪽: P (매 생애 / 10 / 100 / 안 바뀜) 를 화면의 프리셋 버튼으로 고른다."""
    assert name in FoodLearning.presets
    cfg = build_config(FoodLearning.params, FoodLearning.presets, name)
    assert cfg["period"] == period and cfg["compare"] is False
    r = Runner("e1", preset=name, seed=0, overrides={"n_pop": 4, "size": 16, "lifetime": 1},
               snapshot_every=10 ** 9)
    assert r.exp.periods == [period]


# ---------------------------------------------------------------------- [7] 본능화 판정
def _assim_check():
    return next(t for t in FoodLearning.targets() if t.name == "assimilation").check


def _rr(lr, inst):
    return RunResult("e1", "default", 0, {}, {"lr_mean": np.asarray(lr, dtype=float),
                                               "instinct": np.asarray(inst, dtype=float)}, {}, {})


N_GEN = 300
INST_UP = np.linspace(0.5, 0.95, N_GEN)


def _judge(lr, inst=INST_UP):
    ok, msg = _assim_check()({"안 바뀜": [_rr(lr, inst) for _ in range(10)]})
    assert isinstance(msg, str)
    return ok


def test_assim_rejects_rising_learning_rate():
    """학습률이 계속 오르면 '학습률이 내려간다' 가 아니다 (예전 판정: 끝 평균 < 최댓값 이라 통과했다)."""
    assert not _judge(np.linspace(0.2, 0.6, N_GEN))


def test_assim_rejects_flat_noisy_learning_rate():
    rng = np.random.default_rng(0)
    assert not _judge(0.2 + 0.005 * rng.standard_normal(N_GEN))


def test_assim_accepts_real_decline():
    # 단조 하강
    assert _judge(np.linspace(0.2, 0.05, N_GEN))
    # 올랐다가 내려감 (볼드윈 효과의 전형)
    rise = np.linspace(0.2, 0.4, 60)
    fall = np.linspace(0.4, 0.08, N_GEN - 60)
    assert _judge(np.concatenate([rise, fall]))


def test_assim_still_requires_instinct_rise():
    assert not _judge(np.linspace(0.2, 0.05, N_GEN), inst=np.full(N_GEN, 0.5))


# ---------------------------------------------------------------------- [8] 지우개 적합도
def test_erased_individual_has_zero_fitness_and_is_not_elite():
    """지우개로 제거한 개체는 적합도 0 — 에너지가 많았어도 엘리트 부모가 되지 않는다."""
    cfg = {"n_pop": 4, "size": 16, "lifetime": 2, "food_density": 0.0, "food_regrow": 0.0,
           "metabolism": 0.0, "learn_cost": 0.0, "elite": 1, "compare": False, "cell_px": 4}
    exp = FoodLearning(cfg, seed=3)
    exp.px[:] = [2, 10, 2, 10]
    exp.py[:] = [2, 2, 10, 10]
    exp.energy[:] = [40.0, 5.0, 3.0, 1.0]           # 0 번이 가장 부자 → 지우개로 제거
    G0 = exp.G.copy()
    x, y = exp._to_px(0)
    msg = exp.intervene("erase", x, y, radius=1)
    assert msg and "개체 1" in msg
    assert not exp.alive[0] and exp.alive[1:].all()
    assert exp.energy[0] == 0.0
    exp.step()
    exp.step()                                      # 생애 끝 → 다음 세대
    assert exp.generation == 1
    assert exp.lineage.hist[-1][0] == 1             # 엘리트 = 살아 있는 개체 중 최고 (1 번)
    assert np.array_equal(exp.G[0], G0[1])
    assert not np.array_equal(exp.G[0], G0[0])
