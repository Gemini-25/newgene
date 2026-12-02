"""실험 1 (Hinton·Nowlan, 먹이 학습) 핵심 로직 단위 테스트."""
import math

import numpy as np
import pytest

from leaps.core.runner import Runner
from leaps.experiments.e1_hinton_nowlan import ONE, Q, ZERO, HintonNowlan, hn_fitness
from leaps.experiments.e1_learning import BIAS, EAT, HUNGER, N_IN, N_OUT, FoodLearning


# ---------------------------------------------------------------------- Hinton·Nowlan
def test_hn_fitness_formula():
    rng = np.random.default_rng(0)
    L, trials, gain = 20, 1000, 19.0
    allone = np.full((5, L), ONE)
    f, T = hn_fitness(allone, trials, gain, rng)
    # ? 가 없으면 첫 시도에 성공: 남은 시도 999
    assert np.all(T == 1)
    assert np.allclose(f, 1 + gain * (trials - 1) / trials)
    # 0 자리가 하나라도 있으면 절대 못 찾는다 → f = 1
    bad = np.full((50, L), Q)
    bad[:, 3] = ZERO
    f, T = hn_fitness(bad, trials, gain, rng)
    assert np.all(f == 1.0) and np.all(T == 0)


def test_hn_fitness_matches_geometric_draw():
    """f = 1 + 19·n/1000, n = 1000 − T, T ~ Geometric(2^-q) (같은 난수로 직접 뽑은 값과 일치)."""
    a = np.full((200, 20), ONE)
    a[:, :6] = Q                                  # ? 6개 → 성공 확률 1/64
    f, T = hn_fitness(a, 1000, 19.0, np.random.default_rng(42))
    T_ref = np.random.default_rng(42).geometric(np.full(200, 0.5 ** 6))
    ok = T_ref <= 1000
    assert np.array_equal(T, np.where(ok, T_ref, 0))
    assert np.allclose(f, np.where(ok, 1 + 19.0 * (1000 - T_ref) / 1000, 1.0))
    # 평균 첫 성공 시도 ≈ 64
    assert 40 < T[T > 0].mean() < 90


def test_hn_fitness_few_trials_rarely_succeed():
    a = np.full((2000, 20), Q)                    # ? 20개, 시도 1번 → 거의 못 찾는다
    f, T = hn_fitness(a, 1, 19.0, np.random.default_rng(1))
    assert (T > 0).mean() < 0.01
    assert np.all(f == 1.0)                       # 시도 1번이면 찾아도 남은 시도 0 → f = 1


def test_hn_baldwin_effect_reproduces():
    """1 비율이 오르고 ? 비율이 내려간다 (?는 남는다). 0 은 사라진다."""
    r = Runner("e1hn", preset="default", seed=3)
    r.run(generations=40)
    _, one = r.series("frac_one")
    _, q = r.series("frac_q")
    _, zero = r.series("frac_zero")
    assert one[-1] > one[0] + 0.2
    assert q[-1] < q[0] - 0.05
    assert q[-1] > 0.05
    assert zero[-1] < 0.05


def test_hn_initial_ratios_and_inject_tool():
    exp = HintonNowlan(seed=0)
    a = exp.gspec.get(exp.G, "alleles")
    assert abs((a == Q).mean() - 0.5) < 0.02
    assert abs((a == ONE).mean() - 0.25) < 0.02
    img = exp.render()
    picked = exp._pick(2, img.shape[0] // 2, 3)     # 화면 행 순서는 개입 뒤 다시 정렬되므로 먼저 고른다
    assert len(picked) == 7
    msg = exp.intervene("inject", 2, img.shape[0] // 2, radius=3)
    assert msg
    assert np.all(exp.gspec.get(exp.G[picked], "alleles") == ONE)
    assert np.all(exp.found[picked] == 1)


# ---------------------------------------------------------------------- 먹이 학습
def _single(**over):
    cfg = {"n_pop": 4, "size": 16, "lifetime": 50, "food_density": 0.0, "food_regrow": 0.0, "explore": 0.0,
           "move_noise": 0.0}
    cfg.update(over)
    return FoodLearning(cfg, seed=1)


def _set_brain(exp, i, eat_w=None, bias=0.0, plastic=1.0, lr=1.0):
    W = np.zeros((N_IN + 1, N_OUT), dtype=np.float32)
    if eat_w is not None:
        W[:, EAT] = eat_w
    W[BIAS, EAT] += bias
    W[BIAS, 0] = 3.0                      # 이동: 제자리가 가장 크게 (가만히 있음)
    exp.gspec.set(exp.G[i], "brain_w", W.ravel())
    exp.gspec.set(exp.G[i], "brain_plastic", np.full(W.size, plastic))
    exp.gspec.set(exp.G[i], "brain_lr", [lr])
    exp.brains = exp.build_brains(exp.G)


@pytest.mark.parametrize("ate_good", [True, False])
def test_hebbian_learning_moves_toward_reward(ate_good):
    """독을 먹으면 그 색 → 먹기 가중치가 η 만큼 줄고, 영양이면 늘어난다 (Δw = η·r·x·y, y = 먹은 행동 1)."""
    exp = _single()
    lr = 0.7
    _set_brain(exp, 0, bias=3.5, lr=lr)   # 먹기 출력 ≈ 1 → 반드시 먹는다
    exp.alive[1:] = False
    exp.px[0], exp.py[0] = 5, 5
    good = int(exp.good[0])
    color = good if ate_good else 3 - good
    exp.food[0, 5, 5] = color
    w0 = exp.brains.flat[0].reshape(N_IN + 1, N_OUT)[color - 1, EAT]
    exp.step()
    assert exp.n_good[0] == (1 if ate_good else 0) and exp.n_bad[0] == (0 if ate_good else 1)
    w1 = exp.brains.flat[0].reshape(N_IN + 1, N_OUT)[color - 1, EAT]
    expected = w0 + (lr if ate_good else -lr)
    assert math.isclose(float(w1), float(expected), rel_tol=1e-5, abs_tol=1e-5)
    # 타고난 가중치는 그대로 (학습은 생애 동안만)
    assert np.array_equal(exp.brains.innate[0], exp.gspec.get(exp.G[0], "brain_w"))


def test_no_learning_without_plasticity_or_rate():
    for plastic, lr in ((-1.0, 1.0), (1.0, 0.0)):
        exp = _single()
        _set_brain(exp, 0, bias=3.5, plastic=plastic, lr=lr)
        exp.alive[1:] = False
        exp.px[0], exp.py[0] = 5, 5
        exp.food[0, 5, 5] = 3 - int(exp.good[0])
        before = exp.brains.flat[0].copy()
        exp.step()
        assert exp.n_bad[0] == 1
        assert np.array_equal(before, exp.brains.flat[0])


def test_learning_costs_energy_in_proportion_to_rate():
    exp = _single(metabolism=0.0, learn_cost=0.1, energy0=5.0)
    for i, lr in enumerate((0.0, 0.5, 1.0, 2.0)):
        _set_brain(exp, i, lr=lr)
        exp.gspec.set(exp.G[i], "brain_lr", [lr])
    exp.brains = exp.build_brains(exp.G)
    e0 = exp.energy.copy()
    exp.step()
    lrs = exp.brains.eta[:, 0]
    assert np.allclose(e0 - exp.energy, 0.1 * lrs, atol=1e-6)


def test_instinct_accuracy_measure():
    exp = _single()
    good = np.array([1])
    W = np.zeros((1, N_IN + 1, N_OUT), dtype=np.float32)
    W[0, 0, EAT], W[0, 1, EAT] = 4.0, -4.0          # A 먹고 B 안 먹음
    assert exp.accuracy_scores(W.reshape(1, -1), good)[0] > 0.99
    assert exp.accuracy_scores(W.reshape(1, -1), np.array([2]))[0] < 0.01
    assert math.isclose(exp.accuracy_scores(np.zeros((1, W[0].size)), good)[0], 0.5)
    # 배고픔 입력은 PROBE_HUNGER 로 들어간다: 양쪽에 같은 영향 → 정답률은 0.5 근처 유지
    W2 = np.zeros_like(W)
    W2[0, HUNGER, EAT] = 3.0
    assert math.isclose(exp.accuracy_scores(W2.reshape(1, -1), good)[0], 0.5)


def test_swap_period_and_events():
    exp = FoodLearning({"n_pop": 4, "size": 16, "lifetime": 2, "period": 10}, seed=0)
    g0 = int(exp.good[0])
    swaps = []
    for _ in range(2 * 25):
        for e in exp.step():
            if e.kind == "swap":
                assert not e.notify
                swaps.append(e.generation)
    assert exp.generation == 25
    assert swaps == [10, 20]
    assert int(exp.good[0]) == g0           # 두 번 바뀌어 제자리
    never = FoodLearning({"n_pop": 4, "size": 16, "lifetime": 1, "period": 0}, seed=0)
    for _ in range(30):
        assert not [e for e in never.step() if e.kind == "swap"]
    every = FoodLearning({"n_pop": 4, "size": 16, "lifetime": 1, "period": 1}, seed=0)
    seen = []
    for _ in range(6):
        every.step()
        seen.append(int(every.good[0]))
    assert all(a != b for a, b in zip(seen, seen[1:]))


def test_metrics_only_at_generation_end():
    exp = FoodLearning({"n_pop": 6, "size": 16, "lifetime": 5}, seed=0)
    recorded = []
    for _ in range(15):
        exp.step()
        recorded.append(bool(exp.metrics()))
    assert recorded == [False, False, False, False, True] * 3
    m = None
    exp2 = FoodLearning({"n_pop": 6, "size": 16, "lifetime": 1}, seed=0)
    exp2.step()
    m = exp2.metrics()
    for k in ("lr_mean", "instinct", "learned", "accuracy", "fitness", "lr_P10", "inst_P10"):
        assert k in m and np.isfinite(m[k])


def test_compare_mode_runs_four_conditions_tiled():
    exp = FoodLearning({"compare": True, "n_pop": 6, "size": 16, "lifetime": 3, "cell_px": 2}, seed=0)
    assert exp.periods == [1, 10, 100, 0] and len(exp.G) == 24
    img = exp.render()
    assert img.shape == (2 * 32 + 2, 2 * 32 + 2, 3)
    for _ in range(3):
        exp.step()
    m = exp.metrics()
    for lab in ("P1", "P10", "P100", "Pinf"):
        assert f"lr_{lab}" in m and f"inst_{lab}" in m
    # 오른쪽 아래 칸(P=∞)을 누르면 그 조건 개체가 잡힌다
    i = int(np.nonzero((exp.cond == 3) & exp.alive)[0][0])
    x, y = exp._to_px(i)
    ins = exp.inspect(x, y)
    assert ins is not None and "∞" in ins.title


def test_period_short_vs_stable_selects_different_learning():
    """짧게: P=1 은 학습률이 오르고, P=∞ 는 본능 정답률이 오른다 (작은 설정, 60세대)."""
    over = {"n_pop": 80, "size": 32, "lifetime": 40, "mutation": 0.1}
    r1 = Runner("e1", preset="default", seed=0, overrides={**over, "period": 1}, snapshot_every=10 ** 9)
    r1.run(generations=60)
    rinf = Runner("e1", preset="default", seed=0, overrides={**over, "period": 0}, snapshot_every=10 ** 9)
    rinf.run(generations=60)
    _, inst_inf = rinf.series("instinct", x="generation")
    _, lr1 = r1.series("lr_mean", x="generation")
    _, lrinf = rinf.series("lr_mean", x="generation")
    assert inst_inf[-10:].mean() > 0.75
    assert lr1[-10:].mean() > lrinf[-10:].mean()
