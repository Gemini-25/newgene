"""실험 4 (언어의 탄생) 핵심 로직 단위 테스트: 섬, 들림, 피난처, 신호 끄기, 먹이 나눔, 상호정보량 측정, 합체 훅."""
import numpy as np
import pytest

from leaps.experiments._common import SampleRing, box_sum, js_divergence
from leaps.experiments.e4_language import PredatorType, Language, island_layout

BASE = {"size": 32, "n_init": 20, "n_islands": 1, "pred_rate": 0.0, "act_noise": 0.0}


def make(**over):
    cfg = dict(BASE)
    cfg.update(over)
    return Language(cfg, seed=0)


def place(exp, xs, ys):
    """개체를 len(xs) 마리로 줄이고 위치를 정한다."""
    k = len(xs)
    idx = np.arange(k)
    for name in ("G", "energy", "age", "ids", "sig", "hurt", "reward"):
        setattr(exp, name, getattr(exp, name)[idx])
    exp.brains = exp.brains.select(idx)
    exp.px = np.asarray(xs, dtype=np.int64)
    exp.py = np.asarray(ys, dtype=np.int64)


# ---------------------------------------------------------------------- 격자 도우미
def test_island_layout():
    ids, wall = island_layout(16, 16, 2)
    assert wall[:, 0].all() and wall[:, 8].all() and wall.sum() == 32
    assert ids[3, 4] == 0 and ids[3, 12] == 1
    ids, wall = island_layout(16, 16, 4)
    assert set(np.unique(ids)) == {0, 1, 2, 3}
    assert ids[3, 3] == 0 and ids[3, 12] == 1 and ids[12, 3] == 2 and ids[12, 12] == 3
    ids, wall = island_layout(16, 16, 1)
    assert not wall.any() and not ids.any()


def test_box_sum_torus_and_js():
    a = np.zeros((10, 10), dtype=np.float32)
    a[0, 0] = 1
    s = box_sum(a, 1)
    assert s.sum() == 9 and s[9, 9] == 1 and s[1, 1] == 1 and s[2, 2] == 0
    assert js_divergence([1, 0], [1, 0]) == 0.0
    assert abs(js_divergence([1, 0], [0, 1]) - 1.0) < 1e-9


def test_sample_ring_keeps_latest():
    r = SampleRing(5, ("a",))
    r.push(a=np.arange(3))
    r.push(a=np.arange(3, 8))
    (a,) = r.view("a")
    assert list(a) == [3, 4, 5, 6, 7] and r.total == 8


# ---------------------------------------------------------------------- 들림
def test_hearing_radius_self_and_islands():
    exp = make(hear_radius=3)
    place(exp, [10, 13, 14, 11], [10, 10, 10, 13])
    exp.sig[:] = 0
    exp.sig[0] = 2                                   # 개체 0 이 신호 2
    h = exp._hearing()
    assert h.shape == (4, exp.K)
    assert h[0].sum() == 0                           # 자기 신호는 안 들린다
    assert h[1, 1] == 1 and h[3, 1] == 1             # 체비쇼프 거리 3 안
    assert h[2].sum() == 0                           # 거리 4 → 안 들린다
    exp.config["signals_off"] = True
    assert exp._hearing().sum() == 0
    # 섬 경계 장벽 너머로는 안 들린다
    exp2 = make(n_islands=2, hear_radius=4)          # 장벽: x = 0, 16
    place(exp2, [14, 18], [5, 5])
    exp2.sig[:] = [1, 0]
    assert exp2._hearing()[1].sum() == 0


# ---------------------------------------------------------------------- 포식자와 피난처
def test_refuge_protects_only_from_its_predator():
    exp = make(kill_prob=1.0, pred_speed=0.0, pred_detect=1.0)
    for pt in exp.ptypes:
        exp.grid[pt.refuge][...] = 0
    exp.grid["bush"][5, 5] = 1                       # 개체 0 은 덤불 위
    place(exp, [5, 20], [5, 20])
    sky, ground = 0, 1
    exp._add_predators([6, 21], [5, 20], [sky, ground])   # 각각 바로 옆
    out = exp._predators_step()
    assert out["escaped"][0] and not out["killed"][0]     # 덤불은 하늘 포식자를 피한다
    assert out["killed"][1]                                # 맨땅의 개체는 땅 포식자에게 잡힌다
    r = exp.compute_reward(out)
    assert r[0] > 0 and r[1] < 0


def test_signal_raises_detection():
    """신호를 내면 포식자 눈에 띌 확률이 오른다 (알아챌 확률 0 + 신호 가산 1 → 신호 낸 개체만 표적)."""
    exp = make(pred_detect=0.0, sig_visibility=1.0, pred_speed=1.0, kill_prob=1.0, pred_vision=6)
    for pt in exp.ptypes:
        exp.grid[pt.refuge][...] = 0
    place(exp, [10, 20], [10, 20])
    exp.sig[:] = [1, 0]
    exp._add_predators([13, 23], [10, 20], [1, 1])
    p0 = exp.pred.copy()
    exp._predators_step()
    # 신호 낸 개체 쪽 포식자는 다가가고(x 13 → 12), 다른 포식자는 무작위
    assert exp.pred[0, 0] == 12 and exp.pred[0, 1] == 10
    assert p0[0, 0] == 13


def test_signals_off_silences_everyone():
    exp = make(signals_off=True, init_silence=0.0, n_init=60)
    for _ in range(5):
        exp.step()
        assert not exp.sig.any()
    exp2 = make(ablate_at=3, init_silence=0.0, n_init=60)
    kinds = []
    for _ in range(6):
        kinds += [e.kind for e in exp2.step()]
    assert "ablate" in kinds and not exp2.sig.any()


def test_food_sharing_by_alignment():
    for align, own, other in ((1.0, 2.0, 2.0), (0.0, 4.0, 0.0)):
        exp = make(alignment=align, share_frac=0.5, food_value=4.0, hear_radius=3)
        place(exp, [5, 6, 20], [5, 5, 20])
        ate = np.array([True, False, False])
        gain = exp._share_food(ate)
        assert np.allclose(gain, [own, other, 0.0])


# ---------------------------------------------------------------------- 측정
def _fill(exp, sig, ctx, isl):
    exp.ms.push(sig=np.asarray(sig), ctx=np.asarray(ctx), isl=np.asarray(isl))


def test_mutual_information_meaning_detection():
    exp = make(ev_min_samples=100, ev_mi_z=3.0, ev_mi_margin=0.05)
    rng = np.random.default_rng(0)
    typ = rng.integers(0, 2, 600)
    _fill(exp, sig=typ * 2, ctx=typ + 1, isl=np.zeros(600, int))     # 하늘 → 신호 0, 땅 → 신호 2
    exp._measure()
    st = exp.mstat
    assert abs(st["mi_meaning"] - 1.0) < 0.01                         # 완전한 대응 = 1 비트
    assert st["mi_meaning_base"] < 0.02
    assert exp.meaning_reached()
    events = exp.detect_events()
    assert [e.kind for e in events] == ["meaning"]

    exp2 = make(ev_min_samples=100)
    _fill(exp2, sig=rng.integers(0, 4, 600), ctx=rng.integers(1, 3, 600), isl=np.zeros(600, int))
    exp2._measure()
    assert exp2.mstat["mi_meaning"] < exp2.mstat["mi_meaning_base"] + 4 * exp2.mstat["mi_meaning_sd"] + 0.01
    assert not exp2.meaning_reached()


def test_understanding_mi_and_dialect():
    exp = make(n_islands=2, ev_min_samples=40, ev_dialect=0.5)
    rng = np.random.default_rng(1)
    heard = rng.integers(0, 4, 500)
    exp.mu.push(heard=heard, beh=(heard % 2) + 1)          # 신호에 따라 덤불/나무로 간다
    typ = rng.integers(0, 2, 800)
    isl = rng.integers(0, 2, 800)
    sig = np.where(isl == 0, typ, 3 - typ)                 # 섬 0: 하늘=0 땅=1, 섬 1: 하늘=3 땅=2
    _fill(exp, sig=sig, ctx=typ + 1, isl=isl)
    exp._measure()
    assert exp.mstat["mi_understand"] > 0.9
    assert exp.mstat["dialect"] > 0.99
    kinds = [e.kind for e in exp.detect_events()]
    assert kinds == ["meaning", "dialect"]
    norm, rows, cols, raw = exp.dictionary()
    assert norm.shape == (2 * exp.K, 3) and len(rows) == 2 * exp.K and len(cols) == 3


def test_survival_measure_counts_kills_over_exposure():
    exp = make()
    exp._push_survival(1, 10)          # 틱마다 한 번 (창 칸 = 스텝 번호)
    exp.step_count += 1
    exp._push_survival(0, 10)
    assert abs(exp.survival() - 0.95) < 1e-9
    m = exp.metrics()
    assert m["pred_kills"] == 1 and m["pred_expo"] == 20


# ---------------------------------------------------------------------- 상태와 합체 훅
def test_state_roundtrip_keeps_recurrent_state():
    exp = make(n_init=40)
    for _ in range(5):
        exp.step()
    st = exp.get_state()
    assert "brains" not in st and "_brain_h" in st
    h = exp.brains.h.copy()
    exp.step()
    exp.set_state(st)
    assert np.array_equal(exp.brains.h, h)
    assert np.array_equal(exp.brains.innate, exp.gspec.get(exp.G, "brain_w"))


class _Fusion(Language):
    """합체 B 흉내: 가소성 + 포식자 종류 칸 3개."""

    max_predator_types = 3
    plastic = True


def test_fusion_hooks_plasticity_and_new_predator_type():
    exp = _Fusion(dict(BASE, n_init=30, pred_rate=0.2), seed=0)
    assert "brain_plastic" in exp.gspec and "brain_lr" in exp.gspec
    n_in = exp.bspec.n_in
    snake = PredatorType("snake", "뱀", "rock", "바위", (90, 200, 90), (120, 120, 120))
    k = exp.add_predator_type(snake, density=0.05)
    assert k == 2 and "rock" in exp.grid and exp.grid["rock"].sum() > 0
    assert exp.input_size() == n_in                          # 시야 입력 크기는 그대로
    exp.intervene("pred_snake", 5 * exp.config["cell_px"], 5 * exp.config["cell_px"])
    assert (exp.pred[:, 2] == 2).any()
    for _ in range(30):
        exp.step()
    with pytest.raises(ValueError):
        exp.add_predator_type(PredatorType("x", "x", "rock", "바위", (0, 0, 0), (0, 0, 0)))
    # 보상이 있으면 학습한다 (가소성 켬, 학습률 > 0)
    exp.gspec.set(exp.G, "brain_plastic", 1.0)
    exp.gspec.set(exp.G, "brain_lr", 0.5)
    exp.brains = exp.build_brains(exp.G)
    n = len(exp.px)
    x = exp._inputs(exp._vision(), exp._hearing())
    exp.brains.forward(x)
    post = np.zeros((n, exp.bspec.n_out), dtype=np.float32)
    post[:, 0] = 1.0
    before = exp.brains.flat.copy()
    exp.learn(np.ones(n, dtype=np.float32), {"post": post})
    assert not np.array_equal(before, exp.brains.flat)


def test_default_e4_does_not_learn():
    exp = make(n_init=20)
    before = exp.brains.flat.copy()
    exp.brains.forward(exp._inputs(exp._vision(), exp._hearing()))
    exp.learn(np.ones(len(exp.px), dtype=np.float32), {"post": np.ones((len(exp.px), exp.bspec.n_out))})
    assert np.array_equal(before, exp.brains.flat)


def test_render_scaled_and_click_maps_to_cells():
    exp = make(n_init=10, cell_px=4)
    img = exp.render()
    assert img.shape == (32 * 4, 32 * 4, 3)
    x, y = exp._to_px(exp.px[0], exp.py[0])
    ins = exp.inspect(x, y)
    assert ins is not None and ins.pos == (x, y)
    assert any(k.startswith("입력") for k in ins.brain)
