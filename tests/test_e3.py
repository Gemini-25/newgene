"""실험 3 (인공 배아 발생) 단위 테스트: 목표 모양, 적합도, 재생 손상, 백엔드 전환, 그리기·지우개 도구."""
import math

import numpy as np
import pytest

from leaps.core.backend import NUMPY, get_backend
from leaps.core.develop import (
    PALETTE,
    NCAEngine,
    NCASpec,
    alive_mask,
    cell_activations,
    cell_type_counts,
    channel_cell_types,
    classify_cells,
)
from leaps.core.runner import Runner
from leaps.experiments.e3_embryo import (
    COLOR_NAMES,
    Embryo,
    cut_masks,
    make_target,
    overgrowth,
    pixel_match,
)


def _state_from_target(mask, rgb, C=12):
    st = np.zeros((C,) + mask.shape, dtype=np.float32)
    st[0][mask] = 1.0
    st[1:4] = np.where(mask[None], rgb, 0.0)
    return st


# ---------------------------------------------------------------------- 목표 모양
def test_target_shapes():
    H = W = 40
    for kind in ("flag", "circle", "ring", "cross"):
        m, rgb = make_target(kind, H, W, 0.6)
        assert m.shape == (H, W) and m.dtype == bool and rgb.shape == (3, H, W)
        assert 50 < m.sum() < H * W // 2, kind
        assert np.all(rgb[:, ~m] == 0)
    # 프랑스 국기: 왼쪽부터 파랑·흰색·빨강 세 줄무늬, 가운데가 흰색
    m, rgb = make_target("flag", H, W, 0.6)
    ys, xs = np.nonzero(m)
    row = ys[0]
    cols = np.unique(xs)
    colors = [tuple(rgb[:, row, x]) for x in cols]
    assert colors[0] == PALETTE["blue"] and colors[-1] == PALETTE["red"]
    assert tuple(rgb[:, H // 2, W // 2]) == PALETTE["white"]
    assert len({c for c in colors}) == 3
    # 고리는 가운데(씨앗 자리)가 비고, 원은 차 있다
    assert not make_target("ring", H, W)[0][H // 2, W // 2]
    assert make_target("circle", H, W)[0][H // 2, W // 2]
    # 십자는 상하좌우 대칭
    c = make_target("cross", 41, 41)[0]
    assert np.array_equal(c, c[::-1]) and np.array_equal(c, c[:, ::-1]) and np.array_equal(c, c.T)
    # 그린 모양: 그림판 그대로, 색 번호 → 기준 색
    cv = np.zeros((H, W), dtype=np.int8)
    cv[3:6, 4:9] = COLOR_NAMES.index("red") + 1
    m, rgb = make_target("drawn", H, W, canvas=cv)
    assert m.sum() == 15 and tuple(rgb[:, 4, 5]) == PALETTE["red"]
    # 크기 조정값
    assert make_target("circle", H, W, 0.3)[0].sum() < make_target("circle", H, W, 0.8)[0].sum()


# ---------------------------------------------------------------------- 적합도
def test_pixel_match_definition():
    m, rgb = make_target("flag", 24, 24, 0.6)
    perfect = _state_from_target(m, rgb)
    assert pixel_match(perfect, m, rgb) == pytest.approx(1.0)
    empty = np.zeros_like(perfect)
    assert pixel_match(empty, m, rgb) == 0.0
    # 넘치게 자라면(목표 밖 세포) 일치도가 줄고 과성장이 생긴다
    over = perfect.copy()
    over[0] = 1.0
    assert pixel_match(over, m, rgb) == pytest.approx(m.sum() / m.size)
    assert overgrowth(over[None], m)[0] == pytest.approx((m.size - m.sum()) / m.sum())
    assert overgrowth(perfect[None], m)[0] == 0.0
    # 모양은 맞는데 색이 완전히 틀리면 0, 절반 틀리면 그 사이
    wrong = perfect.copy()
    wrong[1:4][:, m] = -rgb[:, m]
    assert pixel_match(wrong, m, rgb, color_tol=1.0) == 0.0
    half = perfect.copy()
    half[1:4][:, m] = rgb[:, m] * 0.5
    v = pixel_match(half, m, rgb, color_tol=1.0)
    assert 0.0 < v < 1.0
    # 배치와 하나 모두
    b = pixel_match(np.stack([perfect, empty]), m, rgb)
    assert b.shape == (2,) and b[0] == pytest.approx(1.0) and b[1] == 0.0
    # 목표·배아 둘 다 비면 1
    assert pixel_match(empty, np.zeros_like(m), rgb) == 1.0


def test_cut_masks_remove_requested_fraction():
    m, rgb = make_target("circle", 32, 32, 0.7)
    st = np.stack([_state_from_target(m, rgb)] * 3)
    for frac in (0.3, 0.5, 0.8):
        for ang in (0.0, 1.0, 4.0):
            cm = cut_masks(st, frac, ang)
            got = (cm & m).sum(axis=(1, 2)) / m.sum()
            assert np.all(np.abs(got - frac) < 0.08), (frac, ang, got)
    # 산 세포가 없으면 가운데를 지나는 반쪽
    cm = cut_masks(np.zeros_like(st), 0.5, 0.0)
    assert 0.4 < cm[0].mean() < 0.6


def test_evaluate_fitness_components():
    e = Embryo(preset="test", seed=1)
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.3, (5, e.spec.n_weights)).astype(np.float32)
    c = e.config
    ev = e._evaluate(X)
    for k in ("fitness", "match", "keep", "over", "regen", "recovery", "cells"):
        assert ev[k].shape == (5,) and np.all(np.isfinite(ev[k])), k
    expect = c["w_match"] * ev["match"] + c["w_keep"] * ev["keep"] - c["overgrow"] * ev["over"] \
        + c["w_regen"] * ev["regen"]
    assert np.allclose(ev["fitness"], expect)
    assert np.all((ev["match"] >= 0) & (ev["match"] <= 1))
    assert np.all((ev["recovery"] >= 0) & (ev["recovery"] <= 1))
    # T 시점 일치도는 같은 가중치로 다시 키워도 같다 (결정적)
    st = e.engine.grow(X, c["T"])["final"]
    assert np.allclose(e._match(st), ev["match"])
    # 재생 옵션을 끄면 재생 항이 빠진다
    e.config["regen"] = False
    ev2 = e._evaluate(X)
    assert np.all(ev2["regen"] == 0) and np.all(ev2["recovery"] == 0)
    assert np.allclose(ev2["fitness"], c["w_match"] * ev2["match"] + c["w_keep"] * ev2["keep"]
                       - c["overgrow"] * ev2["over"])
    assert np.allclose(ev2["match"], ev["match"])     # T 까지는 같다
    # 과성장 벌점을 키우면 적합도는 줄거나 같다
    e.config["overgrow"] = 5.0
    ev3 = e._evaluate(X)
    assert np.all(ev3["fitness"] <= ev2["fitness"] + 1e-12)


def test_grow_damage_at_zero_and_backends_agree():
    spec = NCASpec(height=14, width=14, n_channels=8, hidden=8, fire_rate=0.6)
    W = np.random.default_rng(3).normal(0, 0.4, (3, spec.n_weights)).astype(np.float32)
    st = np.random.default_rng(4).random((3, 8, 14, 14)).astype(np.float32)
    masks = np.zeros((3, 14, 14), dtype=bool)
    masks[:, :, :7] = True
    out = NCAEngine(spec).grow(W, 0, state=st, damage_at=0, damage_masks=masks)
    assert np.all(out["final"][:, :, :, :7] == 0) and np.array_equal(out["final"][:, :, :, 7:], st[:, :, :, 7:])
    a = NCAEngine(spec).grow(W, 8, state=st, damage_at=0, damage_masks=masks, record_every=4,
                             rng=np.random.default_rng(9))
    a2 = NCAEngine(spec).grow(W, 8, state=st, damage_at=0, damage_masks=masks, record_every=4,
                              rng=np.random.default_rng(9))
    assert np.array_equal(a["final"], a2["final"])     # 같은 rng → 같은 결과 (확률적 갱신 포함)
    assert len(a["history"]) == 3
    pytest.importorskip("torch")
    t = NCAEngine(spec, get_backend("torch")).grow(W, 8, state=st, damage_at=0, damage_masks=masks,
                                                   record_every=4, rng=np.random.default_rng(9))
    assert np.allclose(a["final"], t["final"], atol=1e-4)


def test_cell_activations_match_engine_step():
    spec = NCASpec(height=10, width=10, n_channels=6, hidden=5)
    W = np.random.default_rng(5).normal(0, 0.5, (1, spec.n_weights)).astype(np.float32)
    eng = NCAEngine(spec)
    st = eng.grow(W, 4)["final"]
    nxt = eng.grow(W, 1, state=st)["final"]
    act = cell_activations(spec, W[0], st[0], 5, 5)
    assert act["features"].shape == (4, 6) and act["hidden"].shape == (5,) and act["delta"].shape == (6,)
    if alive_mask(st[0])[5, 5] and alive_mask(nxt[0])[5, 5]:
        expect = np.clip(st[0, :, 5, 5] + act["delta"], -1, 1)
        expect[0] = np.clip(expect[0], 0, 1)
        assert np.allclose(nxt[0, :, 5, 5], expect, atol=1e-5)


def test_cell_type_helpers():
    st = np.zeros((2, 8, 4, 4), dtype=np.float32)
    st[:, 0, 0, 0] = 1.0
    st[:, 1:4, 0, 0] = PALETTE["red"]
    st[:, 0, 1, 1] = 1.0
    st[:, 1:4, 1, 1] = (0.9, 0.8, 1.0)       # 흰색에 가까움
    st[:, 5, 1, 1] = 0.7
    kinds = classify_cells(st)
    names = list(PALETTE)
    assert kinds.shape == (2, 4, 4)
    assert kinds[0, 0, 0] == names.index("red") and kinds[0, 1, 1] == names.index("white")
    assert kinds[0, 2, 2] == -1
    two = classify_cells(st[0], palette=[PALETTE["red"], PALETTE["white"]])
    assert two[0, 0] == 0 and two[1, 1] == 1
    cnt = cell_type_counts(st, palette=[PALETTE["red"], PALETTE["white"]])
    assert cnt.shape == (2, 2) and cnt[0].tolist() == [1, 1]
    ct = channel_cell_types(st[0], channel=5, threshold=0.5)
    assert ct[1, 1] == 2 and ct[0, 0] == 1 and ct[2, 2] == 0


# ---------------------------------------------------------------------- 실험
def test_backend_switch_and_determinism():
    res = {}
    for mode in ("numpy", "torch"):
        runs = []
        for _ in range(2):
            e = Embryo(preset="test", seed=2, config={"compute": mode})
            for _ in range(2):
                e.step()
            runs.append(e)
        assert runs[0].metrics() == runs[1].metrics()
        assert np.array_equal(runs[0].render(), runs[1].render())
        res[mode] = runs[0]
    assert res["numpy"].engine.backend is NUMPY
    assert res["torch"].engine.backend.name in ("torch-cpu", "cuda", "numpy")   # torch 가 없으면 NumPy 로
    # 두 백엔드는 부동소수점 오차 안에서 같은 진화를 한다 (2세대 정도면 거의 같다)
    assert abs(res["numpy"].metrics()["best_match"] - res["torch"].metrics()["best_match"]) < 0.05


def test_auto_backend_respects_env(monkeypatch):
    from leaps.core import backend as bk

    bk.get_backend.cache_clear()
    monkeypatch.setenv("LEAPS_BACKEND", "numpy")
    try:
        e = Embryo(preset="test", seed=0)
        assert e.engine.backend.name == "numpy"
        e.step()
        assert e.generation == 1
    finally:
        bk.get_backend.cache_clear()


def test_mutation_scales_search_width():
    e = Embryo(preset="test", seed=0, config={"mutation": 0.0})
    seen = []
    orig = e._evaluate

    def spy(X):
        seen.append(X.copy())
        return orig(X)

    e._evaluate = spy
    e.step()
    X = seen[0]
    assert np.allclose(X, X[0])                   # 탐색 폭 0 → 모두 ES 평균
    e.set_param("mutation", 2.0)
    e.step()
    lam = e.es.lam
    spread = np.std(seen[1][:lam], axis=0).mean()
    assert spread > 0


def test_generation_metrics_and_gallery():
    e = Embryo(preset="test", seed=0)
    for _ in range(5):
        e.step()
    assert e.generation == 5
    m = e.metrics()
    for k in ("best_fitness", "mean_fitness", "best_match", "mean_match", "best_keep", "best_regen", "sigma"):
        assert k in m and math.isfinite(m[k])
    assert m["best_fitness"] >= m["mean_fitness"] - 1e-9 or e.champ_gen < e.generation
    pd = e.panel_data()
    assert len(pd["gallery"]["images"]) >= 2
    assert pd["signal"]["data"].shape == (16, 16)
    # 진화를 끄면 세대가 늘지 않고 지표도 기록하지 않는다 (관찰 배아만 자란다)
    e.set_param("evolve", False)
    age = e.obs_age
    e.step()
    assert e.generation == 5 and e.metrics() == {}
    assert e.obs_age != age or e.obs_w is None


def test_view_time_shows_champion_history():
    e = Embryo(preset="test", seed=0)
    for _ in range(3):
        e.step()
    e.set_param("view_time", 0)
    st, what, age = e._display()
    assert alive_mask(st).sum() == 1 and age == 0          # 세포 하나에서 시작
    img0 = e.render()
    e.set_param("view_time", 2 * e.config["T"])
    assert e._display()[2] == 2 * e.config["T"]
    # 기록은 상태에서 빠지지만, 복원 후 같은 그림이 나온다
    state = e.get_state()
    assert not any(k.startswith("_v_") for k in state)
    img = e.render()
    e2 = Embryo(preset="test", seed=0)
    e2.set_state(state)
    assert np.array_equal(e2.render(), img)
    e2.set_param("view_time", 0)
    assert np.array_equal(e2.render(), img0)


def test_draw_and_undraw_tools():
    e = Embryo(preset="draw", seed=0, config={"grid": 16, "T": 8, "popsize": 8, "hidden": 8})
    assert e.t_mask.sum() == 0
    msg = e.intervene("draw", 8, 8, 2)
    assert msg and e.t_mask.sum() == 13            # 반지름 2 원판 = 13칸
    e.set_param("draw_color", "red")
    e.intervene("draw", 3, 3, 0)
    assert tuple(e.t_rgb[:, 3, 3]) == PALETTE["red"]
    assert e.intervene("undraw", 8, 8, 5)
    assert e.t_mask.sum() == 1
    assert e.intervene("undraw", 12, 12, 1) is None   # 지울 것이 없다
    assert e.intervene("draw", 100, 100, 1) is None   # 격자 밖
    # 다른 목표일 때는 그림판만 바뀌고, '그린 모양'으로 바꾸면 그것이 목표가 된다
    e.set_param("target", "circle")
    circ = e.t_mask.copy()
    e.intervene("draw", 1, 14, 1)
    assert np.array_equal(e.t_mask, circ)
    e.set_param("target", "drawn")
    assert e.t_mask[14, 1] and e.t_mask[3, 3]
    # 그린 목표로 진화가 돈다
    e.step()
    assert e.generation == 1


def test_erase_cuts_observation_embryo_and_it_regrows():
    e = Embryo(preset="test", seed=0)
    e.step()
    # 관찰 배아를 목표 모양으로 채운 뒤 지우개로 자른다
    e.obs_state = _state_from_target(e.t_mask, e.t_rgb, e.spec.n_channels)
    e.obs_age = 10
    n0 = alive_mask(e.obs_state).sum()
    H, W = e.t_mask.shape
    msg = e.intervene("erase", W // 2, H // 2, 3)
    assert msg and e.obs_edited
    assert alive_mask(e.obs_state).sum() < n0
    assert e.obs_cut_age == 10 and e.obs_pre_match == pytest.approx(1.0)
    img = e.render()
    assert np.array_equal(img, e._compose(e.obs_state))    # 화면에 잘린 배아
    # 시간 슬라이더로 기록을 보던 중이어도, 잘린 배아(편집 모드)를 보여준다
    e.set_param("view_time", 3)
    assert e._display()[1].startswith("관찰")
    e.step()
    assert e.obs_age == 10 + e.config["obs_speed"]          # 잘린 상태에서 이어 자란다
    # 빈 곳을 지우면 아무 일도 없다
    e.obs_state = np.zeros_like(e.obs_state)
    assert e.intervene("erase", 1, 1, 1) is None


def test_inspect_cell():
    e = Embryo(preset="test", seed=0)
    for _ in range(2):
        e.step()
    H, W = e.t_mask.shape
    ins = e.inspect(W // 2, H // 2)
    assert ins is not None and ins.pos == (W // 2, H // 2)
    first = next(iter(ins.genome.values()))
    assert first.shape == (e.spec.n_channels,)            # 세포 상태 채널 막대
    assert ins.brain["은닉층 활성 (ReLU)"].shape == (e.spec.hidden,)
    assert e.inspect_id(ins.id).pos == ins.pos
    assert e.locate(ins.id) == ins.pos
    assert e.inspect(-1, 0) is None and e.inspect(W, 0) is None


def test_state_size_is_small():
    """되감기 저장 상태에 큰 것(성장 기록, torch 객체)이 들어가지 않는다."""
    import pickle

    r = Runner("e3", preset="test", seed=0)
    r.run(generations=3)
    r.exp.set_param("view_time", 5)
    r.exp.render()
    blob = pickle.dumps(r.exp.get_state())
    assert len(blob) < 400_000
    assert "_engine" not in r.exp.get_state()
