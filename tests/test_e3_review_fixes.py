"""검토에서 확인된 실험 3·발생 엔진 문제의 회귀 테스트."""
import numpy as np
import pytest

from leaps.core.develop import NCAEngine, NCASpec
from leaps.experiments.e3_embryo import Embryo


def test_empty_drawn_target_pauses_evolution_and_events():
    e = Embryo({"compute": "numpy", "regen": True}, seed=0, preset="draw")
    assert not e.target_ok()
    events = []
    for _ in range(8):
        events += e.step()
    assert e.generation == 0
    assert not [ev for ev in events if ev.notify]
    # 그리면 다시 진행한다
    W, H = e.spec.width, e.spec.height
    e.intervene("draw", W // 2, H // 2, 4)
    assert e.target_ok()
    e.step()
    assert e.generation == 1


def test_small_erase_without_regrowth_is_not_regeneration():
    e = Embryo({"compute": "numpy", "evolve": False, "ev_regen_min": 0.0}, seed=0, preset="quick")
    n = e.spec.n_weights
    e.champ_w = np.zeros(n, dtype=np.float32)     # 변화량 0: 다시 자라지 못하는 규칙
    e.obs_w = e.champ_w.copy()
    st = np.zeros_like(e.obs_state)
    st[0][e.t_mask] = 1.0
    rgb = e.t_rgb if e.t_rgb.shape[0] == 3 else e.t_rgb.transpose(2, 0, 1)
    st[1:4][:, e.t_mask] = rgb[:, e.t_mask]           # 목표와 똑같은 배아 (일치도 1)
    e.obs_state = st
    W, H = e.spec.width, e.spec.height
    ys, xs = np.nonzero(e.t_mask)
    assert e.intervene("erase", int(xs[0]), int(ys[0]), 1)
    for _ in range(3):
        ev = e.step()
        assert not [x for x in ev if x.kind == "first_regen"]


def test_zero_mutation_does_not_move_es_mean():
    e = Embryo({"compute": "numpy", "mutation": 0.0}, seed=0, preset="test")
    m0 = e.es.mean.copy()
    for _ in range(3):
        e.step()
    assert e.generation == 3
    assert np.array_equal(m0, e.es.mean)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_grow_does_not_modify_or_choke_on_input_views(backend):
    if backend == "torch":
        pytest.importorskip("torch")
        from leaps.core.backend import get_backend

        be = get_backend("torch")
    else:
        from leaps.core.backend import NUMPY as be
    spec = NCASpec(height=10, width=10, n_channels=6, hidden=4)
    eng = NCAEngine(spec, be)
    W = np.random.default_rng(0).normal(0, 0.3, (2, spec.n_weights)).astype(np.float32)
    base = eng.grow(W, 4)["final"]
    nhwc = np.ascontiguousarray(base.transpose(0, 2, 3, 1))
    view = nhwc.transpose(0, 3, 1, 2)                  # 비연속 뷰
    before = view.copy()
    masks = np.ones((2, 10, 10), dtype=bool)
    eng.grow(W, 2, state=view, damage_at=0, damage_masks=masks)
    assert np.array_equal(view, before)                # 호출자 배열을 건드리지 않는다
    flipped = base[..., ::-1]                          # 음수 stride
    out = eng.grow(W, 2, state=flipped)["final"]
    ref = eng.grow(W, 2, state=np.ascontiguousarray(flipped))["final"]
    assert np.allclose(out, ref)
