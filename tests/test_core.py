import math

import numpy as np
import pytest

from leaps.core.brain import Brains, BrainSpec
from leaps.core.develop import NCAEngine, NCASpec, state_to_rgb
from leaps.core.evolve import GA, OpenAIES, SepCMAES, proportional_select, tournament_select
from leaps.core.genome import GenomeSpec, Segment
from leaps.core.metrics import Lineage, contingency, mutual_information, shuffled_mi
from leaps.core.params import Param, build_config
from leaps.core.runner import Runner
from leaps.core.world import TorusGrid


def test_params_presets_and_coerce():
    ps = [Param("a", "A", 1, 0, 10), Param("b", "B", 0.5, 0.0, 1.0), Param("c", "C", True),
          Param("d", "D", 10, choices=(1, 10, 0))]
    presets = {"base": {"a": 3}, "child": {"_base": "base", "b": 2.0}}
    cfg = build_config(ps, presets, "child", {"d": "0"})
    assert cfg == {"a": 3, "b": 1.0, "c": True, "d": 0}
    with pytest.raises(KeyError):
        build_config(ps, presets, None, {"zzz": 1})


def test_genome_segments_mutate_crossover_concat(tmp_path):
    rng = np.random.default_rng(0)
    spec = GenomeSpec([Segment("w", 5), Segment("lr", 1, init="const", a=0.1, lo=0, hi=1),
                       Segment("hn", 4, init="choice", discrete=(0.0, 1.0, 2.0), probs=(0.25, 0.25, 0.5))])
    G = spec.random(50, rng)
    assert G.shape == (50, 10) and G.dtype == np.float32
    assert np.allclose(spec.get(G, "lr"), 0.1)
    assert set(np.unique(spec.get(G, "hn"))) <= {0.0, 1.0, 2.0}
    M = spec.mutate(G, rng, 0.5)
    assert set(np.unique(spec.get(M, "hn"))) <= {0.0, 1.0, 2.0}
    assert (spec.get(M, "lr") >= 0).all() and (spec.get(M, "lr") <= 1).all()
    C = spec.crossover(G[:25], G[25:], rng)
    for i in range(25):  # 구간이 통째로 한 부모에서 온다
        w = spec.get(C[i], "w")
        assert np.array_equal(w, spec.get(G[i], "w")) or np.array_equal(w, spec.get(G[25 + i], "w"))
    other = GenomeSpec([Segment("w", 3)])
    fused = spec.concat(other, "a_", "b_")
    assert fused.size == 13 and "b_w" in fused
    spec.save(tmp_path / "g.npz", G)
    spec2, G2 = GenomeSpec.load(tmp_path / "g.npz")
    assert spec2 == spec and np.array_equal(G, G2)


def test_brain_forward_and_hebbian():
    rng = np.random.default_rng(1)
    for spec in (BrainSpec(3, 0, 2), BrainSpec(3, 4, 2), BrainSpec(3, 4, 2, recurrent=True)):
        W = rng.normal(0, 0.5, (6, spec.n_weights)).astype(np.float32)
        b = Brains(spec, W, plastic=np.ones_like(W), eta=np.full(6, 0.5))
        x = rng.normal(size=(6, 3)).astype(np.float32)
        y = b.forward(x)
        assert y.shape == (6, 2)
        before = b.flat.copy()
        b.hebbian(np.array([1, 0, -1, 0, 0, 0]))
        assert not np.array_equal(before[0], b.flat[0])
        assert np.array_equal(before[1], b.flat[1])
        b.reset_weights()
        assert np.array_equal(b.flat, b.innate)
        sub = b.select([0, 2])
        assert sub.n == 2
        both = Brains.concat([sub, b])
        assert both.n == 8
        assert set(b.activations(0)) >= {"입력", "출력"}


def test_hebbian_rule_direction():
    """Δw = η r x y : 입력 1, 출력 양수, 보상 + 면 그 가중치가 커진다."""
    spec = BrainSpec(1, 0, 1, out_act="linear")
    W = np.array([[0.5, 0.0]], dtype=np.float32)  # [입력, 편향] → 출력
    b = Brains(spec, W, plastic=np.array([[1.0, 0.0]]), eta=np.array([0.1]))
    b.forward(np.array([[1.0]], dtype=np.float32))
    b.hebbian(np.array([1.0]))
    assert math.isclose(float(b.flat[0, 0]), 0.5 + 0.1 * 1 * 1 * 0.5, rel_tol=1e-6)
    assert float(b.flat[0, 1]) == 0.0  # 가소성 없는 가중치는 그대로


def test_world_torus():
    g = TorusGrid(10, 12)
    g.add("food")
    dx, dy = g.delta(0, 0, 11, 9)
    assert (int(dx), int(dy)) == (-1, -1)
    assert g.paint("food", 0, 0, 1, 1.0) == 5
    assert g["food"][9, 0] == 1.0 and g["food"][0, 11] == 1.0
    i, j, d2 = g.pairs_within([0, 5], [0, 5], [11, 5], [9, 7], 1.5)
    assert list(zip(i, j)) == [(0, 0)]
    jn, ndx, ndy, nd2 = g.nearest(np.array([0]), np.array([0]), np.array([6, 11]), np.array([6, 1]))
    assert jn[0] == 1 and (ndx[0], ndy[0]) == (-1, 1)
    g.diffuse("food", 0.2)
    assert math.isclose(float(g["food"].sum()), 5.0, rel_tol=1e-5)


def test_nca_numpy_matches_torch():
    pytest.importorskip("torch")
    from leaps.core.backend import get_backend

    spec = NCASpec(height=16, width=16, n_channels=8, hidden=8)
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.3, (3, spec.n_weights)).astype(np.float32)
    a = NCAEngine(spec).grow(W, 12, capture=(6,))
    t = NCAEngine(spec, get_backend("torch")).grow(W, 12, capture=(6,))
    assert np.allclose(a["final"], t["final"], atol=1e-4)
    assert np.allclose(a["capture"][6], t["capture"][6], atol=1e-4)
    img = state_to_rgb(a["final"][0])
    assert img.shape == (16, 16, 3) and img.dtype == np.uint8


def test_nca_damage_and_history():
    spec = NCASpec(height=12, width=12, n_channels=6, hidden=4)
    W = np.random.default_rng(2).normal(0, 0.5, (2, spec.n_weights)).astype(np.float32)
    masks = np.ones((2, 12, 12), dtype=bool)
    out = NCAEngine(spec).grow(W, 6, record_every=2, damage_at=3, damage_masks=masks)
    assert len(out["history"]) == 4
    assert out["final"].shape == (2, 6, 12, 12)


def test_selection_and_ga():
    rng = np.random.default_rng(0)
    f = np.array([0.0, 0.0, 10.0, 0.0])
    assert (proportional_select(f, 50, rng) == 2).all()
    assert (tournament_select(f, 200, 4, rng) == 2).mean() > 0.5
    spec = GenomeSpec([Segment("x", 4)])
    ga = GA(spec, elite=2)
    G = spec.random(20, rng)
    fit = -np.sum(G ** 2, axis=1)
    G2, parents = ga.next_generation(G, fit, rng, 0.1)
    assert G2.shape == G.shape and parents.shape == (20, 2)
    assert np.array_equal(G2[0], G[np.argmax(fit)])


@pytest.mark.parametrize("cls", [SepCMAES, OpenAIES])
def test_es_on_sphere(cls):
    rng = np.random.default_rng(0)
    x0 = np.full(10, 3.0)
    es = SepCMAES(x0, 1.0, 16) if cls is SepCMAES else OpenAIES(x0, sigma=0.3, lr=0.2, popsize=32)
    for _ in range(150):
        X = es.ask(rng)
        es.tell(X, -np.sum(X.astype(np.float64) ** 2, axis=1))
    assert np.sum(es.mean ** 2) < 1.0


def test_mutual_information():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 5000)
    assert mutual_information(a, a) == pytest.approx(2.0, abs=0.02)
    m, s = shuffled_mi(a, a, rng, 5)
    assert m < 0.01
    t = contingency(a, a, 4, 4, "row")
    assert np.allclose(np.diag(t), 1.0)


def test_lineage():
    lin = Lineage(capacity=2)
    root = lin.new(count=2, step=0)
    kids = lin.new(np.array([root[0], root[0]]), step=5)
    gkids = lin.new(np.array([kids[1]]), step=9)
    assert lin.ancestors(int(gkids[0])) == [int(kids[1]), int(root[0])]
    assert lin.root(int(gkids[0])) == int(root[0])
    assert list(lin.roots(np.array([gkids[0], root[1]]))) == [int(root[0]), int(root[1])]


def test_runner_branching_and_replay():
    r = Runner("demo", preset="test", seed=1, snapshot_every=10)
    r.run(steps=30)
    r.intervene("food", 5, 5, 2)
    r.set_param("mutation", 0.3)
    r.run(steps=60)
    img60 = r.exp.render().copy()
    m60 = r.last_metrics()
    r.seek(25)
    assert r.viewing_past and r.exp.config["mutation"] == r.base_config["mutation"]
    r.seek(60)
    assert np.array_equal(img60, r.exp.render())
    assert r.exp.config["mutation"] == pytest.approx(0.3)
    # 과거에서 개입 → 분기
    r.seek(40)
    r.intervene("predator", 3, 3)
    assert r.branch_id == 1 and len(r.branches) == 2
    r.run(steps=70)
    xs, ys = r.series("population")
    assert xs[-1] == 70 and len(xs) == 70
    r.switch_branch(0)
    assert r.step_count == 60 and r.last_metrics() == m60
    kinds = [a[1] for a in r.actions()]
    assert kinds == ["tool", "param"]


def test_runner_memory_cap():
    r = Runner("demo", preset="test", seed=1, snapshot_every=1, memory_mb=0.05)
    r.run(steps=200)
    assert len(r.branch.snapshots) < 20  # 상한을 넘으면 솎아낸다 (0 과 최신은 남김)
    r.seek(3)
    assert r.step_count == 3


def test_io_record_and_replay(tmp_path):
    from leaps.core.io import read_metrics_csv, run_with_actions, runner_from_config

    r = Runner("demo", preset="test", seed=4)
    r.run(steps=20)
    r.intervene("food", 4, 4, 2)
    r.run(steps=50)
    r.save_record(tmp_path / "rec")
    cols = read_metrics_csv(tmp_path / "rec" / "metrics.csv")
    assert len(cols["step"]) == 50
    r2, actions = runner_from_config(tmp_path / "rec" / "config.yaml")
    run_with_actions(r2, actions, steps=50)
    assert np.array_equal(r.exp.render(), r2.exp.render())


def test_cli_run_and_smoke(tmp_path):
    from leaps.cli import main

    assert main(["run", "demo", "--preset", "test", "--seeds", "2", "--steps", "50", "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "seed1" / "metrics.csv").exists()
    assert (tmp_path / "o" / "summary.yaml").exists()
    assert main(["smoke", "demo"]) == 0
    assert main(["list"]) == 0
