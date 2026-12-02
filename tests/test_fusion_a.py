"""합체 A (다세포 + 배아) 핵심 로직."""
import numpy as np

from leaps.experiments.e2_multicell import GERM, SOMA
from leaps.fusion.fa_multicell_embryo import PLAN_GERM, PLAN_SOMA, MulticellEmbryo


def _exp(**ov):
    cfg = {"size": 32, "n_init": 1, "predation": False, "settling": False, "public_goods": False}
    cfg.update(ov)
    return MulticellEmbryo(cfg, seed=0, preset="test")


def _set_plan(e, k, plan):
    s = e.config["dev_size"]
    e.k_plan[k] = 0
    e.k_plan[k, :plan.shape[0], :plan.shape[1]] = plan
    cells = e.cells_of(k)
    e.k_bx[k] = e.c_ox[cells[0]] - s // 2
    e.k_by[k] = e.c_oy[cells[0]] - s // 2
    e.k_planned[k] = 1


def test_genome_is_concatenation():
    e = _exp()
    assert e.gspec.names[:5] == ["attach", "germ_bias", "germ_w", "public", "split"]
    assert e.gspec.names[-1] == "dev_w"
    assert e.gspec.segment("dev_w").size == e.nca_spec().n_weights


def test_plans_are_computed_for_new_individuals():
    e = _exp(n_init=20)
    assert (e.k_planned == 1).all()
    assert e.k_plan.shape == (e.n_clumps, e.config["dev_size"], e.config["dev_size"])
    # 설계도는 유전자에서 결정적으로 나온다
    k = 0
    f = e._founders(np.array([k]))[0]
    again = e.grow_plans(e.c_G[[f]])[0]
    assert np.array_equal(again, e.k_plan[k])


def test_daughters_attach_only_inside_plan_and_detach_when_full():
    e = _exp()
    e.clear_cells()
    s = e.config["dev_size"]
    k = e.place_clump(10, 10, np.array([[0, 0]]))
    plan = np.zeros((s, s), dtype=np.int8)
    c = s // 2
    plan[c, c] = PLAN_GERM
    plan[c, c + 1] = PLAN_SOMA          # 오른쪽 한 칸만 몸
    _set_plan(e, k, plan)
    cx, cy = e.cell_positions()
    valid, tx, ty, attach = e.daughter_placement(np.array([0]), cx, cy, e.occupancy(cx, cy))
    assert valid[0] and attach[0] and (tx[0], ty[0]) == (11, 10)
    # 설계도를 채운 뒤에는 떨어져 나간다
    e._append_cells(np.array([0]), {"c_ox": 1, "c_oy": 0})   # 오른쪽 칸을 채움
    cx, cy = e.cell_positions()
    valid, tx, ty, attach = e.daughter_placement(np.array([0]), cx, cy, e.occupancy(cx, cy))
    assert valid[0] and not attach[0]


def test_cell_types_follow_plan():
    e = _exp()
    e.clear_cells()
    s = e.config["dev_size"]
    k = e.place_clump(5, 5, np.array([[0, 0], [1, 0], [2, 0]]))
    plan = np.zeros((s, s), dtype=np.int8)
    c = s // 2
    plan[c, c:c + 3] = [PLAN_GERM, PLAN_SOMA, PLAN_SOMA]
    _set_plan(e, k, plan)
    t = e.assign_cell_types()
    assert list(t) == [GERM, SOMA, SOMA]


def test_defense_counts_only_outer_soma():
    e = _exp(soma_effect=1.0, soma_defense_w=1.0)
    e.clear_cells()
    off = np.array([[x, y] for y in range(3) for x in range(3)])
    k = e.place_clump(10, 10, off)
    e.c_type = np.full(9, SOMA, dtype=np.int8)
    e.c_type[4] = GERM                       # 가운데만 생식 세포 → 바깥은 모두 체세포
    assert np.isclose(e.clump_traits()["defense"][k], 1.0)
    e.c_type = np.full(9, GERM, dtype=np.int8)
    e.c_type[4] = SOMA                       # 체세포가 안쪽에만 → 방어 0
    assert np.isclose(e.clump_traits()["defense"][k], 0.0)
    idx, n_in = e._outside_index()
    assert n_in == 1 and idx < 0


def test_attach_mode_uses_multicell_rules():
    e = _exp(dev_mode="attach", n_init=30)
    for _ in range(20):
        e.step()
    assert e.metrics()["plan_size"] == 0.0
    p = e.germ_probability(e.differentiation_inputs(), e.c_G)
    assert np.array_equal(e.c_type, np.where(e.c_u < p, GERM, SOMA).astype(np.int8))


def test_fragment_inherits_plan_and_regrows():
    e = _exp()
    e.clear_cells()
    s = e.config["dev_size"]
    k = e.place_clump(10, 10, np.array([[0, 0], [1, 0], [2, 0]]))
    plan = np.zeros((s, s), dtype=np.int8)
    c = s // 2
    plan[c, c:c + 3] = PLAN_GERM
    _set_plan(e, k, plan)
    e._remove_cells(np.array([False, True, False]))   # 가운데를 지우면 두 조각
    assert e.n_clumps == 2
    assert np.array_equal(e.k_plan[0], e.k_plan[1]) and (e.k_planned == 1).all()
