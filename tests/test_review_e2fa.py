"""검토에서 확인된 실험 2 · 합체 A 문제의 회귀 테스트 ([15] [16] [17] [18])."""
import numpy as np
import pytest

from leaps.core.params import build_config
from leaps.core.world import DIRS4
from leaps.experiments.e2_multicell import GERM, SOMA, Multicell
from leaps.fusion.fa_multicell_embryo import PLAN_EMPTY, PLAN_GERM, PLAN_SOMA, MulticellEmbryo

SQUARE3 = [(x, y) for y in range(3) for x in range(3)]


def _empty(cls, preset, **cfg):
    base = {"size": 32, "n_init": 1, "food_diffuse": 0.0}
    base.update(cfg)
    e = cls(config=base, preset=preset, seed=0)
    e.clear_cells()
    e.predators = np.zeros((0, 3), dtype=np.int64)
    return e


def _genomes(e, n, **values):
    G = e.gspec.random(n, e.rng)
    for name, v in values.items():
        e.gspec.set(G, name, v)
    return G


def _set_plan(e, k, rel_plan: dict, bx: int, by: int):
    """덩어리 k 의 설계도를 직접 정한다. rel_plan: {(ox, oy): 값} (덩어리 상대 좌표), 원점 (bx, by)."""
    s = int(e.config["dev_size"])
    e.k_plan[k] = PLAN_EMPTY
    for (ox, oy), v in rel_plan.items():
        e.k_plan[k, oy - by, ox - bx] = v
    e.k_bx[k] = bx
    e.k_by[k] = by
    e.k_planned[k] = 1
    assert e.k_plan.shape[1:] == (s, s)


# ====================================================================== [15] 합체 A: 포식 한계 K
@pytest.mark.parametrize("preset", sorted(MulticellEmbryo.presets))
def test_fa_presets_let_edible_clumps_have_interior_cells(preset):
    """안쪽 세포가 있는 가장 작은 정사각형(3×3, 안쪽 1)이 먹힐 수 있어야 체세포 배치가 방어를 바꿀 수 있다."""
    cfg = build_config(MulticellEmbryo.params, MulticellEmbryo.presets, preset)
    assert cfg["pred_k"] >= 9


def test_fa_outer_defense_changes_defense_of_edible_clump():
    e = _empty(MulticellEmbryo, "default", soma_effect=1.0, soma_defense_w=0.5)
    k = e.place_clump(10, 10, SQUARE3)
    e.c_type = np.full(9, SOMA, dtype=np.int8)
    e.c_type[4] = GERM                             # 가운데(안쪽)만 생식 세포 → 바깥은 모두 체세포
    n = e.clump_sizes()[k]
    assert e._boundary().sum() == 8                # 안쪽 세포 1개
    assert n <= e.config["pred_k"]                 # 이 덩어리는 포식자에게 먹힐 수 있다
    on = e.clump_traits()["defense"][k]
    e.config["defense_outside"] = False
    off = e.clump_traits()["defense"][k]
    assert on == pytest.approx(0.5 * 1.0) and off == pytest.approx(0.5 * 8 / 9)
    assert on != pytest.approx(off)


def test_fa_outer_soma_protects_edible_clumps_from_predators():
    """먹힐 수 있는 크기(≤ K)의 4×3 몸(안쪽 2)을 포식자 옆에 두면, 체세포가 바깥에 다 있을 때
    '바깥 체세포만 셈' 을 켜면 방어 1 이라 하나도 안 먹히고, 끄면(체세포 10/12) 먹힌다."""
    shape = [(x, y) for y in range(3) for x in range(4)]
    eaten = {}
    for flag in (True, False):
        e = _empty(MulticellEmbryo, "default", size=64, soma_effect=1.0, soma_defense_w=1.0, pred_speed=0,
                   pred_radius=1, defense_outside=flag)
        P = []
        for i in range(16):
            x, y = 2 + (i % 4) * 16, 2 + (i // 4) * 16
            k = e.place_clump(x, y, shape)
            P.append((x + 1, y + 1, -1))                    # 몸 가운데(안쪽 세포) 위의 포식자
        e.c_type = np.full(e.n_cells, SOMA, dtype=np.int8)
        e.c_type[~e._boundary()] = GERM                     # 안쪽 2개만 생식 세포
        assert e.clump_sizes()[k] <= e.config["pred_k"]
        e.predators = np.array(P, dtype=np.int64)
        for _ in range(6):
            e._predation()
        eaten[flag] = e.eaten
    assert eaten[True] == 0 and eaten[False] > 0


def test_fa_defense_outside_switch_changes_trajectory():
    """같은 시드에서 '방어는 바깥 체세포만 셈' 을 켜고 끄면 (먹힘이 달라져) 궤적이 달라진다.
    (K=4 일 때는 먹히는 덩어리가 모두 바깥 세포뿐이라 두 궤적이 끝까지 똑같았다.)"""
    a = MulticellEmbryo({"defense_outside": True}, seed=1, preset="quick")
    b = MulticellEmbryo({"defense_outside": False}, seed=1, preset="quick")
    diverged = False
    for _ in range(260):
        a.step()
        b.step()
        assert a.n_cells > 0 and b.n_cells > 0
        if (a.n_cells, a.eaten) != (b.n_cells, b.eaten):
            diverged = True
            break
    assert diverged


# ====================================================================== [16] quick · all 프리셋 전멸
@pytest.mark.parametrize("cls", [Multicell, MulticellEmbryo], ids=["e2", "fa"])
def test_quick_preset_predator_density_not_above_default(cls):
    """세계를 줄이면 포식자 수도 줄여야 한다 (예전: 넓이 1/4 에 포식자 80마리 그대로 → 밀도 4배)."""
    d = build_config(cls.params, cls.presets, "default")
    q = build_config(cls.params, cls.presets, "quick")
    assert q["size"] < d["size"]
    assert q["n_predators"] / q["size"] ** 2 <= d["n_predators"] / d["size"] ** 2


@pytest.mark.parametrize("cls,seed,steps", [(Multicell, 0, 1000), (Multicell, 14, 1000), (Multicell, 29, 1000),
                                            (MulticellEmbryo, 7, 400)],
                         ids=["e2-s0", "e2-s14", "e2-s29", "fa-s7"])
def test_quick_preset_does_not_go_extinct(cls, seed, steps):
    e = cls({}, seed=seed, preset="quick")
    for _ in range(steps):
        e.step()
        assert e.n_cells > 0, f"{cls.id} quick 시드 {seed} 가 {e.step_count} 스텝에 전멸"


@pytest.mark.parametrize("seed", [0, 2])
def test_e2_all_preset_does_not_go_extinct(seed):
    e = Multicell({}, seed=seed, preset="all")
    for _ in range(400):
        e.step()
        assert e.n_cells > 0, f"all 프리셋 시드 {seed} 가 {e.step_count} 스텝에 전멸"


# ====================================================================== [17] 창시 세포가 설계도 밖
def test_fa_full_body_with_founder_outside_plan_is_not_cut():
    e = _empty(MulticellEmbryo, "test", dev_size=9)
    k = e.place_clump(10, 10, [(0, 0), (1, 0), (2, 0)])
    # 창시 세포(0,0) 자리는 설계도 빈칸, 나머지 둘이 설계도를 다 채움 → 세포 수 = 설계도 세포 수 + 1
    _set_plan(e, k, {(1, 0): PLAN_GERM, (2, 0): PLAN_SOMA}, bx=-4, by=-4)
    assert e.cell_plan_values()[0] == PLAN_EMPTY and e.plan_counts()[k] == 2
    assert e.clump_split_size()[k] > e.clump_sizes()[k]
    e._fragment()
    assert e.n_clumps == 1 and e.splits == 0
    assert e.metrics()["mean_split"] < 100                 # 그래프·들여다보기에 터무니없는 값이 나오지 않는다


def test_fa_dev_mode_never_cuts_bodies_by_size():
    """발생 모드에서는 붙는 딸세포가 설계도 칸에만 놓이므로 직선 가르기가 일어나지 않는다."""
    e = MulticellEmbryo({"settling": False}, seed=1, preset="test")
    for _ in range(150):
        e.step()
        if e.n_cells:
            assert (e.clump_sizes() < e.clump_split_size()).all()
    assert e.splits == 0


# ====================================================================== [18] 둘레에 붙인 딸세포 좌표
def _surrounded_line(left: int, arm: int):
    """부모 (left, 0) 가 네 이웃으로 둘러싸이고, 오른쪽으로 (arm, 0) 까지 팔이 뻗은 모양."""
    px = left
    cells = [(px, 0), (px - 1, 0), (px, 1), (px, -1)] + [(x, 0) for x in range(px + 1, arm + 1)]
    return cells


def test_e2_attached_daughter_far_from_parent_gets_true_offset():
    W = 16
    e = _empty(Multicell, "control", size=W, div_prob=1.0, soma_tradeoff=True)
    cells = _surrounded_line(0, 9)                           # 부모 (0,0), 팔 끝 (9,0)
    types = [SOMA] * len(cells)
    types[0] = GERM                                          # 부모만 분열
    k = e.place_clump(3, 5, cells, types=types, energy=1000.0, genomes=_genomes(e, len(cells), attach=1.0))
    target = (10, 0)                                         # 부모에서 10칸 (> W/2)
    occ = {(x, y) for x, y in cells}
    wall = e.grid["wall"]
    for x, y in cells:                                       # 둘레의 빈 칸 중 목표만 열어 둔다
        for d in DIRS4:
            q = (x + int(d[0]), y + int(d[1]))
            if q not in occ and q != target:
                wall[(5 + q[1]) % W, (3 + q[0]) % W] = 1
    parents = e._divide()
    assert len(parents) == 1 and e.n_clumps == 1
    new = e.n_cells - 1
    assert (int(e.c_ox[new]), int(e.c_oy[new])) == target
    shape = e.clump_shape(k)
    assert shape["ox"].max() == 11                           # 덩어리 좌표계 폭이 실제 모양과 같다


def test_fa_perimeter_plan_slot_is_recorded_inside_plan():
    W = 16
    e = _empty(MulticellEmbryo, "test", size=W, dev_size=15, div_prob=1.0)
    cells = _surrounded_line(-1, 6)                          # 부모 (-1,0), 팔 끝 (6,0)
    types = [SOMA] * len(cells)
    types[0] = GERM
    k = e.place_clump(4, 8, cells, types=types, energy=1000.0, genomes=_genomes(e, len(cells), attach=1.0))
    target = (7, 0)                                          # 부모에서 8칸 = W/2
    plan = {c: PLAN_SOMA for c in cells}
    plan[cells[0]] = PLAN_GERM
    plan[target] = PLAN_SOMA                                 # 남은 설계도 빈 칸은 팔 끝 옆 하나
    _set_plan(e, k, plan, bx=-7, by=-7)
    parents = e._divide()
    assert len(parents) == 1 and e.n_clumps == 1
    new = e.n_cells - 1
    assert (int(e.c_ox[new]), int(e.c_oy[new])) == target
    assert e.cell_plan_values()[new] == PLAN_SOMA            # 설계도 칸에 붙었으니 설계도 안 세포로 기록
    assert (e.cell_plan_values() > 0).all()


def test_attached_offsets_prefer_parent_and_use_no_randomness():
    e = _empty(Multicell, "control", div_prob=1.0)
    e.place_clump(10, 10, [(0, 0)], energy=100.0, genomes=_genomes(e, 1, attach=1.0))
    cx, cy = e.cell_positions()
    state = e.rng.bit_generator.state
    ox, oy = e._attached_offsets(np.array([0]), np.array([11]), np.array([10]), cx, cy)
    assert (int(ox[0]), int(oy[0])) == (1, 0)
    assert e.rng.bit_generator.state == state
