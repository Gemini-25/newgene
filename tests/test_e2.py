"""실험 2 (다세포) 핵심 로직 단위 테스트: 분업, 압력 3개, 쪼개짐·계통, 강체 이동, 합체 A 훅."""
import numpy as np
import pytest

from leaps.experiments.e2_multicell import GERM, SOMA, Multicell

SQUARE2 = [(0, 0), (1, 0), (0, 1), (1, 1)]


def square(w, h):
    return [(x, y) for y in range(h) for x in range(w)]


def line(n):
    return [(x, 0) for x in range(n)]


def make(**cfg):
    """세포를 모두 지운 빈 세계 (시험할 덩어리를 직접 놓는다)."""
    base = {"size": 48, "n_init": 1, "food_diffuse": 0.0}
    base.update(cfg)
    e = Multicell(config=base, preset="control", seed=0)
    e.clear_cells()
    e.predators = np.zeros((0, 3), dtype=np.int64)
    return e


def genomes(e, n, **values):
    G = e.gspec.random(n, e.rng)
    for name, v in values.items():
        e.gspec.set(G, name, v)
    return G


def sizes_sorted(e):
    return sorted(e.clump_sizes().tolist())


# ---------------------------------------------------------------------- 분업
def test_only_germ_cells_divide():
    e = make(div_prob=1.0, soma_tradeoff=True, max_cells=10000)
    types = [GERM, SOMA, GERM, SOMA]
    e.place_clump(10, 10, SQUARE2, types=types, energy=1000.0, genomes=genomes(e, 4, attach=1.0))
    parents = e._divide()
    assert len(parents) == 2
    assert set(e.c_type[parents].tolist()) == {GERM}
    assert e.n_cells == 6 and e.n_clumps == 1          # 붙은 딸세포는 같은 덩어리


def test_without_tradeoff_soma_divides_too():
    e = make(div_prob=1.0, soma_tradeoff=False)
    e.place_clump(10, 10, SQUARE2, types=[GERM, SOMA, GERM, SOMA], energy=1000.0,
                  genomes=genomes(e, 4, attach=1.0))
    parents = e._divide()
    assert len(parents) == 4
    assert SOMA in set(e.c_type[parents].tolist())


def test_no_division_below_energy_threshold():
    e = make(div_prob=1.0, div_energy=10.0)
    e.place_clump(10, 10, SQUARE2, energy=4 * 9.9, genomes=genomes(e, 4, attach=1.0))
    assert len(e._divide()) == 0
    e.k_E[:] = 4 * 10.0
    assert len(e._divide()) == 4


def test_somatic_cells_give_clump_functions():
    e = make(soma_effect=1.0, move_base=0.2, soma_move_w=1.0, soma_defense_w=0.5, soma_digest_w=0.5)
    e.place_clump(5, 5, SQUARE2, types=[GERM] * 4)
    e.place_clump(20, 20, SQUARE2, types=[GERM, SOMA, SOMA, SOMA])
    t = e.clump_traits()
    assert t["move"][1] > t["move"][0] == pytest.approx(0.2)
    assert t["defense"][0] == 0.0 and t["defense"][1] == pytest.approx(0.375)
    assert t["digest"][1] > t["digest"][0] == 1.0


def test_differentiation_rule_uses_size_and_outer():
    e = make()
    # 편향 0, 크기 가중치 0, 바깥 가중치 +∞ 방향 → 바깥 세포만 생식 세포
    G = genomes(e, 9, germ_bias=-6.0, germ_w=np.array([0.0, 12.0]))
    e.place_clump(10, 10, square(3, 3), genomes=G)
    e.c_u[:] = 0.5
    t = e.assign_cell_types()
    X = e.differentiation_inputs()
    assert np.allclose(X[:, 0], np.log2(9))
    centre = np.nonzero(X[:, 1] == 0)[0]
    assert len(centre) == 1 and t[centre[0]] == SOMA
    assert (np.delete(t, centre) == GERM).all()


# ---------------------------------------------------------------------- 포식
def test_predation_swallows_only_clumps_up_to_k():
    e = make(pred_k=4, pred_radius=6, pred_speed=0, soma_effect=0.0)
    e.place_clump(16, 17, line(5))            # 5 — 살아남아야
    e.place_clump(17, 19, line(3))            # 3
    e.place_clump(18, 21, line(4))            # 4 (= K, 삼켜진다)
    e.place_clump(24, 20, [(0, 0)])           # 1
    e.place_clump(21, 22, square(3, 3))       # 9 — 살아남아야
    e.place_clump(40, 40, [(0, 0)])           # 1, 멀리 있음 — 살아남아야
    e.predators = np.array([[20, 20, 50]], dtype=np.int64)
    gone = e._predation()
    assert len(gone) == 3
    assert sizes_sorted(e) == [1, 5, 9]


def test_predation_switch_maintains_predator_count():
    e = make(predation=True, n_predators=7)
    e._maintain_predators()
    assert len(e.predators) == 7 and (e.predators[:, 2] < 0).all()
    e.set_param("n_predators", 3)
    e._maintain_predators()
    assert len(e.predators) == 3
    e.set_param("predation", False)
    e._maintain_predators()
    assert len(e.predators) == 0


def test_predator_tool_makes_small_clumps_vanish_first():
    e = make(pred_k=4, pred_radius=2, pred_speed=2, pred_sense=10, pred_chase=1.0, soma_effect=0.0,
             predator_life=200, move_base=0.0, cell_cost=0.0)
    rng = np.random.default_rng(1)
    for _ in range(80):
        n = int(rng.choice([1, 2, 9]))
        e.place_clump(int(rng.integers(0, 48)), int(rng.integers(0, 48)), line(n) if n < 9 else square(3, 3),
                      energy=1e-3)
    big0 = int((e.clump_sizes() > 4).sum())
    small0 = int((e.clump_sizes() <= 4).sum())
    assert e.intervene("predator", 24, 24, radius=3, value=8)
    for _ in range(40):
        e._predation()
    s = e.clump_sizes()
    assert int((s > 4).sum()) == big0
    assert int((s <= 4).sum()) < small0


# ---------------------------------------------------------------------- 침강
def test_settling_keeps_only_large_clumps():
    e = make(settle_survive=0.6, settle_noise=0.0, settle_refill=True)
    x = 2
    for n in [1, 1, 1, 1, 2, 2, 8, 16]:
        e.place_clump(x, 5 + (n > 8) * 10, line(n))
        x += n + 2 if n < 16 else 0
    e.grid["food"][:] = 0.1
    kept = e._settle()
    assert kept == 2
    assert sizes_sorted(e) == [8, 16]
    assert np.allclose(e.grid["food"], 1.0)                    # 새 배지
    assert any(ev.kind == "settle" and not ev.notify for ev in e._v_pending)


def test_settling_survive_one_keeps_everything():
    e = make(settle_survive=1.0)
    for i, n in enumerate([1, 3, 5]):
        e.place_clump(2, 2 + 3 * i, line(n))
    assert e._settle() == 3


# ---------------------------------------------------------------------- 공공재
def _pg_world(**cfg):
    base = dict(public_goods=True, pg_share=1.0, pg_keep_single=0.2, pg_digest=10.0, pg_cost=0.0, eat_frac=0.5,
                food_value=1.0, soma_effect=0.0, sugar_absorb=0.0, sugar_diffuse=0.0, sugar_decay=0.0)
    base.update(cfg)
    e = make(**base)
    e.grid["food"][:] = 1.0
    return e


def test_public_goods_attached_cells_keep_more_digest():
    e = _pg_world()
    e.place_clump(5, 5, [(0, 0)], energy=0.0, genomes=genomes(e, 1, public=1.0))
    e.place_clump(20, 20, square(3, 3), energy=0.0, genomes=genomes(e, 9, public=1.0))
    e._feed()
    single, clump = e.k_E[0], e.k_E[1] / 9
    assert single == pytest.approx(0.5 * 0.2)
    assert clump == pytest.approx(0.5 * (1.0 + 4 * 0.8 + 4 * 0.6) / 9)
    assert clump > 3 * single
    assert e.grid["sugar"].sum() > 0                            # 나머지는 밖으로 퍼진다


def test_public_goods_leak_feeds_non_producers():
    e = _pg_world(sugar_absorb=0.5, sugar_diffuse=0.2)
    e.place_clump(20, 20, [(0, 0)], energy=0.0, genomes=genomes(e, 1, public=1.0))      # 생산자
    e.place_clump(21, 20, [(0, 0)], energy=0.0, genomes=genomes(e, 1, public=0.0))      # 무임승차자
    for _ in range(3):
        e._feed()
    assert e.k_E[1] > 0.0
    assert e.k_E[0] > e.k_E[1]


def test_public_goods_off_is_private_digestion():
    e = _pg_world(public_goods=False)
    e.place_clump(5, 5, [(0, 0)], energy=0.0, genomes=genomes(e, 1, public=0.0))
    e.place_clump(20, 20, square(3, 3), energy=0.0, genomes=genomes(e, 9, public=0.0))
    e._feed()
    assert e.k_E[0] == pytest.approx(0.5) and e.k_E[1] == pytest.approx(9 * 0.5)


def test_public_goods_production_costs_energy():
    e = _pg_world(pg_cost=0.3)
    e.grid["food"][:] = 0.0
    e.place_clump(5, 5, [(0, 0)], energy=1.0, genomes=genomes(e, 1, public=1.0))
    e.place_clump(9, 9, [(0, 0)], energy=1.0, genomes=genomes(e, 1, public=0.0))
    e._feed()
    assert e.k_E[0] == pytest.approx(0.7) and e.k_E[1] == pytest.approx(1.0)


# ---------------------------------------------------------------------- 쪼개짐·계통
def test_fragmentation_makes_new_individuals_with_lineage():
    e = make(max_split=8)
    k = e.place_clump(10, 10, square(4, 4), energy=16.0, genomes=genomes(e, 16, split=8.0))
    root = int(e.k_id[k])
    e0 = float(e.k_E.sum())
    new = e._fragment()
    s = sizes_sorted(e)
    assert max(s) < 8 and sum(s) == 16 and len(s) >= 3          # 16 → 8+8 → 4개 안팎 (쪼개짐 크기 8)
    assert len(new) == len(s) - 1 and e.n_cells == 16
    assert e.k_E.sum() == pytest.approx(e0)
    assert root in e.k_id.tolist()                              # 한 조각은 원래 개체
    for i in new:
        assert root in e.lineage.ancestors(int(i))
    cx, cy = e.cell_positions()
    assert len(np.unique(cy * e.grid.w + cx)) == 16             # 조각은 제자리


def test_pieces_are_always_connected():
    e = Multicell(preset="test", seed=6)
    for _ in range(200):
        e.step()
    before = e.n_clumps
    assert len(e._split_disconnected(np.ones(e.n_clumps, dtype=bool))) == 0   # 이미 모두 이어져 있다
    assert e.n_clumps == before


def test_dead_cell_breaks_clump_into_new_individuals():
    e = make(cell_life=100)
    k = e.place_clump(10, 10, line(5), energy=50.0)
    root = int(e.k_id[k])
    e.c_age[:] = 0
    e.c_life[:] = 1.0
    e.c_age[2] = 100                                           # 가운데 세포가 늙어 죽는다
    e._death()
    assert sizes_sorted(e) == [2, 2]
    assert e.k_E.sum() == pytest.approx(40.0)                  # 죽은 세포 몫만 줄어든다
    child = [int(i) for i in e.k_id if int(i) != root]
    assert root in e.k_id.tolist() and len(child) == 1 and e.lineage.parent[child[0]] == root


def test_split_size_gene_is_capped_by_param():
    e = make(max_split=64)
    e.place_clump(10, 10, line(3), genomes=genomes(e, 3, split=3.0))
    assert e.clump_split_size()[0] == 8
    e.set_param("max_split", 5)
    assert e.clump_split_size()[0] == 5


def test_detached_daughter_is_new_individual():
    e = make(div_prob=1.0)
    k = e.place_clump(10, 10, [(0, 0)], energy=100.0, genomes=genomes(e, 1, attach=0.0))
    pid = int(e.k_id[k])
    e._divide()
    assert e.n_clumps == 2 and e.n_cells == 2
    child = int(e.k_id[1])
    assert e.lineage.parent[child] == pid
    assert e.k_root[1] == e.k_root[0]
    assert e.k_E.sum() == pytest.approx(100.0)                  # 에너지는 나눌 뿐


def test_attached_daughter_stays_in_clump():
    e = make(div_prob=1.0)
    e.place_clump(10, 10, [(0, 0)], energy=100.0, genomes=genomes(e, 1, attach=1.0))
    e._divide()
    assert e.n_clumps == 1 and e.n_cells == 2
    assert sorted(np.abs(e.c_ox) + np.abs(e.c_oy)) == [0, 1]    # 이웃 칸에 붙음


def test_inner_germ_cell_pushes_daughter_to_perimeter():
    e = make(div_prob=1.0)
    types = [SOMA] * 9
    types[4] = GERM                                            # 가운데만 생식 세포 (이웃이 다 참)
    e.place_clump(10, 10, square(3, 3), types=types, energy=1000.0, genomes=genomes(e, 9, attach=1.0))
    parents = e._divide()
    assert len(parents) == 1 and e.n_cells == 10 and e.n_clumps == 1


# ---------------------------------------------------------------------- 강체 이동
def test_rigid_movement_keeps_shape_and_never_overlaps():
    e = Multicell(preset="test", seed=2)
    W = e.grid.w
    for _ in range(150):
        ox, oy, kx = e.c_ox.copy(), e.c_oy.copy(), e.k_x.copy()
        e._move()
        assert np.array_equal(ox, e.c_ox) and np.array_equal(oy, e.c_oy)
        d = np.mod(e.k_x - kx, W)
        assert np.isin(d, [0, 1, W - 1]).all()
        e.step()
        cx, cy = e.cell_positions()
        assert len(np.unique(cy * W + cx)) == e.n_cells          # 한 칸에 세포 하나
        assert not (e.grid["wall"][cy, cx] > 0).any()


def test_walls_block_movement():
    e = make(move_base=1.0, taxis=0.0, cell_cost=0.0)
    e.place_clump(10, 10, [(0, 0)])
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        e.grid["wall"][10 + dy, 10 + dx] = 1
    for _ in range(20):
        e._move()
    assert (e.k_x[0], e.k_y[0]) == (10, 10)


# ---------------------------------------------------------------------- 합체 A 훅
def test_hook_assign_cell_types_override():
    class AllSoma(Multicell):
        def assign_cell_types(self):
            return np.full(self.n_cells, SOMA, dtype=np.int8)

    e = AllSoma(config={"div_prob": 1.0}, preset="control", seed=0)
    for _ in range(30):
        e.step()
    assert e.births == 0


def test_hook_daughter_placement_override():
    class NoRoom(Multicell):
        def daughter_placement(self, parents, cx, cy, occ):
            m = len(parents)
            return np.zeros(m, bool), np.zeros(m, np.int64), np.zeros(m, np.int64), np.zeros(m, bool)

    e = NoRoom(preset="test", seed=0)
    for _ in range(30):
        e.step()
    assert e.births == 0


def test_hook_extra_cell_field_follows_cells():
    class Tagged(Multicell):
        def cell_field_specs(self):
            specs = super().cell_field_specs()
            specs["c_tag"] = (np.float32, (2,))
            return specs

        def on_cells_born(self, parents, new_cells, attached):
            self.c_tag[new_cells, 1] = self.c_tag[parents, 1] + 1     # 세대 수

    e = Tagged(preset="test", seed=3)
    e.c_tag[:, 0] = np.arange(e.n_cells)
    for _ in range(120):
        e.step()
        assert e.c_tag.shape == (e.n_cells, 2)
    assert e.c_tag[:, 1].max() > 0
    assert e.get_state()["c_tag"].shape == (e.n_cells, 2)


def test_genome_spec_hook_and_shape_access():
    class Bigger(Multicell):
        def build_genome_spec(self):
            from leaps.core.genome import GenomeSpec, Segment
            return super().build_genome_spec().concat(GenomeSpec([Segment("extra", 3, label="추가")]))

    e = Bigger(preset="test", seed=4)
    assert "extra" in e.gspec and e.c_G.shape[1] == e.gspec.size
    for _ in range(60):
        e.step()
    k = int(np.argmax(e.clump_sizes()))
    sh = e.clump_shape(k)
    assert len(sh["ox"]) == e.clump_sizes()[k] and sh["ox"].min() == 0 and sh["oy"].min() == 0
    grids, x0, y0 = e.clump_grids(16)
    assert (grids[k] >= 0).sum() == min(16 * 16, e.clump_sizes()[k])
    assert e.clump_index(int(e.k_id[k])) == k


# ---------------------------------------------------------------------- 들여다보기·멸종
def test_inspect_clump():
    e = Multicell(preset="test", seed=5)
    for _ in range(80):
        e.step()
    k = int(np.argmax(e.clump_sizes()))
    i = int(e.cells_of(k)[-1])
    cx, cy = e.cell_positions()
    ins = e.inspect(int(cx[i]), int(cy[i]))
    assert ins is not None and ins.id == int(e.k_id[k])
    assert ins.info["세포 수"] == e.clump_sizes()[k]
    assert ins.info["생식 세포"] + ins.info["체세포"] == ins.info["세포 수"]
    assert ins.image.ndim == 3 and ins.image.dtype == np.uint8
    assert "출력: 생식 세포 확률" in ins.brain
    assert ins.brain["덩어리 세포별 생식 확률 (모양)"].ndim == 2
    again = e.inspect_id(ins.id)
    assert again.genome["부착 확률"] == pytest.approx(ins.genome["부착 확률"])   # 클릭한 세포를 기억
    assert e.locate(ins.id) == (int(cx[i]), int(cy[i]))


def test_extinction_is_safe():
    e = Multicell(config={"cell_cost": 1.0}, preset="test", seed=0)
    for _ in range(30):
        e.step()
    assert e.n_cells == 0 and e.n_clumps == 0
    assert e.render().shape[2] == 3
    m = e.metrics()
    assert all(np.isfinite(v) for v in m.values())
    assert e.inspect(5, 5) is None and e.inspect_id(0) is None
    e.intervene("erase", 5, 5, 3)
    e.intervene("predator", 5, 5, 3)
    e.panel_data()
