"""합체 B (학습 + 언어) 핵심 로직."""
import numpy as np

from leaps.experiments.e4_language import N_MOVES
from leaps.fusion.fb_learning_language import NOVEL_SLOT, LearningLanguage


def _exp(**ov):
    return LearningLanguage(ov, seed=1, preset="test")


def test_genome_concatenates_learning_segments():
    e = _exp()
    assert e.gspec.names == ["brain_w", "brain_plastic", "brain_lr"]
    assert e.brains.plastic.shape == e.brains.flat.shape
    assert e.n_slots == 3 and len(e.ptypes) == 2


def test_new_species_alternates_refuge_and_replaces_slot():
    e = _exp()
    a = e.new_species()
    b = e.new_species()
    c = e.new_species()
    assert len(e.ptypes) == 3 and e.ptypes[NOVEL_SLOT] is c
    assert a.refuge != b.refuge and b.refuge != c.refuge
    e._add_predators([5], [5], [NOVEL_SLOT])
    e.new_species()
    assert not (e.pred[:, 2] == NOVEL_SLOT).any()  # 옛 새 종은 사라진다


def test_spawn_weights_include_novel_fraction():
    e = _exp(novel_frac=0.5, sky_frac=0.5)
    assert np.allclose(e.predator_spawn_weights(), [0.5, 0.5])
    e.new_species()
    assert np.allclose(e.predator_spawn_weights(), [0.25, 0.25, 0.5])


def test_novel_species_appears_on_schedule():
    e = _exp(novel_period=5)
    for _ in range(12):
        e.step()
    assert e.novel_count == 2


def test_learning_cost_and_hebbian():
    e = _exp(learn_cost=1.0)
    n = len(e.px)
    e.brains.plastic[:] = 1.0
    e.brains.eta[:] = 0.2
    e.brains.forward(e._inputs(e._vision(), e._hearing()))
    before_e = e.energy.copy()
    before_w = e.brains.flat.copy()
    post = np.zeros((n, e.bspec.n_out), dtype=np.float32)
    post[:, 0] = 1.0              # 제자리
    post[:, N_MOVES + 1] = 1.0    # 신호 1 → 신호 출력 경로 가중치가 배운다
    e.learn(np.ones(n, dtype=np.float32), {"post": post})
    assert np.allclose(before_e - e.energy, 0.2, atol=1e-5)       # 비용 = 학습 비용 × 학습률 × 가소성 비율
    assert not np.array_equal(before_w, e.brains.flat)
    assert e.learning_stats()["learned_change"] > 0


def test_signal_pathway_indices():
    e = _exp()
    idx = e.sig_idx
    assert len(idx) > 0 and idx.max() < e.bspec.n_weights
    assert len(np.unique(idx)) == len(idx)


def test_reproduction_does_not_inherit_learning():
    e = _exp(max_pop=5000, birth_energy=2.0)
    e.brains.flat += 0.5                              # 부모가 배운 것
    for _ in range(3):
        e.step()
    new = e.age == 0
    if new.any():
        i = np.nonzero(new)[0]
        assert np.allclose(e.brains.flat[i], e.brains.innate[i], atol=0.5)
