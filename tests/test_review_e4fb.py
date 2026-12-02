"""검토 지적 회귀 테스트 — 실험 4 / 합체 B (e4fb 묶음).

[12] 같은 틱에 사라진 포식자가 낸 사냥·노출이 빠지거나 다른 종류로 집계되던 문제
[13] 피난처 입력을 포식자 칸마다 다시 매핑해서, 새 포식자 종이 바뀌어도 '배워야 하는' 상황이 생기지 않던 문제
[14] pred_new 도구로 장벽 칸을 누르면 새 종이 생기는데 개입으로 기록되지 않던 문제
"""
import copy

import numpy as np
import pytest

from leaps.core.runner import Runner
from leaps.experiments.e4_language import Language, PredatorType
from leaps.fusion.fb_learning_language import NOVEL_SLOT, LearningLanguage

ROCK = PredatorType("snake", "뱀", "rock", "바위", (90, 200, 90), (120, 120, 120))


def _fb(**ov):
    cfg = {"n_islands": 1, "pred_rate": 0.0, "act_noise": 0.0, "novel_period": 0}
    cfg.update(ov)
    return LearningLanguage(cfg, seed=1, preset="test")


def _e4(**ov):
    cfg = {"size": 32, "n_init": 20, "n_islands": 1, "pred_rate": 0.0, "act_noise": 0.0}
    cfg.update(ov)
    return Language(cfg, seed=0)


def place(exp, xs, ys):
    """개체를 len(xs) 마리로 줄이고 위치를 정한다 (신호는 모두 침묵)."""
    idx = np.arange(len(xs))
    for name in ("G", "energy", "age", "ids", "sig", "hurt", "reward"):
        setattr(exp, name, getattr(exp, name)[idx])
    exp.brains = exp.brains.select(idx)
    exp.px = np.asarray(xs, dtype=np.int64)
    exp.py = np.asarray(ys, dtype=np.int64)
    exp.sig[:] = 0


def clear_refuges(exp):
    for ch in ("bush", "tree"):
        exp.grid[ch][...] = 0


def species_with_refuge(exp, refuge):
    """새 종을 들여서 피난처가 refuge 인 종이 될 때까지 (덤불↔나무 번갈아)."""
    for _ in range(3):
        pt = exp.new_species()
        if pt.refuge == refuge:
            return pt
    raise AssertionError("피난처를 고를 수 없다")


# ====================================================================== [13] 피난처 입력 = 고정 채널
def test_e4_refuge_inputs_keep_meaning():
    """E4 단독(종류 2개, 채널 2개): 입력 크기·뜻이 예전과 같다 (채널 k = k번째 종류의 피난처)."""
    e = _e4()
    assert e.refuge_channels == ["bush", "tree"]
    assert e.input_size() == 3 * 2 + 5 * 2 + 4 + e.K + 1
    lay = e.input_layout()
    x = e._inputs(e._vision(), e._hearing())
    ref = x[:, lay["refuge"]].reshape(len(e.px), 2, 5)
    for k, pt in enumerate(e.ptypes):
        assert np.array_equal(ref[:, k, 0], (e.grid[pt.refuge][e.py, e.px] > 0).astype(np.float32))


def test_fb_refuge_input_is_species_independent_so_innate_response_goes_wrong():
    """합체 B: 새 종이 바뀌어도 칸 2 포식자를 본 개체의 피난처 입력은 같은 채널(덤불·나무)을 가리킨다.

    입력 전체가 종과 무관하게 같으므로, 타고난 뇌는 어느 종에게나 같은 반응을 한다 — 그런데 맞는 피난처는
    종마다 다르다 → 새 칸에 대한 타고난 반응은 주기마다 틀려지고, 배워야 맞출 수 있다."""
    e = _fb()
    assert e.refuge_channels == ["bush", "tree"]
    lay = e.input_layout()
    assert lay["refuge"].stop - lay["refuge"].start == 5 * 2     # 피난처 입력 = [덤불, 나무] 2채널
    clear_refuges(e)
    e.grid["food"][...] = 0
    e.grid["bush"][10, 10] = 1                                   # 개체는 덤불 위
    place(e, [10], [10])
    xs, hidden = {}, {}
    for refuge in ("bush", "tree", "bush"):
        pt = species_with_refuge(e, refuge)
        e.pred = e.pred[:0]
        e._add_predators([12], [10], [NOVEL_SLOT])               # 칸 2 포식자가 보인다
        vis = e._vision()
        assert vis["seen"][0, NOVEL_SLOT] and not vis["seen"][0, :NOVEL_SLOT].any()
        x = e._inputs(vis, e._hearing())[0]
        ref = x[lay["refuge"]].reshape(2, 5)
        assert ref[0, 0] == 1.0 and ref[1, 0] == 0.0             # 채널 0 = 덤불 위, 채널 1 = 나무 아님 (종과 무관)
        xs.setdefault(refuge, []).append(x.copy())
        hidden[refuge] = bool(e._refuge_stack()[NOVEL_SLOT, 10, 10])
        assert pt.refuge == refuge
    assert hidden == {"bush": True, "tree": False}               # 맞는 피난처는 종마다 다르다
    assert np.array_equal(xs["bush"][0], xs["tree"][0])          # 그런데 입력은 똑같다
    assert np.array_equal(xs["bush"][0], xs["bush"][1])


def test_runtime_new_refuge_channel_gets_a_spare_input_slot():
    """포식자 칸이 남는 합체(E4 훅)는 실행 중 새 피난처 채널을 빈 입력 자리에 넣는다 (뇌 구조는 그대로)."""

    class _Fusion3(Language):
        max_predator_types = 3

    e = _Fusion3({"size": 32, "n_init": 20, "n_islands": 1, "pred_rate": 0.0}, seed=0)
    n_in = e.input_size()
    assert e.refuge_channels == ["bush", "tree"]
    e.add_predator_type(ROCK, density=0.05)
    assert e.input_size() == n_in and e.refuge_channels == ["bush", "tree", "rock"]
    clear_refuges(e)
    e.grid["rock"][...] = 0
    e.grid["rock"][e.py[0], e.px[0]] = 1
    lay = e.input_layout()
    ref = e._inputs(e._vision(), e._hearing())[0, lay["refuge"]].reshape(3, 5)
    assert ref[:, 0].tolist() == [0.0, 0.0, 1.0]


def test_fb_rejects_new_refuge_channel_without_side_effects():
    """합체 B 의 피난처 입력은 [덤불, 나무] 로 고정 — 새 피난처 채널을 가진 종류는 아무것도 바꾸지 않고 거절."""
    e = _fb()
    st = copy.deepcopy(e.rng.bit_generator.state)
    with pytest.raises(ValueError):
        e.add_predator_type(ROCK, density=0.05)
    assert "rock" not in e.grid and len(e.ptypes) == 2 and e.refuge_channels == ["bush", "tree"]
    assert e.rng.bit_generator.state == st


def test_refuge_channels_survive_state_roundtrip():
    e = _fb()
    e.new_species()
    st = e.get_state()
    e.refuge_channels.append("x")
    e.set_state(st)
    assert e.refuge_channels == ["bush", "tree"]


# ====================================================================== [12] 사라진 포식자의 사냥·노출
def _kill_setup(**ov):
    e = _fb(kill_prob=1.0, pred_detect=1.0, pred_speed=0.0, pred_meals=1, pred_vision=3, **ov)
    species_with_refuge(e, "bush")
    clear_refuges(e)
    e.grid["tree"][10, 10] = 1                       # 나무 위: 땅 포식자는 피하지만 새 종(덤불)에게는 드러남
    place(e, [10], [10])
    e.pred = e.pred[:0]
    return e


def test_kill_by_departing_last_predator_is_counted():
    """사냥 수를 채운 새 종 포식자가 그 틱에 사라져도 그 사냥·노출은 새 종 몫으로 센다."""
    e = _kill_setup()
    e._add_predators([11], [10], [NOVEL_SLOT])
    out = e._predators_step()
    assert out["killed"][0] and len(e.pred) == 0     # 마지막 포식자가 사냥을 채우고 사라졌다
    assert out["killer_type"][0] == NOVEL_SLOT and out["expo_type"][0] == NOVEL_SLOT
    e.compute_reward(out)
    assert e.kill_type.tolist() == [0.0, 1.0] and e.expo_type.tolist() == [0.0, 1.0]


def test_kill_by_departing_predator_not_misattributed_to_remaining_type():
    """다른 종류(땅 포식자)가 남아 있어도 사라진 새 종 포식자의 사냥을 땅 포식자 몫으로 세지 않는다.
    보상의 피난처 판정도 죽인 종류(새 종 → 덤불) 기준: 나무 위에서 죽었으면 '드러나 있음' 벌."""
    e = _kill_setup()
    e._add_predators([11, 25], [10, 25], [NOVEL_SLOT, 1])   # 땅 포식자는 시야 밖 멀리
    out = e._predators_step()
    assert out["killed"][0]
    assert e.pred[:, 2].tolist() == [1]
    assert out["killer_type"][0] == NOVEL_SLOT
    r = e.compute_reward(out)
    assert e.kill_type.tolist() == [0.0, 1.0] and e.expo_type.tolist() == [0.0, 1.0]
    c = e.config
    assert np.isclose(r[0], -float(c["reward_hurt"]) - float(c["reward_exposed"]))


def test_exposure_type_is_nearest_predator_in_vision():
    e = _fb(pred_detect=0.0, sig_visibility=0.0, pred_speed=0.0, pred_vision=4)
    e.new_species()
    clear_refuges(e)
    place(e, [10, 30], [10, 30])
    e.pred = e.pred[:0]
    e._add_predators([13, 10], [10, 12], [NOVEL_SLOT, 0])   # 새 종 거리 3, 하늘 거리 2
    out = e._predators_step()
    assert out["exposed"].tolist() == [True, False]
    assert out["expo_type"].tolist() == [0, -1] and out["killer_type"].tolist() == [-1, -1]


def test_e4_info_has_cause_types_without_predators():
    e = _e4()
    out = e._predators_step()
    n = len(e.px)
    for k in ("killer_type", "expo_type"):
        assert out[k].shape == (n,) and (out[k] == -1).all()


# ====================================================================== [14] pred_new 장벽 칸
def _wall_pixel(e):
    s = int(e.config["cell_px"])
    wy, wx = np.argwhere(e.grid["wall"] > 0)[0]
    return int(wx) * s + s // 2, int(wy) * s + s // 2


def test_pred_new_on_wall_changes_nothing():
    e = LearningLanguage({"n_islands": 2, "novel_period": 0}, seed=1, preset="test")
    st = copy.deepcopy(e.rng.bit_generator.state)
    x, y = _wall_pixel(e)
    assert e.intervene("pred_new", x, y) is None
    assert e.novel_count == 0 and len(e.ptypes) == 2 and e.novel_refuge is None
    assert e.rng.bit_generator.state == st and not e._v_pending


def test_pred_new_on_wall_keeps_rewind_consistent():
    r = Runner("fb", preset="test", seed=2, snapshot_every=10 ** 9)
    r.run(steps=5)
    x, y = _wall_pixel(r.exp)
    assert r.intervene("pred_new", x, y) is None
    r.run(steps=15)
    head, nc, img = r.step_count, r.exp.novel_count, r.exp.render().copy()
    r.seek(0)
    r.seek(head)
    assert r.exp.novel_count == nc and np.array_equal(img, r.exp.render())
