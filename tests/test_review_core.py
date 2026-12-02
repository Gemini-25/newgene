"""검토에서 확인된 코어(실행기·기록·배치·CLI) 문제의 회귀 테스트."""
import pickle
import warnings

import numpy as np
import pytest

from leaps.core.io import (
    load_checkpoint,
    load_yaml,
    read_metrics_csv,
    run_config,
    run_with_actions,
    runner_from_config,
    save_checkpoint,
)
from leaps.core.params import Param
from leaps.core.runner import Runner, _unpack
from leaps.experiments.demo import Demo


class _Probe(Demo):
    """데모 + 선택지 조정값 + '아무 일도 안 하는' 도구 (개입 규약 시험용)."""

    id = "probe"
    params = Demo.params + [Param("mode", "모드", "a", choices=("a", "b"), group="시험"),
                            Param("boom", "터지는 값", 0.0, 0.0, 1.0, group="시험")]
    tools = Demo.tools + ("noop", "dirty")
    tool_labels = {"noop": "아무것도 안 함", "dirty": "바꾸고도 안 했다고 함"}

    def on_param_change(self, name, value):
        if name == "boom" and value > 0.5:
            raise RuntimeError("실험 쪽 오류")

    def intervene(self, tool, x, y, radius=2, value=None):
        if tool == "noop":
            return None
        if tool == "dirty":  # 규약 위반: 상태를 건드리고 None
            self.grid.paint("food", x, y, radius, 1.0)
            return None
        return super().intervene(tool, x, y, radius, value)


@pytest.fixture
def step_guard(monkeypatch):
    """고치기 전 코드가 끝없이 돌면 테스트가 멈추지 않고 실패하게 한다."""
    orig = Runner.step
    calls = {"n": 0}

    def guarded(self, n=1):
        calls["n"] += n
        if calls["n"] > 3000:
            raise RuntimeError("끝없이 돈다")
        return orig(self, n)

    monkeypatch.setattr(Runner, "step", guarded)
    return calls


# ---------------------------------------------------------------------- [1] 설정 파일에 실행 길이
def test_config_records_length_and_cli_replays_it(tmp_path):
    from leaps.cli import main

    r = Runner("demo", preset="test", seed=2)
    r.run(steps=12)
    r.intervene("food", 4, 4, 2)
    r.run(steps=37)
    r.save_record(tmp_path / "rec")
    cfg = load_yaml(tmp_path / "rec" / "config.yaml")
    assert cfg["steps"] == 37 and cfg["generations"] == 0
    assert main(["run", "--config", str(tmp_path / "rec" / "config.yaml"), "--out", str(tmp_path / "rep")]) == 0
    a = read_metrics_csv(tmp_path / "rec" / "metrics.csv")
    b = read_metrics_csv(tmp_path / "rep" / "metrics.csv")
    assert len(b["step"]) == 37
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    assert load_yaml(tmp_path / "rep" / "config.yaml")["steps"] == 37


def test_config_steps_is_branch_head_when_viewing_past():
    r = Runner("demo", preset="test", seed=2, snapshot_every=10)
    r.run(steps=30)
    r.seek(14)
    cfg = run_config(r)
    assert cfg["steps"] == 30  # 기록(지표·사건·개입)은 분기 끝까지다


def test_max_seconds_run_is_reproducible(tmp_path):
    from leaps.core.batch import run_once

    res = run_once("demo", preset="test", seed=1, max_seconds=0.3, out_dir=str(tmp_path / "a"))
    cfg = load_yaml(tmp_path / "a" / "config.yaml")
    assert cfg["steps"] == res.steps_run
    r, acts = runner_from_config(cfg)
    run_with_actions(r, acts, steps=cfg["steps"])
    assert r.step_count == res.steps_run
    assert r.last_metrics()["population"] == res.last("population")


def test_run_with_actions_warns_about_unapplied_actions():
    r = Runner("demo", preset="test", seed=1)
    with pytest.warns(UserWarning, match="적용되지 않았다"):
        left = run_with_actions(r, [(20, "tool", {"tool": "food", "x": 3, "y": 3, "radius": 2, "value": None})],
                                steps=10)
    assert left == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run_with_actions(Runner("demo", preset="test", seed=1),
                                [(5, "tool", {"tool": "food", "x": 3, "y": 3, "radius": 2, "value": None})],
                                steps=10) == 0


# ---------------------------------------------------------------------- [2] 체크포인트
def _ckpt_source(tmp_path):
    r = Runner("demo", preset="test", seed=6, snapshot_every=10)
    r.run(steps=20)
    r.intervene("food", 5, 5, 2)
    r.run(steps=35)
    r.intervene("wall", 9, 9, 3)       # 체크포인트 스텝에 한 개입 (상태에 이미 들어가 있다)
    save_checkpoint(r, tmp_path / "c.pkl")
    return r


def test_checkpoint_seek_before_base_and_record(tmp_path):
    r = _ckpt_source(tmp_path)
    r2 = load_checkpoint(tmp_path / "c.pkl")
    assert r2.preset == "test" and r2.step_count == 35 and r2.base_step == 35
    assert np.array_equal(r.exp.render(), r2.exp.render())
    assert run_config(r2)["actions"] == run_config(r)["actions"]
    r.run(steps=60)
    r2.run(steps=60)
    img60 = r2.exp.render().copy()
    assert np.array_equal(r.exp.render(), img60)
    # 체크포인트보다 앞으로는 못 가고 체크포인트 스텝에 멈춘다 (예전: RuntimeError)
    assert r2.seek(10) == 35 and r2.step_count == 35
    r.seek(35)
    assert np.array_equal(r.exp.render(), r2.exp.render())  # 둘 다 '행동 적용 전' 상태
    assert r2.seek(60) == 60
    assert np.array_equal(img60, r2.exp.render())          # 체크포인트 스텝의 개입이 두 번 적용되지 않는다
    assert r2.switch_branch(0, step=0) == 35
    assert r2.branch_list()[0]["fork_step"] == 35
    # 불러온 실행기의 설정으로 처음부터 재현된다
    cfg = run_config(r2)
    assert cfg["steps"] == 60 and cfg["preset"] == "test"
    r3, acts = runner_from_config(cfg)
    run_with_actions(r3, acts, steps=cfg["steps"])
    r2.seek(60)
    assert np.array_equal(r3.exp.render(), r2.exp.render())


def test_checkpoint_branch_from_past_after_load(tmp_path):
    _ckpt_source(tmp_path)
    r2 = load_checkpoint(tmp_path / "c.pkl")
    r2.run(steps=50)
    img50 = r2.exp.render().copy()
    r2.seek(40)
    r2.intervene("predator", 3, 3)
    assert r2.branch_id == 1
    r2.run(steps=55)
    r2.seek(36)
    r2.seek(55)
    r2.switch_branch(0)
    assert r2.step_count == 50 and np.array_equal(img50, r2.exp.render())


def test_checkpoint_while_viewing_past_keeps_only_history(tmp_path):
    r = Runner("demo", preset="test", seed=6, snapshot_every=10)
    r.run(steps=20)
    r.intervene("food", 5, 5, 2)
    r.run(steps=30)
    r.intervene("wall", 9, 9, 3)
    r.run(steps=40)
    r.seek(30)                                  # 스텝 30, 그 스텝의 개입 전
    save_checkpoint(r, tmp_path / "p.pkl")
    with open(tmp_path / "p.pkl", "rb") as f:
        data = pickle.load(f)
    assert [a[0] for a in data["config"]["actions"]] == [20]
    assert data["config"]["steps"] == 30
    r2 = load_checkpoint(tmp_path / "p.pkl")
    assert np.array_equal(r.exp.render(), r2.exp.render())


def test_old_format_checkpoint_does_not_double_apply(tmp_path):
    r = Runner("demo", preset="test", seed=6, snapshot_every=10)
    r.run(steps=35)
    r.intervene("wall", 9, 9, 3)
    with open(tmp_path / "old.pkl", "wb") as f:  # 예전 save_checkpoint 형식 (상태에 그 스텝의 개입이 들어 있다)
        pickle.dump({"config": run_config(r), "state": r.exp.get_state(), "step": r.step_count}, f)
    r2 = load_checkpoint(tmp_path / "old.pkl")
    r.run(steps=50)
    r2.run(steps=50)
    img = r2.exp.render().copy()
    assert np.array_equal(r.exp.render(), img)
    r2.seek(0)
    r2.seek(50)
    assert np.array_equal(img, r2.exp.render())


# ---------------------------------------------------------------------- [3] 없는 프리셋
def test_unknown_preset_is_an_error(tmp_path, monkeypatch):
    from leaps.cli import main
    from leaps.core.batch import run_once

    with pytest.raises(KeyError):
        Runner("demo", preset="nope")
    assert Runner("demo", preset=None).preset is None
    assert Runner("demo", preset="").preset is None
    res = run_once("demo", preset="nope", steps=5, catch=True)
    assert res.error and "nope" in res.error
    assert main(["run", "demo", "--preset", "nope", "--steps", "5", "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()

    import leaps.viewer.app as app_mod

    called = []
    monkeypatch.setattr(app_mod, "main", lambda **kw: called.append(kw) or 0)
    assert main(["gui", "demo", "--preset", "nope"]) == 2
    assert not called
    assert main(["gui", "demo", "--preset", "quick"]) == 0 and called
    # 재시작은 문서대로 너그럽다 (없는 이름이면 기본값 위)
    r = Runner("demo", preset="test")
    r.restart(preset="nope")
    assert r.preset is None


def test_cli_config_with_unknown_preset(tmp_path):
    from leaps.cli import main
    from leaps.core.io import save_yaml

    r = Runner("demo", preset="test", seed=0)
    r.run(steps=5)
    cfg = run_config(r)
    cfg["preset"] = "nope"
    save_yaml(tmp_path / "c.yaml", cfg)
    assert main(["run", "--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "o")]) == 2


# ---------------------------------------------------------------------- [4] 생태형 + 세대 수
def test_generations_on_ecological_is_rejected(tmp_path, step_guard):
    from leaps.cli import main
    from leaps.core.batch import run_once
    from leaps.core.io import save_yaml

    r = Runner("demo", preset="test")
    with pytest.raises(ValueError):
        r.run(generations=2)
    with pytest.raises(ValueError):
        run_with_actions(Runner("demo", preset="test"), [], generations=2)
    with pytest.raises(ValueError):
        run_once("demo", preset="test", generations=2)
    assert run_once("demo", preset="test", generations=2, catch=True).error
    assert main(["run", "demo", "--preset", "test", "--generations", "2", "--out", str(tmp_path / "o")]) == 2
    r.run(steps=5)
    save_yaml(tmp_path / "c.yaml", run_config(r))
    assert main(["run", "--config", str(tmp_path / "c.yaml"), "--generations", "2",
                 "--out", str(tmp_path / "o2")]) == 2
    assert step_guard["n"] == 5


def test_generations_still_work_for_generational():
    r = Runner("e1hn", preset="test", seed=0)
    r.run(generations=2, max_steps=100000)
    assert r.generation == 2


# ---------------------------------------------------------------------- [5] 과거에서 아무 일도 안 한 행동
def _past_runner():
    r = Runner(_Probe, preset="test", seed=3, snapshot_every=10)
    r.run(steps=40)
    r.seek(25)
    assert r.viewing_past
    return r


def test_noop_intervention_in_past_does_not_fork():
    r = _past_runner()
    img = r.exp.render().copy()
    assert r.intervene("noop", 5, 5) is None
    assert r.intervene("dirty", 5, 5, 3) is None
    assert len(r.branches) == 1 and r.branch_id == 0 and r.head == 40 and r.step_count == 25
    assert np.array_equal(img, r.exp.render())  # 안 했다고 했으니 상태도 그대로
    assert r.actions() == []


def test_failed_or_noop_set_param_in_past_does_not_fork():
    r = _past_runner()
    with pytest.raises(ValueError):
        r.set_param("mode", "zzz")
    with pytest.raises(ValueError):
        r.set_param("size", 48)            # 구조 값
    assert r.set_param("mutation", r.exp.config["mutation"]) == r.exp.config["mutation"]
    with pytest.raises(RuntimeError):
        r.set_param("boom", 0.9)           # 값은 맞지만 실험이 예외 → 되돌리고 분기 없음
    assert r.exp.config["boom"] == 0.0
    assert len(r.branches) == 1 and r.branch_id == 0 and r.head == 40 and r.step_count == 25
    assert r.actions() == []


def test_fork_snapshot_is_state_before_the_action():
    r = _past_runner()
    food_before = r.exp.grid["food"].copy()
    ev = r.intervene("food", 7, 7, 3)
    assert ev is not None and r.branch_id == 1 and len(r.branches) == 2
    snap = _unpack(r.branch.snapshots[25])
    assert np.array_equal(snap["grid"]["food"], food_before)
    assert not np.array_equal(r.exp.grid["food"], food_before)
    r.run(steps=45)
    img = r.exp.render().copy()
    r.seek(26)
    r.seek(45)
    assert np.array_equal(img, r.exp.render())
    r.switch_branch(0)
    assert r.step_count == 40

    r = _past_runner()
    mut0 = r.exp.config["mutation"]
    r.set_param("mode", "b")
    assert r.branch_id == 1
    snap = _unpack(r.branch.snapshots[25])
    assert snap["config"]["mode"] == "a" and r.exp.config["mode"] == "b" and snap["config"]["mutation"] == mut0
    assert r.actions() == [(25, "param", {"name": "mode", "value": "b"})]


def test_checkpoint_keeps_pending_events(tmp_path):
    """체크포인트 저장이 '아직 스텝이 안 찍힌 사건' 을 지우지 않는다."""
    from leaps.core.io import save_checkpoint

    r = Runner("fb", preset="test", seed=0)
    r.run(steps=20)
    r.intervene("novel_now", 5, 5)
    save_checkpoint(r, tmp_path / "c.ckpt")
    ev = r.step()
    assert any(e.kind == "novel" for e in ev)
