"""설정(YAML)·체크포인트·기록(CSV) 저장과 불러오기.

설정 파일 형식 (``leaps run --config 파일.yaml`` 로 그대로 재현된다):

    experiment: e1
    preset: quick
    seed: 3
    steps: 1500                        # 실행 길이 (기록의 마지막 스텝) — --steps/--generations 가 없으면 이만큼
    generations: 0                     # 참고용: 그때의 세대
    params: {flip_period: 10, ...}     # 완전한 설정
    actions: [[120, tool, {...}], ...] # 선택: 개입 기록 (재현용)
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _plain(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def save_yaml(path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(data), f, allow_unicode=True, sort_keys=False)


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _head_generation(runner) -> int | None:
    """현재 분기 끝(head)의 세대. 과거를 보는 중이면 지표 기록에서 찾는다 (없으면 None)."""
    if not runner.viewing_past:
        return int(runner.generation)
    for st, gs, _ in runner.branch.series.values():
        if st and st[-1] == runner.head:
            return int(gs[-1])
    return None


def run_config(runner) -> dict:
    """현재 분기 기록을 처음부터 재현하는 설정: 시드 + 완전한 설정 + 개입 기록 + 길이(분기의 마지막 스텝)."""
    return {
        "experiment": runner.cls.id,
        "preset": runner.preset,
        "seed": runner.seed,
        "steps": int(runner.head),
        "generations": _head_generation(runner),
        "params": dict(runner.base_config),
        "actions": [list(a) for a in runner.actions()],
    }


def save_record(runner, out_dir) -> Path:
    """현재 분기의 설정·지표(CSV)·사건(JSON)을 폴더에 저장한다. 다른 분기는 branch_<id>/ 아래."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(out / "config.yaml", run_config(runner))
    _write_series_csv(out / "metrics.csv", runner.branch.series)
    with open(out / "events.json", "w", encoding="utf-8") as f:
        json.dump([e.to_dict() for e in runner.branch.events], f, ensure_ascii=False, indent=1)
    for b in runner.branches.values():
        if b.id == runner.branch_id:
            continue
        d = out / f"branch_{b.id}"
        d.mkdir(exist_ok=True)
        _write_series_csv(d / "metrics.csv", b.series)
        with open(d / "events.json", "w", encoding="utf-8") as f:
            json.dump([e.to_dict() for e in b.events], f, ensure_ascii=False, indent=1)
    return out


def _write_series_csv(path, series: dict) -> None:
    """긴 형식이 아니라 넓은 형식: step, generation, 지표1, 지표2, ... (없는 칸은 빈칸)."""
    rows: dict[int, dict] = {}
    for key, (st, gs, vs) in series.items():
        for s, g, v in zip(st, gs, vs):
            r = rows.setdefault(int(s), {"step": int(s), "generation": int(g)})
            r[key] = v
    keys = ["step", "generation"] + sorted(series)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in sorted(rows):
            w.writerow(rows[s])


def read_metrics_csv(path) -> dict[str, np.ndarray]:
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        cols: dict[str, list] = {k: [] for k in r.fieldnames or []}
        for row in r:
            for k in cols:
                v = row.get(k, "")
                cols[k].append(float(v) if v not in ("", None) else np.nan)
    return {k: np.asarray(v) for k, v in cols.items()}


CHECKPOINT_FORMAT = 2


def save_checkpoint(runner, path) -> None:
    """현재 상태를 통째로 저장 (설정 + 실험 상태 + 지금 상태에 이른 개입 기록).

    - config.actions / config.steps: 지금 스텝까지 (과거를 보는 중이면 그 스텝의 행동은 아직 적용 전이라 뺀다).
    - state: 지금 상태. base_state: 지금 스텝에 한 행동이 있으면 그 '행동 적용 전' 상태 (되감기 저장 상태 규약).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    s = runner.step_count
    past = runner.viewing_past
    cfg = run_config(runner)
    cfg["steps"] = int(s)
    cfg["generations"] = int(runner.generation)
    cfg["actions"] = [a for a in cfg["actions"] if a[0] < s or (a[0] == s and not past)]
    data = {"format": CHECKPOINT_FORMAT, "config": cfg, "state": runner.exp.get_state(), "step": s}
    if any(a[0] == s for a in cfg["actions"]):
        data["base_state"] = runner._pre_action_state()
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_checkpoint(path):
    """체크포인트에서 Runner 를 만든다(그 시점부터 이어 돌릴 수 있다).

    체크포인트 스텝(``runner.base_step``)보다 앞으로는 되감을 수 없다. 개입 기록과 프리셋 이름은 이어받으므로
    불러온 실행기의 run_config()/save_record() 는 처음부터 재현되는 설정을 쓴다.
    """
    from .runner import Runner

    with open(path, "rb") as f:
        data = pickle.load(f)
    cfg = data["config"]
    r = Runner(cfg["experiment"], preset=None, seed=cfg["seed"], overrides=cfg["params"])
    r.preset = cfg.get("preset") or None
    state = data["state"]
    actions = [tuple(a) for a in cfg.get("actions") or []]
    if data.get("format", 1) >= 2:
        base = data.get("base_state", state)
    else:  # 옛 형식: 상태에 그 스텝의 행동이 이미 들어 있어 되감기에서 두 번 적용되지 않게 뺀다
        base = state
        s = int(state.get("step_count", data.get("step", 0)))
        actions = [a for a in actions if int(a[0]) < s]
    r._rebase(base, actions, state=state)
    return r


def runner_from_config(path_or_dict):
    """설정 파일로 Runner 를 만들고, 개입 기록이 있으면 그대로 재현할 준비를 한다.

    반환 (runner, actions) — actions 는 run_with_actions 로 재생한다.
    """
    from .runner import Runner

    cfg = load_yaml(path_or_dict) if not isinstance(path_or_dict, dict) else path_or_dict
    r = Runner(cfg["experiment"], preset=cfg.get("preset"), seed=int(cfg.get("seed", 0)),
               overrides=cfg.get("params") or {})
    return r, [tuple(a) for a in cfg.get("actions") or []]


def run_with_actions(runner, actions, steps: int | None = None, generations: int | None = None) -> int:
    """기록된 개입을 제 스텝에 적용하며 돌린다(재현). 길이 안에 적용하지 못한 개입 수를 돌려준다(있으면 경고).

    generations 는 세대형 실험에만 쓴다 (생태형은 끝나지 않는다 → ValueError).
    """
    if generations is not None and runner.cls.kind != "generational":
        raise ValueError(f"'{runner.cls.id}' 는 생태형 실험이라 세대가 없다 — steps 로 길이를 정한다")
    pending = sorted(actions, key=lambda a: a[0])
    i = 0

    def apply_due():
        nonlocal i
        while i < len(pending) and pending[i][0] <= runner.step_count:
            s, kind, payload = pending[i]
            if kind == "param":
                runner.set_param(payload["name"], payload["value"])
            elif kind == "tool":
                runner.intervene(payload["tool"], payload["x"], payload["y"], payload["radius"], payload.get("value"))
            i += 1

    while True:
        apply_due()
        if steps is not None and runner.step_count >= steps:
            break
        if generations is not None and runner.generation >= generations:
            break
        if steps is None and generations is None:
            break
        runner.step()
    left = len(pending) - i
    if left:
        warnings.warn(f"기록된 개입 {left}개가 적용되지 않았다 (스텝 {pending[i][0]}부터; 실행은 스텝 "
                      f"{runner.step_count}에서 끝남) — 실행 길이가 기록보다 짧다", UserWarning, stacklevel=2)
    return left


def user_preset_dir(exp_id: str) -> Path:
    """사용자가 화면에서 저장한 프리셋 폴더: ~/.leaps/presets/<실험>/"""
    base = Path(os.environ.get("LEAPS_HOME", Path.home() / ".leaps"))
    d = base / "presets" / exp_id
    return d


def save_user_preset(exp_id: str, name: str, params: dict) -> Path:
    d = user_preset_dir(exp_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.yaml"
    save_yaml(path, {"experiment": exp_id, "name": name, "params": params})
    return path


def load_user_presets(exp_id: str) -> dict[str, dict]:
    d = user_preset_dir(exp_id)
    out = {}
    if d.is_dir():
        for p in sorted(d.glob("*.yaml")):
            try:
                data = load_yaml(p)
                out[data.get("name", p.stem)] = dict(data.get("params") or {})
            except Exception:
                continue
    return out
