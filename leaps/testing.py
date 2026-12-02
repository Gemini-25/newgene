"""실험 계약 검사 (기능 완료 기준의 자동 테스트).

    - 헤드리스로 1000스텝(세대형은 20세대) 에러 없이 돈다          → check_headless
    - 같은 시드와 설정이면 같은 결과가 나온다                         → check_determinism
    - 상태 저장/복원 후 이어 돌리면 같은 결과 (되감기의 바탕)          → check_state_roundtrip
    - 사건 감지기가 test 프리셋에서 각각 한 번씩 발동한다              → check_headless (events)
    - 되감기·분기, 개체 들여다보기, 직접 개입이 동작한다               → check_rewind / check_inspect / check_intervene
    - 조정값이 전부 바뀌고 실행 중 반영된다(구조 값은 재시작)           → check_params

pytest(tests/test_contract.py)와 ``leaps smoke`` 가 이 함수들을 쓴다.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from leaps.core.experiment import MUTATION_PARAM, STANDARD_TOOLS, Experiment, Inspection
from leaps.core.params import build_config
from leaps.core.runner import Runner


class ContractError(AssertionError):
    pass


def _fail(msg: str):
    raise ContractError(msg)


def headless_length(cls: type[Experiment]) -> dict[str, int]:
    return {"generations": 20} if cls.kind == "generational" else {"steps": 1000}


def short_length(cls: type[Experiment], steps: int = 40, gens: int = 2) -> dict[str, int]:
    return {"generations": gens} if cls.kind == "generational" else {"steps": steps}


def _run_short(r: Runner, cls, steps=40, gens=2, max_steps=100000):
    n = short_length(cls, steps, gens)
    if "generations" in n:
        r.run(generations=r.generation + n["generations"], max_steps=r.step_count + max_steps)
    else:
        r.run(steps=r.step_count + n["steps"])


# ---------------------------------------------------------------------- 선언
def check_declarations(exp_id: str, cls: type[Experiment]) -> None:
    if cls.id != exp_id:
        _fail(f"클래스 id '{cls.id}' != 등록 id '{exp_id}'")
    if not cls.name:
        _fail("name 이 비었다")
    if cls.kind not in ("ecological", "generational"):
        _fail(f"kind 는 ecological|generational: {cls.kind}")
    names = [p.name for p in cls.params]
    if MUTATION_PARAM not in names:
        _fail(f"표준 조정값 '{MUTATION_PARAM}'(돌연변이 세기) 가 없다")
    if not cls.param(MUTATION_PARAM).live:
        _fail(f"'{MUTATION_PARAM}' 는 live 여야 한다(실시간 조절)")
    for p in cls.params:
        if not p.label:
            _fail(f"조정값 {p.name} 에 label 이 없다")
        if p.kind in ("int", "float") and (p.min is None or p.max is None):
            _fail(f"숫자 조정값 {p.name} 에 min/max 가 없다 (슬라이더 범위)")
    for need in ("default", "test"):
        if need not in cls.presets:
            _fail(f"프리셋 '{need}' 가 없다")
    for name in cls.presets:
        build_config(cls.params, cls.presets, name)  # 알 수 없는 키면 예외
    if not cls.tools:
        _fail("직접 개입 도구가 하나도 없다")
    for t in cls.tools:
        if t not in STANDARD_TOOLS and t not in cls.tool_labels:
            _fail(f"도구 '{t}' 의 이름(tool_labels)이 없다")
    if not cls.event_kinds:
        _fail("event_kinds (알림 사건 목록) 가 비었다")
    if not cls.panels:
        _fail("panels 가 비었다")
    ids = [p.id for p in cls.panels]
    if len(set(ids)) != len(ids):
        _fail(f"패널 id 중복: {ids}")


# ---------------------------------------------------------------------- 헤드리스
def _check_image(img: Any, where: str) -> None:
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        _fail(f"{where}: render() 는 [H, W, 3] uint8 이어야 한다 (받음: "
              f"{type(img).__name__} {getattr(img, 'shape', None)} {getattr(img, 'dtype', None)})")
    if img.shape[0] < 4 or img.shape[1] < 4:
        _fail(f"{where}: 이미지가 너무 작다 {img.shape}")


def _check_panel_data(cls, pdata: dict, where: str) -> None:
    for p in cls.panels:
        if p.kind == "line":
            continue
        if p.source not in pdata:
            _fail(f"{where}: 패널 '{p.id}' 의 source '{p.source}' 가 panel_data() 에 없다")
        d = pdata[p.source]
        if p.kind == "heatmap":
            a = np.asarray(d.get("data"))
            if a.ndim != 2:
                _fail(f"{where}: 히트맵 '{p.id}' data 는 2D 여야 한다 ({a.shape})")
        elif p.kind == "table":
            if "cells" not in d:
                _fail(f"{where}: 표 '{p.id}' 에 cells 가 없다")
        elif p.kind == "gallery":
            for im in d.get("images", []):
                _check_image(im, f"{where} 갤러리 '{p.id}'")
        elif p.kind == "image":
            if d.get("image") is not None:
                _check_image(d["image"], f"{where} 이미지 '{p.id}'")
        elif p.kind == "bars":
            if len(d.get("labels", [])) != len(d.get("values", [])):
                _fail(f"{where}: 막대 '{p.id}' labels/values 길이가 다르다")


def check_headless(exp_id: str, cls: type[Experiment], max_seconds: float = 300.0) -> dict:
    """test 프리셋으로 1000스텝(세대형 20세대) — 에러, 지표, 이미지, 패널, 사건 발동 검사."""
    r = Runner(exp_id, preset="test", seed=0)
    length = headless_length(cls)
    t0 = time.perf_counter()
    every = 50 if cls.kind == "ecological" else 1
    last_check = -1

    def progress(run: Runner):
        nonlocal last_check
        s = run.step_count
        if s // every != last_check:
            last_check = s // every
            _check_image(run.exp.render(), f"스텝 {s}")
            _check_panel_data(cls, run.exp.panel_data(), f"스텝 {s}")
        if time.perf_counter() - t0 > max_seconds:
            _fail(f"{max_seconds:.0f}초 안에 끝나지 않았다 (스텝 {s}, 세대 {run.generation})")

    r.run(**length, progress=progress, max_steps=10 ** 7)
    elapsed = time.perf_counter() - t0
    if cls.kind == "generational" and r.generation < 20:
        _fail(f"세대가 늘지 않는다 (세대 {r.generation})")
    for k, (_, _, vs) in r.branch.series.items():
        bad = [v for v in vs if not isinstance(v, float) or math.isinf(v)]
        if bad:
            _fail(f"지표 '{k}' 에 무한대/숫자 아닌 값")
    keys = set(r.branch.series)
    for p in cls.panels:
        if p.kind == "line":
            missing = [s for s in p.series if s not in keys]
            if missing:
                _fail(f"선 그래프 '{p.id}' 의 지표가 기록되지 않았다: {missing}")
    fired = {e.kind for e in r.events(notify_only=True)}
    missing = [k for k in cls.event_kinds if k not in fired]
    if missing:
        _fail(f"test 프리셋에서 발동하지 않은 사건: {missing} (발동: {sorted(fired)})")
    undeclared = sorted(fired - set(cls.event_kinds))
    if undeclared:
        _fail(f"event_kinds 에 선언되지 않은 알림 사건: {undeclared}")
    return {"seconds": elapsed, "steps": r.step_count, "generations": r.generation, "events": sorted(fired)}


# ---------------------------------------------------------------------- 재현성
def _series_equal(a: Runner, b: Runner) -> str | None:
    if set(a.branch.series) != set(b.branch.series):
        return "지표 이름이 다르다"
    for k in a.branch.series:
        va, vb = a.branch.series[k][2], b.branch.series[k][2]
        if len(va) != len(vb) or not np.array_equal(np.asarray(va), np.asarray(vb), equal_nan=True):
            return f"지표 '{k}' 가 다르다"
    return None


def check_determinism(exp_id: str, cls: type[Experiment]) -> None:
    runs = []
    for _ in range(2):
        r = Runner(exp_id, preset="test", seed=7)
        _run_short(r, cls, steps=60, gens=2)
        runs.append(r)
    diff = _series_equal(*runs)
    if diff:
        _fail(f"같은 시드·설정인데 결과가 다르다: {diff}")
    if not np.array_equal(runs[0].exp.render(), runs[1].exp.render()):
        _fail("같은 시드·설정인데 화면이 다르다")
    r3 = Runner(exp_id, preset="test", seed=8)
    _run_short(r3, cls, steps=60, gens=2)
    if _series_equal(runs[0], r3) is None and np.array_equal(runs[0].exp.render(), r3.exp.render()):
        _fail("시드를 바꿔도 결과가 똑같다 (난수를 self.rng 로 뽑는지 확인)")


def check_state_roundtrip(exp_id: str, cls: type[Experiment]) -> None:
    r = Runner(exp_id, preset="test", seed=3, snapshot_every=10 ** 9)
    _run_short(r, cls, steps=30, gens=1)
    state = r.exp.get_state()
    s0 = r.step_count
    n = 20 if cls.kind == "ecological" else None
    if n is None:
        g = r.generation + 1
        r.run(generations=g, max_steps=s0 + 100000)
        n = r.step_count - s0
    else:
        r.run(steps=s0 + n)
    ref = (r.last_metrics(), r.exp.render().copy())
    r.exp.set_state(state)
    if r.exp.step_count != s0:
        _fail("set_state 후 step_count 가 복원되지 않았다")
    for _ in range(n):
        r.exp.step()
    m2 = {k: float(v) for k, v in r.exp.metrics().items()}
    img2 = r.exp.render()
    if not np.array_equal(ref[1], img2):
        _fail("상태를 복원해 다시 돌렸는데 화면이 다르다 (상태가 get_state 에 다 들어가는지, 화면 전용 값은 _v_ 접두사인지)")
    for k, v in m2.items():
        if k in ref[0] and not (ref[0][k] == v or (math.isnan(ref[0][k]) and math.isnan(v))):
            _fail(f"상태를 복원해 다시 돌렸는데 지표 '{k}' 가 다르다 ({ref[0][k]} != {v})")


# ---------------------------------------------------------------------- 되감기
def check_rewind(exp_id: str, cls: type[Experiment]) -> None:
    r = Runner(exp_id, preset="test", seed=5, snapshot_every=max(1, cls.snapshot_every // 5))
    _run_short(r, cls, steps=60, gens=3)
    head = r.step_count
    img_head = r.exp.render().copy()
    mid = head // 2
    r.seek(mid)
    if r.step_count != mid:
        _fail(f"seek({mid}) 후 스텝이 {r.step_count}")
    r.seek(head)
    if not np.array_equal(img_head, r.exp.render()):
        _fail("과거로 갔다가 다시 끝으로 왔는데 화면이 다르다 (재현성 문제)")
    r.seek(mid)
    r.step()
    if len(r.branches) != 2 or r.branch_id == 0:
        _fail("과거에서 다시 돌렸는데 새 분기가 생기지 않았다")
    r.switch_branch(0)
    if r.step_count != head:
        _fail("원래 분기로 돌아가지 못했다")


# ---------------------------------------------------------------------- 들여다보기
def find_inspectable(exp: Experiment, budget: int = 600) -> Inspection | None:
    img = exp.render()
    h, w = img.shape[:2]
    rng = np.random.default_rng(0)
    pts = [(w // 2, h // 2)]
    # 먼저 배경이 아닌 칸부터
    nz = np.argwhere(img.reshape(h, w, 3).sum(axis=2) > 0)
    if len(nz):
        pick = nz[rng.choice(len(nz), size=min(len(nz), budget // 2), replace=False)]
        pts += [(int(x), int(y)) for y, x in pick]
    pts += [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(budget // 2)]
    for x, y in pts:
        ins = exp.inspect(x, y)
        if ins is not None:
            return ins
    return None


def check_inspect(exp_id: str, cls: type[Experiment]) -> Inspection:
    r = Runner(exp_id, preset="test", seed=11)
    _run_short(r, cls, steps=30, gens=1)
    ins = find_inspectable(r.exp)
    if ins is None:
        _fail("화면 어디를 눌러도 들여다볼 개체가 없다 (inspect)")
    if not isinstance(ins, Inspection):
        _fail("inspect() 는 Inspection 을 돌려줘야 한다")
    if not ins.genome:
        _fail("Inspection.genome (유전자 구간 막대) 이 비었다")
    for k, v in ins.genome.items():
        a = np.asarray(v)
        if a.ndim != 1:
            _fail(f"유전자 구간 '{k}' 은 1D 배열이어야 한다 ({a.shape})")
    for k, v in ins.brain.items():
        if np.asarray(v).ndim not in (1, 2):
            _fail(f"뇌 활성 '{k}' 은 1D/2D 여야 한다")
    again = r.exp.inspect_id(ins.id)
    if again is None:
        _fail("inspect_id(방금 찾은 id) 가 None 이다")
    r.step()
    pos = r.exp.locate(ins.id)
    if pos is not None and (len(pos) != 2):
        _fail("locate() 는 (x, y) 또는 None")
    return ins


# ---------------------------------------------------------------------- 개입
def check_intervene(exp_id: str, cls: type[Experiment]) -> None:
    r = Runner(exp_id, preset="test", seed=13)
    _run_short(r, cls, steps=20, gens=1)
    img = r.exp.render()
    h, w = img.shape[:2]
    did = 0
    for tool in cls.tools:
        for (x, y) in [(w // 2, h // 2), (1, 1), (w - 2, h - 2)]:
            ev = r.intervene(tool, x, y, radius=3)
            did += ev is not None
        r.step()
    if did == 0:
        _fail("어떤 도구도 아무 일을 하지 않았다")
    acts = r.actions()
    if not acts:
        _fail("개입이 기록되지 않았다")
    # 되감기에도 개입이 남는다: 과거로 갔다가 끝으로 오면 같은 화면
    head_img = r.exp.render().copy()
    head = r.step_count
    r.seek(0)
    r.seek(head)
    if not np.array_equal(head_img, r.exp.render()):
        _fail("개입 후 되감았다가 돌아왔는데 화면이 다르다 (intervene 이 self.rng 만 쓰는지 확인)")
    # 돌연변이 슬라이더
    p = cls.param(MUTATION_PARAM)
    r.set_param(MUTATION_PARAM, p.max)
    r.step()


# ---------------------------------------------------------------------- 조정값
def _extreme(p, which: str):
    if p.kind == "bool":
        return which == "max"
    if p.kind == "choice":
        return p.choices[-1] if which == "max" else p.choices[0]
    if p.kind == "str":
        return p.default
    return p.max if which == "max" else p.min


def check_params(exp_id: str, cls: type[Experiment], structural_steps: int = 2) -> None:
    """live 조정값을 전부 최댓값/최솟값으로 바꿔도 돌고, 구조 값은 재시작으로 적용된다."""
    r = Runner(exp_id, preset="test", seed=17)
    _run_short(r, cls, steps=10, gens=1)
    live = [p for p in cls.params if p.live]
    for which in ("max", "min"):
        for p in live:
            v = r.set_param(p.name, _extreme(p, which))
            if r.exp.config[p.name] != v:
                _fail(f"조정값 '{p.name}' 이 반영되지 않았다")
        r.step()
    for p in live:
        r.set_param(p.name, r.base_config[p.name])
    r.step()
    # 구조 값: 하나씩 다른 값으로 재시작
    for p in [p for p in cls.params if not p.live]:
        cur = r.base_config[p.name]
        alt = _extreme(p, "min")
        if alt == cur:
            alt = _extreme(p, "max") if p.kind in ("bool", "choice") else cur
        if alt == cur:
            continue
        r.restart(preset="test", overrides={p.name: alt}, seed=17)
        if r.exp.config[p.name] != alt:
            _fail(f"재시작 후 구조 조정값 '{p.name}' 이 반영되지 않았다")
        for _ in range(structural_steps):
            r.step()
    try:
        r.set_param(next(p.name for p in cls.params if not p.live), None)
        _fail("live 가 아닌 조정값을 실행 중에 바꿀 수 있다 (재시작 버튼으로만 적용해야 한다)")
    except StopIteration:
        pass
    except (ValueError, TypeError):
        pass


ALL_CHECKS = [
    ("선언", check_declarations),
    ("헤드리스", check_headless),
    ("재현성", check_determinism),
    ("상태 복원", check_state_roundtrip),
    ("되감기", check_rewind),
    ("들여다보기", check_inspect),
    ("개입", check_intervene),
    ("조정값", check_params),
]


def run_contract(exp_id: str, verbose: bool = True) -> list[tuple[str, bool, str]]:
    from leaps.core.registry import get_experiment

    cls = get_experiment(exp_id)
    out = []
    for name, fn in ALL_CHECKS:
        t0 = time.perf_counter()
        try:
            res = fn(exp_id, cls)
            msg = f"{time.perf_counter() - t0:.1f}s" + (f" {res}" if isinstance(res, dict) else "")
            out.append((name, True, msg))
        except Exception as exc:  # noqa: BLE001
            out.append((name, False, f"{exc.__class__.__name__}: {exc}"))
        if verbose:
            n, ok, msg = out[-1]
            print(f"  {'✓' if ok else '✗'} {n}: {msg}", flush=True)
    return out
