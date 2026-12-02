"""실행기: 실험 하나를 돌리면서 지표·사건·타임랩스·개입을 기록한다.

화면(뷰어의 백그라운드 프로세스)과 배치 실행(CLI)과 테스트가 모두 이 클래스를 쓴다.

타임랩스·되감기·분기
    - ``snapshot_every`` 스텝마다 실험 상태를 압축해 저장한다(메모리 상한 ``memory_mb``; 넘치면 솎아낸다).
    - ``seek(step)`` : 그 스텝 이전의 가장 가까운 저장 상태로 돌아가 기록된 개입을 다시 적용하며
      정확히 그 스텝까지 다시 돌린다(결정적이라 같은 상태가 된다).
    - 과거로 간 뒤 ``step()`` 하거나 개입하면 새 분기(branch)가 생긴다. 옛 기록은 그대로 남는다.
      개입이 아무 일도 하지 않았으면(도구가 None, 조정값이 그대로이거나 잘못된 값) 분기를 만들지 않는다.
    - 되감을 수 있는 가장 이른 스텝은 ``base_step`` 이다(보통 0, 체크포인트에서 불러오면 그 스텝).

개입 기록
    - 조정값 변경과 도구 사용은 '행동(action)'으로 (스텝, 종류, 내용) 기록되고, 사건(kind="intervention")으로도 남는다.
    - 행동의 스텝 = 그 행동 직전까지 끝낸 스텝 수. 스텝 s 의 저장 상태는 s 번째 스텝 직후, 행동 적용 전 상태다.
"""
from __future__ import annotations

import pickle
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .events import KIND_INTERVENTION, Event
from .experiment import Experiment
from .params import build_config, param_map


@dataclass
class Branch:
    id: int
    parent: int | None
    fork_step: int
    actions: list[tuple[int, str, dict]] = field(default_factory=list)
    snapshots: dict[int, Any] = field(default_factory=dict)        # 스텝 → 압축된 상태
    series: dict[str, tuple[list, list, list]] = field(default_factory=dict)  # key → (steps, gens, values)
    events: list[Event] = field(default_factory=list)
    head: int = 0
    label: str = ""


# 이보다 큰 저장 상태는 백그라운드 스레드에서 압축한다 (zlib 은 GIL 을 놓으므로 시뮬레이션·화면이 멈추지 않는다)
ASYNC_COMPRESS_BYTES = 256 * 1024
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leaps-snapshot")
    return _POOL


class _Blob:
    """압축 중인 저장 상태. 압축이 끝나면 원본 바이트를 버린다."""

    __slots__ = ("raw", "fut")

    def __init__(self, raw: bytes):
        self.raw = raw
        self.fut = _pool().submit(zlib.compress, raw, 1)

    def size(self) -> int:
        if self.fut.done():
            self.raw = None
            return len(self.fut.result())
        return len(self.raw)

    def load(self) -> Any:
        if self.raw is not None and not self.fut.done():
            return pickle.loads(self.raw)
        self.raw = None
        return pickle.loads(zlib.decompress(self.fut.result()))


def _pack(state: Any):
    raw = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    if len(raw) >= ASYNC_COMPRESS_BYTES:
        return _Blob(raw)
    return zlib.compress(raw, 1)


def _unpack(blob) -> Any:
    if isinstance(blob, _Blob):
        return blob.load()
    return pickle.loads(zlib.decompress(blob))


def _size(blob) -> int:
    return blob.size() if isinstance(blob, _Blob) else len(blob)


class Runner:
    def __init__(
        self,
        exp: str | type[Experiment],
        preset: str | None = "default",
        seed: int = 0,
        overrides: dict[str, Any] | None = None,
        snapshot_every: int | None = None,
        memory_mb: float = 512.0,
        record: bool = True,
    ):
        from .registry import get_experiment

        self.cls: type[Experiment] = get_experiment(exp) if isinstance(exp, str) else exp
        if preset and preset not in self.cls.presets:
            raise KeyError(f"'{self.cls.id}' 에 프리셋 '{preset}' 이 없다. 가능한 프리셋: {', '.join(self.cls.presets)}")
        self.preset = preset or None
        self.seed = int(seed)
        self.base_config = build_config(self.cls.params, self.cls.presets, self.preset, overrides)
        self.snapshot_every = int(snapshot_every or self.cls.snapshot_every or 50)
        self.memory_limit = int(memory_mb * 1024 * 1024)
        self.record = record
        self.wall_time = 0.0
        self._reset()

    # ------------------------------------------------------------------ 기본
    def _reset(self) -> None:
        self.exp: Experiment = self.cls(dict(self.base_config), seed=self.seed)
        self.branches: dict[int, Branch] = {0: Branch(0, None, 0, label="원본")}
        self.branch_id = 0
        self._next_branch = 1
        self.base_step = 0          # 되감을 수 있는 가장 이른 스텝 (기록의 시작)
        self._snapshot()

    def _rebase(self, base_state: dict[str, Any], actions=(), state: dict[str, Any] | None = None) -> None:
        """저장된 상태(체크포인트)에서 기록을 새로 시작한다. 그보다 앞 스텝으로는 되감을 수 없다.

        - base_state: 그 스텝의 '행동 적용 전' 상태 (저장 상태 규약). 그 스텝의 루트 저장 상태가 된다.
        - actions: 그 스텝까지의 행동 기록 (재현용 설정에 그대로 남는다).
        - state: 그 스텝의 행동까지 적용된 지금 상태. 없으면 base_state 에 그 스텝의 행동을 적용한다.
        """
        self.exp.set_state(base_state)
        s = int(self.exp.step_count)
        root = Branch(0, None, s, label="원본")
        root.actions = [(int(a[0]), a[1], a[2]) for a in actions if int(a[0]) <= s]
        root.head = s
        self.branches = {0: root}
        self.branch_id = 0
        self._next_branch = 1
        self.base_step = s
        self._snapshot()
        if state is not None:
            self.exp.set_state(state)
        else:
            for kind, payload in self._actions_at(0, s):
                self._apply_action(kind, payload)

    @property
    def branch(self) -> Branch:
        return self.branches[self.branch_id]

    @property
    def step_count(self) -> int:
        return self.exp.step_count

    @property
    def generation(self) -> int:
        return self.exp.generation

    @property
    def head(self) -> int:
        return self.branch.head

    @property
    def viewing_past(self) -> bool:
        return self.exp.step_count < self.branch.head

    @property
    def config(self) -> dict[str, Any]:
        return self.exp.config

    def restart(self, overrides: dict[str, Any] | None = None, seed: int | None = None,
                preset: str | None = None, from_defaults: bool = False) -> None:
        """새로 시작 (구조가 바뀌는 조정값은 이것으로 적용). 기존 기록은 버린다.

        - 기본: overrides 를 '현재 설정' 위에 덮어쓴다.
        - preset 을 주면 그 프리셋 위에 덮어쓴다 (없는 이름·빈 문자열이면 기본값 위).
        - from_defaults=True 면 기본값 위에 덮어쓴다 (사용자가 저장한 프리셋 적용).
        """
        if from_defaults:
            preset = ""
        if preset is not None:
            self.preset = preset if preset in self.cls.presets else None
            base = build_config(self.cls.params, self.cls.presets, self.preset, overrides)
        else:
            base = dict(self.exp.config)
            pm = param_map(self.cls.params)
            for k, v in (overrides or {}).items():
                base[k] = pm[k].coerce(v)
        self.base_config = base
        if seed is not None:
            self.seed = int(seed)
        self.wall_time = 0.0
        self._reset()

    # ------------------------------------------------------------------ 진행
    def step(self, n: int = 1) -> list[Event]:
        out: list[Event] = []
        for _ in range(n):
            if self.viewing_past:
                self._fork()
            t0 = time.perf_counter()
            events = self.exp.step()
            self.wall_time += time.perf_counter() - t0
            b = self.branch
            s = self.exp.step_count
            for e in events:
                e.branch = b.id
            b.events.extend(events)
            if self.record:
                m = self.exp.metrics()
                if m:
                    g = self.exp.generation
                    for k, v in m.items():
                        ser = b.series.get(k)
                        if ser is None:
                            ser = b.series[k] = ([], [], [])
                        ser[0].append(s)
                        ser[1].append(g)
                        ser[2].append(float(v))
            b.head = s
            if s % self.snapshot_every == 0:
                self._snapshot()
            out.extend(events)
        return out

    def run(self, steps: int | None = None, generations: int | None = None, max_seconds: float | None = None,
            until: Callable[[list[Event]], bool] | None = None, max_steps: int | None = None,
            progress: Callable[["Runner"], None] | None = None) -> list[Event]:
        """조건 중 하나가 될 때까지 돌린다. steps/generations 는 '지금부터 더' 가 아니라 '총' 기준.

        generations 는 세대형 실험에만 쓴다 (생태형은 세대가 늘지 않아 끝나지 않는다 → ValueError).
        """
        if generations is not None and self.cls.kind != "generational":
            raise ValueError(f"'{self.cls.id}' 는 생태형 실험이라 세대가 없다 — steps 로 길이를 정한다")
        out: list[Event] = []
        t0 = time.perf_counter()
        while True:
            if steps is not None and self.exp.step_count >= steps:
                break
            if generations is not None and self.exp.generation >= generations:
                break
            if max_steps is not None and self.exp.step_count >= max_steps:
                break
            if max_seconds is not None and time.perf_counter() - t0 >= max_seconds:
                break
            ev = self.step()
            out.extend(ev)
            if progress is not None:
                progress(self)
            if until is not None and until(ev):
                break
        return out

    def run_to_next_event(self, max_steps: int = 100000, max_seconds: float | None = None) -> Event | None:
        """다음 알림 사건까지 빨리 감기."""
        found: list[Event] = []

        def until(ev):
            hit = [e for e in ev if e.notify]
            if hit:
                found.append(hit[0])
                return True
            return False

        self.run(max_steps=self.exp.step_count + max_steps, max_seconds=max_seconds, until=until)
        return found[0] if found else None

    # ------------------------------------------------------------------ 개입
    def set_param(self, name: str, value: Any) -> Any:
        """live 조정값 변경. 기록에 남고 되감기에서도 재현된다. live 가 아니면 ValueError.

        과거를 보는 중이면 새 분기를 만든다 — 단, 값이 잘못됐거나(예외) 지금 값과 같으면 분기 없이 끝난다.
        """
        p = param_map(self.cls.params)[name]
        if not p.live:
            raise ValueError(f"'{name}' 은 재시작이 필요한 조정값이다 (restart 로 적용)")
        v = p.coerce(value)  # 잘못된 값이면 여기서 예외 — 분기를 만들기 전에
        if self.viewing_past and name in self.exp.config and self.exp.config[name] == v:
            return v  # 바뀌는 것이 없다: 분기를 만들지 않는다
        v = self._act(lambda: self.exp.set_param(name, v), did=lambda _: True)
        self._log_action("param", {"name": name, "value": v},
                         Event(kind=KIND_INTERVENTION, message=f"조정: {p.label} = {p.choice_label(v)}",
                               notify=False, data={"param": name, "value": v}))
        return v

    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value: Any = None) -> Event | None:
        """도구 사용. 도구가 아무 일도 안 했으면(None) 기록하지 않고 None (과거에서는 분기도 만들지 않는다)."""
        if tool not in self.cls.tools:
            raise ValueError(f"이 실험은 '{tool}' 도구를 지원하지 않는다: {self.cls.tools}")
        desc = self._act(lambda: self.exp.intervene(tool, int(x), int(y), int(radius), value))
        if not desc:
            return None
        ev = self.exp.intervention_event(tool, desc, x, y, radius=int(radius), value=value)
        self._log_action("tool", {"tool": tool, "x": int(x), "y": int(y), "radius": int(radius), "value": value}, ev)
        return ev

    def _act(self, fn: Callable[[], Any], did: Callable[[Any], bool] = bool) -> Any:
        """행동 fn() 을 적용하고 결과를 돌려준다. 분기 끝이면 그냥 적용한다.

        과거를 보는 중이면 행동이 실제로 무언가 했을 때만(did(결과) 가 참) 새 분기를 만들고, 분기점 저장 상태는
        행동 적용 전 상태로 한다(머리 docstring 의 규약). 예외가 나거나 아무 일도 안 했으면 상태를 되돌리고
        분기를 만들지 않는다.
        """
        if not self.viewing_past:
            return fn()
        pre = self.exp.get_state()
        try:
            out = fn()
        except BaseException:
            self.exp.set_state(pre)
            raise
        if not did(out):
            self.exp.set_state(pre)  # '아무 일도 안 했다' 고 했으니 혹시 건드린 것도 되돌린다
            return out
        self._fork(state=pre)
        return out

    def _log_action(self, kind: str, payload: dict, ev: Event) -> None:
        b = self.branch
        s = self.exp.step_count
        b.actions.append((s, kind, payload))
        ev.step, ev.generation, ev.branch = s, self.exp.generation, b.id
        b.events.append(ev)

    def _apply_action(self, kind: str, payload: dict) -> None:
        if kind == "param":
            self.exp.set_param(payload["name"], payload["value"])
        elif kind == "tool":
            self.exp.intervene(payload["tool"], payload["x"], payload["y"], payload["radius"], payload["value"])

    # ------------------------------------------------------------------ 타임랩스·되감기
    def _snapshot(self) -> None:
        b = self.branch
        b.snapshots[self.exp.step_count] = _pack(self.exp.get_state())
        self._enforce_memory()

    def memory_used(self) -> int:
        return sum(_size(v) for b in self.branches.values() for v in b.snapshots.values())

    def _enforce_memory(self) -> None:
        """메모리 상한을 넘으면 오래된 저장 상태를 하나 건너 하나씩 솎는다(분기점·0·최신은 남긴다)."""
        guard = 0
        while self.memory_used() > self.memory_limit and guard < 64:
            guard += 1
            removed = False
            for b in sorted(self.branches.values(), key=lambda br: br.id):
                keys = sorted(b.snapshots)
                protected = {keys[0], keys[-1]} if keys else set()
                protected.add(b.fork_step)
                cand = [k for k in keys if k not in protected]
                for k in cand[::2][: max(1, len(cand) // 2)]:
                    del b.snapshots[k]
                    removed = True
            if not removed:
                break

    def _chain_lookup(self, branch_id: int, s: int) -> tuple[int, bytes]:
        """분기 사슬을 따라 s 이하의 가장 가까운 저장 상태."""
        bid: int | None = branch_id
        target = s
        while bid is not None:
            b = self.branches[bid]
            cands = [k for k in b.snapshots if b.fork_step <= k <= target] if b.parent is not None else \
                [k for k in b.snapshots if k <= target]
            if cands:
                k = max(cands)
                return k, b.snapshots[k]
            target = min(target, b.fork_step)
            bid = b.parent
        raise RuntimeError("저장 상태를 찾지 못했다")

    def _actions_at(self, branch_id: int, t: int) -> list[tuple[str, dict]]:
        b = self.branches[branch_id]
        if b.parent is not None and t < b.fork_step:
            return self._actions_at(b.parent, t)
        return [(k, p) for (s, k, p) in b.actions if s == t]

    def seek(self, step: int) -> int:
        """현재 분기의 base_step..head 사이 스텝으로 간다. 실제로 간 스텝을 돌려준다."""
        s = int(np.clip(step, self.base_step, self.branch.head))
        if s == self.exp.step_count:
            return s
        return self._restore(s)

    def _replay(self, branch_id: int, s: int, final_actions: bool) -> None:
        """분기 사슬의 저장 상태에서 기록된 행동을 다시 적용하며 스텝 s 까지 돌린다.
        final_actions 면 스텝 s 의 행동까지 적용한다(분기 끝의 상태)."""
        k, blob = self._chain_lookup(branch_id, s)
        self.exp.set_state(_unpack(blob))
        for t in range(k, s):
            for kind, payload in self._actions_at(branch_id, t):
                self._apply_action(kind, payload)
            self.exp.step()
        if final_actions:
            for kind, payload in self._actions_at(branch_id, s):
                self._apply_action(kind, payload)

    def _restore(self, s: int) -> int:
        b = self.branch
        s = int(np.clip(s, self.base_step, b.head))
        self._replay(b.id, s, final_actions=s == b.head)
        return s

    def _pre_action_state(self) -> dict[str, Any]:
        """지금 스텝의 '행동 적용 전' 상태 (체크포인트용). 지금 상태는 바꾸지 않는다.
        분기 끝에서 이 스텝에 한 행동이 있으면 저장 상태에서 다시 돌려 얻는다."""
        s = self.exp.step_count
        if self.viewing_past or not self._actions_at(self.branch_id, s):
            return self.exp.get_state()
        cur = self.exp.get_state()
        pending = list(self.exp._v_pending)          # set_state 가 비우는 '아직 안 찍힌 사건' 을 지킨다
        try:
            self._replay(self.branch_id, s, final_actions=False)
            return self.exp.get_state()
        finally:
            self.exp.set_state(cur)
            self.exp._v_pending = pending

    def _fork(self, state: dict[str, Any] | None = None) -> None:
        """지금(과거) 시점에서 새 분기를 만든다. 옛 분기 기록은 그대로 남는다.
        state: 분기점에 저장할 상태 (기본: 지금 상태). 행동 적용 전 상태여야 한다."""
        parent = self.branch
        s = self.exp.step_count
        nb = Branch(self._next_branch, parent.id, s, label=f"분기 {self._next_branch} (스텝 {s}에서)")
        self._next_branch += 1
        for key, (st, gs, vs) in parent.series.items():
            n = int(np.searchsorted(np.asarray(st), s, side="right"))
            nb.series[key] = (st[:n], gs[:n], vs[:n])
        nb.events = [e for e in parent.events if e.step < s or (e.step == s and e.kind != KIND_INTERVENTION)]
        nb.head = s
        self.branches[nb.id] = nb
        self.branch_id = nb.id
        nb.snapshots[s] = _pack(self.exp.get_state() if state is None else state)
        self._enforce_memory()

    def switch_branch(self, branch_id: int, step: int | None = None) -> int:
        """다른 분기 기록으로 옮겨 간다(기본: 그 분기의 마지막 스텝)."""
        if branch_id not in self.branches:
            raise KeyError(branch_id)
        self.branch_id = branch_id
        b = self.branch
        target = b.head if step is None else int(np.clip(step, self.base_step, b.head))
        return self._restore(target)

    # ------------------------------------------------------------------ 기록 읽기
    def series(self, key: str, x: str = "step") -> tuple[np.ndarray, np.ndarray]:
        """현재 분기의 지표 시계열 (x, y). 과거를 보고 있으면 지금 스텝까지만."""
        ser = self.branch.series.get(key)
        if ser is None:
            return np.zeros(0), np.zeros(0)
        st, gs, vs = ser
        n = int(np.searchsorted(np.asarray(st), self.exp.step_count, side="right"))
        xs = np.asarray(st[:n] if x == "step" else gs[:n], dtype=np.float64)
        return xs, np.asarray(vs[:n], dtype=np.float64)

    def series_keys(self) -> list[str]:
        return sorted(self.branch.series)

    def events(self, notify_only: bool = False, upto_now: bool = False) -> list[Event]:
        ev = self.branch.events
        if upto_now:
            ev = [e for e in ev if e.step <= self.exp.step_count]
        if notify_only:
            ev = [e for e in ev if e.notify]
        return list(ev)

    def last_metrics(self) -> dict[str, float]:
        return {k: v[2][-1] for k, v in self.branch.series.items() if v[2]}

    def actions(self) -> list[tuple[int, str, dict]]:
        """현재 분기에 유효한 모든 행동 (분기 사슬 포함), 스텝 순."""
        out = []
        bid: int | None = self.branch_id
        limit = None
        while bid is not None:
            b = self.branches[bid]
            out.extend(a for a in b.actions if limit is None or a[0] < limit)
            limit = b.fork_step if limit is None else min(limit, b.fork_step)
            bid = b.parent
        return sorted(out, key=lambda a: a[0])

    def branch_list(self) -> list[dict]:
        return [{"id": b.id, "parent": b.parent, "fork_step": b.fork_step, "head": b.head, "label": b.label}
                for b in self.branches.values()]

    # ------------------------------------------------------------------ 저장
    def save_record(self, out_dir) -> None:
        from .io import save_record

        save_record(self, out_dir)

    def save_checkpoint(self, path) -> None:
        from .io import save_checkpoint

        save_checkpoint(self, path)
