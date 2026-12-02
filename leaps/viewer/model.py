"""화면 쪽 상태 사본: 워커가 보낸 프레임을 받아 지표·사건·설정·분기를 들고 있는다. Qt 없음."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

_VERSIONS = itertools.count(1)  # 모든 지표에 걸쳐 겹치지 않는 판 번호


class SeriesStore:
    """지표 하나의 (steps, gens, values). 덧붙이기가 잦아서 용량을 두 배씩 늘린다."""

    def __init__(self) -> None:
        self.n = 0
        self._st = np.zeros(256, np.int64)
        self._gs = np.zeros(256, np.int64)
        self._vs = np.zeros(256, np.float64)
        self.version = next(_VERSIONS)

    def truncate(self, n: int) -> None:
        n = max(0, min(int(n), self.n))
        if n != self.n:
            self.n = n
            self.version = next(_VERSIONS)

    def append(self, st, gs, vs) -> None:
        k = len(st)
        if not k:
            return
        need = self.n + k
        if need > len(self._st):
            cap = max(need, len(self._st) * 2)
            for name in ("_st", "_gs", "_vs"):
                old = getattr(self, name)
                new = np.zeros(cap, old.dtype)
                new[:self.n] = old[:self.n]
                setattr(self, name, new)
        self._st[self.n:need] = st
        self._gs[self.n:need] = gs
        self._vs[self.n:need] = vs
        self.n = need
        self.version = next(_VERSIONS)

    @property
    def steps(self) -> np.ndarray:
        return self._st[:self.n]

    @property
    def gens(self) -> np.ndarray:
        return self._gs[:self.n]

    @property
    def values(self) -> np.ndarray:
        return self._vs[:self.n]


class EventCursor:
    """사건 목록을 덧붙은 만큼만 읽는 커서 (목록이 처음부터 바뀌면 reset=True)."""

    def __init__(self) -> None:
        self.epoch: int | None = None
        self.n = 0

    def take(self, model: "ViewModel") -> tuple[bool, list[dict]]:
        reset = self.epoch != model.events_epoch
        if reset:
            self.epoch = model.events_epoch
            self.n = 0
        new = model.events[self.n:]
        self.n = len(model.events)
        return reset, new


class ViewModel:
    def __init__(self) -> None:
        self.reset_all()

    def reset_all(self) -> None:
        self.info: dict | None = None
        self.exp_id: str | None = None
        self.preset: str | None = None
        self.seed = 0
        self.config: dict[str, Any] = {}
        self.reset_run()

    def reset_run(self) -> None:
        """재시작·실험 전환 때: 실행 기록만 비운다."""
        self.step = 0
        self.generation = 0
        self.head = 0
        self.branch = 0
        self.past = False
        self.mode = "pause"
        self.speed = 1
        self.sps = 0.0
        self.ack = 0
        self.image: np.ndarray | None = None
        self.image_dirty = False
        self.series: dict[str, SeriesStore] = {}
        self.series_dirty = False
        self.events: list[dict] = []
        self.events_epoch = next(_VERSIONS)   # 사건 목록이 처음부터 바뀔 때마다 새 번호 (분기·재시작)
        self.events_dirty = False
        self.panels: dict[str, Any] = {}
        self.panels_dirty = False
        self.panels_version = 0
        self.config_dirty = False
        self.status: dict[str, Any] = {"branches": [], "memory": 0, "memory_limit": 0, "backend": ""}
        self.status_dirty = False
        self.selection: dict | None = None
        self.selection_dirty = False
        self.frames = 0

    # ------------------------------------------------------------------ 적용
    def apply(self, m: dict) -> None:
        self.frames += 1
        self.step = m["step"]
        self.generation = m["generation"]
        self.head = m["head"]
        self.branch = m["branch"]
        self.past = m["past"]
        self.mode = m["mode"]
        self.speed = m["speed"]
        self.sps = m["sps"]
        self.ack = m["ack"]
        if "image" in m:
            self.image = m["image"]
            self.image_dirty = True
        ser = m.get("series")
        if ser is not None:
            if ser["reset"]:
                self.series = {}
            for k, (keep, st, gs, vs) in ser["data"].items():
                store = self.series.get(k)
                if store is None:
                    store = self.series[k] = SeriesStore()
                store.truncate(keep)
                store.append(st, gs, vs)
            self.series_dirty = True
        ev = m.get("events")
        if ev is not None:
            keep, new = ev
            if keep < len(self.events) or keep == 0:
                self.events = self.events[:keep]
                self.events_epoch = next(_VERSIONS)
            self.events.extend(new)
            self.events_dirty = True
        if "panels" in m:
            self.panels = m["panels"]
            self.panels_dirty = True
            self.panels_version = next(_VERSIONS)
        if "config" in m:
            self.config = dict(m["config"])
            self.config_dirty = True
        if "status" in m:
            self.status = m["status"]
            self.status_dirty = True
        if "selection" in m:
            self.selection = m["selection"]
            self.selection_dirty = True

    # ------------------------------------------------------------------ 읽기
    def series_xy(self, key: str, x: str = "step") -> tuple[np.ndarray, np.ndarray]:
        s = self.series.get(key)
        if s is None:
            return np.zeros(0), np.zeros(0)
        return (s.steps if x == "step" else s.gens), s.values

    def notify_events(self) -> list[dict]:
        return [e for e in self.events if e["notify"]]

    def branch_label(self) -> str:
        for b in self.status.get("branches", []):
            if b["id"] == self.branch:
                return b["label"]
        return "원본" if self.branch == 0 else f"분기 {self.branch}"
