"""실험 계약(인터페이스). 모든 실험은 이 클래스를 물려받는다.

실험이 하는 일
    - 조정값(``params``)과 프리셋(``presets``) 선언 — 숫자를 코드에 박지 않는다
    - ``setup()`` : 설정(self.config)과 난수(self.rng)로 초기 상태 만들기
    - ``advance()`` : 한 스텝 진행
    - ``render()`` : 세계 화면 이미지 [H, W, 3] uint8 (image[y, x])
    - ``metrics()`` : 이번 스텝에 기록할 숫자들 (그래프용). 기록할 게 없으면 {}
    - ``panel_data()`` : 선 그래프가 아닌 패널(히트맵·표·갤러리) 데이터
    - ``detect_events()`` : 사건 감지기 (``self.latch.once(...)`` 로 한 번만 발동)
    - ``inspect(x, y)`` / ``inspect_id(id)`` / ``locate(id)`` : 개체 들여다보기·따라가기
    - ``intervene(tool, x, y, radius, value)`` : 직접 개입 (도구 팔레트)

코어가 하는 일 (실험은 신경 쓰지 않는다)
    - 스텝 세기, 사건에 스텝/세대 찍기, 지표 저장, 타임랩스 저장·되감기·분기, 개입 기록
    - 화면: 알림, 타임라인, 슬라이더, 그래프, 들여다보기 창, 도구 팔레트

재현성 규칙
    - 무작위는 반드시 ``self.rng`` (np.random.Generator) 로만 뽑는다. 전역 np.random / random 금지.
    - 상태는 실험 객체의 속성으로 둔다. 기본 ``get_state()`` 가 속성을 통째로 깊은 복사한다.
      화면 전용 값(애니메이션 카운터 등, 시뮬레이션에 영향 없음)은 이름을 ``_v_`` 로 시작해 상태에서 뺀다.
    - torch 텐서를 상태로 들고 있으면 되감기 저장이 느려지므로, 스텝 사이에는 numpy 로 들고 있기를 권장.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import numpy as np

from .events import KIND_INTERVENTION, Event, EventLatch
from .params import Param, build_config, param_map

# 표준 도구 (직접 개입). 실험은 지원하는 것만 ``tools`` 에 적는다. 새 도구는 ``tool_labels`` 로 이름을 준다.
STANDARD_TOOLS: dict[str, str] = {
    "food": "먹이 붓",
    "predator": "포식자 투입",
    "erase": "지우개",
    "wall": "장벽 그리기",
}

# 모든 실험이 가져야 하는 표준 조정값 이름 (도구 팔레트의 '돌연변이율 실시간 조절')
MUTATION_PARAM = "mutation"


@dataclass
class PanelSpec:
    """화면 패널 선언. 실험은 Qt 코드를 쓰지 않고 이것만 선언한다.

    kind:
        "line"    : 지표 시계열. ``series`` = metrics() 키들, ``labels`` = 범례 이름
        "heatmap" : panel_data()[source] = {"data": 2D [행, 열], "rows": [..]|None, "cols": [..]|None,
                                             "levels": (lo, hi)|None, "xlabel": str, "ylabel": str}
        "table"   : panel_data()[source] = {"rows": [..], "cols": [..], "cells": 2D 목록(문자열/숫자)}
        "gallery" : panel_data()[source] = {"images": [H,W,3 uint8 ...], "captions": [str ...]}
        "image"   : panel_data()[source] = {"image": H,W,3 uint8, "caption": str}
        "bars"    : panel_data()[source] = {"labels": [..], "values": [..]}
    """

    id: str
    title: str
    kind: str = "line"
    series: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    source: str = ""
    x: str = "step"                 # line: "step" | "generation"
    vlines: tuple[str, ...] = ()    # line: 이 사건 종류가 난 시점에 세로선 (예: "swap")
    ylim: tuple[float, float] | None = None
    log_y: bool = False


@dataclass
class Inspection:
    """개체(또는 군체) 들여다보기 결과."""

    id: Any
    title: str
    pos: tuple[int, int] | None = None
    age: float | None = None
    energy: float | None = None
    genome: dict[str, np.ndarray] = field(default_factory=dict)   # 구간 이름 → 값 (막대로 표시)
    brain: dict[str, np.ndarray] = field(default_factory=dict)    # 층 이름 → 활성 (실시간 표시)
    lineage: list[Any] = field(default_factory=list)              # 조상 번호, 가까운 쪽부터
    info: dict[str, Any] = field(default_factory=dict)            # 그 밖의 값
    image: np.ndarray | None = None                               # 선택: 모양 그림 (군체, 배아)


@dataclass
class Target:
    """현상 목표 (조정 단계에서 ``leaps check`` 로 검증). 하루 빌드에서는 선언만 하고 통과는 요구하지 않는다.

    ``conditions`` 의 각 조건(이름 → 덮어쓸 조정값)을 ``seeds`` 개 시드로 돌리고,
    ``check({조건이름: [RunResult, ...]}) -> (통과 여부, 설명)`` 으로 판정한다.
    """

    name: str
    description: str
    check: Callable[[dict[str, list]], tuple[bool, str]]
    conditions: dict[str, dict[str, Any]] = field(default_factory=lambda: {"기본": {}})
    preset: str = "default"
    seeds: int = 10
    steps: int | None = None
    generations: int | None = None
    max_seconds: float | None = None


class Experiment:
    # ---- 클래스 선언 (하위 클래스가 채운다) ----
    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    kind: ClassVar[str] = "ecological"          # "ecological" | "generational"
    base_rate: ClassVar[float] = 30.0           # 1배속일 때 초당 스텝 수
    snapshot_every: ClassVar[int] = 50          # 타임랩스 저장 간격(스텝)
    params: ClassVar[list[Param]] = []
    presets: ClassVar[dict[str, dict[str, Any]]] = {"default": {}, "test": {}}
    panels: ClassVar[list[PanelSpec]] = []
    tools: ClassVar[tuple[str, ...]] = ()
    tool_labels: ClassVar[dict[str, str]] = {}
    event_kinds: ClassVar[dict[str, str]] = {}  # notify 사건 종류 → 설명. test 프리셋에서 각각 한 번은 발동해야 한다

    # 상태에서 빼는 속성 이름 (``_v_`` 로 시작하는 이름도 빠진다)
    _transient: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0, preset: str | None = None):
        """``config`` 는 완전한 설정이 아니어도 된다 — 기본값 ← preset ← config 순으로 합친다."""
        self.config: dict[str, Any] = build_config(self.params, self.presets, preset, config)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.step_count = 0
        self.generation = 0
        self.latch = EventLatch()
        self._v_pending: list[Event] = []
        self._v_backend = None
        self.setup()

    # ---------------------------------------------------------------- 하위 클래스가 구현
    def setup(self) -> None:
        raise NotImplementedError

    def advance(self) -> None:
        raise NotImplementedError

    def render(self) -> np.ndarray:
        raise NotImplementedError

    def metrics(self) -> dict[str, float]:
        return {}

    def panel_data(self) -> dict[str, Any]:
        return {}

    def detect_events(self) -> list[Event]:
        return []

    def inspect(self, x: int, y: int) -> Inspection | None:
        return None

    def inspect_id(self, ent_id: Any) -> Inspection | None:
        return None

    def locate(self, ent_id: Any) -> tuple[int, int] | None:
        return None

    def intervene(self, tool: str, x: int, y: int, radius: int = 2, value: Any = None) -> str | None:
        """도구를 적용하고 한 일을 짧게 설명해 돌려준다(사건 기록용). 아무 일도 안 했으면 None."""
        return None

    def on_param_change(self, name: str, value: Any) -> None:
        """live 조정값이 바뀐 뒤 불린다. 캐시를 다시 만들어야 하면 여기서."""

    @classmethod
    def targets(cls) -> list[Target]:
        return []

    # ---------------------------------------------------------------- 코어가 제공
    @property
    def backend(self):
        """연산 장치 (필요할 때만 torch 를 import 한다)."""
        if self._v_backend is None:
            from .backend import get_backend

            self._v_backend = get_backend()
        return self._v_backend

    def emit(self, kind: str, message: str, notify: bool = False, pos: tuple[int, int] | None = None,
             **data: Any) -> None:
        """advance() 안에서 사건을 낸다 (예: 먹이 뒤바뀜). 스텝 번호는 코어가 찍는다."""
        self._v_pending.append(Event(kind=kind, message=message, notify=notify, pos=pos, data=data))

    def step(self) -> list[Event]:
        """한 스텝 진행하고 이번 스텝의 사건들을 돌려준다."""
        self.advance()
        self.step_count += 1
        events = self._v_pending + list(self.detect_events() or [])
        self._v_pending = []
        for e in events:
            e.step = self.step_count
            e.generation = self.generation
        return events

    def set_param(self, name: str, value: Any) -> Any:
        """live 조정값을 바꾼다. live 가 아니면 ValueError (재시작으로 적용해야 한다)."""
        p = param_map(self.params).get(name)
        if p is None:
            raise KeyError(f"알 수 없는 조정값: {name}")
        if not p.live:
            raise ValueError(f"'{name}' 은 구조가 바뀌는 값이라 재시작해야 적용된다")
        v = p.coerce(value)
        self.config[name] = v
        self.on_param_change(name, v)
        return v

    def get_state(self) -> dict[str, Any]:
        skip = self._transient
        return {k: copy.deepcopy(v) for k, v in self.__dict__.items()
                if not k.startswith("_v_") and k not in skip}

    def set_state(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            setattr(self, k, copy.deepcopy(v))
        self._v_pending = []

    # ---------------------------------------------------------------- 정보
    @classmethod
    def param(cls, name: str) -> Param:
        return param_map(cls.params)[name]

    @classmethod
    def tool_label(cls, tool: str) -> str:
        return cls.tool_labels.get(tool) or STANDARD_TOOLS.get(tool, tool)

    def intervention_event(self, tool: str, message: str, x: int | None = None, y: int | None = None,
                           **data: Any) -> Event:
        pos = (int(x), int(y)) if x is not None and y is not None else None
        return Event(kind=KIND_INTERVENTION, message=message, notify=False, pos=pos,
                     data={"tool": tool, **data})
