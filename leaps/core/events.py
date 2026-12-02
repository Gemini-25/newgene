"""사건(Event).

실험은 자기 사건 감지기만 등록한다. 알림·타임라인 표시·그 시점으로 가기는 코어와 화면이 한다.

- ``notify=True``  : 화면에 알림을 띄우고 타임라인에 표시한다 (예: 첫 군체 등장).
- ``notify=False`` : 기록과 그래프 세로선에만 쓴다 (예: 먹이 뒤바뀜, 세대 끝).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    kind: str
    message: str
    step: int = -1
    generation: int = -1
    notify: bool = True
    pos: tuple[int, int] | None = None
    data: dict[str, Any] = field(default_factory=dict)
    branch: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = {
            "kind": self.kind,
            "message": self.message,
            "step": int(self.step),
            "generation": int(self.generation),
            "notify": bool(self.notify),
            "branch": int(self.branch),
        }
        if self.pos is not None:
            d["pos"] = [int(self.pos[0]), int(self.pos[1])]
        if self.data:
            d["data"] = {k: _plain(v) for k, v in self.data.items()}
        return d


def _plain(v: Any) -> Any:
    try:
        import numpy as np

        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
    except Exception:  # pragma: no cover
        pass
    return v


# 코어가 직접 내는 사건 종류
KIND_INTERVENTION = "intervention"  # 직접 개입(도구 사용, 조정값 변경)
KIND_GENERATION = "generation"      # 세대 끝 (notify=False 로 내는 것을 권장)


class EventLatch:
    """'한 번만 발동' 사건 감지 도우미.

    실험의 상태에 포함되므로(실험 객체의 속성으로 두면 기본 get_state 가 저장한다)
    되감기 후에도 이미 발동한 사건이 다시 발동하지 않는다.

        ev = self.latch.once("first_colony", n_colonies > 0, "첫 군체 등장", pos=(x, y))
        if ev: events.append(ev)
    """

    def __init__(self) -> None:
        self.fired: set[str] = set()

    def once(self, kind: str, condition: bool, message: str, **kw: Any) -> Event | None:
        if kind in self.fired or not condition:
            return None
        self.fired.add(kind)
        return Event(kind=kind, message=message, **kw)

    def has(self, kind: str) -> bool:
        return kind in self.fired

    def reset(self, kind: str | None = None) -> None:
        if kind is None:
            self.fired.clear()
        else:
            self.fired.discard(kind)
