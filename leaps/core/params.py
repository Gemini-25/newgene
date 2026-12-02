"""조정값(슬라이더)과 프리셋.

명세 원칙: 조정할 값은 전부 슬라이더나 프리셋으로 화면에 꺼낸다. 코드 안에 숫자를 박아두지 않는다.
실험은 ``Param`` 목록과 프리셋 딕셔너리만 선언하고, 화면(슬라이더)과 CLI(--set)는 이것을 읽어 만든다.

- ``live=True``  : 실행 중에 바꾸면 바로 반영된다.
- ``live=False`` : 구조가 바뀌는 값(격자 크기, 개체 수 등). 화면에서는 '재시작' 버튼으로 적용한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple | None = None
    live: bool = True
    group: str = ""
    log: bool = False
    help: str = ""
    choice_labels: tuple | None = None  # choices 를 화면에 보일 이름 (없으면 str(choice))

    @property
    def kind(self) -> str:
        """'choice' | 'bool' | 'int' | 'float' | 'str'"""
        if self.choices is not None:
            return "choice"
        if isinstance(self.default, bool):
            return "bool"
        if isinstance(self.default, int):
            return "int"
        if isinstance(self.default, float):
            return "float"
        return "str"

    def coerce(self, value: Any) -> Any:
        """값을 이 조정값의 형식으로 바꾸고 범위 안으로 자른다."""
        k = self.kind
        if k == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on", "y")
            return bool(value)
        if k == "choice":
            if value in self.choices:
                return value
            for c in self.choices:
                if str(c) == str(value):
                    return c
            raise ValueError(f"{self.name}: {value!r} 는 선택지 {self.choices} 에 없다")
        if k == "str":
            return str(value)
        v = float(value)
        if math.isnan(v):
            raise ValueError(f"{self.name}: NaN")
        if self.min is not None:
            v = max(v, float(self.min))
        if self.max is not None:
            v = min(v, float(self.max))
        if k == "int":
            return int(round(v))
        return float(v)

    def choice_label(self, value: Any) -> str:
        if self.choices is not None and self.choice_labels is not None:
            for c, lab in zip(self.choices, self.choice_labels):
                if c == value:
                    return str(lab)
        return str(value)


def param_map(params: Iterable[Param]) -> dict[str, Param]:
    out: dict[str, Param] = {}
    for p in params:
        if p.name in out:
            raise ValueError(f"조정값 이름 중복: {p.name}")
        out[p.name] = p
    return out


def defaults(params: Iterable[Param]) -> dict[str, Any]:
    return {p.name: p.coerce(p.default) for p in params}


def resolve_preset(presets: Mapping[str, Mapping[str, Any]], name: str | None) -> dict[str, Any]:
    """프리셋을 펼친다. 프리셋은 ``"_base": "다른프리셋"`` 으로 다른 프리셋을 물려받을 수 있다."""
    if not name:
        return {}
    if name not in presets:
        raise KeyError(f"프리셋 '{name}' 없음. 가능한 프리셋: {sorted(presets)}")
    seen = set()
    chain = []
    cur: str | None = name
    while cur:
        if cur in seen:
            raise ValueError(f"프리셋 상속 순환: {cur}")
        seen.add(cur)
        p = presets[cur]
        chain.append(p)
        cur = p.get("_base")
    out: dict[str, Any] = {}
    for p in reversed(chain):
        out.update({k: v for k, v in p.items() if not k.startswith("_")})
    return out


def build_config(
    params: Iterable[Param],
    presets: Mapping[str, Mapping[str, Any]] | None = None,
    preset: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """기본값 ← 프리셋 ← 덮어쓰기 순으로 합친 완전한 설정을 만든다."""
    params = list(params)
    pm = param_map(params)
    cfg = defaults(params)
    layers = [resolve_preset(presets or {}, preset), dict(overrides or {})]
    for layer in layers:
        for k, v in layer.items():
            if k not in pm:
                if strict:
                    raise KeyError(f"알 수 없는 조정값: {k}")
                continue
            cfg[k] = pm[k].coerce(v)
    return cfg


def parse_assignments(items: Iterable[str]) -> dict[str, str]:
    """CLI 의 ``--set key=value`` 목록을 딕셔너리로."""
    out = {}
    for it in items or ():
        if "=" not in it:
            raise ValueError(f"key=value 형식이 아니다: {it}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out
