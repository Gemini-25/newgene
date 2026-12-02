"""실험 등록. 문자열 경로로 들고 있다가 쓸 때 import 한다(무거운 의존성은 필요할 때만)."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .experiment import Experiment

EXPERIMENTS: dict[str, str] = {
    "e1hn": "leaps.experiments.e1_hinton_nowlan:HintonNowlan",
    "e1": "leaps.experiments.e1_learning:FoodLearning",
    "e2": "leaps.experiments.e2_multicell:Multicell",
    "e3": "leaps.experiments.e3_embryo:Embryo",
    "e4": "leaps.experiments.e4_language:Language",
    "fa": "leaps.fusion.fa_multicell_embryo:MulticellEmbryo",
    "fb": "leaps.fusion.fb_learning_language:LearningLanguage",
    "demo": "leaps.experiments.demo:Demo",
}

# 화면 목록 순서와 묶음
GROUPS: list[tuple[str, list[str]]] = [
    ("실험", ["e1hn", "e1", "e2", "e3", "e4"]),
    ("합체", ["fa", "fb"]),
    ("기타", ["demo"]),
]


def register(exp_id: str, path: str) -> None:
    EXPERIMENTS[exp_id] = path


def get_experiment(exp_id: str) -> "type[Experiment]":
    if exp_id not in EXPERIMENTS:
        raise KeyError(f"알 수 없는 실험 '{exp_id}'. 가능한 실험: {', '.join(EXPERIMENTS)}")
    mod, _, cls = EXPERIMENTS[exp_id].partition(":")
    return getattr(importlib.import_module(mod), cls)


def available(include_demo: bool = True) -> list[str]:
    """import 가 되는 실험 id 목록."""
    out = []
    for k in EXPERIMENTS:
        if k == "demo" and not include_demo:
            continue
        try:
            get_experiment(k)
            out.append(k)
        except Exception:
            continue
    return out
