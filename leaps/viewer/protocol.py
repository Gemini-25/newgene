"""화면(GUI 프로세스) ↔ 시뮬레이션 워커 사이의 메시지 형식. Qt·torch 를 import 하지 않는다.

명령 (화면 → 워커): ``(이름, {인자}, 순번)`` 튜플을 명령 큐에 넣는다.

    play / pause / step{n} / speed{mult}            재생·일시정지·한 스텝·속도 (mult 0 = 최대)
    ff                                              다음 알림 사건까지 빨리 감기
    set_param{name, value}                          live 조정값
    intervene{tool, x, y, radius, value}            직접 개입
    inspect{x, y} / select{id} / follow{on}         들여다보기·선택·따라가기
    seek{step} / switch_branch{id}                  되감기·분기 전환
    restart{overrides, seed, preset}                재시작 (overrides 는 지금 설정 위에)
    preset{name, overrides, seed}                   프리셋으로 재시작 (내 프리셋: name="" + overrides)
    load{exp_id, preset, seed, overrides}           실험 바꾸기
    quit

결과 (워커 → 화면): 피클된 ``dict`` 바이트. 종류는 둘뿐이다.

    {"type": "frame", ...}   최신 상태. 큐가 차면 버려진다(최신 것만). 버려져도 잃는 것이 없도록
                             지표·사건은 '화면이 이미 가진 것' 기준의 차이로 보내고, 알림(notes)은
                             실제로 전달될 때까지 다음 프레임에 계속 실린다.
    {"type": "fatal", "traceback": str}   워커가 죽었다.

프레임 필드: ack(처리한 마지막 명령 순번. 재기동한 워커는 SimClient 가 그때까지 쓴 순번에서 이어 센다), step, generation, head, branch, past, mode, speed, sps,
    image?(새 화면), series?({"reset": bool, "data": {키: (유지할 행 수, steps, gens, values)}}),
    events?((유지할 개수, [사건 dict ...])), panels?(panel_data), config?, status?(분기·메모리·연산 장치),
    selection?(선택한 개체의 최신 들여다보기), notes?([알림 dict ...]).
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

# 속도 배수 (0 = 최대)
SPEEDS: tuple[int, ...] = (1, 2, 4, 8, 16, 0)


def speed_label(mult: int) -> str:
    return "최대" if mult == 0 else f"{mult}배속"


# 큐 크기: 프레임이 이만큼 밀리면 새 프레임은 버린다
FRAME_QUEUE_SIZE = 3

INSPECT_TOOL = "inspect"  # 도구 팔레트의 '들여다보기'


# ---------------------------------------------------------------------- 값 변환
def _is_torch(obj: Any) -> bool:
    return type(obj).__module__.split(".")[0] == "torch" and hasattr(obj, "detach")


def sanitize(obj: Any, depth: int = 0) -> Any:
    """화면 프로세스로 보낼 수 있게 바꾼다: torch 텐서 → numpy, numpy 스칼라 → 파이썬 수, 모르는 객체 → 문자열.

    (화면 프로세스가 torch 를 import 하지 않도록, 그리고 실험 내부 객체가 끌려가지 않도록.)
    """
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return [sanitize(x, depth + 1) for x in obj.tolist()]
        return np.array(obj, copy=True)
    if isinstance(obj, np.generic):
        return obj.item()
    if _is_torch(obj):
        try:
            return np.array(obj.detach().cpu().numpy(), copy=True)
        except Exception:  # noqa: BLE001
            return str(obj)
    if depth > 8:
        return str(obj)
    if isinstance(obj, dict):
        return {(k if isinstance(k, (str, int, float, tuple)) else str(k)): sanitize(v, depth + 1)
                for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(sanitize(x, depth + 1) for x in obj)
    if isinstance(obj, (list, set, frozenset)):
        return [sanitize(x, depth + 1) for x in obj]
    return str(obj)


def to_rgb_u8(img: Any) -> np.ndarray:
    """render() 결과를 [H, W, 3] uint8 연속 배열(복사본)로. 계약 위반(회색조·RGBA·실수)도 너그럽게 받는다."""
    if _is_torch(img):
        img = img.detach().cpu().numpy()
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.ndim == 3 and a.shape[2] >= 4:
        a = a[:, :, :3]
    if a.ndim != 3:
        raise ValueError(f"render() 는 [H, W, 3] 이어야 한다 (받음 {a.shape})")
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            hi = float(np.nanmax(a)) if a.size else 1.0
            scale = 255.0 if hi <= 1.0 + 1e-6 else 1.0
            a = np.clip(np.nan_to_num(a) * scale, 0, 255).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)
    return np.array(a, dtype=np.uint8, order="C", copy=True)


def event_dict(e: Any) -> dict:
    """core.events.Event → 화면용 dict."""
    data = getattr(e, "data", None) or {}
    pos = getattr(e, "pos", None)
    return {
        "kind": str(e.kind),
        "message": str(e.message),
        "step": int(e.step),
        "generation": int(e.generation),
        "notify": bool(e.notify),
        "pos": (int(pos[0]), int(pos[1])) if pos is not None else None,
        "branch": int(getattr(e, "branch", 0)),
        "intervention": e.kind == "intervention",
        "tool": data.get("tool"),
        "param": data.get("param"),
    }


def plain_id(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (int, str, float)) or v is None:
        return v
    if isinstance(v, (tuple, list)):
        return tuple(plain_id(x) for x in v)
    return str(v)


def inspection_dict(insp: Any) -> dict | None:
    """core.experiment.Inspection → 화면용 dict (배열은 numpy 1D/이미지)."""
    if insp is None:
        return None
    genome = {}
    for k, v in (insp.genome or {}).items():
        a = sanitize(v)
        genome[str(k)] = np.asarray(a, dtype=np.float64).ravel() if not isinstance(a, str) else np.zeros(0)
    brain = {}
    for k, v in (insp.brain or {}).items():
        a = sanitize(v)
        brain[str(k)] = np.asarray(a, dtype=np.float64).ravel() if not isinstance(a, str) else np.zeros(0)
    img = None
    if insp.image is not None:
        try:
            img = to_rgb_u8(insp.image)
        except Exception:  # noqa: BLE001
            img = None
    pos = insp.pos
    return {
        "id": plain_id(insp.id),
        "title": str(insp.title),
        "pos": (int(pos[0]), int(pos[1])) if pos is not None else None,
        "age": None if insp.age is None else float(insp.age),
        "energy": None if insp.energy is None else float(insp.energy),
        "genome": genome,
        "brain": brain,
        "lineage": [plain_id(x) for x in (insp.lineage or [])],
        "info": {str(k): _info_value(v) for k, v in (insp.info or {}).items()},
        "image": img,
    }


def _info_value(v: Any) -> Any:
    v = sanitize(v)
    if isinstance(v, np.ndarray):
        if v.size <= 8:
            return np.array2string(v, precision=3, separator=", ")
        return f"배열 {tuple(v.shape)}"
    if isinstance(v, (list, tuple)) and len(v) > 12:
        return f"목록 ({len(v)}개)"
    return v


def class_info(cls: Any) -> dict:
    """실험 클래스 선언을 화면으로 보낼 정보로. (화면 프로세스는 실험 모듈을 import 하지 않는다.)"""
    from leaps.core.experiment import MUTATION_PARAM

    names = [p.name for p in cls.params]
    return {
        "id": cls.id,
        "name": cls.name or cls.id,
        "description": cls.description,
        "kind": cls.kind,
        "base_rate": float(cls.base_rate),
        "snapshot_every": int(cls.snapshot_every),
        "params": [dataclasses.replace(p) for p in cls.params],
        "presets": {k: dict(v) for k, v in cls.presets.items()},
        "panels": [dataclasses.replace(p) for p in cls.panels],
        "tools": [(t, cls.tool_label(t)) for t in cls.tools],
        "event_kinds": dict(cls.event_kinds),
        "mutation_param": MUTATION_PARAM if MUTATION_PARAM in names else None,
    }


def pick_default_experiment(available: list[str]) -> str:
    """exp_id 가 없을 때: e1 우선, 없으면 화면 목록(GROUPS) 순서의 첫 실험, 그것도 없으면 demo."""
    from leaps.core.registry import GROUPS

    if "e1" in available:
        return "e1"
    for _, ids in GROUPS:
        for i in ids:
            if i in available and i != "demo":
                return i
    if "demo" in available or not available:
        return "demo"
    return available[0]


def scan_registry() -> dict[str, dict]:
    """등록된 실험마다 불러오기를 시도한다 → {id: {"ok", "name", "error"}}."""
    import traceback

    from leaps.core.registry import EXPERIMENTS, get_experiment

    out = {}
    for k in list(EXPERIMENTS):
        try:
            cls = get_experiment(k)
            out[k] = {"ok": True, "name": cls.name or k, "error": ""}
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exception_only(type(exc), exc)
            out[k] = {"ok": False, "name": k, "error": "".join(tb).strip()}
    return out
