"""연산 장치 선택. NumPy 가 기본이고, 배아·대규모 개체는 PyTorch(+CUDA)를 쓴다.

GPU 가 없으면 CPU 로 자동 전환한다. PyTorch 가 아예 없으면 NumPy 로 돈다.
환경 변수 ``LEAPS_BACKEND`` 로 강제할 수 있다: ``numpy`` | ``torch`` (CPU) | ``cuda`` | ``auto``.

torch 는 import 가 느리므로, 필요한 실험만 ``get_backend()`` 를 부른다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class Backend:
    name: str            # "cuda" | "torch-cpu" | "numpy"
    torch: Any = None    # torch 모듈 (numpy 백엔드면 None)
    device: Any = None   # torch.device

    @property
    def is_torch(self) -> bool:
        return self.torch is not None

    @property
    def gpu(self) -> bool:
        return self.name == "cuda"

    def describe(self) -> str:
        return {"cuda": "GPU (CUDA)", "torch-cpu": "CPU (PyTorch)", "numpy": "CPU (NumPy)"}[self.name]

    # --- 배열 변환 도우미 ---
    def asarray(self, x, dtype=None):
        if self.torch is None:
            import numpy as np

            return np.asarray(x, dtype=dtype or np.float32)
        t = self.torch
        if isinstance(x, t.Tensor):
            return x.to(self.device, dtype=dtype or t.float32)
        return t.as_tensor(x, dtype=dtype or t.float32, device=self.device)

    def to_numpy(self, x):
        if self.torch is not None and isinstance(x, self.torch.Tensor):
            return x.detach().cpu().numpy()
        import numpy as np

        return np.asarray(x)


NUMPY = Backend("numpy")


@lru_cache(maxsize=8)
def get_backend(prefer: str | None = None) -> Backend:
    """``prefer``: None/'auto' → CUDA > numpy(CPU)… 단, torch 가 있으면 CPU 에서도 torch 를 쓴다."""
    prefer = (prefer or os.environ.get("LEAPS_BACKEND") or "auto").lower()
    if prefer == "numpy":
        return NUMPY
    try:
        import torch  # noqa: F401
    except Exception:
        return NUMPY
    import torch

    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return Backend("cuda", torch, torch.device("cuda"))
    return Backend("torch-cpu", torch, torch.device("cpu"))
