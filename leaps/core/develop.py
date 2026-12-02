"""발생 엔진: 세포 격자에서 모든 세포가 같은 작은 신경망을 돌린다 (신경 세포 자동자, NCA).

상태 ``state[B, C, H, W]`` — B 개체(배아)를 한 번에 키운다(배치 실행).
채널 규약 (C = n_channels):
    0        : 생존(alive) — 0.1 이 넘으면 살아 있는 세포
    1..3     : 보이는 색 (RGB, -1..1)
    4..C-1   : 신호 물질

한 스텝:
    1) 인식: 채널마다 [자기값, 소벨x, 소벨y, 이웃평균] → 4C 특징 (신호 물질 기울기 포함)
    2) 규칙: 특징 + 편향 → 은닉(ReLU) → C (상태 변화량). 개체마다 가중치가 다르다(유전자).
    3) 갱신: 살아 있는 세포와 그 이웃만 바뀐다. 빈 이웃 칸의 생존 채널이 오르면 그 칸에 세포가 생긴다(분열).

경계는 0 으로 막혀 있다(토러스가 아님 — 배아가 반대편으로 넘어가지 않게).
NumPy 와 PyTorch(GPU/CPU) 두 경로가 같은 결과를 낸다(부동소수점 오차 범위).

빠르게 돌리는 방법 (결과는 위 정의와 같다)
    - PyTorch: 인식 커널(고정 3×3 네 개)을 개체별 W1 에 미리 접어 넣어 '개체별 3×3 합성곱'으로 만들고,
      배치 전체를 groups=B 그룹 합성곱 한 번으로 돌린다(특징 텐서를 만들지 않음). CPU 에서는 channels_last
      메모리 배치를 쓴다(4코어 CPU 에서 원래 방식보다 약 4배 빠름). GPU 에서는 같은 코드가 CUDA 로 돈다.
    - NumPy: 상태를 [B, H, W, C](채널 마지막)로 들고, 분리 가능한 소벨/상자 필터로 특징을 만들고,
      개체 몇 개씩 묶어(캐시에 들어가게) 처리한다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .backend import NUMPY, Backend
from .genome import Segment

ALIVE = 0
RGB = slice(1, 4)
ALIVE_THRESHOLD = 0.1
NUMPY_CHUNK = 4  # NumPy 경로에서 한 번에 처리할 개체 수 (캐시 크기에 맞춘 성능 상수, 결과와 무관)


PARALLEL_WORK = 1_000_000  # 배치×칸×은닉 이 이보다 작으면 CPU 스레드 1개 (스레드 동기화 비용이 더 크다)


def cpu_threads(work: int | None = None) -> int:
    """CPU 경로의 스레드 수. 환경 변수 ``LEAPS_THREADS`` 가 있으면 그 값, 없으면 코어 수의 절반
    (단, 일감 ``work`` 가 ``PARALLEL_WORK`` 보다 작으면 1).

    OpenMP/BLAS 스레드를 코어 수만큼 쓰면 화면(다른 프로세스)이나 다른 작업과 CPU 를 나눌 때 스레드끼리 기다리느라
    수십 배 느려질 수 있다(측정, 4코어에 부하가 있을 때: 40×40 배아 65개 4스레드 23초 vs 2스레드 0.8초,
    16×16 배아 13개 2스레드 0.57초 vs 1스레드 0.08초). 결과(수치)는 스레드 수와 무관하다.
    """
    env = os.environ.get("LEAPS_THREADS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    if work is not None and work < PARALLEL_WORK:
        return 1
    return max(1, (os.cpu_count() or 2) // 2)


_BLAS = {"fn": None, "searched": False, "n": None}


def limit_numpy_blas_threads(n: int | None = None) -> bool:
    """NumPy 에 딸린 OpenBLAS 의 스레드 수를 ``n``(기본 cpu_threads())으로 맞춘다 (가능할 때만, 실패해도 무해).

    NumPy 경로의 행렬곱이 OpenBLAS 스레드를 코어 수만큼 쓰면 부하가 있을 때 크게 느려진다(측정: 1.0초 → 3.1초).
    threadpoolctl 없이 ctypes 로 OpenBLAS 의 set_num_threads 를 부른다. 결과(수치)는 스레드 수와 무관하다.
    """
    n = int(n or cpu_threads())
    if not _BLAS["searched"]:
        _BLAS["searched"] = True
        try:
            import ctypes
            import glob

            base = os.path.dirname(np.__file__)
            cands = glob.glob(os.path.join(base, os.pardir, "numpy.libs", "*openblas*")) + \
                glob.glob(os.path.join(base, ".libs", "*openblas*"))
            for path in cands:
                lib = ctypes.CDLL(path)
                for name in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                             "openblas_set_num_threads64_", "openblas_set_num_threads"):
                    fn = getattr(lib, name, None)
                    if fn is not None:
                        _BLAS["fn"] = fn
                        break
                if _BLAS["fn"] is not None:
                    break
        except Exception:  # noqa: BLE001 — 성능 조정일 뿐이다
            _BLAS["fn"] = None
    if _BLAS["fn"] is None:
        return False
    if _BLAS["n"] != n:
        try:
            import ctypes

            _BLAS["fn"](ctypes.c_int(n))
            _BLAS["n"] = n
        except Exception:  # noqa: BLE001
            return False
    return True


@dataclass(frozen=True)
class NCASpec:
    height: int = 40
    width: int = 40
    n_channels: int = 12
    hidden: int = 16
    update_scale: float = 0.1     # 변화량 배율
    fire_rate: float = 1.0        # 1 이면 결정적, <1 이면 칸마다 확률적으로 갱신

    @property
    def n_signals(self) -> int:
        return self.n_channels - 4

    @property
    def n_features(self) -> int:
        return 4 * self.n_channels

    @property
    def shapes(self) -> list[tuple[str, tuple[int, int]]]:
        return [("W1", (self.n_features + 1, self.hidden)), ("W2", (self.hidden, self.n_channels))]

    @property
    def n_weights(self) -> int:
        return sum(r * c for _, (r, c) in self.shapes)

    def weight_segment(self, name: str = "nca_w", std: float = 0.1, mut: float = 1.0) -> Segment:
        return Segment(name, self.n_weights, init="normal", a=0.0, b=std, lo=-5.0, hi=5.0, mut=mut,
                       label="발생 규칙 가중치")


# 인식 커널 (자기, 소벨x, 소벨y, 이웃평균). conv2d(교차상관) 기준, numpy 경로와 같은 정의.
_KERNELS = np.array([
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
], dtype=np.float32) * np.array([1.0, 0.125, 0.125, 0.125], dtype=np.float32)[:, None, None]


class NCAEngine:
    def __init__(self, spec: NCASpec, backend: Backend | None = None):
        self.spec = spec
        self.backend = backend or NUMPY
        self._t_kernels = None
        self._np_bufs: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ 공용
    def seed_state(self, batch: int, seed_pos: tuple[int, int] | None = None, rgb=(0.0, 0.0, 0.0)) -> np.ndarray:
        """세포 하나(가운데)만 살아 있는 초기 상태. numpy [B, C, H, W]."""
        s = self.spec
        st = np.zeros((batch, s.n_channels, s.height, s.width), dtype=np.float32)
        x, y = seed_pos if seed_pos is not None else (s.width // 2, s.height // 2)
        st[:, ALIVE, y, x] = 1.0
        st[:, RGB, y, x] = np.asarray(rgb, dtype=np.float32)[None, :]
        if s.n_signals > 0:
            st[:, 4, y, x] = 1.0  # 첫 신호 채널에 '원점' 표시
        return st

    def split_weights(self, weights: np.ndarray):
        s = self.spec
        out, i = [], 0
        for _, (r, c) in s.shapes:
            out.append(weights[:, i:i + r * c].reshape(-1, r, c))
            i += r * c
        return out

    def grow(
        self,
        weights: np.ndarray,
        steps: int,
        state: np.ndarray | None = None,
        capture: tuple[int, ...] = (),
        record_every: int = 0,
        damage_at: int | None = None,
        damage_masks: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """배아 B 개를 ``steps`` 스텝 키운다.

        weights [B, n_weights] (numpy). 반환 딕셔너리 (모두 numpy):
            "final"   : [B, C, H, W]
            "capture" : {t: [B, C, H, W]}   — capture 에 적은 스텝 직후 상태
            "history" : [[B, C, H, W] ...]  — record_every 마다 (애니메이션용, 0 스텝 포함)
        ``damage_at`` 스텝 직후 ``damage_masks[B, H, W]`` 가 True 인 칸을 지운다(재생 실험).
        ``damage_at=0`` 이면 첫 스텝 전에(받은 상태를) 지운다 — 이미 키운 상태에서 이어 자라게 할 때.
        ``fire_rate < 1`` 이면 ``rng`` 로 칸마다 갱신 여부를 뽑는다(rng 가 없으면 결정적으로 모두 갱신).
        """
        weights = np.asarray(weights, dtype=np.float32)
        B = weights.shape[0]
        if state is None:
            state = self.seed_state(B)
        state = np.ascontiguousarray(state, dtype=np.float32)   # 음수 stride·비연속 입력 정규화 (torch 경로 안전)
        if state.shape[0] != B:
            raise ValueError(f"상태 배치 {state.shape[0]} != 가중치 배치 {B}")
        capture = tuple(int(t) for t in capture)
        dmask = None
        if damage_at is not None and damage_masks is not None:
            dmask = np.asarray(damage_masks, dtype=bool)
            if dmask.shape != (B, self.spec.height, self.spec.width):
                raise ValueError(f"damage_masks 모양 {dmask.shape} != {(B, self.spec.height, self.spec.width)}")
        if self.backend.is_torch:
            return self._grow_torch(weights, int(steps), state, capture, record_every, damage_at, dmask, rng)
        return self._grow_numpy(weights, int(steps), state, capture, record_every, damage_at, dmask, rng)

    def _fire(self, rng, B: int):
        if self.spec.fire_rate < 1.0 and rng is not None:
            return (rng.random((B, self.spec.height, self.spec.width)) < self.spec.fire_rate).astype(np.float32)
        return None

    # ------------------------------------------------------------------ NumPy
    def _perceive_np(self, x: np.ndarray) -> np.ndarray:
        """[B, C, H, W] → [B, 4C, H, W] (참고용·들여다보기용 단순 구현)."""
        H, W = x.shape[2], x.shape[3]
        p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))

        def r(dy, dx):
            return p[:, :, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]

        sx = (r(-1, 1) + 2 * r(0, 1) + r(1, 1) - r(-1, -1) - 2 * r(0, -1) - r(1, -1)) * 0.125
        sy = (r(1, -1) + 2 * r(1, 0) + r(1, 1) - r(-1, -1) - 2 * r(-1, 0) - r(-1, 1)) * 0.125
        nb = (r(-1, -1) + r(-1, 0) + r(-1, 1) + r(0, -1) + r(0, 1) + r(1, -1) + r(1, 0) + r(1, 1)) * 0.125
        return np.concatenate([x, sx, sy, nb], axis=1)

    @staticmethod
    def _maxpool_np(a: np.ndarray) -> np.ndarray:
        H, W = a.shape[-2], a.shape[-1]
        p = np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
        m = a.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    np.maximum(m, p[:, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W], out=m)
        return m

    @staticmethod
    def _living_cl(alive: np.ndarray) -> np.ndarray:
        """[B, H, W] 생존값 → 3×3 안에 산 세포가 하나라도 있으면 True (= maxpool > 문턱)."""
        m = alive > ALIVE_THRESHOLD
        p = np.pad(m, ((0, 0), (1, 1), (1, 1)))
        r = p[:, :, :-2] | p[:, :, 1:-1] | p[:, :, 2:]
        return r[:, :-2] | r[:, 1:-1] | r[:, 2:]

    def _np_buf(self, n: int, H: int, W: int, C: int) -> np.ndarray:
        buf = self._np_bufs.get(n)
        if buf is None or buf.shape != (n, H, W, 4 * C):
            buf = self._np_bufs[n] = np.empty((n, H, W, 4 * C), dtype=np.float32)
        return buf

    def _step_cl(self, x: np.ndarray, W1a: np.ndarray, b1: np.ndarray, W2s: np.ndarray,
                 fire: np.ndarray | None) -> np.ndarray:
        """채널 마지막 [b, H, W, C] 한 스텝. W1a [b, 4C, h], b1 [b, 1, h], W2s [b, h, C] (update_scale 곱함)."""
        b, H, W, C = x.shape
        pre = self._living_cl(x[..., ALIVE])
        p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        f = self._np_buf(b, H, W, C)
        f[..., :C] = x
        v = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]                 # 세로 [1,2,1] → [b, H, W+2, C]
        np.subtract(v[:, :, 2:], v[:, :, :-2], out=f[..., C:2 * C])
        rs = p[:, :, :-2] + p[:, :, 1:-1] + p[:, :, 2:]           # 가로 [1,1,1] → [b, H+2, W, C]
        u = rs + p[:, :, 1:-1]                                     # 가로 [1,2,1]
        np.subtract(u[:, 2:], u[:, :-2], out=f[..., 2 * C:3 * C])
        np.subtract(rs[:, :-2] + rs[:, 1:-1] + rs[:, 2:], x, out=f[..., 3 * C:])
        f[..., C:] *= np.float32(0.125)
        h = np.matmul(f.reshape(b, H * W, 4 * C), W1a)
        h += b1
        np.maximum(h, 0.0, out=h)
        d = np.matmul(h, W2s).reshape(b, H, W, C)
        if fire is not None:
            d *= fire[..., None]
        x = x + d * pre[..., None]
        post = self._living_cl(x[..., ALIVE])
        x *= (pre & post)[..., None]
        np.clip(x, -1.0, 1.0, out=x)
        np.maximum(x[..., ALIVE], 0.0, out=x[..., ALIVE])
        return x

    def _prep_np(self, W1: np.ndarray, W2: np.ndarray):
        F = self.spec.n_features
        W1a = np.ascontiguousarray(W1[:, :F], dtype=np.float32)
        b1 = np.ascontiguousarray(W1[:, F][:, None, :], dtype=np.float32)
        W2s = np.ascontiguousarray(W2 * np.float32(self.spec.update_scale), dtype=np.float32)
        return W1a, b1, W2s

    def _step_all_cl(self, x: np.ndarray, prep, fire) -> np.ndarray:
        W1a, b1, W2s = prep
        B = x.shape[0]
        out = np.empty_like(x)
        for i in range(0, B, NUMPY_CHUNK):
            sl = slice(i, i + NUMPY_CHUNK)
            out[sl] = self._step_cl(x[sl].copy(), W1a[sl], b1[sl], W2s[sl], None if fire is None else fire[sl])
        return out

    def step_numpy(self, x: np.ndarray, W1: np.ndarray, W2: np.ndarray, fire: np.ndarray | None = None) -> np.ndarray:
        """한 스텝 (NumPy). x [B, C, H, W] → [B, C, H, W]."""
        xc = np.ascontiguousarray(np.asarray(x, dtype=np.float32).transpose(0, 2, 3, 1))
        xc = self._step_all_cl(xc, self._prep_np(W1, W2), fire)
        return np.ascontiguousarray(xc.transpose(0, 3, 1, 2))

    def _grow_numpy(self, weights, steps, state, capture, record_every, damage_at, dmask, rng):
        s = self.spec
        limit_numpy_blas_threads(cpu_threads(weights.shape[0] * s.height * s.width * s.hidden))
        prep = self._prep_np(*self.split_weights(weights))
        x = state.transpose(0, 2, 3, 1).copy()                      # [B, H, W, C] 새 C-연속 복사본 (호출자 배열 보호)

        def nchw(a):
            return np.ascontiguousarray(a.transpose(0, 3, 1, 2))

        if dmask is not None and damage_at == 0:
            x *= (~dmask)[..., None]
        out = {"capture": {}, "history": []}
        if record_every:
            out["history"].append(nchw(x))
        for t in range(1, steps + 1):
            x = self._step_all_cl(x, prep, self._fire(rng, x.shape[0]))
            if dmask is not None and t == damage_at:
                x *= (~dmask)[..., None]
            if t in capture:
                out["capture"][t] = nchw(x)
            if record_every and t % record_every == 0:
                out["history"].append(nchw(x))
        out["final"] = nchw(x)
        return out

    # ------------------------------------------------------------------ PyTorch
    def _kernels(self):
        """인식 커널 [4, 3, 3] (torch, 장치 위)."""
        if self._t_kernels is None:
            torch = self.backend.torch
            self._t_kernels = torch.as_tensor(_KERNELS, device=self.backend.device)
        return self._t_kernels

    def _fold_torch(self, W1, W2):
        """W1 [B, 4C+1, h], W2 [B, h, C] (torch) → 그룹 합성곱 가중치.

        K[b, j, c] = Σ_k W1[b, k·C + c, j] · 커널_k  (인식 + 첫 층을 3×3 합성곱 하나로 접는다)
        """
        torch = self.backend.torch
        s = self.spec
        C, h = s.n_channels, s.hidden
        B = W1.shape[0]
        Kf = torch.einsum("bkcj,kyx->bjcyx", W1[:, :4 * C].reshape(B, 4, C, h), self._kernels())
        Kf = Kf.reshape(B * h, C, 3, 3).contiguous()
        b1 = W1[:, 4 * C].reshape(B * h).contiguous()
        W2c = (W2.transpose(1, 2) * s.update_scale).reshape(B * C, h, 1, 1).contiguous()
        return Kf, b1, W2c

    def _living_t(self, a):
        """[1, B, H, W] 생존값 → 3×3 안에 산 세포가 있으면 True."""
        torch = self.backend.torch
        m = (a > ALIVE_THRESHOLD).to(a.dtype)
        p = torch.nn.functional.pad(m, (1, 1, 1, 1))
        r = torch.maximum(torch.maximum(p[..., :-2], p[..., 1:-1]), p[..., 2:])
        r = torch.maximum(torch.maximum(r[..., :-2, :], r[..., 1:-1, :]), r[..., 2:, :])
        return r > 0.5

    def _step_t(self, xs, P, B: int, fire=None):
        """xs [1, B·C, H, W] (CPU 는 channels_last) 한 스텝. 제자리에서 바꾼 xs 를 돌려준다."""
        torch = self.backend.torch
        F = torch.nn.functional
        s = self.spec
        C, H, W = s.n_channels, s.height, s.width
        Kf, b1, W2c = P
        x5 = xs.view(1, B, C, H, W)
        pre = self._living_t(x5[:, :, ALIVE])[:, :, None]           # [1, B, 1, H, W]
        z = torch.relu_(F.conv2d(xs, Kf, b1, padding=1, groups=B))
        d5 = F.conv2d(z, W2c, groups=B).view(1, B, C, H, W)
        if fire is not None:
            d5 = d5 * fire[None, :, None]
        x5.addcmul_(d5, pre.to(xs.dtype))
        post = self._living_t(x5[:, :, ALIVE])[:, :, None]
        x5.mul_(pre & post)
        x5.clamp_(-1.0, 1.0)
        x5[:, :, ALIVE].clamp_(min=0.0)
        return xs

    def _to_xs(self, x):
        """[B, C, H, W] torch → 작업용 [1, B·C, H, W] (복사본)."""
        torch = self.backend.torch
        B, C, H, W = x.shape
        xs = x.reshape(1, B * C, H, W)
        if not self.backend.gpu:
            return xs.contiguous(memory_format=torch.channels_last).clone(memory_format=torch.channels_last)
        return xs.contiguous().clone()

    def step_torch(self, x, W1, W2, fire=None):
        """한 스텝 (PyTorch). x [B, C, H, W] 텐서, W1 [B, 4C+1, h], W2 [B, h, C] → [B, C, H, W]."""
        B = x.shape[0]
        xs = self._step_t(self._to_xs(x), self._fold_torch(W1, W2), B, fire)
        return xs.view(1, B, *x.shape[1:])[0].contiguous()

    def _grow_torch(self, weights, steps, state, capture, record_every, damage_at, dmask, rng):
        torch = self.backend.torch
        dev = self.backend.device
        s = self.spec
        B = weights.shape[0]
        C, H, W = s.n_channels, s.height, s.width
        W1n, W2n = self.split_weights(weights)
        if not self.backend.gpu:
            nt = cpu_threads(B * H * W * s.hidden)
            if torch.get_num_threads() != nt:
                torch.set_num_threads(nt)   # 프로세스 전체 설정 (이 프로세스에서 torch 는 발생 엔진만 쓴다)
        with torch.no_grad():
            W1 = torch.as_tensor(np.ascontiguousarray(W1n), device=dev)
            W2 = torch.as_tensor(np.ascontiguousarray(W2n), device=dev)
            P = self._fold_torch(W1, W2)
            xs = self._to_xs(torch.as_tensor(state, device=dev))
            dm = None
            if dmask is not None:
                dm = torch.as_tensor(~dmask, device=dev).to(torch.float32)[None, :, None]  # [1, B, 1, H, W]

            def snap():
                return xs.view(1, B, C, H, W)[0].contiguous().cpu().numpy()

            if dm is not None and damage_at == 0:
                xs.view(1, B, C, H, W).mul_(dm)
            out = {"capture": {}, "history": []}
            if record_every:
                out["history"].append(snap())
            for t in range(1, steps + 1):
                fn = self._fire(rng, B)
                fire = None if fn is None else torch.as_tensor(fn, device=dev)
                xs = self._step_t(xs, P, B, fire)
                if dm is not None and t == damage_at:
                    xs.view(1, B, C, H, W).mul_(dm)
                if t in capture:
                    out["capture"][t] = snap()
                if record_every and t % record_every == 0:
                    out["history"].append(snap())
            out["final"] = snap()
        return out


# ---------------------------------------------------------------------- 들여다보기 도우미
def cell_activations(spec: NCASpec, weights: np.ndarray, state: np.ndarray, x: int, y: int) -> dict[str, np.ndarray]:
    """한 세포에서 규칙 신경망이 하는 일 (numpy, 한 배아).

    weights [n_weights], state [C, H, W] → {"features": [4, C] (자기·소벨x·소벨y·이웃),
    "hidden": [hidden] (ReLU 은닉 활성), "delta": [C] (이번 스텝 상태 변화량, update_scale 곱함)}
    """
    w = np.asarray(weights, dtype=np.float32).reshape(1, -1)
    W1, W2 = NCAEngine(spec).split_weights(w)
    f = NCAEngine(spec)._perceive_np(np.asarray(state, dtype=np.float32)[None])[0][:, int(y), int(x)]  # [4C]
    h = np.maximum(f @ W1[0, :-1] + W1[0, -1], 0.0)
    d = (h @ W2[0]) * np.float32(spec.update_scale)
    return {"features": f.reshape(4, spec.n_channels), "hidden": h.astype(np.float32), "delta": d.astype(np.float32)}


# ---------------------------------------------------------------------- 세포 종류 (합체 A 용)
# 보이는 색 채널(RGB, -1..1)의 기준 색. 세포 종류 = 가장 가까운 기준 색.
PALETTE: dict[str, tuple[float, float, float]] = {
    "white": (1.0, 1.0, 1.0),
    "red": (1.0, -1.0, -1.0),
    "blue": (-1.0, -1.0, 1.0),
    "green": (-1.0, 1.0, -1.0),
    "yellow": (1.0, 1.0, -1.0),
    "cyan": (-1.0, 1.0, 1.0),
    "magenta": (1.0, -1.0, 1.0),
}
PALETTE_LABELS: dict[str, str] = {
    "white": "흰색", "red": "빨강", "blue": "파랑", "green": "초록",
    "yellow": "노랑", "cyan": "청록", "magenta": "자홍",
}


def _palette_array(palette) -> np.ndarray:
    if palette is None:
        palette = PALETTE
    if isinstance(palette, dict):
        palette = list(palette.values())
    return np.asarray(palette, dtype=np.float32).reshape(-1, 3)


def classify_cells(state: np.ndarray, palette=None) -> np.ndarray:
    """세포 종류 지도. state [.., C, H, W] → [.., H, W] int: -1 = 빈 칸, k = 가장 가까운 기준 색 번호.

    ``palette`` 는 {이름: (r, g, b)} 또는 [(r, g, b), ...] (-1..1). 없으면 ``PALETTE`` 순서.
    합체 A: 예를 들어 기준 색을 [생식 세포 색, 체세포 색] 두 개로 주면 0 = 생식, 1 = 체세포.
    """
    state = np.asarray(state)
    pal = _palette_array(palette)                                     # [K, 3]
    rgb = np.moveaxis(state[..., RGB, :, :], -3, -1)                  # [.., H, W, 3]
    d = ((rgb[..., None, :] - pal) ** 2).sum(-1)                      # [.., H, W, K]
    kind = np.argmin(d, axis=-1).astype(np.int64)
    kind[~alive_mask(state)] = -1
    return kind


def cell_type_counts(state: np.ndarray, palette=None) -> np.ndarray:
    """세포 종류별 세포 수. state [.., C, H, W] → [.., K] int."""
    pal = _palette_array(palette)
    kind = classify_cells(state, pal)
    return np.stack([(kind == k).sum(axis=(-2, -1)) for k in range(len(pal))], axis=-1)


def channel_cell_types(state: np.ndarray, channel: int, threshold: float = 0.0) -> np.ndarray:
    """채널 하나로 세포 두 종류 나누기. state [.., C, H, W] → [.., H, W] int:
    0 = 빈 칸, 1 = 살아 있고 채널값 ≤ threshold (예: 체세포), 2 = 살아 있고 채널값 > threshold (예: 생식 세포).
    """
    state = np.asarray(state)
    alive = alive_mask(state)
    hi = state[..., int(channel), :, :] > threshold
    return np.where(alive, np.where(hi, 2, 1), 0).astype(np.int64)


# ---------------------------------------------------------------------- 보기 도우미
def state_to_rgb(state: np.ndarray, background=(16, 16, 20)) -> np.ndarray:
    """한 배아 상태 [C, H, W] → 이미지 [H, W, 3] uint8. 죽은 칸은 배경색."""
    alive = state[ALIVE] > ALIVE_THRESHOLD
    rgb = ((np.clip(state[RGB], -1, 1) + 1.0) * 127.5).transpose(1, 2, 0)
    img = np.empty(rgb.shape, dtype=np.uint8)
    img[...] = np.asarray(background, dtype=np.uint8)
    img[alive] = rgb[alive].astype(np.uint8)
    return img


def alive_mask(state: np.ndarray) -> np.ndarray:
    """[.., C, H, W] → [.., H, W] bool"""
    return state[..., ALIVE, :, :] > ALIVE_THRESHOLD
