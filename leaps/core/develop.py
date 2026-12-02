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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import NUMPY, Backend
from .genome import Segment

ALIVE = 0
RGB = slice(1, 4)
ALIVE_THRESHOLD = 0.1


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


class NCAEngine:
    def __init__(self, spec: NCASpec, backend: Backend | None = None):
        self.spec = spec
        self.backend = backend or NUMPY
        self._t_kernels = None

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
            "history" : [[B, C, H, W] ...]  — record_every 마다 (애니메이션용)
        ``damage_at`` 스텝 직후 ``damage_masks[B, H, W]`` 가 True 인 칸을 지운다(재생 실험).
        """
        weights = np.asarray(weights, dtype=np.float32)
        B = weights.shape[0]
        if state is None:
            state = self.seed_state(B)
        if self.backend.is_torch:
            return self._grow_torch(weights, steps, state, capture, record_every, damage_at, damage_masks, rng)
        return self._grow_numpy(weights, steps, state, capture, record_every, damage_at, damage_masks, rng)

    # ------------------------------------------------------------------ NumPy
    def _perceive_np(self, x: np.ndarray) -> np.ndarray:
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

    def step_numpy(self, x: np.ndarray, W1: np.ndarray, W2: np.ndarray, fire: np.ndarray | None = None) -> np.ndarray:
        s = self.spec
        B, C, H, Wd = x.shape
        pre = self._maxpool_np(x[:, ALIVE]) > ALIVE_THRESHOLD
        f = self._perceive_np(x).reshape(B, s.n_features, H * Wd).transpose(0, 2, 1)  # [B, HW, F]
        f = np.concatenate([f, np.ones((B, H * Wd, 1), dtype=np.float32)], axis=2)
        h = np.maximum(np.matmul(f, W1), 0.0)
        d = np.matmul(h, W2).transpose(0, 2, 1).reshape(B, C, H, Wd)
        upd = d * np.float32(s.update_scale)
        if fire is not None:
            upd = upd * fire[:, None]
        x = x + upd * pre[:, None]
        post = self._maxpool_np(x[:, ALIVE]) > ALIVE_THRESHOLD
        x = x * (pre & post)[:, None]
        x[:, ALIVE] = np.clip(x[:, ALIVE], 0.0, 1.0)
        x[:, 1:] = np.clip(x[:, 1:], -1.0, 1.0)
        return x.astype(np.float32, copy=False)

    def _grow_numpy(self, weights, steps, state, capture, record_every, damage_at, damage_masks, rng):
        W1, W2 = self.split_weights(weights)
        x = np.array(state, dtype=np.float32, copy=True)
        out = {"capture": {}, "history": []}
        if record_every:
            out["history"].append(x.copy())
        for t in range(1, steps + 1):
            fire = None
            if self.spec.fire_rate < 1.0 and rng is not None:
                fire = (rng.random((x.shape[0], x.shape[2], x.shape[3])) < self.spec.fire_rate).astype(np.float32)
            x = self.step_numpy(x, W1, W2, fire)
            if damage_at is not None and t == damage_at and damage_masks is not None:
                x = x * (~np.asarray(damage_masks, dtype=bool))[:, None]
            if t in capture:
                out["capture"][t] = x.copy()
            if record_every and t % record_every == 0:
                out["history"].append(x.copy())
        out["final"] = x
        return out

    # ------------------------------------------------------------------ PyTorch
    def _kernels(self):
        if self._t_kernels is None:
            torch = self.backend.torch
            C = self.spec.n_channels
            ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
            sobx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) * 0.125
            soby = sobx.T.clone()
            nb = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.float32) * 0.125
            # 출력 채널 순서를 numpy 와 같게: [x(C), sx(C), sy(C), nb(C)]
            k = torch.stack([ident, sobx, soby, nb])            # [4, 3, 3]
            k = k[:, None].repeat(1, C, 1, 1)                     # [4, C, 3, 3]
            k = k.reshape(4 * C, 1, 3, 3)                         # 순서: kernel-major
            self._t_kernels = k.to(self.backend.device)
        return self._t_kernels

    def step_torch(self, x, W1, W2, fire=None):
        torch = self.backend.torch
        F = torch.nn.functional
        s = self.spec
        B, C, H, Wd = x.shape
        pre = F.max_pool2d(x[:, ALIVE:ALIVE + 1], 3, 1, 1) > ALIVE_THRESHOLD
        # 깊이별 합성곱: 입력 채널 c 마다 커널 4개. 그룹 conv 출력 순서는 [c0k0..c0k3, c1k0..] 이므로 재배열
        k = self._kernels()
        kk = k.reshape(4, C, 1, 3, 3).transpose(0, 1).reshape(4 * C, 1, 3, 3)
        f = F.conv2d(x, kk, padding=1, groups=C)                   # [B, C*4, H, W] (c-major)
        f = f.reshape(B, C, 4, H, Wd).transpose(1, 2).reshape(B, 4 * C, H * Wd)  # kernel-major
        f = f.transpose(1, 2)                                       # [B, HW, F]
        f = torch.cat([f, torch.ones(B, H * Wd, 1, device=x.device)], dim=2)
        h = torch.relu(torch.bmm(f, W1))
        d = torch.bmm(h, W2).transpose(1, 2).reshape(B, C, H, Wd)
        upd = d * s.update_scale
        if fire is not None:
            upd = upd * fire[:, None]
        x = x + upd * pre
        post = F.max_pool2d(x[:, ALIVE:ALIVE + 1], 3, 1, 1) > ALIVE_THRESHOLD
        x = x * (pre & post)
        x = torch.cat([x[:, :1].clamp(0.0, 1.0), x[:, 1:].clamp(-1.0, 1.0)], dim=1)
        return x

    def _grow_torch(self, weights, steps, state, capture, record_every, damage_at, damage_masks, rng):
        torch = self.backend.torch
        dev = self.backend.device
        W1n, W2n = self.split_weights(weights)
        W1 = torch.as_tensor(np.ascontiguousarray(W1n), device=dev)
        W2 = torch.as_tensor(np.ascontiguousarray(W2n), device=dev)
        x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=dev)
        dm = None
        if damage_masks is not None:
            dm = torch.as_tensor(~np.asarray(damage_masks, dtype=bool), device=dev)[:, None].float()
        out = {"capture": {}, "history": []}
        if record_every:
            out["history"].append(x.detach().cpu().numpy())
        with torch.no_grad():
            for t in range(1, steps + 1):
                fire = None
                if self.spec.fire_rate < 1.0 and rng is not None:
                    fn = (rng.random((x.shape[0], x.shape[2], x.shape[3])) < self.spec.fire_rate).astype(np.float32)
                    fire = torch.as_tensor(fn, device=dev)
                x = self.step_torch(x, W1, W2, fire)
                if dm is not None and t == damage_at:
                    x = x * dm
                if t in capture:
                    out["capture"][t] = x.detach().cpu().numpy()
                if record_every and t % record_every == 0:
                    out["history"].append(x.detach().cpu().numpy())
        out["final"] = x.detach().cpu().numpy()
        return out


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
