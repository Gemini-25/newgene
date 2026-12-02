"""배치 실행: 시드 여러 개로 돌려 비교하는 검증용 보조 도구 (CLI, 스모크 테스트, 현상 목표 검증)."""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .events import Event


@dataclass
class RunResult:
    exp_id: str
    preset: str | None
    seed: int
    config: dict[str, Any]
    series: dict[str, np.ndarray]          # 지표 → 값
    steps: dict[str, np.ndarray]           # 지표 → 스텝
    generations: dict[str, np.ndarray]     # 지표 → 세대
    events: list[Event] = field(default_factory=list)
    steps_run: int = 0
    generations_run: int = 0
    wall_time: float = 0.0
    error: str | None = None

    def last(self, key: str, default: float = float("nan")) -> float:
        v = self.series.get(key)
        return float(v[-1]) if v is not None and len(v) else default

    def mean_last(self, key: str, frac: float = 0.1, default: float = float("nan")) -> float:
        v = self.series.get(key)
        if v is None or not len(v):
            return default
        k = max(1, int(len(v) * frac))
        return float(np.nanmean(v[-k:]))

    def fired(self, kind: str) -> Event | None:
        for e in self.events:
            if e.kind == kind:
                return e
        return None


def run_once(exp_id: str, preset: str | None = "default", seed: int = 0, overrides: dict | None = None,
             steps: int | None = None, generations: int | None = None, max_seconds: float | None = None,
             out_dir: str | None = None, catch: bool = False) -> RunResult:
    """한 번 돌리고 결과를 돌려준다. steps/generations/max_seconds 가 다 없으면 실험 종류별 기본
    (생태형 1000 스텝, 세대형 20 세대). 없는 프리셋이면 KeyError, 생태형에 generations 를 주면 ValueError."""
    from .runner import Runner

    t0 = time.perf_counter()
    try:
        r = Runner(exp_id, preset=preset, seed=seed, overrides=overrides, record=True,
                   snapshot_every=10 ** 9)  # 배치에서는 타임랩스 저장을 끈다 (없는 프리셋이면 여기서 KeyError)
        if generations is not None and r.cls.kind != "generational":
            raise ValueError(f"'{r.cls.id}' 는 생태형 실험이라 세대가 없다 — steps 로 길이를 정한다")
        if steps is None and generations is None and max_seconds is None:
            if r.cls.kind == "generational":
                generations = 20
            else:
                steps = 1000
        r.run(steps=steps, generations=generations, max_seconds=max_seconds)
        b = r.branch
        res = RunResult(
            exp_id=exp_id, preset=preset, seed=seed, config=dict(r.base_config),
            series={k: np.asarray(v[2]) for k, v in b.series.items()},
            steps={k: np.asarray(v[0]) for k, v in b.series.items()},
            generations={k: np.asarray(v[1]) for k, v in b.series.items()},
            events=list(b.events), steps_run=r.step_count, generations_run=r.generation,
            wall_time=time.perf_counter() - t0,
        )
        if out_dir:
            r.save_record(out_dir)
        return res
    except Exception as exc:  # noqa: BLE001
        if not catch:
            raise
        import traceback

        return RunResult(exp_id, preset, seed, dict(overrides or {}), {}, {}, {}, error=traceback.format_exc(),
                         wall_time=time.perf_counter() - t0)


def _worker(kw):
    return run_once(catch=True, **kw)


def run_many(jobs: list[dict], processes: int = 1) -> list[RunResult]:
    """여러 실행을 (선택적으로) 병렬로. jobs 는 run_once 인자 딕셔너리 목록."""
    if processes <= 1 or len(jobs) <= 1:
        return [run_once(catch=True, **j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes) as pool:
        return pool.map(_worker, jobs)


def check_target(exp_id: str, target, seeds: int | None = None, processes: int = 1) -> tuple[bool, str, dict]:
    """현상 목표 하나를 검증한다."""
    n = seeds or target.seeds
    jobs, keys = [], []
    for cond, ov in target.conditions.items():
        for s in range(n):
            jobs.append(dict(exp_id=exp_id, preset=target.preset, seed=s, overrides=ov, steps=target.steps,
                             generations=target.generations, max_seconds=target.max_seconds))
            keys.append(cond)
    results = run_many(jobs, processes)
    grouped: dict[str, list[RunResult]] = {}
    for k, res in zip(keys, results):
        grouped.setdefault(k, []).append(res)
    errors = [r.error for r in results if r.error]
    if errors:
        return False, "실행 오류:\n" + errors[0], grouped
    ok, msg = target.check(grouped)
    return bool(ok), msg, grouped


def summary_plot(results: list[RunResult], panels, path) -> bool:
    """선 그래프 패널마다 시드 평균(±표준편차) 요약 그래프 PNG. matplotlib 이 없으면 False."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    _korean_font(plt)
    lines = [p for p in panels if p.kind == "line"]
    if not lines:
        return False
    fig, axes = plt.subplots(len(lines), 1, figsize=(8, 2.6 * len(lines)), squeeze=False)
    for ax, p in zip(axes[:, 0], lines):
        for i, key in enumerate(p.series):
            ys = [r.series[key] for r in results if key in r.series and len(r.series[key])]
            if not ys:
                continue
            xsrc = [r.steps[key] if p.x == "step" else r.generations[key] for r in results if key in r.series]
            n = min(len(y) for y in ys)
            Y = np.stack([y[:n] for y in ys])
            X = xsrc[0][:n]
            lab = p.labels[i] if i < len(p.labels) else key
            m = np.nanmean(Y, 0)
            ax.plot(X, m, label=lab)
            if len(ys) > 1:
                sd = np.nanstd(Y, 0)
                ax.fill_between(X, m - sd, m + sd, alpha=0.2)
        ax.set_title(p.title)
        ax.set_xlabel("세대" if p.x == "generation" else "스텝")
        if p.ylim:
            ax.set_ylim(*p.ylim)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def _korean_font(plt) -> None:
    from matplotlib import font_manager

    for name in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
