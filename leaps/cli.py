"""명령줄 도구.

    leaps gui [실험] [--preset 이름] [--seed N]       # 실시간 관찰 화면 (기본)
    leaps list                                         # 실험·프리셋 목록
    leaps run e1 --preset quick --seeds 10             # 배치 실행 → CSV + 요약 그래프
    leaps run --config runs/e1/seed0/config.yaml       # 설정 파일로 완전히 재현
    leaps smoke [실험 ...]                             # 헤드리스 1000스텝(세대형 20세대) 스모크 테스트
    leaps check e1 [--target 이름] [--seeds N]         # 현상 목표 검증 (조정 단계)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _setup_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass


def cmd_list(args) -> int:
    from leaps.core.registry import EXPERIMENTS, GROUPS, get_experiment

    for group, ids in GROUPS:
        print(f"[{group}]")
        for i in ids:
            if i not in EXPERIMENTS:
                continue
            try:
                cls = get_experiment(i)
                kind = "세대형" if cls.kind == "generational" else "생태형"
                print(f"  {i:6s} {cls.name}  ({kind}) — 프리셋: {', '.join(cls.presets)}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {i:6s} (불러오기 실패: {exc.__class__.__name__}: {exc})")
    return 0


def _overrides(args) -> dict:
    from leaps.core.params import parse_assignments

    return parse_assignments(args.set or [])


def _check_preset(cls, preset) -> bool:
    """없는 프리셋이면 가능한 프리셋을 알려주고 False (조용히 기본값으로 돌리지 않는다)."""
    if preset and preset not in cls.presets:
        print(f"'{cls.id}' 에 프리셋 '{preset}' 이 없다. 가능한 프리셋: {', '.join(cls.presets)}", file=sys.stderr)
        return False
    return True


def _check_generations(cls, generations) -> bool:
    """생태형 실험은 세대가 늘지 않으므로 --generations 로는 끝나지 않는다."""
    if generations is not None and cls.kind != "generational":
        print(f"'{cls.id}' 는 생태형 실험이다 — 생태형 실험은 --steps 를 쓴다 (--generations 는 세대형 전용)",
              file=sys.stderr)
        return False
    return True


def _replay_length(cls, cfg: dict, steps, gens) -> tuple[int | None, int | None]:
    """재현 길이: 명령줄 > 설정 파일의 steps (기록 길이) > 설정 파일의 generations(세대형) > 종류별 기본."""
    if steps is not None or gens is not None:
        return steps, gens
    if cfg.get("steps") is not None:
        return int(cfg["steps"]), None
    if cls.kind == "generational":
        return None, int(cfg["generations"]) if cfg.get("generations") is not None else 20
    return 1000, None


def cmd_run(args) -> int:
    import warnings

    from leaps.core.batch import run_many, summary_plot
    from leaps.core.io import load_yaml, run_with_actions, runner_from_config, save_yaml
    from leaps.core.registry import get_experiment

    if args.config:
        cfg = load_yaml(args.config)
        cls = get_experiment(cfg["experiment"])
        if not _check_preset(cls, cfg.get("preset")) or not _check_generations(cls, args.generations):
            return 2
        runner, actions = runner_from_config(cfg)
        steps, gens = _replay_length(cls, cfg, args.steps, args.generations)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            left = run_with_actions(runner, actions, steps=steps, generations=gens)
        out = Path(args.out or f"results/{runner.cls.id}-replay-seed{runner.seed}")
        runner.save_record(out)
        print(f"재현 완료: 스텝 {runner.step_count}, 세대 {runner.generation}, {time.perf_counter() - t0:.1f}초 → {out}")
        if left:
            print(f"주의: 기록된 개입 {left}개가 실행 길이 밖이라 적용되지 않았다", file=sys.stderr)
        return 0

    if not args.experiment:
        print("실험 이름이 필요하다 (leaps list 로 확인)", file=sys.stderr)
        return 2
    cls = get_experiment(args.experiment)
    if not _check_preset(cls, args.preset) or not _check_generations(cls, args.generations):
        return 2
    ov = _overrides(args)
    out = Path(args.out or f"results/{cls.id}-{args.preset}")
    seeds = list(range(args.seed, args.seed + args.seeds))
    jobs = [dict(exp_id=cls.id, preset=args.preset, seed=s, overrides=ov, steps=args.steps,
                 generations=args.generations, max_seconds=args.max_seconds, out_dir=str(out / f"seed{s}"))
            for s in seeds]
    print(f"{cls.name}: 프리셋 '{args.preset}', 시드 {seeds[0]}..{seeds[-1]} ({len(seeds)}개), 병렬 {args.jobs}")
    t0 = time.perf_counter()
    results = run_many(jobs, processes=args.jobs)
    failed = [r for r in results if r.error]
    for r in results:
        status = "오류" if r.error else "완료"
        print(f"  시드 {r.seed}: {status} — 스텝 {r.steps_run}, 세대 {r.generations_run}, {r.wall_time:.1f}초, "
              f"사건 {sum(e.notify for e in r.events)}개")
    ok = [r for r in results if not r.error]
    if ok:
        keys = sorted({k for r in ok for k in r.series})
        summary = {}
        for k in keys:
            vals = [r.last(k) for r in ok if k in r.series]
            summary[k] = {"mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals))}
        events = {}
        for r in ok:
            for e in r.events:
                if e.notify:
                    events.setdefault(e.kind, []).append(e.step)
        save_yaml(out / "summary.yaml", {"experiment": cls.id, "preset": args.preset, "seeds": seeds,
                                         "overrides": ov, "final": summary,
                                         "events_first_step": {k: v for k, v in events.items()}})
        if summary_plot(ok, cls.panels, out / "summary.png"):
            print(f"요약 그래프: {out / 'summary.png'}")
        print(f"기록: {out}  (총 {time.perf_counter() - t0:.1f}초)")
    for r in failed:
        print(f"\n[시드 {r.seed} 오류]\n{r.error}", file=sys.stderr)
    return 1 if failed else 0


def cmd_smoke(args) -> int:
    from leaps.core.batch import run_once
    from leaps.core.registry import EXPERIMENTS, get_experiment

    ids = args.experiments or [k for k in EXPERIMENTS if k != "demo"]
    bad = 0
    for i in ids:
        try:
            cls = get_experiment(i)
        except Exception as exc:  # noqa: BLE001
            print(f"✗ {i}: 불러오기 실패 — {exc}")
            bad += 1
            continue
        r = run_once(i, preset="test", seed=0, catch=True)
        if r.error:
            bad += 1
            print(f"✗ {i} {cls.name}: 오류\n{r.error}")
            continue
        fired = {e.kind for e in r.events if e.notify}
        missing = [k for k in cls.event_kinds if k not in fired]
        mark = "✓" if not missing else "△"
        print(f"{mark} {i:5s} {cls.name}: 스텝 {r.steps_run}, 세대 {r.generations_run}, {r.wall_time:.1f}초, "
              f"사건 {len(fired)}/{len(cls.event_kinds)}" + (f" (미발동: {', '.join(missing)})" if missing else ""))
        if missing:
            bad += 1
    return 1 if bad else 0


def cmd_check(args) -> int:
    from leaps.core.batch import check_target
    from leaps.core.registry import get_experiment

    cls = get_experiment(args.experiment)
    targets = cls.targets()
    if args.target:
        targets = [t for t in targets if t.name == args.target]
    if not targets:
        print("검증할 현상 목표가 없다")
        return 1
    passed = 0
    for t in targets:
        t0 = time.perf_counter()
        ok, msg, _ = check_target(cls.id, t, seeds=args.seeds, processes=args.jobs)
        passed += ok
        print(f"{'✓' if ok else '✗'} {t.name}: {t.description}\n    {msg}  ({time.perf_counter() - t0:.0f}초)")
    print(f"{passed}/{len(targets)} 통과")
    return 0 if passed == len(targets) else 1


def cmd_gui(args) -> int:
    if args.experiment:
        from leaps.core.registry import get_experiment

        try:
            cls = get_experiment(args.experiment)
        except Exception:  # noqa: BLE001  불러오기 실패는 화면이 알려준다
            cls = None
        if cls is not None and not _check_preset(cls, args.preset):
            return 2
    try:
        from leaps.viewer.app import main as gui_main
    except ImportError as exc:
        print(f"화면을 열 수 없다 (PySide6/pyqtgraph 설치 필요): {exc}", file=sys.stderr)
        return 1
    return gui_main(exp_id=args.experiment, preset=args.preset, seed=args.seed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="leaps", description="생명의 도약 — 학습·다세포·발생·언어의 진화")
    sub = p.add_subparsers(dest="cmd")

    g = sub.add_parser("gui", help="실시간 관찰 화면")
    g.add_argument("experiment", nargs="?", default=None)
    g.add_argument("--preset", default="default")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_gui)

    sub.add_parser("list", help="실험·프리셋 목록").set_defaults(func=cmd_list)

    r = sub.add_parser("run", help="배치 실행 (CSV + 요약 그래프)")
    r.add_argument("experiment", nargs="?")
    r.add_argument("--preset", default="default")
    r.add_argument("--seeds", type=int, default=1, help="시드 개수")
    r.add_argument("--seed", type=int, default=0, help="첫 시드")
    r.add_argument("--steps", type=int, default=None)
    r.add_argument("--generations", type=int, default=None)
    r.add_argument("--max-seconds", type=float, default=None)
    r.add_argument("--set", action="append", metavar="KEY=VALUE", help="조정값 덮어쓰기 (여러 번 가능)")
    r.add_argument("--jobs", type=int, default=1, help="병렬 프로세스 수")
    r.add_argument("--out", default=None)
    r.add_argument("--config", default=None, help="저장된 config.yaml 로 재현")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("smoke", help="헤드리스 스모크 테스트 (test 프리셋)")
    s.add_argument("experiments", nargs="*")
    s.set_defaults(func=cmd_smoke)

    c = sub.add_parser("check", help="현상 목표 검증")
    c.add_argument("experiment")
    c.add_argument("--target", default=None)
    c.add_argument("--seeds", type=int, default=None)
    c.add_argument("--jobs", type=int, default=1)
    c.set_defaults(func=cmd_check)
    return p


def main(argv=None) -> int:
    _setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        args = parser.parse_args(["gui"] + list(argv or sys.argv[1:]))
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
