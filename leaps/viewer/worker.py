"""시뮬레이션 워커: Runner 를 소유하고 명령을 받아 최대 속도로(또는 정한 배속으로) 돌리며 최신 프레임을 보낸다.

백그라운드 프로세스(``worker_main``)와 같은 프로세스 모드(``SimClient(inprocess=True)``)가 이 클래스를 같이 쓴다.
Qt 를 import 하지 않는다. torch 는 실험이 연산 장치를 쓸 때만 실험 쪽에서 불러온다.

시간 규칙
    - 프레임(화면 이미지 + 상태)은 최대 60Hz. ``render()`` 는 프레임당 한 번, 상태가 바뀐 때만.
    - 패널 데이터(panel_data)는 최대 8Hz, 선택한 개체 들여다보기는 10Hz(따라가기 중 위치는 30Hz).
    - 결과 큐가 차 있으면 프레임을 만들지도 않는다(화면이 못 따라오면 최신 것만 간다).
"""
from __future__ import annotations

import bisect
import pickle
import queue
import time
import traceback
from collections import deque
from typing import Any

import numpy as np

from .protocol import (
    class_info,
    event_dict,
    inspection_dict,
    pick_default_experiment,
    plain_id,
    sanitize,
    scan_registry,
    to_rgb_u8,
)

FRAME_INTERVAL = 1.0 / 60.0
PANEL_INTERVAL = 1.0 / 8.0
SELECT_INTERVAL = 1.0 / 10.0
FOLLOW_INTERVAL = 1.0 / 30.0
STATUS_INTERVAL = 0.25
SPS_WINDOW = 0.5
FF_MAX_STEPS = 1_000_000        # 다음 사건까지 빨리 감기: 이만큼 가도 사건이 없으면 멈춘다
STEP_CMD_MAX = 100_000


class SimWorker:
    def __init__(self, cmd_q, out_q, exp_id: str | None = None, preset: str | None = "default", seed: int = 0,
                 overrides: dict | None = None, memory_mb: float = 512.0, autoplay: bool = False,
                 speed: int = 1, registry: dict | None = None, ack0: int = 0):
        self.cmd_q = cmd_q
        self.out_q = out_q
        self.running = True
        self.memory_mb = float(memory_mb)
        self.notes: list[dict] = []
        # 처리한 마지막 명령 순번. 재기동한 워커는 화면(SimClient)이 그때까지 쓴 순번에서 이어 센다:
        # 옛 워커로 보냈지만 처리되지 못한 명령은 다시 오지 않으므로 '처리됨(지난 일)' 으로 본다.
        self.ack = int(ack0)
        self.mode = "play" if autoplay else "pause"
        self.speed = int(speed)
        self.renders = 0          # 시험용: render() 호출 수
        self.frames_sent = 0
        self.runner = None
        self._inbox: deque = deque()
        self._registry_sent = False
        if registry:
            from leaps.core import registry as reg

            reg.EXPERIMENTS.update(registry)
        if exp_id is None:
            scan = scan_registry()
            exp_id = pick_default_experiment([k for k, v in scan.items() if v["ok"]])
            self.notes.append({"type": "registry", "items": scan})
            self._registry_sent = True
        self._load(exp_id, preset, seed, overrides)

    # ------------------------------------------------------------------ 불러오기·초기화
    def _load(self, exp_id: str, preset: str | None, seed: int, overrides: dict | None) -> None:
        from leaps.core.params import param_map
        from leaps.core.registry import get_experiment
        from leaps.core.runner import Runner

        cls = get_experiment(exp_id)
        pm = param_map(cls.params)
        ov = {k: v for k, v in (overrides or {}).items() if k in pm}
        runner = Runner(cls, preset=preset, seed=int(seed), overrides=ov, memory_mb=self.memory_mb)
        self.runner = runner
        self.cls = cls
        self.info = class_info(cls)
        self.series_keys = sorted({k for p in cls.panels if p.kind == "line" for k in p.series})
        self.has_panel_data = any(p.kind != "line" for p in cls.panels)
        self._reset_sync()
        self.notes.append({"type": "hello", "info": self.info, "preset": runner.preset, "seed": runner.seed,
                           "memory_limit": runner.memory_limit})

    def _reset_sync(self) -> None:
        """화면이 가진 사본을 모른다고 보고 처음부터 다시 보낸다."""
        now = time.perf_counter()
        self.version = 1
        self.sent_version = 0
        self.panel_version = 0
        self.last_frame = 0.0
        self.last_panel = 0.0
        self.last_status = 0.0
        self.gui_branch: int | None = None
        self.gui_series: dict[str, int] = {}
        self.gui_events_branch: int | None = None
        self.gui_events_n = 0
        self.sent_config: dict | None = None
        self.sent_status: dict | None = None
        self.sel_id: Any = None
        self.sel_track = False
        self.sel_version = 0
        self.last_sel = 0.0
        self.follow = False
        self.last_follow = 0.0
        self.credit = 1.0
        self.last_play_t = now
        self._sps_t = now
        self._sps_n = 0
        self.sps = 0.0
        self.ff_start = 0

    # ------------------------------------------------------------------ 주 루프
    def tick(self, budget: float = FRAME_INTERVAL) -> float:
        """명령 처리 → (재생 중이면) 스텝 진행 → 프레임 보내기. 돌려주는 값 = 다음 할 일까지 쉬어도 되는 시간(초)."""
        t0 = time.perf_counter()
        deadline = t0 + budget
        self._drain()
        if not self.running:
            return 0.0
        wait = 0.03
        if self.mode == "play":
            wait = self._play(deadline)
        elif self.mode == "ff":
            self._ff(deadline)
            wait = 0.0
        self._update_sps()
        self._maybe_send()
        if not self._registry_sent and self.frames_sent > 0:
            self._registry_sent = True
            self.notes.append({"type": "registry", "items": scan_registry()})
        return wait

    def wait(self, timeout: float) -> None:
        """다음 명령이 오거나 timeout 이 지날 때까지 쉰다 (프로세스 모드)."""
        if timeout <= 0:
            return
        try:
            item = self.cmd_q.get(timeout=min(timeout, 0.05))
        except queue.Empty:
            return
        self._inbox.append(item)

    def _drain(self) -> None:
        items = list(self._inbox)
        self._inbox.clear()
        while True:
            try:
                items.append(self.cmd_q.get_nowait())
            except queue.Empty:
                break
            except (EOFError, OSError):
                self.running = False
                return
        # 잇따른 seek 는 마지막 것만 (타임라인 끌기)
        merged: list = []
        for it in items:
            if merged and it[0] == "seek" and merged[-1][0] == "seek":
                merged[-1] = it
            else:
                merged.append(it)
        for name, args, seq in merged:
            self._handle(name, args or {}, seq)
            self.ack = max(self.ack, int(seq))
            if not self.running:
                break

    # ------------------------------------------------------------------ 명령
    def _note(self, kind: str, **kw) -> None:
        self.notes.append({"type": kind, **kw})

    def _error(self, message: str, tb: str = "") -> None:
        self.notes.append({"type": "error", "message": message, "traceback": tb})

    def _handle(self, name: str, a: dict, seq: int) -> None:
        r = self.runner
        if name == "quit":
            self.running = False
        elif name == "play":
            if self.mode != "play":
                self.credit = 1.0
                self.last_play_t = time.perf_counter()
            self.mode = "play"
        elif name == "pause":
            self.mode = "pause"
        elif name == "step":
            self.mode = "pause"
            self._step(max(1, min(int(a.get("n", 1)), STEP_CMD_MAX)))
        elif name == "speed":
            self.speed = int(a.get("mult", 1))
            self.credit = min(self.credit, 1.0)
        elif name == "ff":
            self.mode = "ff"
            self.ff_start = r.step_count
        elif name == "seek":
            r.seek(int(a["step"]))
            self.version += 1
        elif name == "switch_branch":
            self._switch_branch(a)
        elif name == "set_param":
            try:
                v = r.set_param(a["name"], a["value"])
                self._note("param_set", name=a["name"], value=sanitize(v))
            except (ValueError, KeyError, TypeError) as exc:
                self._error(f"조정값을 바꾸지 못했다: {exc}")
            self.version += 1
        elif name == "intervene":
            self._intervene(a)
        elif name == "inspect":
            self._inspect(int(a["x"]), int(a["y"]))
        elif name == "select":
            self._select(a.get("id"), track=None)
        elif name == "follow":
            self.follow = bool(a.get("on"))
            self.sel_version = 0
        elif name == "restart":
            self._restart(a)
        elif name == "preset":  # 프리셋 적용 = 그 프리셋으로 재시작 (내 프리셋은 name="" + overrides)
            name = a.get("name", "")
            self._restart({"preset": name or None, "overrides": a.get("overrides"), "seed": a.get("seed"),
                           "from_defaults": not name})
        elif name == "load":
            self._switch_experiment(a)
        elif name == "scan_registry":
            self._note("registry", items=scan_registry())
        else:
            self._error(f"알 수 없는 명령: {name}")

    def _switch_branch(self, a: dict) -> None:
        """분기 전환. 화면의 분기 목록은 재시작·실험 전환·재기동 직후 잠깐 옛 실행의 것일 수 있으므로
        없는 분기 id 는 워커를 죽이지 않고 오류로 알린다."""
        r = self.runner
        try:
            bid = int(a["id"])
            step = a.get("step")
            step = None if step is None else int(step)
        except (KeyError, TypeError, ValueError):
            self._error(f"분기를 옮기지 못했습니다: 잘못된 분기 번호 {a.get('id')!r}")
            return
        if bid not in r.branches:
            self._error(f"없는 분기입니다: {bid} (재시작이나 실험 전환으로 사라진 기록입니다)")
            self.sent_status = None  # 화면의 분기 목록을 다음 프레임에서 바로 다시 맞춘다
            return
        r.switch_branch(bid, step)
        self.version += 1

    def _intervene(self, a: dict) -> None:
        r = self.runner
        try:
            ev = r.intervene(a["tool"], int(a["x"]), int(a["y"]), int(a.get("radius", 2)), a.get("value"))
        except ValueError as exc:
            self._error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001  실험 코드 오류: 알리고 계속
            self._error(f"개입 중 오류: {exc}", traceback.format_exc())
            self.version += 1
            return
        self.version += 1
        self._note("intervened", tool=a["tool"], message=ev.message if ev is not None else None,
                   step=r.step_count)

    def _inspect(self, x: int, y: int) -> None:
        exp = self.runner.exp
        try:
            insp = exp.inspect(x, y)
        except Exception as exc:  # noqa: BLE001
            self._error(f"들여다보기 중 오류: {exc}", traceback.format_exc())
            return
        if insp is None:
            self._note("inspect", x=x, y=y, insp=None, track=False)
            return
        ent = plain_id(insp.id)
        track = False
        if ent is not None:
            try:
                track = exp.inspect_id(insp.id) is not None
            except Exception:  # noqa: BLE001
                track = False
        self._select(insp.id, track=track)
        pos = insp.pos
        if pos is None:
            try:
                pos = exp.locate(insp.id)
            except Exception:  # noqa: BLE001
                pos = None
        d = inspection_dict(insp)
        if d is not None and d["pos"] is None and pos is not None:
            d["pos"] = (int(pos[0]), int(pos[1]))
        self._note("inspect", x=x, y=y, insp=d, track=track)

    def _select(self, ent: Any, track: bool | None) -> None:
        self.sel_id = ent
        if ent is None:
            self.sel_track = False
        elif track is None:
            try:
                self.sel_track = self.runner.exp.inspect_id(ent) is not None
            except Exception:  # noqa: BLE001
                self.sel_track = False
        else:
            self.sel_track = bool(track)
        self.sel_version = self.version  # 방금 보낸 것과 같은 상태: 다음 변화부터 갱신
        self.last_sel = time.perf_counter()

    def _restart(self, a: dict) -> None:
        r = self.runner
        try:
            ov = a.get("overrides") or None
            if ov:
                from leaps.core.params import param_map

                pm = param_map(self.cls.params)
                ov = {k: v for k, v in ov.items() if k in pm}
            if a.get("from_defaults"):
                r.restart(overrides=ov, seed=a.get("seed"), from_defaults=True)
            else:
                r.restart(overrides=ov, seed=a.get("seed"), preset=a.get("preset"))
        except Exception as exc:  # noqa: BLE001
            self._error(f"재시작하지 못했다: {exc}", traceback.format_exc())
            return
        keep_mode = self.mode if self.mode != "ff" else "pause"
        self._reset_sync()
        self.mode = keep_mode
        self._note("restarted", preset=r.preset, seed=r.seed)

    def _switch_experiment(self, a: dict) -> None:
        old = (self.runner, self.cls, self.info, self.series_keys, self.has_panel_data)
        keep_mode = self.mode if self.mode != "ff" else "pause"
        try:
            self._load(a["exp_id"], a.get("preset", "default"), int(a.get("seed", 0)), a.get("overrides"))
        except Exception as exc:  # noqa: BLE001
            self.runner, self.cls, self.info, self.series_keys, self.has_panel_data = old
            self._note("load_failed", exp_id=a.get("exp_id"), message=str(exc), traceback=traceback.format_exc())
            return
        self.mode = keep_mode

    # ------------------------------------------------------------------ 진행
    def _step(self, n: int) -> None:
        evs = self.runner.step(n)
        self.version += 1
        self._sps_n += n
        for e in evs:
            if e.notify:
                self._note("event", event=event_dict(e))

    def _play(self, deadline: float) -> float:
        now = time.perf_counter()
        if self.speed <= 0:  # 최대 속도: 프레임 시간 동안 계속
            while True:
                self._step(1)
                if self.mode != "play" or time.perf_counter() >= deadline:
                    break
            return 0.0
        rate = max(1e-6, float(self.cls.base_rate) * self.speed)
        dt = max(0.0, now - self.last_play_t)
        self.last_play_t = now
        self.credit = min(self.credit + dt * rate, max(1.0, rate * 0.1))
        while self.credit >= 1.0:
            self._step(1)
            self.credit -= 1.0
            if self.mode != "play" or time.perf_counter() >= deadline:
                break
        if self.credit < 1.0:
            return (1.0 - self.credit) / rate
        return 0.0

    def _ff(self, deadline: float) -> None:
        r = self.runner
        s0 = r.step_count
        budget = max(0.005, deadline - time.perf_counter())
        ev = r.run_to_next_event(max_steps=FF_MAX_STEPS, max_seconds=budget)
        n = r.step_count - s0
        if n:
            self.version += 1
            self._sps_n += n
        if ev is not None:
            self.mode = "pause"
            d = event_dict(ev)
            self._note("event", event=d)
            self._note("ff_done", event=d)
        elif r.step_count - self.ff_start >= FF_MAX_STEPS:
            self.mode = "pause"
            self._note("ff_none", steps=r.step_count - self.ff_start)

    def _update_sps(self) -> None:
        now = time.perf_counter()
        dt = now - self._sps_t
        # 느린 실험(스텝 하나가 창보다 긴 경우)은 스텝이 하나라도 끝날 때까지(최대 5초) 창을 늘린다
        if dt >= SPS_WINDOW and (self._sps_n > 0 or dt >= 5.0 or self.mode == "pause"):
            self.sps = self._sps_n / dt
            self._sps_n = 0
            self._sps_t = now

    # ------------------------------------------------------------------ 프레임
    def _status(self) -> dict:
        r = self.runner
        bk = getattr(r.exp, "_v_backend", None)
        if bk is not None:
            backend = bk.describe()
        else:
            from leaps.core.backend import NUMPY

            backend = NUMPY.describe()
        return {
            "branches": r.branch_list(),
            "memory": int(r.memory_used()),
            "memory_limit": int(r.memory_limit),
            "backend": backend,
        }

    def _pending(self, now: float) -> bool:
        if self.notes or self.version != self.sent_version:
            return True
        if self.has_panel_data and self.panel_version != self.version and now - self.last_panel >= PANEL_INTERVAL:
            return True
        if self.sel_id is not None and self.sel_version != self.version and (
                now - self.last_sel >= SELECT_INTERVAL or (self.follow and now - self.last_follow >= FOLLOW_INTERVAL)):
            return True
        if now - self.last_status >= STATUS_INTERVAL:
            return True
        return False

    def _maybe_send(self) -> None:
        now = time.perf_counter()
        if not self._pending(now):
            return
        if not self.notes and now - self.last_frame < FRAME_INTERVAL:
            return
        try:
            if self.out_q.full():
                return
        except (NotImplementedError, OSError):
            pass
        msg, commit = self._build_frame(now)
        if msg is None:
            return
        try:
            self.out_q.put_nowait(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
        except queue.Full:
            return
        commit()
        self.frames_sent += 1

    def _visible_n(self, st: list, s: int, past: bool) -> int:
        return bisect.bisect_right(st, s) if past else len(st)

    def _build_frame(self, now: float):
        r = self.runner
        b = r.branch
        s = r.step_count
        past = r.viewing_past
        msg: dict[str, Any] = {
            "type": "frame", "ack": self.ack, "exp_id": self.info["id"], "step": s, "generation": r.generation,
            "head": b.head, "branch": b.id, "past": past, "mode": self.mode, "speed": self.speed,
            "sps": self.sps if self.mode != "pause" else 0.0,
        }
        commits: list = []

        if self.version != self.sent_version:
            img = to_rgb_u8(r.exp.render())
            self.renders += 1
            msg["image"] = img
            v = self.version
            commits.append(lambda: setattr(self, "sent_version", v))

        # 지표: 화면이 가진 행 수 기준의 차이
        reset = self.gui_branch != b.id
        data = {}
        counts = {}
        for k in self.series_keys:
            ser = b.series.get(k)
            if ser is None:
                if reset:
                    counts[k] = 0
                continue
            st, gs, vs = ser
            n = self._visible_n(st, s, past)
            have = 0 if reset else self.gui_series.get(k, 0)
            counts[k] = n
            if n < have:
                data[k] = (n, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
            elif n > have:
                data[k] = (have, np.asarray(st[have:n], dtype=np.int64), np.asarray(gs[have:n], dtype=np.int64),
                           np.asarray(vs[have:n], dtype=np.float64))
        if reset or data:
            msg["series"] = {"reset": reset, "data": data}
            bid = b.id

            def _c_series(counts=counts, bid=bid, reset=reset):
                if reset:
                    self.gui_series = {}
                self.gui_series.update(counts)
                self.gui_branch = bid

            commits.append(_c_series)

        # 사건: 분기마다 덧붙기만 한다
        ev_reset = self.gui_events_branch != b.id
        have = 0 if ev_reset else self.gui_events_n
        evs = b.events
        if ev_reset or len(evs) > have:
            msg["events"] = (have, [event_dict(e) for e in evs[have:]])
            n_ev, bid = len(evs), b.id

            def _c_events(n_ev=n_ev, bid=bid):
                self.gui_events_n = n_ev
                self.gui_events_branch = bid

            commits.append(_c_events)

        # 패널 데이터 (덜 자주)
        if self.has_panel_data and self.panel_version != self.version and \
                (now - self.last_panel >= PANEL_INTERVAL or self.panel_version == 0):
            msg["panels"] = sanitize(r.exp.panel_data() or {})
            v = self.version

            def _c_panel(v=v):
                self.panel_version = v
                self.last_panel = now

            commits.append(_c_panel)

        # 선택한 개체
        if self.sel_id is not None and self.sel_version != self.version:
            due_sel = now - self.last_sel >= SELECT_INTERVAL
            due_follow = self.follow and now - self.last_follow >= FOLLOW_INTERVAL
            if due_sel or due_follow:
                sel: dict[str, Any] = {"id": plain_id(self.sel_id)}
                try:
                    pos = r.exp.locate(self.sel_id)
                except Exception:  # noqa: BLE001
                    pos = None
                sel["pos"] = (int(pos[0]), int(pos[1])) if pos is not None else None
                if due_sel and self.sel_track:
                    try:
                        insp = r.exp.inspect_id(self.sel_id)
                    except Exception as exc:  # noqa: BLE001
                        self._error(f"들여다보기 갱신 중 오류: {exc}", traceback.format_exc())
                        self.sel_track = False
                        insp = None
                    sel["insp"] = inspection_dict(insp)
                    sel["alive"] = insp is not None
                elif not self.sel_track:
                    sel["alive"] = True if pos is not None else None  # 추적이 안 되는 실험: 모름
                msg["selection"] = sel
                v = self.version

                def _c_sel(v=v, due_sel=due_sel):
                    self.last_follow = now
                    if due_sel:
                        self.last_sel = now
                        self.sel_version = v

                commits.append(_c_sel)

        cfg = dict(r.exp.config)
        if cfg != self.sent_config:
            msg["config"] = sanitize(cfg)
            commits.append(lambda cfg=cfg: setattr(self, "sent_config", cfg))

        if now - self.last_status >= STATUS_INTERVAL or self.sent_status is None:
            st_ = self._status()
            if st_ != self.sent_status:
                msg["status"] = st_

            def _c_status(st_=st_):
                self.sent_status = st_
                self.last_status = now

            commits.append(_c_status)

        if self.notes:
            notes = list(self.notes)
            msg["notes"] = notes

            def _c_notes(k=len(notes)):
                del self.notes[:k]

            commits.append(_c_notes)

        def commit():
            self.last_frame = now
            for c in commits:
                c()

        return msg, commit


# ---------------------------------------------------------------------- 프로세스 진입점
def _send_fatal(out_q, tb: str, phase: str = "run") -> None:
    msg = pickle.dumps({"type": "fatal", "traceback": tb, "phase": phase}, protocol=pickle.HIGHEST_PROTOCOL)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            out_q.put(msg, timeout=0.5)
            break
        except queue.Full:
            continue
        except Exception:  # noqa: BLE001
            break
    try:
        out_q.close()
        out_q.join_thread()
    except Exception:  # noqa: BLE001
        pass


def worker_main(cmd_q, out_q, init: dict) -> None:
    """백그라운드 프로세스(spawn) 진입점."""
    import multiprocessing as mp

    try:
        worker = SimWorker(cmd_q, out_q, **init)
    except BaseException:  # noqa: BLE001
        _send_fatal(out_q, traceback.format_exc(), phase="load")
        return
    parent = mp.parent_process()
    last_check = time.time()
    while worker.running:
        try:
            wait = worker.tick()
        except BaseException:  # noqa: BLE001
            _send_fatal(out_q, traceback.format_exc())
            return
        if wait > 0:
            worker.wait(wait)
        if time.time() - last_check > 1.0:
            last_check = time.time()
            if parent is not None and not parent.is_alive():
                break
    try:
        out_q.cancel_join_thread()
    except Exception:  # noqa: BLE001
        pass
