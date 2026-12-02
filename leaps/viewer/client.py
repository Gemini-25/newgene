"""화면 쪽에서 시뮬레이션 워커를 다루는 손잡이. Qt 를 import 하지 않는다.

    client = SimClient("demo", preset="default", seed=0)            # 백그라운드 프로세스 (spawn)
    client = SimClient("demo", inprocess=True)                      # 같은 프로세스 (시험·디버깅)
    client.send("play"); client.send("speed", mult=4)
    for msg in client.poll(): ...                                   # 프레임/fatal dict
    client.pump()                                                   # 같은 프로세스 모드에서만: 워커 한 틱
    client.stop()

백그라운드 모드에서 워커 프로세스가 죽으면 poll() 이 ``{"type": "fatal", ...}`` 을 돌려준다
(워커가 트레이스백을 보내지 못하고 죽었으면 종료 코드로 만든 메시지).
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import queue
import time
import traceback
from typing import Any

from .protocol import FRAME_QUEUE_SIZE


class SimClient:
    def __init__(self, exp_id: str | None = None, preset: str | None = "default", seed: int = 0,
                 overrides: dict | None = None, inprocess: bool = False, memory_mb: float = 512.0,
                 autoplay: bool = False, speed: int = 1):
        self.inprocess = bool(inprocess)
        self.memory_mb = memory_mb
        self._seq = 0
        self.proc = None
        self.worker = None
        self.cmd_q = None
        self.out_q = None
        self.dead = False
        self.fatal: dict | None = None
        self.exp_id = exp_id
        self.start(exp_id, preset, seed, overrides, autoplay=autoplay, speed=speed)

    # ------------------------------------------------------------------ 시작·정지
    def start(self, exp_id: str | None, preset: str | None = "default", seed: int = 0,
              overrides: dict | None = None, autoplay: bool = False, speed: int = 1) -> None:
        from leaps.core.registry import EXPERIMENTS

        self.stop()
        self.dead = False
        self.fatal = None
        self._fatal_delivered = False
        self.exp_id = exp_id
        # ack0: 새 워커의 ack 를 지금까지 쓴 순번에서 시작한다 (재기동 뒤에도 '보낸 순번 ≤ ack' 비교가 맞게)
        init = dict(exp_id=exp_id, preset=preset, seed=int(seed), overrides=dict(overrides or {}),
                    memory_mb=self.memory_mb, autoplay=autoplay, speed=int(speed), registry=dict(EXPERIMENTS),
                    ack0=self._seq)
        self.started_at = time.perf_counter()
        if self.inprocess:
            from .worker import SimWorker

            self.cmd_q = queue.Queue()
            self.out_q = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
            try:
                self.worker = SimWorker(self.cmd_q, self.out_q, **init)
            except Exception:  # noqa: BLE001
                self.worker = None
                self._die(traceback.format_exc(), phase="load")
        else:
            from .worker import worker_main

            ctx = mp.get_context("spawn")
            self.cmd_q = ctx.Queue()
            self.out_q = ctx.Queue(maxsize=FRAME_QUEUE_SIZE)
            self.proc = ctx.Process(target=worker_main, args=(self.cmd_q, self.out_q, init), daemon=True,
                                    name="leaps-sim")
            self.proc.start()

    def stop(self, timeout: float = 2.0) -> None:
        if self.inprocess:
            self.worker = None
            self.cmd_q = self.out_q = None
            return
        p = self.proc
        if p is None:
            return
        try:
            if p.is_alive():
                self.cmd_q.put(("quit", {}, self._next_seq()))
                t_end = time.perf_counter() + timeout
                while p.is_alive() and time.perf_counter() < t_end:
                    self._drain_discard()
                    p.join(0.05)
            if p.is_alive():
                p.terminate()
                p.join(1.0)
            if p.is_alive():  # pragma: no cover
                p.kill()
                p.join(1.0)
        finally:
            for q in (self.cmd_q, self.out_q):
                try:
                    q.cancel_join_thread()
                    q.close()
                except Exception:  # noqa: BLE001
                    pass
            self.proc = None
            self.cmd_q = self.out_q = None

    def _drain_discard(self) -> None:
        try:
            while True:
                self.out_q.get_nowait()
        except (queue.Empty, OSError, EOFError, ValueError):
            pass

    # ------------------------------------------------------------------ 명령·결과
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @property
    def last_seq(self) -> int:
        return self._seq

    def send(self, cmd: str, **args: Any) -> int:
        """명령을 보내고 순번을 돌려준다 (프레임의 ack 와 비교해 처리 여부를 안다)."""
        seq = self._next_seq()
        if self.dead or self.cmd_q is None:
            return seq
        try:
            self.cmd_q.put((cmd, args, seq))
        except (OSError, ValueError):
            pass
        return seq

    def pump(self, budget: float = 0.010) -> None:
        """같은 프로세스 모드: 워커를 한 틱(최대 budget 초) 돌린다. 백그라운드 모드에서는 아무 일도 안 한다."""
        if not self.inprocess or self.worker is None or self.dead:
            return
        try:
            self.worker.tick(budget)
            if not self.worker.running:
                self.worker = None
        except Exception:  # noqa: BLE001
            self._die(traceback.format_exc())

    def _die(self, tb: str, phase: str = "run") -> None:
        self.dead = True
        self.worker = None
        self.fatal = {"type": "fatal", "traceback": tb, "phase": phase}

    def poll(self, max_msgs: int = 64) -> list[dict]:
        out: list[dict] = []
        if self.out_q is not None:
            for _ in range(max_msgs):
                try:
                    raw = self.out_q.get_nowait()
                except queue.Empty:
                    break
                except (OSError, EOFError, ValueError):
                    break
                msg = pickle.loads(raw) if isinstance(raw, (bytes, bytearray)) else raw
                if msg.get("type") == "fatal":
                    self.dead = True
                    self.fatal = msg
                    continue
                out.append(msg)
        if not self.inprocess and self.proc is not None and not self.dead and not self.proc.is_alive():
            # 마지막 메시지가 파이프에 남아 있을 수 있다
            time.sleep(0.05)
            try:
                while True:
                    raw = self.out_q.get_nowait()
                    msg = pickle.loads(raw)
                    if msg.get("type") == "fatal":
                        self.fatal = msg
                    else:
                        out.append(msg)
            except (queue.Empty, OSError, EOFError, ValueError):
                pass
            self.dead = True
            if self.fatal is None:
                code = self.proc.exitcode
                self.fatal = {"type": "fatal", "phase": "run",
                              "traceback": f"워커 프로세스가 갑자기 끝났다 (종료 코드 {code}).\n"
                                           "메모리 부족이나 확장 모듈 오류일 수 있다."}
        if self.fatal is not None and not self._fatal_delivered:
            out.append(self.fatal)
            self._fatal_delivered = True
        return out

    @property
    def alive(self) -> bool:
        if self.dead:
            return False
        if self.inprocess:
            return self.worker is not None
        return self.proc is not None and self.proc.is_alive()

    def restart_worker(self, exp_id: str | None, preset: str | None, seed: int, overrides: dict | None = None,
                       autoplay: bool = False, speed: int = 1) -> None:
        """죽은 워커를 새로 띄운다."""
        self.start(exp_id, preset, seed, overrides, autoplay=autoplay, speed=speed)
