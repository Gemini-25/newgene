"""뷰어 검토에서 찾은 문제들의 회귀 테스트 — 오프스크린 Qt, 같은 프로세스 모드(SimClient(inprocess=True)).

    python -m pytest tests/test_viewer_review.py -q

- [9]  화면에 남은 옛 분기 목록을 누르면 switch_branch KeyError 로 워커 전체가 죽던 문제
- [10] 타임라인으로 같은 스텝에 두 번째로 되감으면 무시되던 문제 (_seek_sent 중복 제거가 끌기 밖까지 남음)
- [11] 워커 재기동 뒤 재생·배속 버튼이 옛 상태로 굳던 문제 (새 워커 ack 는 0부터, _transport_seq 는 옛 순번)
"""
from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtTest  # noqa: E402

Qt = QtCore.Qt


# ---------------------------------------------------------------------- 도우미
@pytest.fixture(scope="module")
def app():
    from leaps.viewer.style import setup_application

    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    setup_application(a)
    yield a


def spin(app, t: float = 0.1) -> None:
    end = time.perf_counter() + t
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.002)


def wait_until(app, cond, timeout: float = 15.0, msg: str = "") -> None:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        app.processEvents()
        try:
            if cond():
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.002)
    raise AssertionError(f"시간 안에 조건이 안 됨: {msg}")


def open_window(app, exp_id="demo", preset="test", autoplay=False, seed=0):
    from leaps.viewer.app import MainWindow

    w = MainWindow(exp_id, preset=preset, seed=seed, inprocess=True, autoplay=autoplay)
    w.show()
    wait_until(app, lambda: w._hello and w.model.image is not None, 30.0, f"{exp_id} 첫 프레임")
    return w


def close_window(app, w) -> None:
    w.shutdown()
    w.close()
    w.deleteLater()
    spin(app, 0.02)


def settled(w) -> bool:
    """보낸 명령이 모두 처리된 프레임을 받았다."""
    return w.model.ack >= w.client.last_seq


def run_steps(app, w, n: int, timeout: float = 20.0) -> None:
    target = w.model.step + n
    w.set_speed(0)
    w.play()
    wait_until(app, lambda: w.model.step >= target, timeout, f"스텝 {target}")
    w.pause()
    w.set_speed(1)
    wait_until(app, lambda: w.model.mode == "pause" and settled(w), 5.0, "일시정지")


def make_branch(app, w) -> None:
    """과거로 되감은 뒤 다시 돌려 분기 1 을 만든다."""
    run_steps(app, w, 40)
    w.goto_event_step(10)
    wait_until(app, lambda: w.model.step == 10 and w.model.past, 5, "되감기")
    w.step_once()
    wait_until(app, lambda: w.model.branch == 1 and settled(w), 5, "분기 생성")
    wait_until(app, lambda: w.branches.list.count() == 2, 5, "분기 목록")


def branch_ids(w) -> list[int]:
    lst = w.branches.list
    return [int(lst.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(lst.count())]


def drag_timeline(w, step: int) -> None:
    """타임라인을 실제 마우스로 눌러 step 위치에서 놓는다."""
    tl = w.timeline
    p = QtCore.QPoint(int(round(tl.step_to_x(step))), tl.height() // 2 + 2)
    QtTest.QTest.mousePress(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
    QtTest.QTest.mouseRelease(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)


# ---------------------------------------------------------------------- [9] 없는 분기로 옮기기
def test_worker_switch_to_unknown_branch_is_an_error_not_fatal():
    """워커: 없는 분기 id 로 switch_branch 를 받아도 죽지 않고 오류 알림만 보낸다."""
    from leaps.viewer.client import SimClient

    c = SimClient("demo", preset="test", inprocess=True)
    try:
        c.send("step", n=5)
        c.send("switch_branch", id=7)
        c.send("switch_branch", id="분기")  # 숫자가 아닌 id 도
        c.send("step", n=3)
        notes = []
        for _ in range(20):
            c.pump(0.01)
            for m in c.poll():
                assert m.get("type") != "fatal", m.get("traceback")
                notes.extend(m.get("notes", ()))
        assert c.alive and not c.dead
        errs = [n["message"] for n in notes if n["type"] == "error"]
        assert len(errs) == 2 and "없는 분기" in errs[0], errs
        r = c.worker.runner
        assert r.branch_id == 0 and r.step_count == 8  # 뒤의 명령도 계속 처리된다
    finally:
        c.stop()


def test_stale_branch_list_after_respawn_does_not_kill_worker(app):
    """재기동 직후 화면의 옛 분기 목록은 바로 비워지고, 옛 id 로 옮기기를 보내도 워커가 죽지 않는다."""
    w = open_window(app)
    try:
        make_branch(app, w)
        assert branch_ids(w) == [0, 1]
        w.respawn()
        assert w.branches.list.count() == 0  # 새 워커의 상태가 오기 전: 옛 줄을 누를 수 없다
        w.branches.switch_requested.emit(1)  # 그래도 옛 id 가 가면(경쟁 상태) 오류로만 알린다
        wait_until(app, lambda: w._hello and w.model.image is not None and settled(w), 10, "재기동")
        spin(app, 0.3)
        assert w.fatal is None, w.fatal and w.fatal.get("traceback")
        assert w.client.alive
        assert any("없는 분기" in msg for msg, _ in w.errors), w.errors
        assert branch_ids(w) == [0]
        assert w.client.worker.runner.branch_id == 0
    finally:
        close_window(app, w)


def test_branch_list_cleared_on_restart_until_processed(app):
    """재시작·프리셋을 보내면 옛 분기 목록을 바로 비우고, 새 실행의 목록으로 다시 채운다."""
    w = open_window(app)
    try:
        make_branch(app, w)
        w.restart()
        assert w.branches.list.count() == 0
        w._update_status()  # 상태 표시줄 갱신이 옛 모델 상태로 목록을 되살리지 않는다
        assert w.branches.list.count() == 0
        wait_until(app, lambda: settled(w) and branch_ids(w) == [0], 5, "재시작 뒤 분기 목록")
        make_branch(app, w)
        w.apply_preset("test")
        assert w.branches.list.count() == 0
        wait_until(app, lambda: settled(w) and branch_ids(w) == [0], 5, "프리셋 뒤 분기 목록")
        assert w.fatal is None and not w.errors, w.errors
    finally:
        close_window(app, w)


# ---------------------------------------------------------------------- [10] 같은 스텝으로 두 번째 되감기
def test_second_timeline_seek_to_same_step_after_play(app):
    """스텝 0 으로 끌어 되감고 → 재생(분기) → 다시 스텝 0 으로 끌면 또 되감긴다."""
    w = open_window(app)
    try:
        r = w.client.worker.runner
        run_steps(app, w, 60)
        drag_timeline(w, 0)
        wait_until(app, lambda: w.model.step == 0 and r.step_count == 0, 5, "첫 되감기")
        run_steps(app, w, 30)  # 그 시점부터 다시 돌리면 갈라진 기록
        assert r.branch_id == 1 and r.step_count >= 30
        drag_timeline(w, 0)
        wait_until(app, lambda: w.model.step == 0 and r.step_count == 0, 5, "두 번째 되감기 (같은 스텝)")
        # 한 스텝·다음 사건까지 뒤에도
        w.step_once()
        wait_until(app, lambda: r.step_count == 1 and settled(w), 5, "한 스텝")
        drag_timeline(w, 0)
        wait_until(app, lambda: r.step_count == 0 and w.model.step == 0, 5, "한 스텝 뒤 되감기")
        # request_seek 로 직접 부른 경우(끌기 끝 신호 없음)도 재생 뒤에는 다시 보낸다
        w.request_seek(0)
        run_steps(app, w, 10)
        w.request_seek(0)
        wait_until(app, lambda: r.step_count == 0 and w.model.step == 0, 5, "request_seek 뒤 재생 후 되감기")
        assert w.fatal is None and not w.errors, w.errors
    finally:
        close_window(app, w)


def test_seek_dedup_still_works_within_one_drag(app):
    """한 번의 끌기 안에서는 같은 스텝을 여러 번 보내지 않는다."""
    w = open_window(app)
    try:
        run_steps(app, w, 60)
        sent = []
        orig = w.client.send

        def spy(cmd, **a):
            if cmd == "seek":
                sent.append(a["step"])
            return orig(cmd, **a)

        w.client.send = spy
        tl = w.timeline
        p = QtCore.QPoint(int(round(tl.step_to_x(20))), tl.height() // 2 + 2)
        QtTest.QTest.mousePress(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
        for _ in range(5):
            QtTest.QTest.mouseMove(tl, p)
            spin(app, 0.06)  # 솎기 타이머(40ms)가 지나도
        QtTest.QTest.mouseRelease(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
        spin(app, 0.1)
        assert sent and len(set(sent)) == 1 and len(sent) == 1, sent
        r = w.client.worker.runner
        wait_until(app, lambda: r.step_count == sent[0], 5, "끌기 되감기")
    finally:
        close_window(app, w)


# ---------------------------------------------------------------------- [11] 재기동 뒤 재생·배속 버튼
def _transport_running(app, w) -> None:
    w.set_speed(0)
    w.play()
    wait_until(app, lambda: w.model.mode == "play" and settled(w) and w.play_btn.text() == "일시정지", 5,
               "재생 중 표시")
    assert w.speed_buttons[0].isChecked()


def test_transport_buttons_follow_respawned_worker(app):
    w = open_window(app)
    try:
        _transport_running(app, w)
        w.respawn()  # 새 워커: autoplay=False, 1배속
        wait_until(app, lambda: w._hello and w.model.image is not None, 10, "재기동")
        wait_until(app, lambda: w.play_btn.text() == "재생" and w.speed_buttons[1].isChecked(), 3,
                   f"재기동 뒤 버튼 (지금 {w.play_btn.text()!r})")
        assert w.client.worker.mode == "pause" and w.client.worker.speed == 1
        # 그 재생 버튼을 누르면 실제로 재생된다 (누른 것과 반대로 가지 않는다)
        w.play_btn.click()
        wait_until(app, lambda: w.client.worker.mode == "play" and w.play_btn.text() == "일시정지", 5, "재생")
        assert w.fatal is None and not w.errors, w.errors
    finally:
        close_window(app, w)


def test_transport_buttons_after_load_with_dead_worker(app):
    """죽은 워커에서 실험을 고르면(load_experiment 의 재기동 경로) 버튼도 새 워커를 따른다."""
    w = open_window(app)
    try:
        _transport_running(app, w)
        w.client._die("시험용: 워커가 죽었다")
        wait_until(app, lambda: w.fatal is not None and w.fatal_dialog is not None, 5, "워커 죽음")
        w.fatal_dialog.reject()
        assert not w.client.alive
        w.load_experiment("demo", preset="test")
        wait_until(app, lambda: w._hello and w.client.alive and w.model.image is not None, 10, "다시 불러오기")
        wait_until(app, lambda: w.play_btn.text() == "재생" and w.speed_buttons[1].isChecked(), 3,
                   f"불러온 뒤 버튼 (지금 {w.play_btn.text()!r})")
        assert w.client.worker.mode == "pause"
        assert w.model.ack >= w.client.last_seq  # 새 워커의 ack 는 화면의 순번에서 이어진다
    finally:
        close_window(app, w)
