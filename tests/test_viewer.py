"""뷰어(leaps.viewer) 화면 테스트 — 오프스크린 Qt (conftest 가 QT_QPA_PLATFORM=offscreen 설정).

대부분은 같은 프로세스 모드(SimClient(inprocess=True))로 빠르고 결정적으로 돌리고,
실제 백그라운드 프로세스(spawn) 경로도 따로 시험한다.

    python -m pytest tests/test_viewer.py -q
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtTest  # noqa: E402

from leaps.core import registry  # noqa: E402
from leaps.experiments.demo import Demo  # noqa: E402

Qt = QtCore.Qt


# ---------------------------------------------------------------------- 시험용 실험
class PanelDemo(Demo):
    """데모 + 모든 패널 종류(table/gallery/image/bars/heatmap with labels/log line/vlines)."""

    id = "vdemo"
    name = "뷰어 시험: 모든 패널"
    panels = Demo.panels + [
        Demo.panels[0].__class__("logpop", "개체 수 (로그)", "line", series=("population",), labels=("개체 수",),
                                 log_y=True, vlines=("first_birth",)),
        Demo.panels[0].__class__("ylim", "평균 에너지 (고정 범위)", "line", series=("mean_energy",), x="generation",
                                 ylim=(0.0, 20.0)),
        Demo.panels[0].__class__("tab", "표", "table", source="tab"),
        Demo.panels[0].__class__("gal", "갤러리", "gallery", source="gal"),
        Demo.panels[0].__class__("img", "그림", "image", source="img"),
        Demo.panels[0].__class__("bars", "막대", "bars", source="bars"),
        Demo.panels[0].__class__("hm2", "라벨 히트맵", "heatmap", source="hm2"),
    ]

    def panel_data(self) -> dict:
        d = super().panel_data()
        n = len(self.px)
        img = self.render()
        d["tab"] = {"rows": ["개체", "먹이"], "cols": ["값", "비고"],
                    "cells": [[n, "마리"], [float(self.grid["food"].sum()), "칸"]]}
        d["gal"] = {"images": [img, img[::2, ::2].copy()], "captions": ["전체", "절반"]}
        d["img"] = {"image": img, "caption": f"스텝 {self.step_count}"}
        d["bars"] = {"labels": ["가", "나", "다"], "values": [n, -1.0, 2.5]}
        d["hm2"] = {"data": np.arange(6, dtype=float).reshape(2, 3), "rows": ["r0", "r1"], "cols": ["a", "b", "c"],
                    "levels": (0, 5), "xlabel": "열", "ylabel": "행"}
        return d


class Crashy(Demo):
    id = "crashy"
    name = "뷰어 시험: 오류"

    def advance(self) -> None:
        if self.step_count >= 5:
            raise RuntimeError("일부러 낸 오류")
        super().advance()


@pytest.fixture
def extra_experiments():
    """시험용 실험을 잠시 등록한다 (끝나면 지운다)."""
    added = {"vdemo": f"{__name__}:PanelDemo", "crashy": f"{__name__}:Crashy"}
    old = dict(registry.EXPERIMENTS)
    registry.EXPERIMENTS.update(added)
    yield added
    registry.EXPERIMENTS.clear()
    registry.EXPERIMENTS.update(old)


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


def open_window(app, exp_id="demo", preset="test", inprocess=True, autoplay=False, seed=0):
    from leaps.viewer.app import MainWindow

    w = MainWindow(exp_id, preset=preset, seed=seed, inprocess=inprocess, autoplay=autoplay)
    w.show()
    wait_until(app, lambda: w._hello and w.model.image is not None, 30.0, f"{exp_id} 첫 프레임")
    return w


def close_window(app, w) -> None:
    w.shutdown()
    w.close()
    w.deleteLater()
    spin(app, 0.02)


def runner_of(w):
    return w.client.worker.runner


@pytest.fixture
def win(app):
    w = open_window(app)
    yield w
    assert not w.errors, w.errors
    assert w.fatal is None, w.fatal
    close_window(app, w)


def run_steps(app, w, n: int, timeout: float = 20.0) -> None:
    """최대 속도로 n 스텝 더 돌리고 멈춘다."""
    target = w.model.step + n
    w.set_speed(0)
    w.play()
    wait_until(app, lambda: w.model.step >= target, timeout, f"스텝 {target}")
    w.pause()
    w.set_speed(1)
    wait_until(app, lambda: w.model.mode == "pause" and w.model.ack >= w.client.last_seq, 5.0, "일시정지")


# ---------------------------------------------------------------------- 화면 쪽 상태 (Qt 없음)
def test_series_store_and_model():
    from leaps.viewer.model import EventCursor, SeriesStore, ViewModel

    s = SeriesStore()
    for i in range(1000):
        s.append([i], [0], [float(i)])
    assert s.n == 1000 and s.values[-1] == 999.0
    v = s.version
    s.truncate(10)
    assert s.n == 10 and s.version != v and list(s.steps) == list(range(10))
    m = ViewModel()
    base = dict(type="frame", ack=1, step=3, generation=0, head=3, branch=0, past=False, mode="play", speed=1, sps=0)
    m.apply({**base, "series": {"reset": True, "data": {"a": (0, np.array([1, 2, 3]), np.zeros(3, int),
                                                             np.array([1.0, 2.0, 3.0]))}},
             "events": (0, [{"kind": "x", "message": "m", "step": 2, "generation": 0, "notify": True}])})
    assert m.series["a"].n == 3 and len(m.events) == 1
    cur = EventCursor()
    reset, new = cur.take(m)
    assert reset and len(new) == 1
    m.apply({**base, "series": {"reset": False, "data": {"a": (2, np.zeros(0, int), np.zeros(0, int), np.zeros(0))}},
             "events": (1, [{"kind": "y", "message": "n", "step": 3, "generation": 0, "notify": False}])})
    assert m.series["a"].n == 2 and len(m.events) == 2
    reset, new = cur.take(m)
    assert not reset and [e["kind"] for e in new] == ["y"]
    m.apply({**base, "events": (0, [{"kind": "z", "message": "o", "step": 1, "generation": 0, "notify": True}])})
    reset, new = cur.take(m)  # 분기 전환 등으로 처음부터
    assert reset and [e["kind"] for e in new] == ["z"]


def test_worker_frames_and_drop_policy():
    """큐가 차면 프레임을 만들지 않고, 지표·사건은 잃지 않는다. render 는 프레임당 한 번 이하."""
    from leaps.viewer.client import SimClient
    from leaps.viewer.model import ViewModel

    c = SimClient("demo", preset="test", inprocess=True)
    c.send("speed", mult=0)
    c.send("play")
    for _ in range(40):  # 화면이 읽지 않는 동안: 큐가 차고 나머지는 버려진다
        c.pump(0.01)
    w = c.worker
    assert c.out_q.qsize() <= 3
    m = ViewModel()
    for _ in range(60):
        c.pump(0.01)
        for msg in c.poll():
            m.apply(msg)
    c.send("pause")
    r = w.runner
    end = time.perf_counter() + 3.0
    while time.perf_counter() < end:  # 멈춘 뒤 마지막 프레임까지
        c.pump(0.01)
        for msg in c.poll():
            m.apply(msg)
        if m.mode == "pause" and m.step == r.step_count and not w.notes and w.version == w.sent_version:
            break
        time.sleep(0.01)
    assert m.step == r.step_count > 50
    xs, ys = r.series("population")
    assert m.series["population"].n == len(xs)
    assert np.array_equal(m.series["population"].values, ys)
    assert len(m.events) == len(r.events())
    assert w.renders <= w.frames_sent
    c.stop()


def test_world_view_coordinates_and_gl_fallback(app):
    """정사각형이 아닌 이미지에서도 클릭 좌표 = image[y, x]. OpenGL 이 실제로 안 되면 일반 렌더로 떨어진다."""
    from leaps.viewer.world import WorldView

    v = WorldView()
    v.resize(500, 300)
    v.show()
    img = np.zeros((16, 40, 3), np.uint8)
    img[5, 33] = 255
    v.set_image(img)
    spin(app, 0.1)
    got = []
    v.clicked.connect(lambda x, y: got.append((x, y)))
    for cell in ((33, 5), (0, 0), (39, 15)):
        QtTest.QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                                v.cell_to_widget(*cell))
        spin(app, 0.05)
    assert got == [(33, 5), (0, 0), (39, 15)]
    # 도구 모드: 클릭은 stroke 로
    strokes = []
    v.stroke.connect(lambda x, y, first: strokes.append((x, y, first)))
    v.set_tool("food")
    QtTest.QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                            v.cell_to_widget(10, 3))
    spin(app, 0.05)
    assert strokes == [(10, 3, True)] and len(got) == 3
    # OpenGL 문맥은 만들어졌지만 QOpenGLWidget 이 안 되는 플랫폼 흉내 → 일반 렌더로
    v.gl = True
    for _ in range(8):
        v.set_image(img)
        spin(app, 0.01)
    assert v.gl is False and type(v.viewport()) is QtWidgets.QWidget
    v.close()


# ---------------------------------------------------------------------- 메인 창 (같은 프로세스)
def test_open_play_and_widgets(app, win):
    r = runner_of(win)
    cls = r.cls
    assert set(win.params.controls) == {p.name for p in cls.params}
    assert len(win.panels.panels) == len(cls.panels)
    assert win.toolpal.tools == ["inspect"] + list(cls.tools)
    assert win.toolpal.mutation is not None and win.toolpal.mutation.p.name == "mutation"
    assert "데모" in win.windowTitle()
    run_steps(app, win, 60)
    assert win.model.step == r.step_count >= 60
    assert win.model.image.shape == r.exp.render().shape
    assert win.world.img.image.shape == win.model.image.shape
    spin(app, 0.3)
    line = win.panels.panels[0]
    x, y = line.curves["population"].getData()
    assert x is not None and len(x) > 0
    assert win.panels.panels[2].updates > 0  # 히트맵
    assert "스텝" in win.sb_step.text() and win.sb_backend.text().startswith("연산:")
    assert win.client.worker.renders <= win.client.worker.frames_sent
    win.grab()  # 그리기 중 예외가 없어야 한다


def test_speed_control(app, win):
    r = runner_of(win)
    win.set_speed(1)
    win.play()
    spin(app, 0.2)
    s0, t0 = r.step_count, time.perf_counter()
    spin(app, 1.0)
    rate1 = (r.step_count - s0) / (time.perf_counter() - t0)
    win.set_speed(4)
    spin(app, 0.2)
    s0, t0 = r.step_count, time.perf_counter()
    spin(app, 1.0)
    rate4 = (r.step_count - s0) / (time.perf_counter() - t0)
    win.pause()
    spin(app, 0.1)
    assert 0.3 * cls_rate(r) <= rate1 <= 1.5 * cls_rate(r), rate1  # 1배속 = base_rate 스텝/초
    assert rate4 > 1.8 * rate1, (rate1, rate4)
    s = r.step_count
    win.step_once()
    wait_until(app, lambda: r.step_count == s + 1 and win.model.step == s + 1, 5, "한 스텝")
    spin(app, 0.2)
    assert r.step_count == s + 1  # 한 스텝 뒤에는 멈춰 있다


def cls_rate(r) -> float:
    return float(r.cls.base_rate)


def test_live_and_restart_params(app, win):
    r = runner_of(win)
    c = win.params.controls["food_value"]
    c.user_set(7.5)
    wait_until(app, lambda: r.exp.config["food_value"] == 7.5, 5, "live 반영")
    assert any(e.data.get("param") == "food_value" for e in r.events())
    # 구조 값: 재시작 필요 표시 → 재시작으로 적용
    size = win.params.controls["size"]
    size.user_set(48)
    spin(app, 0.2)
    assert size.is_pending and "재시작 필요" in size.label.text()
    assert "적용" in win.params.restart_btn.text()
    assert r.exp.config["size"] == 32
    win.restart()
    wait_until(app, lambda: r.exp.config["size"] == 48 and win.model.image is not None
               and win.model.image.shape[:2] == (48, 48), 10, "재시작 적용")
    assert r.exp.config["food_value"] == 7.5  # live 값은 유지
    assert not size.is_pending and win.params.restart_btn.text() == "재시작"
    # 되감기하면 슬라이더도 그 시점 설정으로 돌아간다
    run_steps(app, win, 30)
    s1 = r.step_count
    c.user_set(9.0)
    wait_until(app, lambda: r.exp.config["food_value"] == 9.0, 5)
    run_steps(app, win, 20)
    win.request_seek(s1 - 10)
    wait_until(app, lambda: r.step_count == s1 - 10 and c.value() == 7.5, 5, "되감기 후 슬라이더")
    # 숫자칸으로 바꾸기 (log 가 아닌 float)
    c.spin.setValue(5.0)
    wait_until(app, lambda: r.exp.config["food_value"] == 5.0, 5, "숫자칸")


def test_inspect_click_follow_and_death(app, win):
    r = runner_of(win)
    run_steps(app, win, 10)
    i = int(np.argmax(r.exp.energy))  # 오래 살 것 같은 개체
    x, y = int(r.exp.px[i]), int(r.exp.py[i])
    vp = win.world.viewport()
    QtTest.QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                            win.world.cell_to_widget(x, y))
    wait_until(app, lambda: win.inspector.current_id is not None, 5, "클릭 들여다보기")
    sel = win.selected_id
    px, py = r.exp.locate(sel)
    assert abs(px - x) <= 2 and abs(py - y) <= 2  # 클릭한 칸 근처의 개체 (image[y, x] 좌표)
    assert not win.inspector.genome_box.isHidden() and not win.inspector.brain_box.isHidden()
    assert not win.inspector.lineage_box.isHidden() and "에너지" in win.inspector.stats.text()
    assert win.inspector.track and win.inspector.alive
    assert win.world.marker.isVisible()
    # 따라가기: 카메라가 개체를 중심에 두고 확대, 들여다보기가 계속 갱신된다
    win.follow_action.setChecked(True)
    n0 = win.inspector.updates
    win.set_speed(1)
    win.play()
    wait_until(app, lambda: win.inspector.updates > n0 + 2, 10, "들여다보기 갱신")
    win.pause()
    wait_until(app, lambda: win.model.mode == "pause" and win.model.ack >= win.client.last_seq, 5)
    spin(app, 0.3)
    pos = r.exp.locate(sel)
    if pos is None:  # 그 사이 죽었다면 '죽음' 표시가 떠야 한다
        wait_until(app, lambda: win.inspector.alive is False, 5, "죽음 표시")
        return
    cx, cy = win.world.view_center()
    assert abs(cx - (pos[0] + 0.5)) <= 2.5 and abs(cy - (pos[1] + 0.5)) <= 2.5
    (x0, x1), _ = win.world.vb.viewRange()
    assert (x1 - x0) < r.exp.config["size"]  # 확대됨
    # 지우개로 없애면 '죽음' 표시
    win.toolpal.select("erase")
    win.world._on_click(pos[0], pos[1])
    win.step_once()
    wait_until(app, lambda: win.inspector.alive is False, 5, "죽음 표시")
    assert "죽음" in win.inspector.status.text()
    win.toolpal.select(None)
    win.clear_selection()
    assert win.inspector.current_id is None and not win.follow_action.isChecked()
    # 빈 곳(개체 없는 칸) 클릭: 선택이 생기지 않는다
    n = r.exp.config["size"]  # 토러스: 가장자리 너머도 이웃
    occupied = set(zip(r.exp.px.tolist(), r.exp.py.tolist()))
    empty = next(((ex, ey) for ey in range(n) for ex in range(n)
                  if all(((ex + dx) % n, (ey + dy) % n) not in occupied
                         for dx in range(-3, 4) for dy in range(-3, 4))), None)
    if empty is not None:
        win._on_world_click(*empty)
        wait_until(app, lambda: any(n["type"] == "inspect" and n["insp"] is None for n in win.notes_seen), 5)
        assert win.selected_id is None


def test_tools_and_mutation_slider(app, win):
    r = runner_of(win)
    run_steps(app, win, 5)
    cx, cy = 16, 16
    for i, tool in enumerate(r.cls.tools):
        win.toolpal.select(tool)
        assert win.world.tool == tool
        if i == 0:  # 실제 마우스 클릭 경로
            QtTest.QTest.mouseClick(win.world.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                                    win.world.cell_to_widget(cx, cy))
        else:
            win.world._on_click(cx + i, cy)
        wait_until(app, lambda t=tool: any(e.kind == "intervention" and e.data.get("tool") == t for e in r.events()),
                   5, f"도구 {tool}")
    # 끌기: 붓 간격마다 여러 번 적용
    win.toolpal.select("food")
    n_before = sum(1 for e in r.events() if e.data.get("tool") == "food")
    win.world._on_stroke(2, 2, True)
    for x in range(3, 20):
        win.world._on_stroke(x, 2, False)
    win.world._stroke_last = None
    wait_until(app, lambda: sum(1 for e in r.events() if e.data.get("tool") == "food") >= n_before + 4, 5, "끌기")
    spin(app, 0.2)
    assert len(win.timeline.interventions) >= len(r.cls.tools)
    # 돌연변이율 슬라이더 (도구 팔레트) ↔ 조정값 패널
    win.toolpal.mutation.user_set(0.3)
    wait_until(app, lambda: abs(r.exp.config["mutation"] - 0.3) < 1e-9, 5, "돌연변이율")
    wait_until(app, lambda: abs(win.params.controls["mutation"].value() - 0.3) < 1e-9, 5, "패널 동기화")
    win.toolpal.select(None)
    assert win.world.tool is None


def test_seek_branch_and_switch(app, win):
    r = runner_of(win)
    run_steps(app, win, 100)
    head = r.step_count
    # 타임라인을 실제로 눌러 끌기
    tl = win.timeline
    p = QtCore.QPoint(int(tl.step_to_x(head * 0.4)), tl.height() // 2 + 2)
    QtTest.QTest.mousePress(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
    QtTest.QTest.mouseRelease(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
    wait_until(app, lambda: abs(r.step_count - head * 0.4) <= 2 and win.model.past, 5, "타임라인 끌기")
    win.request_seek(40)
    wait_until(app, lambda: r.step_count == 40 and win.model.step == 40, 5, "seek 40")
    spin(app, 0.2)
    assert win.model.series["population"].n == len(r.series("population")[0])
    assert win.timeline.head == head and win.timeline.value == 40
    # 그 시점부터 다시 돌리면 분기가 생긴다
    win.set_speed(1)
    win.play()
    wait_until(app, lambda: len(r.branches) == 2 and win.model.branch == 1, 5, "분기 생성")
    win.pause()
    spin(app, 0.4)
    assert win.branches.list.count() == 2
    assert "분기 1" in win.sb_branch.text()
    assert win.model.status["memory"] > 0 and "MB" in win.branches.memory.text()
    # 분기 목록에서 원본으로
    item = win.branches.list.item(0)
    win.branches.list.itemClicked.emit(item)
    wait_until(app, lambda: r.branch_id == 0 and r.step_count == head and win.model.branch == 0, 5, "분기 전환")
    spin(app, 0.2)
    assert win.model.series["population"].n == len(r.series("population")[0])


def test_events_toast_marker_and_log(app, win):
    r = runner_of(win)
    win.fast_forward()
    wait_until(app, lambda: any(n["type"] == "ff_done" for n in win.notes_seen), 10, "다음 사건까지")
    assert win.model.mode == "pause" or win.client.worker.mode == "pause"
    assert win.toasts_shown and win.world_pane.visible_toasts()
    ev = next(n["event"] for n in win.notes_seen if n["type"] == "ff_done")
    assert ev["step"] == r.step_count
    run_steps(app, win, 120)
    spin(app, 0.3)
    notify = [e for e in r.events() if e.notify]
    assert len(win.timeline.notify) == len(notify) >= 2
    # 타임라인의 사건 표시를 누르면 그 시점으로
    e0 = win.timeline.notify[0]
    QtTest.QTest.mouseClick(win.timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                            win.timeline.marker_pos(e0))
    wait_until(app, lambda: r.step_count == e0["step"], 5, "사건 표시 누르기")
    # 알림(토스트)을 누르면 그 시점으로
    head = r.branch.head
    win.request_seek(head)
    wait_until(app, lambda: r.step_count == head, 5)
    t = win.world_pane.show_toast(win.timeline.notify[-1], "시험")
    QtTest.QTest.mouseClick(t, Qt.MouseButton.LeftButton)
    wait_until(app, lambda: r.step_count == win.timeline.notify[-1]["step"], 5, "토스트 누르기")
    # 사건 기록 줄을 누르면 그 시점으로
    log = win.event_log
    assert log.table.rowCount() >= 2
    row = next(i for i, e in enumerate(log.rows) if e["notify"])
    log.table.cellClicked.emit(row, 0)
    wait_until(app, lambda: r.step_count == log.rows[row]["step"], 5, "사건 기록 누르기")


def test_presets_save_and_load(app, win, tmp_path, monkeypatch):
    monkeypatch.setenv("LEAPS_HOME", str(tmp_path))
    r = runner_of(win)
    win.params.controls["food_value"].user_set(6.5)
    wait_until(app, lambda: r.exp.config["food_value"] == 6.5, 5)
    win.params.controls["n_init"].user_set(20)  # 재시작 필요 값도 프리셋에 들어간다
    path = win.save_preset("내 설정")
    assert path and os.path.exists(path)
    assert (tmp_path / "presets" / "demo" / "내 설정.yaml").exists()
    texts = [win.preset_combo.itemText(i) for i in range(win.preset_combo.count())]
    assert "★ 내 설정" in texts
    win.params.controls["food_value"].user_set(3.0)
    wait_until(app, lambda: r.exp.config["food_value"] == 3.0, 5)
    run_steps(app, win, 10)
    idx = texts.index("★ 내 설정")
    win._on_preset_activated(idx)
    wait_until(app, lambda: r.exp.config["food_value"] == 6.5 and r.exp.config["n_init"] == 20
               and r.step_count == 0, 5, "내 프리셋 적용")
    wait_until(app, lambda: win.params.controls["food_value"].value() == 6.5, 5, "슬라이더 동기화")
    # 클래스 프리셋
    i_quick = [win.preset_combo.itemText(i) for i in range(win.preset_combo.count())].index("quick")
    win._on_preset_activated(i_quick)
    wait_until(app, lambda: r.exp.config["size"] == 48 and r.preset == "quick", 5, "quick 프리셋")
    wait_until(app, lambda: win.params.controls["size"].value() == 48, 5)
    # 시드 입력 + 재시작
    win.seed_spin.setValue(5)
    win.restart()
    wait_until(app, lambda: r.seed == 5 and r.step_count == 0, 5, "시드")


def test_switch_experiment_and_all_panel_kinds(app, extra_experiments):
    w = open_window(app, "demo")
    try:
        wait_until(app, lambda: w.registry_items, 15, "실험 목록 검사")
        for exp_id, d in w.registry_items.items():
            it = w._exp_item(exp_id)
            if it is not None:
                assert it.isEnabled() == d["ok"], exp_id  # 불러오기 실패한 실험은 회색
        assert w.registry_items["vdemo"]["ok"]
        it = w._exp_item("vdemo")
        w.exp_combo.setCurrentIndex(it.row())
        w._on_exp_activated(it.row())
        wait_until(app, lambda: w.model.exp_id == "vdemo" and w.model.image is not None, 10, "실험 전환")
        assert len(w.panels.panels) == len(PanelDemo.panels)
        assert w.panels.tabs is not None  # 패널이 많으면 탭
        run_steps(app, w, 30)
        spin(app, 0.5)
        kinds = {p.spec.kind: p for p in w.panels.panels}
        for k in ("table", "gallery", "image", "bars", "heatmap"):
            assert kinds[k].updates > 0, k
        tab = next(p for p in w.panels.panels if p.spec.kind == "table")
        assert tab.table.rowCount() == 2 and tab.table.item(0, 1).text() == "마리"
        gal = next(p for p in w.panels.panels if p.spec.kind == "gallery")
        assert gal.list.count() == 2
        logp = next(p for p in w.panels.panels if p.spec.id == "logpop")
        assert logp.vlines and logp.vlines[0].isVisible()
        assert "모든 패널" in w.windowTitle()
        # 다시 데모로
        w.load_experiment("demo")
        wait_until(app, lambda: w.model.exp_id == "demo" and len(w.panels.panels) == len(Demo.panels), 10)
        # 없는 실험: 오류 알림 후 그대로
        w.load_experiment("없는실험")
        wait_until(app, lambda: w.errors, 5, "불러오기 실패 알림")
        w.errors.clear()
        assert w.model.exp_id == "demo" and w.client.alive
    finally:
        close_window(app, w)


def test_worker_crash_dialog_and_restart_inprocess(app, extra_experiments):
    w = open_window(app, "crashy", preset="default", autoplay=True)
    try:
        wait_until(app, lambda: w.fatal is not None, 10, "워커 오류")
        assert "일부러 낸 오류" in w.fatal["traceback"]
        assert w.fatal_dialog is not None and w.fatal_dialog.isVisible()
        assert "RuntimeError" in w.fatal_dialog.text.toPlainText()
        w.fatal_dialog.restart_btn.click()
        wait_until(app, lambda: w.fatal is None and w._hello and w.client.alive and w.model.image is not None,
                   10, "재시작")
        assert w.model.exp_id == "crashy" and w.model.step == 0
    finally:
        close_window(app, w)


# ---------------------------------------------------------------------- 실제 백그라운드 프로세스
def test_background_process_frames(app):
    w = open_window(app, "demo", preset="default", inprocess=False, autoplay=True)
    try:
        assert w.client.proc is not None and w.client.proc.is_alive()
        wait_until(app, lambda: w.model.step >= 20, 20, "프로세스 프레임")
        f0, s0 = w.model.frames, w.model.step
        w.set_speed(0)
        spin(app, 1.5)
        assert w.model.step > s0 + 100 and w.model.frames > f0 + 20
        assert w.model.status.get("backend")
        assert w.model.series["population"].n > 0
        # 조정값 → 워커 → 설정 되돌아옴
        w.params.controls["food_value"].user_set(8.0)
        wait_until(app, lambda: w.model.config.get("food_value") == 8.0, 10, "프로세스 조정값")
        # 들여다보기 (가운데 근처 여러 곳)
        w.pause()
        spin(app, 0.3)
        for x in range(0, 64, 4):
            w._on_world_click(x, 32)
        wait_until(app, lambda: any(n["type"] == "inspect" for n in w.notes_seen), 10, "프로세스 들여다보기")
        assert not w.errors
    finally:
        proc = w.client.proc
        close_window(app, w)
    assert proc is not None and not proc.is_alive()


def test_background_process_death_and_restart(app):
    w = open_window(app, "demo", preset="test", inprocess=False, autoplay=True)
    try:
        wait_until(app, lambda: w.model.step > 0, 20)
        w.client.proc.kill()
        wait_until(app, lambda: w.fatal is not None, 10, "프로세스 죽음 감지")
        assert "종료 코드" in w.fatal["traceback"]
        w.fatal_dialog.restart_btn.click()
        wait_until(app, lambda: w.fatal is None and w._hello and w.model.image is not None, 20, "프로세스 재시작")
        assert w.client.proc.is_alive()
    finally:
        close_window(app, w)


def test_gui_process_does_not_import_torch_or_experiments():
    """화면 프로세스는 실험 모듈도 torch 도 import 하지 않는다 (연산 장치 이름은 워커가 알려 준다)."""
    import subprocess
    import sys

    exp = "e3" if "e3" in registry.available() else "demo"
    code = f"""
import os, sys, time
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PySide6 import QtWidgets
app = QtWidgets.QApplication([])
from leaps.viewer.app import MainWindow
if __name__ == '__main__':
    w = MainWindow({exp!r}, preset='test', inprocess=False, autoplay=True)
    w.show()
    t0 = time.perf_counter()
    while (w.model.image is None or not w.model.status.get('backend')) and time.perf_counter() - t0 < 90:
        app.processEvents(); time.sleep(0.01)
    print('RESULT', w.model.image is not None, w.model.status.get('backend'), 'torch' in sys.modules,
          any(m.startswith('leaps.experiments.') for m in sys.modules), sep='|')
    w.shutdown()
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=150,
                         env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line is not None, out.stdout[-2000:] + out.stderr[-2000:]
    _, got_img, backend, torch_loaded, exp_loaded = line.split("|")
    assert got_img == "True" and backend not in ("", "None")
    assert torch_loaded == "False" and exp_loaded == "False", line


# ---------------------------------------------------------------------- 등록된 모든 실험
@pytest.mark.parametrize("exp_id", registry.available())
def test_open_every_available_experiment(app, exp_id):
    w = open_window(app, exp_id, preset="test", autoplay=True)
    try:
        w.set_speed(0)
        r = runner_of(w)
        end = time.perf_counter() + 4.0
        while time.perf_counter() < end and w.model.step < 30:
            spin(app, 0.05)
        assert w.model.step > 0
        h, wd = w.model.image.shape[:2]
        w.pause()
        spin(app, 0.2)
        w._on_world_click(wd // 2, h // 2)
        spin(app, 0.3)
        tools = list(r.cls.tools)
        if tools:
            w.toolpal.select(tools[0])
            w.world._on_click(wd // 2, h // 2)
            spin(app, 0.3)
            w.toolpal.select(None)
        w.grab()
        assert w.fatal is None, w.fatal and w.fatal["traceback"]
        assert not [e for e in w.errors if e[1]], w.errors  # 실험 코드 오류(트레이스백) 없음
    finally:
        close_window(app, w)


def test_main_entry_point(app, monkeypatch):
    from leaps.viewer import app as app_mod

    def closer():
        for tw in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(tw, app_mod.MainWindow) and tw.isVisible() and tw._hello:
                tw.close()
                QtWidgets.QApplication.instance().quit()
                return
        QtCore.QTimer.singleShot(100, closer)

    QtCore.QTimer.singleShot(300, closer)
    t0 = time.perf_counter()
    rc = app_mod.main("demo", preset="test", seed=1, inprocess=True)
    assert rc == 0 and time.perf_counter() - t0 < 30
