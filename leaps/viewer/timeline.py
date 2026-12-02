"""타임라인: [0, head] 슬라이더 + 사건 표시.

- 끌면 ``seek_requested(step)`` (과거로 가기). 놓으면 ``seek_finished``.
- 알림 사건 표시(위쪽 삼각형)를 누르면 ``event_clicked(step)``. 개입은 아래쪽 작은 눈금.
- 마우스를 올리면 사건 내용을 풍선 도움말로 보여준다.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .style import ACCENT, MUTED, kind_color

Qt = QtCore.Qt


class Timeline(QtWidgets.QWidget):
    seek_requested = QtCore.Signal(int)
    seek_finished = QtCore.Signal(int)
    event_clicked = QtCore.Signal(int)

    MARGIN = 12
    HIT = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(44)
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.head = 0
        self.value = 0
        self.dragging = False
        self.notify: list[dict] = []
        self.interventions: list[dict] = []
        self.kind_labels: dict[str, str] = {}
        self._iv_steps: list[int] = []
        from .model import EventCursor

        self._cursor = EventCursor()
        self.setToolTip("끌어서 과거로 갑니다. 위쪽 표시는 알림 사건, 아래쪽 눈금은 직접 개입입니다.")

    # ------------------------------------------------------------------ 상태
    def set_range(self, head: int) -> None:
        head = max(0, int(head))
        if head != self.head:
            self.head = head
            self.update()

    def set_value(self, step: int) -> None:
        if self.dragging:
            return
        step = int(step)
        if step != self.value:
            self.value = step
            self.update()

    def set_events(self, events: list[dict], kind_labels: dict[str, str] | None = None) -> None:
        """사건 목록 전체로 다시 만든다."""
        self.notify, self.interventions, self._iv_steps = [], [], []
        self._add(events)
        if kind_labels is not None:
            self.kind_labels = kind_labels
        self.update()

    def sync(self, model, kind_labels: dict[str, str] | None = None) -> None:
        """화면 모델에서 새로 덧붙은 사건만 반영한다 (사건이 많아도 프레임마다 전부 훑지 않게)."""
        reset, new = self._cursor.take(model)
        if kind_labels is not None:
            self.kind_labels = kind_labels
        if reset:
            self.notify, self.interventions, self._iv_steps = [], [], []
        if reset or new:
            self._add(new)
            self.update()

    def _add(self, events: list[dict]) -> None:
        for e in events:
            if e["notify"]:
                self.notify.append(e)
            elif e.get("intervention"):
                self.interventions.append(e)
                self._iv_steps.append(int(e["step"]))

    # ------------------------------------------------------------------ 좌표
    def _x0x1(self) -> tuple[float, float]:
        return float(self.MARGIN), float(max(self.MARGIN + 1, self.width() - self.MARGIN))

    def step_to_x(self, step: float) -> float:
        x0, x1 = self._x0x1()
        if self.head <= 0:
            return x0
        return x0 + (x1 - x0) * float(step) / float(self.head)

    def x_to_step(self, x: float) -> int:
        x0, x1 = self._x0x1()
        if self.head <= 0:
            return 0
        t = (x - x0) / (x1 - x0)
        return int(round(min(1.0, max(0.0, t)) * self.head))

    def _track_y(self) -> int:
        return int(self.height() * 0.55)

    def marker_at(self, pos: QtCore.QPointF) -> dict | None:
        """위치 근처의 알림 사건 (가장 가까운 것)."""
        best, bd = None, self.HIT + 1
        ty = self._track_y()
        if pos.y() > ty + 4:
            return None
        for e in self.notify:
            d = abs(self.step_to_x(e["step"]) - pos.x())
            if d < bd:
                best, bd = e, d
        return best

    def marker_pos(self, event: dict) -> QtCore.QPoint:
        """시험용: 사건 표시의 위젯 좌표."""
        return QtCore.QPoint(int(round(self.step_to_x(event["step"]))), self._track_y() - 9)

    # ------------------------------------------------------------------ 그리기
    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        x0, x1 = self._x0x1()
        ty = self._track_y()
        # 트랙
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor("#2a2e36"))
        p.drawRoundedRect(QtCore.QRectF(x0, ty - 3, x1 - x0, 6), 3, 3)
        xv = self.step_to_x(min(self.value, self.head))
        p.setBrush(QtGui.QColor(ACCENT))
        p.drawRoundedRect(QtCore.QRectF(x0, ty - 3, max(0.0, xv - x0), 6), 3, 3)
        if self.value < self.head:  # 과거를 보는 중: 앞으로의 기록은 흐리게
            p.setBrush(QtGui.QColor(76, 155, 232, 70))
            p.drawRect(QtCore.QRectF(xv, ty - 3, x1 - xv, 6))
        # 개입 눈금 (같은 픽셀은 한 번만)
        if self._iv_steps and self.head > 0:
            steps = np.asarray(self._iv_steps[-20000:], dtype=np.float64)
            xs = np.unique(np.round(x0 + (x1 - x0) * steps / self.head).astype(np.int64))
            p.setPen(QtGui.QPen(QtGui.QColor(MUTED), 1))
            for x in xs[-2000:]:
                p.drawLine(int(x), ty + 5, int(x), ty + 10)
        # 알림 사건 표시
        for e in self.notify:
            x = self.step_to_x(e["step"])
            col = QtGui.QColor(kind_color(e["kind"]))
            p.setPen(QtGui.QPen(col.darker(150), 1))
            p.setBrush(col)
            tri = QtGui.QPolygonF([QtCore.QPointF(x - 5, ty - 14), QtCore.QPointF(x + 5, ty - 14),
                                   QtCore.QPointF(x, ty - 5)])
            p.drawPolygon(tri)
        # 손잡이
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.5))
        p.setBrush(QtGui.QColor(ACCENT))
        p.drawEllipse(QtCore.QPointF(xv, ty), 6, 6)
        p.end()

    # ------------------------------------------------------------------ 마우스
    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pos = ev.position()
        hit = self.marker_at(pos)
        if hit is not None:
            self.event_clicked.emit(int(hit["step"]))
            return
        self.dragging = True
        self._drag_to(pos.x())

    def mouseMoveEvent(self, ev):  # noqa: N802
        pos = ev.position()
        if self.dragging:
            self._drag_to(pos.x())
            return
        hit = self.marker_at(pos)
        if hit is not None:
            near = [e for e in self.notify if abs(self.step_to_x(e["step"]) - self.step_to_x(hit["step"])) < 3]
            lines = [f"스텝 {e['step']:,} · {self.kind_labels.get(e['kind'], e['kind'])}: {e['message']}"
                     for e in near[:6]]
            QtWidgets.QToolTip.showText(ev.globalPosition().toPoint(), "\n".join(lines), self)
        else:
            s = self.x_to_step(pos.x())
            QtWidgets.QToolTip.showText(ev.globalPosition().toPoint(), f"스텝 {s:,}", self)

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if self.dragging and ev.button() == Qt.MouseButton.LeftButton:
            self._drag_to(ev.position().x())
            self.dragging = False
            self.seek_finished.emit(self.value)

    def _drag_to(self, x: float) -> None:
        s = self.x_to_step(x)
        if s != self.value:
            self.value = s
            self.update()
        self.seek_requested.emit(s)
