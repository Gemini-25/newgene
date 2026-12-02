"""세계 화면: pyqtgraph ImageItem (가장 가까운 이웃 확대, 종횡비 고정, image[y, x] 좌표 그대로).

- 들여다보기 모드: 왼쪽 클릭 → ``clicked(x, y)``. 왼쪽 끌기 = 화면 이동, 휠 = 확대.
- 도구 모드: 왼쪽 클릭/끌기 → ``stroke(x, y, first)``. 가운데 끌기 = 화면 이동.
- OpenGL 을 쓸 수 있으면 뷰포트를 QOpenGLWidget 으로(이미지가 텍스처로 그려진다), 아니면 일반 렌더.
- 알림(토스트)은 세계 화면 위에 겹쳐 띄우고, 누르면 ``toast_clicked(step)``.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .style import ACCENT, WARN, kind_color, opengl_available

Qt = QtCore.Qt


class _WorldViewBox(pg.ViewBox):
    def __init__(self, owner: "WorldView"):
        super().__init__(lockAspect=True, invertY=True, enableMenu=False)
        self.owner = owner

    def cell_at(self, scene_pos) -> tuple[int, int]:
        p = self.mapSceneToView(scene_pos)
        return int(math.floor(p.x())), int(math.floor(p.y()))

    def mouseClickEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            x, y = self.cell_at(ev.scenePos())
            self.owner._on_click(x, y)
        elif ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            self.owner.show_all()
        else:
            super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):  # noqa: N802
        if self.owner.tool is not None and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            if ev.isStart():
                x, y = self.cell_at(ev.buttonDownScenePos())
                self.owner._on_stroke(x, y, True)
            x, y = self.cell_at(ev.scenePos())
            self.owner._on_stroke(x, y, False)
            if ev.isFinish():
                self.owner._stroke_last = None
            return
        super().mouseDragEvent(ev, axis)


class WorldView(pg.GraphicsView):
    clicked = QtCore.Signal(int, int)
    stroke = QtCore.Signal(int, int, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gl = False
        if opengl_available():
            try:
                self.useOpenGL(True)
                # QOpenGLWidget 뷰포트는 부분 갱신을 못 하므로 전체 갱신
                self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
                self.gl = True
            except Exception:  # noqa: BLE001
                self.useOpenGL(False)
                self.gl = False
        self.vb = _WorldViewBox(self)
        self.setCentralItem(self.vb)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.img.setAutoDownsample(False)
        self.vb.addItem(self.img)
        self.shape: tuple[int, int] | None = None   # (H, W)
        self.tool: str | None = None
        self.radius = 2
        self._stroke_last: tuple[int, int] | None = None
        self.hover_cell: tuple[int, int] | None = None
        # 선택 표시
        self.marker = QtWidgets.QGraphicsRectItem(0, 0, 1, 1)
        pen = pg.mkPen(WARN, width=2)
        pen.setCosmetic(True)
        self.marker.setPen(pen)
        self.marker.setZValue(10)
        self.marker.hide()
        self.vb.addItem(self.marker, ignoreBounds=True)
        # 붓 커서
        self.brush_cursor = QtWidgets.QGraphicsEllipseItem(0, 0, 1, 1)
        cpen = pg.mkPen(ACCENT, width=1, style=Qt.PenStyle.DashLine)
        cpen.setCosmetic(True)
        self.brush_cursor.setPen(cpen)
        self.brush_cursor.setZValue(11)
        self.brush_cursor.hide()
        self.vb.addItem(self.brush_cursor, ignoreBounds=True)
        self.scene().sigMouseMoved.connect(self._on_hover)
        self.setMinimumSize(240, 240)
        self.setToolTip("")

    # ------------------------------------------------------------------ 이미지
    def set_image(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        if self.gl:
            self._check_gl()
        self.img.setImage(img, autoLevels=False, levels=None, autoDownsample=False)
        if self.shape != (h, w):
            self.shape = (h, w)
            self.show_all()

    def _check_gl(self) -> None:
        """OpenGL 뷰포트가 실제로 초기화됐는지 확인하고, 안 됐으면 일반 렌더로 떨어진다.

        (문맥은 만들어져도 QOpenGLWidget 을 못 쓰는 플랫폼이 있다.)
        """
        if not self.isVisible():
            return
        self._gl_checks = getattr(self, "_gl_checks", 0) + 1
        if self._gl_checks < 6:
            return
        vp = self.viewport()
        ok = bool(getattr(vp, "isValid", lambda: False)())
        if not ok:
            self.useOpenGL(False)
            self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
            self.gl = False
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor if self.tool is None else
                                      Qt.CursorShape.CrossCursor)
        else:
            self._gl_checks = -10 ** 9  # 확인 끝

    def show_all(self) -> None:
        if self.shape is None:
            return
        h, w = self.shape
        self.vb.setRange(xRange=(0, w), yRange=(0, h), padding=0.02)

    def center_on(self, x: float, y: float, window: float | None = None) -> None:
        """(x, y) 칸을 화면 가운데로. window 를 주면 그 칸 수만큼 보이게 확대한다."""
        (x0, x1), (y0, y1) = self.vb.viewRange()
        cx, cy = x + 0.5, y + 0.5
        if window is not None:
            hw = hh = window / 2.0
        else:
            hw, hh = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        self.vb.setRange(xRange=(cx - hw, cx + hw), yRange=(cy - hh, cy + hh), padding=0)

    def view_center(self) -> tuple[float, float]:
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0

    def set_marker(self, pos: tuple[int, int] | None, dead: bool = False) -> None:
        if pos is None:
            self.marker.hide()
            return
        x, y = pos
        self.marker.setRect(QtCore.QRectF(x - 1, y - 1, 3, 3))
        pen = pg.mkPen("#888888" if dead else WARN, width=2, style=Qt.PenStyle.DotLine if dead else
                       Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        self.marker.setPen(pen)
        self.marker.show()

    # ------------------------------------------------------------------ 입력
    def inside(self, x: int, y: int) -> bool:
        return self.shape is not None and 0 <= x < self.shape[1] and 0 <= y < self.shape[0]

    def cell_to_widget(self, x: float, y: float) -> QtCore.QPoint:
        """시험용: 칸 (x, y) 가운데의 뷰포트 좌표."""
        sp = self.vb.mapViewToScene(QtCore.QPointF(x + 0.5, y + 0.5))
        return self.mapFromScene(sp)

    def set_tool(self, tool: str | None) -> None:
        self.tool = tool
        self._stroke_last = None
        if tool is None:
            self.brush_cursor.hide()
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def set_radius(self, r: int) -> None:
        self.radius = max(0, int(r))

    def _on_click(self, x: int, y: int) -> None:
        if not self.inside(x, y):
            return
        if self.tool is None:
            self.clicked.emit(x, y)
        else:
            self._stroke_last = None
            self._on_stroke(x, y, True)
            self._stroke_last = None

    def _on_stroke(self, x: int, y: int, first: bool) -> None:
        if not self.inside(x, y):
            return
        if not first and self._stroke_last is not None:
            lx, ly = self._stroke_last
            if (x - lx) ** 2 + (y - ly) ** 2 < max(1, self.radius) ** 2:
                return  # 붓 간격만큼 움직였을 때만
        self._stroke_last = (x, y)
        self.stroke.emit(x, y, first)

    def _on_hover(self, scene_pos) -> None:
        if self.shape is None:
            return
        x, y = self.vb.cell_at(scene_pos)
        if self.tool is not None and self.inside(x, y):
            r = self.radius
            self.brush_cursor.setRect(QtCore.QRectF(x + 0.5 - r - 0.5, y + 0.5 - r - 0.5, 2 * r + 1, 2 * r + 1))
            self.brush_cursor.show()
        else:
            self.brush_cursor.hide()
        if self.inside(x, y):
            self.hover_cell = (x, y)
        else:
            self.hover_cell = None


class Toast(QtWidgets.QFrame):
    clicked = QtCore.Signal(int)

    def __init__(self, parent, event: dict, label: str):
        super().__init__(parent)
        self.setObjectName("toast")
        self.ev_data = event
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(2)
        head = QtWidgets.QLabel(f"<b style='color:{kind_color(event['kind'])}'>●</b> <b>{label}</b>"
                                f" <span style='color:#8b919b'>· 스텝 {event['step']:,}</span>")
        body = QtWidgets.QLabel(event["message"])
        body.setWordWrap(True)
        lay.addWidget(head)
        lay.addWidget(body)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("누르면 이 시점으로 갑니다")
        self.setFixedWidth(300)
        self.adjustSize()

    def mousePressEvent(self, ev):  # noqa: N802
        self.clicked.emit(int(self.ev_data["step"]))
        self.hide()
        self.deleteLater()


class WorldPane(QtWidgets.QWidget):
    """세계 화면 + 겹쳐 띄우는 알림."""

    toast_clicked = QtCore.Signal(int)
    TOAST_MS = 6000
    MAX_TOASTS = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = WorldView(self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.toasts: list[Toast] = []

    def show_toast(self, event: dict, label: str) -> Toast:
        t = Toast(self, event, label)
        t.clicked.connect(self.toast_clicked)
        t.destroyed.connect(lambda *_: self._forget(t))
        self.toasts.append(t)
        while len(self.toasts) > self.MAX_TOASTS:
            old = self.toasts.pop(0)
            old.hide()
            old.deleteLater()
        t.show()
        t.raise_()
        QtCore.QTimer.singleShot(self.TOAST_MS, t, lambda: (t.hide(), t.deleteLater()))
        self._layout_toasts()
        return t

    def visible_toasts(self) -> list[Toast]:
        out = []
        for t in self.toasts:
            try:
                if t.isVisible():
                    out.append(t)
            except RuntimeError:
                continue
        return out

    def _forget(self, t) -> None:
        self.toasts = [x for x in self.toasts if x is not t]
        self._layout_toasts()

    def _layout_toasts(self) -> None:
        y = 8
        for t in list(self.toasts):
            try:
                t.adjustSize()
                t.move(self.width() - t.width() - 10, y)
                y += t.height() + 6
            except RuntimeError:
                continue

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self._layout_toasts()
