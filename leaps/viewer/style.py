"""화면 꾸미기: 한글 글꼴, 어두운 테마, 색, numpy → QImage."""
from __future__ import annotations

import os
import sys
import zlib

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

BG = "#16181d"
PANEL_BG = "#1d2026"
FG = "#d6d9de"
MUTED = "#8b919b"
ACCENT = "#4c9be8"
WARN = "#f2a33a"
DANGER = "#e15759"
OK = "#59a14f"

# 계열 색 (선 그래프·유전자 구간)
SERIES_COLORS = ["#4c9be8", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#edc948", "#76b7b2", "#ff9da7",
                 "#9c755f", "#bab0ac"]

# 한글 글꼴 후보 (먼저 있는 것)
FONT_CANDIDATES = {
    "win32": ["Malgun Gothic", "맑은 고딕", "Gulim", "Dotum"],
    "darwin": ["Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR"],
    "linux": ["Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "NanumBarunGothic", "UnDotum",
              "Noto Sans CJK JP", "Noto Sans CJK SC", "Baekmuk Gulim", "DejaVu Sans"],
}


def series_color(i: int) -> str:
    return SERIES_COLORS[i % len(SERIES_COLORS)]


def kind_color(kind: str) -> str:
    """사건 종류마다 고정된 색."""
    return SERIES_COLORS[zlib.crc32(kind.encode("utf-8")) % len(SERIES_COLORS)]


def pick_font_family() -> str | None:
    fams = set(QtGui.QFontDatabase.families())
    plat = "win32" if sys.platform.startswith("win") else ("darwin" if sys.platform == "darwin" else "linux")
    for name in FONT_CANDIDATES[plat] + FONT_CANDIDATES["linux"]:
        if name in fams:
            return name
    return None


_GL_OK: bool | None = None


def opengl_available() -> bool:
    """세계 화면에 OpenGL 을 쓸 수 있는지. LEAPS_OPENGL=0 이면 끈다, 1 이면 (만들 수만 있으면) 켠다.

    오프스크린·minimal 플랫폼이나 OpenGL 문맥을 만들 수 없으면 일반(래스터) 렌더로 떨어진다.
    """
    global _GL_OK
    if _GL_OK is not None:
        return _GL_OK
    env = os.environ.get("LEAPS_OPENGL", "auto").lower()
    ok = False
    if env not in ("0", "false", "off", "no"):
        app = QtWidgets.QApplication.instance()
        plat = app.platformName() if app is not None else ""
        if plat not in ("offscreen", "minimal", "vnc") or env in ("1", "true", "on", "yes"):
            try:
                ctx = QtGui.QOpenGLContext()
                ok = bool(ctx.create())
                del ctx
            except Exception:  # noqa: BLE001
                ok = False
    _GL_OK = ok
    return ok


def setup_application(app: QtWidgets.QApplication) -> None:
    pg.setConfigOptions(imageAxisOrder="row-major", antialias=False, background=BG, foreground=FG,
                        useOpenGL=False)
    if getattr(app, "_leaps_styled", False):
        return
    app._leaps_styled = True  # type: ignore[attr-defined]
    app.setStyle("Fusion")
    fam = pick_font_family()
    if fam:
        f = QtGui.QFont(fam)
        f.setPointSizeF(9.5 if sys.platform.startswith("win") else 10.0)
        app.setFont(f)
    pal = QtGui.QPalette()
    c = QtGui.QColor
    R = QtGui.QPalette.ColorRole
    pal.setColor(R.Window, c(BG))
    pal.setColor(R.WindowText, c(FG))
    pal.setColor(R.Base, c("#111317"))
    pal.setColor(R.AlternateBase, c(PANEL_BG))
    pal.setColor(R.ToolTipBase, c("#2a2e36"))
    pal.setColor(R.ToolTipText, c(FG))
    pal.setColor(R.Text, c(FG))
    pal.setColor(R.Button, c("#262a31"))
    pal.setColor(R.ButtonText, c(FG))
    pal.setColor(R.BrightText, c("#ffffff"))
    pal.setColor(R.Highlight, c(ACCENT))
    pal.setColor(R.HighlightedText, c("#ffffff"))
    pal.setColor(R.Link, c(ACCENT))
    pal.setColor(R.PlaceholderText, c(MUTED))
    for role in (R.WindowText, R.Text, R.ButtonText):
        pal.setColor(QtGui.QPalette.ColorGroup.Disabled, role, c("#5d626b"))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QToolTip {{ color: {FG}; background: #2a2e36; border: 1px solid #3a3f48; }}
        QGroupBox {{ border: 1px solid #2c3038; border-radius: 4px; margin-top: 14px; padding-top: 4px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {MUTED}; }}
        QDockWidget::title {{ background: #20232a; padding: 4px 8px; }}
        QToolButton:checked, QPushButton:checked {{ background: #2f5d8a; border: 1px solid {ACCENT}; }}
        QPushButton#restartPending {{ background: #6b4a12; border: 1px solid {WARN}; }}
        QLabel#pendingMark {{ color: {WARN}; }}
        QLabel#muted {{ color: {MUTED}; }}
        QFrame#toast {{ background: rgba(32, 36, 44, 235); border: 1px solid {ACCENT}; border-radius: 6px; }}
        QStatusBar QLabel {{ padding: 0 6px; }}
    """)


def rgb_to_qimage(arr: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    if a.ndim == 2:
        a = np.ascontiguousarray(np.repeat(a[:, :, None], 3, axis=2))
    h, w = a.shape[:2]
    img = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
    return img.copy()


def rgb_to_pixmap(arr: np.ndarray, max_side: int | None = None) -> QtGui.QPixmap:
    pm = QtGui.QPixmap.fromImage(rgb_to_qimage(arr))
    if max_side:
        pm = pm.scaled(max_side, max_side, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                       QtCore.Qt.TransformationMode.FastTransformation)
    return pm


class ImageLabel(QtWidgets.QLabel):
    """그림을 종횡비를 지키며 가장 가까운 이웃으로 확대해 보여준다."""

    def __init__(self, parent=None, min_size: int = 64):
        super().__init__(parent)
        self._pm: QtGui.QPixmap | None = None
        self.setMinimumSize(min_size, min_size)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)

    def set_array(self, arr: np.ndarray | None) -> None:
        if arr is None:
            self._pm = None
            self.clear()
            return
        self._pm = QtGui.QPixmap.fromImage(rgb_to_qimage(arr))
        self._rescale()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self._rescale()

    def _rescale(self) -> None:
        if self._pm is None or self._pm.isNull():
            return
        s = self.size()
        self.setPixmap(self._pm.scaled(max(1, s.width() - 2), max(1, s.height() - 2),
                                       QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                       QtCore.Qt.TransformationMode.FastTransformation))
