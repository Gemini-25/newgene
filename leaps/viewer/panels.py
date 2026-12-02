"""실험이 선언한 PanelSpec 을 그대로 그린다 (실험은 Qt 코드를 쓰지 않는다).

    line    : 지표 시계열 (x = 스텝 또는 세대), 범례, vlines 사건 세로선, ylim, log_y
    heatmap : {"data": 2D [행, 열], "rows", "cols", "levels", "xlabel", "ylabel"}
    table   : {"rows", "cols", "cells"}
    gallery : {"images": [...], "captions": [...]}
    image   : {"image", "caption"}
    bars    : {"labels", "values"}
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .style import FG, MUTED, ImageLabel, kind_color, rgb_to_pixmap, series_color

Qt = QtCore.Qt
MAX_VLINES = 300


def _plot_widget(title: str) -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.setMenuEnabled(False)
    w.getPlotItem().hideButtons()
    w.showGrid(x=True, y=True, alpha=0.15)
    return w


def _ticks(labels, limit: int = 40):
    labels = list(labels or [])
    if not labels or len(labels) > limit:
        return None
    return [[(i + 0.5, str(lab)) for i, lab in enumerate(labels)]]


class PanelBase(QtWidgets.QFrame):
    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(6, 4, 6, 6)
        self.lay.setSpacing(2)
        self.title = QtWidgets.QLabel(f"<b>{spec.title}</b>")
        self.lay.addWidget(self.title)
        self.setMinimumHeight(180)
        self.updates = 0

    def update_from(self, model) -> None:  # pragma: no cover - 하위 클래스
        raise NotImplementedError

    def _source(self, model) -> Any:
        return (model.panels or {}).get(self.spec.source)


class LinePanel(PanelBase):
    def __init__(self, spec, kind_labels: dict, parent=None):
        super().__init__(spec, parent)
        self.kind_labels = kind_labels
        self.plot = _plot_widget(spec.title)
        self.lay.addWidget(self.plot)
        pi = self.plot.getPlotItem()
        pi.setLabel("bottom", "세대" if spec.x == "generation" else "스텝")
        labels = list(spec.labels) + list(spec.series[len(spec.labels):])
        if len(spec.series) > 1 or spec.labels:
            pi.addLegend(offset=(6, 4), labelTextColor=FG, brush=pg.mkBrush(22, 24, 29, 200))
        self.curves = {}
        for i, key in enumerate(spec.series):
            c = pi.plot([], [], name=labels[i] if i < len(labels) else key, pen=pg.mkPen(series_color(i), width=1.6),
                        connect="finite")
            self.curves[key] = c
        pi.setDownsampling(auto=True, mode="peak")
        pi.setClipToView(True)
        if spec.log_y:
            pi.setLogMode(y=True)
        if spec.ylim is not None:
            lo, hi = spec.ylim
            if spec.log_y:
                lo, hi = np.log10(max(lo, 1e-12)), np.log10(max(hi, 1e-12))
            pi.setYRange(lo, hi, padding=0)
            pi.enableAutoRange(axis="y", enable=False)
        self.vlines: list[pg.InfiniteLine] = []
        self._versions: dict[str, int] = {}
        from .model import EventCursor

        self._cursor = EventCursor()
        self._vl_events: list[dict] = []

    def update_from(self, model) -> None:
        spec = self.spec
        changed = False
        for key, curve in self.curves.items():
            store = model.series.get(key)
            ver = store.version if store is not None else None
            if self._versions.get(key) == ver:
                continue
            self._versions[key] = ver
            changed = True
            if store is None or store.n == 0:
                curve.setData([], [])
                continue
            x = store.steps if spec.x == "step" else store.gens
            y = store.values
            if spec.log_y:
                y = np.where(y > 0, y, np.nan)
            curve.setData(x.astype(np.float64), y)
        if spec.vlines:
            reset, new = self._cursor.take(model)
            if reset:
                self._vl_events = []
            add = [e for e in new if e["kind"] in spec.vlines]
            if reset or add:
                self._vl_events.extend(add)
                self._set_vlines(self._vl_events[-MAX_VLINES:])
        if changed:
            self.updates += 1

    def _set_vlines(self, evs: list[dict]) -> None:
        pi = self.plot.getPlotItem()
        while len(self.vlines) < len(evs):
            ln = pg.InfiniteLine(angle=90, movable=False)
            pi.addItem(ln, ignoreBounds=True)
            self.vlines.append(ln)
        for i, ln in enumerate(self.vlines):
            if i < len(evs):
                e = evs[i]
                x = e["generation"] if self.spec.x == "generation" else e["step"]
                ln.setPen(pg.mkPen(kind_color(e["kind"]), width=1, style=Qt.PenStyle.DashLine))
                ln.setPos(x)
                ln.setToolTip(f"{self.kind_labels.get(e['kind'], e['kind'])}: {e['message']}")
                ln.show()
            else:
                ln.hide()


class HeatmapPanel(PanelBase):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.plot = _plot_widget(spec.title)
        self.lay.addWidget(self.plot)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.img.setColorMap(pg.colormap.get("viridis"))
        self.plot.addItem(self.img)
        self.plot.getPlotItem().getViewBox().setDefaultPadding(0.0)
        self._labels = None
        self._shape = None

    def update_from(self, model) -> None:
        d = self._source(model)
        if not isinstance(d, dict) or d.get("data") is None:
            return
        a = np.asarray(d["data"], dtype=np.float64)
        if a.ndim != 2 or a.size == 0:
            return
        lv = d.get("levels")
        if lv is None:
            fin = a[np.isfinite(a)]
            lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
            if hi <= lo:
                hi = lo + 1.0
            lv = (lo, hi)
        self.img.setImage(a, levels=tuple(float(v) for v in lv), autoLevels=False)
        if self._shape != a.shape:
            self._shape = a.shape
            self.plot.getPlotItem().getViewBox().autoRange(padding=0)
        labels = (d.get("xlabel", ""), d.get("ylabel", ""), tuple(map(str, d.get("cols") or ())),
                  tuple(map(str, d.get("rows") or ())))
        if labels != self._labels:
            self._labels = labels
            pi = self.plot.getPlotItem()
            pi.setLabel("bottom", labels[0])
            pi.setLabel("left", labels[1])
            pi.getAxis("bottom").setTicks(_ticks(labels[2]))
            pi.getAxis("left").setTicks(_ticks(labels[3]))
        self.updates += 1


class TablePanel(PanelBase):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.lay.addWidget(self.table)
        self._sig = None

    def update_from(self, model) -> None:
        d = self._source(model)
        if not isinstance(d, dict):
            return
        cells = d.get("cells") or []
        rows = [str(r) for r in (d.get("rows") or [])]
        cols = [str(c) for c in (d.get("cols") or [])]
        sig = repr((rows, cols, cells))
        if sig == self._sig:
            return
        self._sig = sig
        nr = max(len(rows), len(cells))
        nc = max(len(cols), max((len(r) for r in cells), default=0))
        t = self.table
        t.setRowCount(nr)
        t.setColumnCount(nc)
        if cols:
            t.setHorizontalHeaderLabels(cols + [""] * (nc - len(cols)))
        if rows:
            t.setVerticalHeaderLabels(rows + [""] * (nr - len(rows)))
        for i, row in enumerate(cells):
            for j, v in enumerate(row):
                txt = f"{v:.4g}" if isinstance(v, float) else str(v)
                it = t.item(i, j)
                if it is None:
                    it = QtWidgets.QTableWidgetItem(txt)
                    t.setItem(i, j, it)
                elif it.text() != txt:
                    it.setText(txt)
        t.resizeColumnsToContents()
        self.updates += 1


class GalleryPanel(PanelBase):
    THUMB = 96

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.list = QtWidgets.QListWidget()
        self.list.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.list.setMovement(QtWidgets.QListView.Movement.Static)
        self.list.setIconSize(QtCore.QSize(self.THUMB, self.THUMB))
        self.list.setSpacing(4)
        self.list.setWordWrap(True)
        self.lay.addWidget(self.list)
        self._ident = None

    def update_from(self, model) -> None:
        d = self._source(model)
        if not isinstance(d, dict):
            return
        images = list(d.get("images") or [])
        caps = [str(c) for c in (d.get("captions") or [])]
        if model.panels_version == self._ident:
            return
        self._ident = model.panels_version
        lw = self.list
        while lw.count() > len(images):
            lw.takeItem(lw.count() - 1)
        for i, im in enumerate(images):
            try:
                pm = rgb_to_pixmap(np.asarray(im), self.THUMB)
            except Exception:  # noqa: BLE001
                continue
            cap = caps[i] if i < len(caps) else ""
            if i < lw.count():
                it = lw.item(i)
                it.setIcon(QtGui.QIcon(pm))
                it.setText(cap)
            else:
                it = QtWidgets.QListWidgetItem(QtGui.QIcon(pm), cap)
                it.setSizeHint(QtCore.QSize(self.THUMB + 16, self.THUMB + 36))
                lw.addItem(it)
        self.updates += 1


class ImagePanel(PanelBase):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.image = ImageLabel(min_size=120)
        self.caption = QtWidgets.QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lay.addWidget(self.image, 1)
        self.lay.addWidget(self.caption)
        self._ident = None

    def update_from(self, model) -> None:
        d = self._source(model)
        if not isinstance(d, dict) or model.panels_version == self._ident:
            return
        self._ident = model.panels_version
        im = d.get("image")
        self.image.set_array(None if im is None else np.asarray(im))
        self.caption.setText(str(d.get("caption", "")))
        self.updates += 1


class BarsPanel(PanelBase):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.plot = _plot_widget(spec.title)
        self.lay.addWidget(self.plot)
        self.bars = pg.BarGraphItem(x=[], height=[], width=0.7, brush=series_color(0), pen=None)
        self.plot.addItem(self.bars)
        self._labels = None
        self._sig = None

    def update_from(self, model) -> None:
        d = self._source(model)
        if not isinstance(d, dict):
            return
        labels = [str(x) for x in (d.get("labels") or [])]
        vals = np.asarray(d.get("values") or [], dtype=np.float64).ravel()
        n = min(len(labels), len(vals)) if labels else len(vals)
        vals = np.nan_to_num(vals[:n])
        sig = (tuple(labels[:n]), vals.tobytes())
        if sig == self._sig:
            return
        self._sig = sig
        x = np.arange(n, dtype=np.float64)
        brushes = [pg.mkBrush(series_color(0) if v >= 0 else series_color(3)) for v in vals]
        self.bars.setOpts(x=x, height=vals, width=0.7, brushes=brushes)
        if tuple(labels[:n]) != self._labels:
            self._labels = tuple(labels[:n])
            ax = self.plot.getPlotItem().getAxis("bottom")
            ax.setTicks([[(float(i), lab) for i, lab in enumerate(self._labels)]] if n <= 40 else None)
        self.plot.getPlotItem().getViewBox().autoRange()
        self.updates += 1


class UnknownPanel(PanelBase):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        lab = QtWidgets.QLabel(f"알 수 없는 패널 종류: {spec.kind}")
        lab.setStyleSheet(f"color: {MUTED}")
        self.lay.addWidget(lab)
        self.setMinimumHeight(60)

    def update_from(self, model) -> None:
        pass


def make_panel(spec, kind_labels: dict) -> PanelBase:
    k = spec.kind
    if k == "line":
        return LinePanel(spec, kind_labels)
    if k == "heatmap":
        return HeatmapPanel(spec)
    if k == "table":
        return TablePanel(spec)
    if k == "gallery":
        return GalleryPanel(spec)
    if k == "image":
        return ImagePanel(spec)
    if k == "bars":
        return BarsPanel(spec)
    return UnknownPanel(spec)


class PanelArea(QtWidgets.QWidget):
    """패널들을 담는다. 4개 이하면 세로로 쌓아 스크롤, 그보다 많으면 탭(탭마다 최대 3개)."""

    PER_TAB = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.panels: list[PanelBase] = []
        self._container: QtWidgets.QWidget | None = None
        self.tabs: QtWidgets.QTabWidget | None = None

    def build(self, specs, kind_labels: dict) -> None:
        if self._container is not None:
            self.lay.removeWidget(self._container)
            self._container.deleteLater()
        self.panels = [make_panel(s, kind_labels) for s in specs]
        self.tabs = None
        if len(self.panels) <= 4:
            self._container = self._scroll(self.panels)
        else:
            self.tabs = QtWidgets.QTabWidget()
            for i in range(0, len(self.panels), self.PER_TAB):
                chunk = self.panels[i:i + self.PER_TAB]
                first = chunk[0].spec.title
                if len(first) > 14:
                    first = first[:13] + "…"
                name = first + (f" 외 {len(chunk) - 1}" if len(chunk) > 1 else "")
                self.tabs.addTab(self._scroll(chunk), name)
            self._container = self.tabs
        self.lay.addWidget(self._container)

    @staticmethod
    def _scroll(panels) -> QtWidgets.QScrollArea:
        inner = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(6)
        for p in panels:
            v.addWidget(p, 1)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sc.setWidget(inner)
        return sc

    def update_from(self, model, lines: bool = True, others: bool = True) -> None:
        for p in self.panels:
            if isinstance(p, LinePanel):
                if lines:
                    p.update_from(model)
            elif others:
                try:
                    p.update_from(model)
                except Exception:  # noqa: BLE001  잘못된 패널 데이터 하나가 화면 전체를 멈추지 않게
                    import traceback

                    traceback.print_exc()
