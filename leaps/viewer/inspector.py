"""개체 들여다보기 창: 유전자 구간 막대, 뇌 활성 실시간 표시, 조상 계통, 나이·에너지, info 표, 모양 그림."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .style import DANGER, MUTED, OK, ImageLabel, series_color

Qt = QtCore.Qt
BAR_LIMIT = 48       # 이보다 뉴런이 많은 층은 히트맵 한 줄로
GENOME_BAR_LIMIT = 1500


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        if abs(v) >= 1000 or v == int(v):
            return f"{v:,.0f}"
        return f"{v:.3g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def _id_text(v) -> str:
    return f"#{v}" if isinstance(v, int) else str(v)


class GenomeView(pg.PlotWidget):
    """유전자 구간마다 막대 묶음 (구간 사이는 띄우고 색을 바꾼다). 구간 이름은 아래 범례(``legend``)에."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMenuEnabled(False)
        self.getPlotItem().hideButtons()
        self.setMouseEnabled(x=True, y=False)
        self.showGrid(y=True, alpha=0.15)
        self.setMinimumHeight(150)
        self.getPlotItem().getAxis("bottom").setStyle(showValues=False)
        self._items: list = []
        self._layout_sig = None
        self.legend = QtWidgets.QLabel("")
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.TextFormat.RichText)

    def set_genome(self, genome: dict[str, np.ndarray]) -> None:
        sig = tuple((k, len(v)) for k, v in genome.items())
        pi = self.getPlotItem()
        rebuild = sig != self._layout_sig
        if rebuild:
            for it in self._items:
                pi.removeItem(it)
            self._items = []
            self._layout_sig = sig
        x0 = 0.0
        total = sum(len(v) for v in genome.values())
        for i, (name, vals) in enumerate(genome.items()):
            n = len(vals)
            xs = x0 + np.arange(n, dtype=np.float64)
            col = series_color(i)
            vals = np.nan_to_num(np.asarray(vals, dtype=np.float64))
            if rebuild:
                if total <= GENOME_BAR_LIMIT:
                    it = pg.BarGraphItem(x=xs + 0.5, height=vals, width=0.85, brush=col, pen=None)
                else:
                    it = pg.PlotDataItem(xs + 0.5, vals, pen=pg.mkPen(col, width=1))
                pi.addItem(it)
                self._items.append(it)
            else:
                it = self._items[i]
                if isinstance(it, pg.BarGraphItem):
                    it.setOpts(height=vals)
                else:
                    it.setData(xs + 0.5, vals)
            x0 += n + max(1.0, total * 0.02)
        if rebuild:
            pi.getViewBox().autoRange(padding=0.03)
            self.legend.setText(" &nbsp; ".join(
                f"<span style='color:{series_color(i)}'>■</span> {name} <span style='color:{MUTED}'>({n})</span>"
                for i, (name, n) in enumerate(sig)))


class BrainView(pg.GraphicsLayoutWidget):
    """층별 활성: 작은 층은 막대(양수 주황/음수 파랑), 큰 층은 히트맵 한 줄."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)
        self._rows: dict[str, tuple] = {}
        self._sig = None
        self.cmap = pg.colormap.get("CET-D1")

    def set_brain(self, brain: dict[str, np.ndarray]) -> None:
        sig = tuple((k, len(v)) for k, v in brain.items())
        if sig != self._sig:
            self.clear()
            self._rows = {}
            self._sig = sig
            for r, (name, vals) in enumerate(brain.items()):
                pi = self.addPlot(row=r, col=0)
                pi.hideButtons()
                pi.setMenuEnabled(False)
                pi.setMouseEnabled(x=False, y=False)
                pi.getAxis("left").setWidth(10)
                pi.getAxis("left").setStyle(showValues=False)
                pi.setTitle(f"{name} <span style='color:{MUTED}'>({len(vals)})</span>", size="9pt")
                pi.getAxis("bottom").setStyle(showValues=len(vals) <= BAR_LIMIT)
                pi.addLine(y=0, pen=pg.mkPen("#5d626b", width=1))
                if len(vals) <= BAR_LIMIT:
                    item = pg.BarGraphItem(x=np.arange(len(vals)), height=np.zeros(len(vals)), width=0.8)
                    pi.addItem(item)
                    pi.setYRange(-1.05, 1.05, padding=0)
                    kind = "bars"
                else:
                    item = pg.ImageItem(axisOrder="row-major")
                    item.setColorMap(self.cmap)
                    pi.addItem(item)
                    kind = "image"
                self._rows[name] = (kind, item, pi)
            self.setFixedHeight(max(90, 96 * max(1, len(brain))))
        for name, vals in brain.items():
            kind, item, pi = self._rows[name]
            v = np.nan_to_num(np.asarray(vals, dtype=np.float64))
            if kind == "bars":
                brushes = [pg.mkBrush("#f28e2b" if x >= 0 else "#4c9be8") for x in v]
                item.setOpts(height=v, brushes=brushes)
                hi = max(1.0, float(np.abs(v).max()) if v.size else 1.0)
                pi.setYRange(-hi * 1.05, hi * 1.05, padding=0)
            else:
                hi = max(1e-6, float(np.abs(v).max()) if v.size else 1.0)
                item.setImage(v[None, :], levels=(-hi, hi), autoLevels=False)


class Inspector(QtWidgets.QWidget):
    clear_requested = QtCore.Signal()

    def __init__(self, follow_action: QtGui.QAction, parent=None):
        super().__init__(parent)
        self.current_id = None
        self.alive: bool | None = None
        self.track = False
        self.updates = 0
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        head = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("<b>들여다보기</b>")
        self.status = QtWidgets.QLabel("")
        follow_btn = QtWidgets.QToolButton()
        follow_btn.setDefaultAction(follow_action)
        follow_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        clear_btn = QtWidgets.QToolButton()
        clear_btn.setText("선택 해제")
        clear_btn.clicked.connect(self.clear_requested)
        head.addWidget(self.title, 1)
        head.addWidget(self.status)
        head.addWidget(follow_btn)
        head.addWidget(clear_btn)
        outer.addLayout(head)

        self.placeholder = QtWidgets.QLabel("세계 화면에서 개체를 누르면 유전자·뇌 활성·조상 계통이 여기에 보입니다.\n"
                                            "'따라가기' 를 켜면 카메라가 그 개체를 따라갑니다.")
        self.placeholder.setObjectName("muted")
        self.placeholder.setWordWrap(True)
        outer.addWidget(self.placeholder)

        self.body = QtWidgets.QWidget()
        b = QtWidgets.QVBoxLayout(self.body)
        b.setContentsMargins(0, 0, 0, 0)
        self.stats = QtWidgets.QLabel("")
        self.stats.setTextFormat(Qt.TextFormat.RichText)
        b.addWidget(self.stats)
        self.genome_box = QtWidgets.QGroupBox("유전자 구간")
        gl = QtWidgets.QVBoxLayout(self.genome_box)
        self.genome = GenomeView()
        gl.addWidget(self.genome)
        gl.addWidget(self.genome.legend)
        b.addWidget(self.genome_box)
        self.brain_box = QtWidgets.QGroupBox("뇌 활성 (실시간)")
        bl = QtWidgets.QVBoxLayout(self.brain_box)
        self.brain = BrainView()
        bl.addWidget(self.brain)
        b.addWidget(self.brain_box)
        self.image_box = QtWidgets.QGroupBox("모양")
        il = QtWidgets.QVBoxLayout(self.image_box)
        self.image = ImageLabel(min_size=96)
        self.image.setMinimumHeight(120)
        il.addWidget(self.image)
        b.addWidget(self.image_box)
        self.lineage = QtWidgets.QLabel("")
        self.lineage.setWordWrap(True)
        self.lineage.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lin_box = QtWidgets.QGroupBox("조상 계통 (가까운 쪽부터)")
        ll = QtWidgets.QVBoxLayout(lin_box)
        ll.addWidget(self.lineage)
        b.addWidget(lin_box)
        self.lineage_box = lin_box
        self.info = QtWidgets.QTableWidget(0, 2)
        self.info.setHorizontalHeaderLabels(["항목", "값"])
        self.info.horizontalHeader().setStretchLastSection(True)
        self.info.verticalHeader().setVisible(False)
        self.info.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.info.verticalHeader().setDefaultSectionSize(22)
        self.info_box = QtWidgets.QGroupBox("그 밖의 값")
        fl = QtWidgets.QVBoxLayout(self.info_box)
        fl.addWidget(self.info)
        b.addWidget(self.info_box)
        b.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(self.body)
        outer.addWidget(scroll, 1)
        self.scroll_area = scroll
        self.clear()

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self.current_id = None
        self.alive = None
        self.title.setText("<b>들여다보기</b>")
        self.status.setText("")
        self.placeholder.show()
        self.scroll_area.hide()

    def show_inspection(self, d: dict | None, track: bool | None = None, alive: bool | None = True) -> None:
        if track is not None:
            self.track = bool(track)
        if d is None:
            self.set_alive(alive)
            return
        self.placeholder.hide()
        self.scroll_area.show()
        new = d["id"] != self.current_id
        self.current_id = d["id"]
        self.title.setText(f"<b>{d['title']}</b>")
        parts = []
        if d.get("pos") is not None:
            parts.append(f"위치 <b>({d['pos'][0]}, {d['pos'][1]})</b>")
        parts.append(f"나이 <b>{_fmt(d.get('age'))}</b>")
        parts.append(f"에너지 <b>{_fmt(d.get('energy'))}</b>")
        self.stats.setText(" &nbsp; · &nbsp; ".join(parts))
        genome = d.get("genome") or {}
        self.genome_box.setVisible(bool(genome))
        if genome:
            self.genome.set_genome(genome)
        brain = d.get("brain") or {}
        self.brain_box.setVisible(bool(brain))
        if brain:
            self.brain.set_brain(brain)
        img = d.get("image")
        self.image_box.setVisible(img is not None)
        if img is not None:
            self.image.set_array(img)
        lin = d.get("lineage") or []
        self.lineage_box.setVisible(True)
        self.lineage.setText(" ← ".join(_id_text(x) for x in lin) if lin else "(기록된 조상 없음)")
        info = d.get("info") or {}
        self.info_box.setVisible(bool(info))
        if info:
            self.info.setRowCount(len(info))
            for r, (k, v) in enumerate(info.items()):
                for c, txt in enumerate((k, _fmt(v))):
                    it = self.info.item(r, c)
                    if it is None:
                        self.info.setItem(r, c, QtWidgets.QTableWidgetItem(txt))
                    elif it.text() != txt:
                        it.setText(txt)
            self.info.setFixedHeight(min(260, 26 + 22 * len(info)))
        if new:
            self.scroll_area.verticalScrollBar().setValue(0)
        self.set_alive(alive)
        self.updates += 1

    def set_alive(self, alive: bool | None) -> None:
        self.alive = alive
        if self.current_id is None:
            self.status.setText("")
        elif alive is False:
            self.status.setText(f"<b style='color:{DANGER}'>죽음 / 사라짐</b>")
        elif not self.track:
            self.status.setText(f"<span style='color:{MUTED}'>클릭한 순간의 모습 (실시간 추적 안 됨)</span>")
        else:
            self.status.setText(f"<span style='color:{OK}'>살아 있음 · 실시간</span>")
