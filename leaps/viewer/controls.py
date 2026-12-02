"""조정값 슬라이더, 도구 팔레트, 사건 기록, 분기 목록."""
from __future__ import annotations

import math
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from .protocol import INSPECT_TOOL
from .style import MUTED, WARN, kind_color

Qt = QtCore.Qt
SLIDER_STEPS = 1000


# ---------------------------------------------------------------------- 조정값 하나
class ParamControl(QtWidgets.QWidget):
    """Param 하나: float/int → 슬라이더+숫자(log 면 로그 눈금), bool → 체크박스, choice → 콤보, str → 입력칸.

    사용자가 값을 '확정'하면 ``committed(name, value)`` (슬라이더는 놓을 때, 숫자칸은 Enter/화살표).
    ``set_value`` 는 신호를 내지 않는다(설정 동기화용).
    """

    committed = QtCore.Signal(str, object)

    def __init__(self, p, parent=None, show_label: bool = True):
        super().__init__(parent)
        self.p = p
        self.kind = p.kind
        self._value: Any = p.coerce(p.default)
        self._block = False
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.is_pending = False
        self.label = QtWidgets.QLabel(self._label_text())
        tip = p.help or ""
        if not p.live:
            tip = (tip + "\n" if tip else "") + "구조가 바뀌는 값: 바꾼 뒤 '재시작' 으로 적용됩니다."
        tip = (tip + "\n" if tip else "") + f"({p.name})"
        self.label.setToolTip(tip)
        self.label.setMinimumWidth(96)
        self.label.setWordWrap(True)
        if show_label:
            lay.addWidget(self.label, 2)
        self.slider = self.spin = self.check = self.combo = self.edit = None
        k = self.kind
        if k in ("int", "float"):
            self._lo, self._hi = self._range()
            self._log = bool(p.log) and self._lo > 0
            self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, SLIDER_STEPS)
            self.slider.setMinimumWidth(70)
            self.slider.valueChanged.connect(self._slider_moved)
            self.slider.sliderReleased.connect(self._slider_released)
            if k == "int":
                self.spin = QtWidgets.QSpinBox()
                self.spin.setRange(int(math.floor(self._lo)), int(math.ceil(self._hi)))
                self.spin.setSingleStep(max(1, int(p.step or 1)))
            else:
                self.spin = QtWidgets.QDoubleSpinBox()
                self.spin.setDecimals(self._decimals())
                self.spin.setRange(self._lo, self._hi)
                self.spin.setSingleStep(float(p.step) if p.step else (self._hi - self._lo) / 100.0)
                if self._log:
                    self.spin.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            self.spin.setKeyboardTracking(False)
            self.spin.setMinimumWidth(78)
            self.spin.valueChanged.connect(self._spin_changed)
            lay.addWidget(self.slider, 3)
            lay.addWidget(self.spin, 0)
        elif k == "bool":
            self.check = QtWidgets.QCheckBox()
            self.check.toggled.connect(lambda v: self._commit(bool(v)))
            lay.addWidget(self.check, 3)
        elif k == "choice":
            self.combo = QtWidgets.QComboBox()
            labels = p.choice_labels or tuple(str(c) for c in p.choices)
            for c, lab in zip(p.choices, labels):
                self.combo.addItem(str(lab), c)
            self.combo.activated.connect(lambda i: self._commit(p.choices[i]))
            lay.addWidget(self.combo, 3)
        else:
            self.edit = QtWidgets.QLineEdit()
            self.edit.editingFinished.connect(lambda: self._commit(self.edit.text()))
            lay.addWidget(self.edit, 3)
        self.set_value(self._value)

    def _label_text(self) -> str:
        t = self.p.label + ("" if self.p.live else " ↻")
        if self.is_pending:
            t += "\n(재시작 필요)"
        return t

    # ------------------------------------------------------------------ 범위·눈금
    def _range(self) -> tuple[float, float]:
        p = self.p
        d = float(p.default)
        lo = float(p.min) if p.min is not None else (min(0.0, d) if not p.log else d / 100.0)
        hi = float(p.max) if p.max is not None else (max(1.0, abs(d) * 4) if not p.log else d * 100.0)
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def _decimals(self) -> int:
        p = self.p
        cand = [abs(x) for x in (p.step, p.min, p.default) if x not in (None, 0)]
        if self._log:
            cand.append(self._lo)
        if not cand:
            return 3
        m = min(cand)
        return int(min(8, max(2, math.ceil(-math.log10(m)) + 1 if m < 1 else 2)))

    def _to_pos(self, v: float) -> int:
        lo, hi = self._lo, self._hi
        v = min(hi, max(lo, float(v)))
        if self._log:
            t = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            t = (v - lo) / (hi - lo)
        return int(round(t * SLIDER_STEPS))

    def _from_pos(self, pos: int) -> Any:
        lo, hi = self._lo, self._hi
        t = pos / SLIDER_STEPS
        v = math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo))) if self._log else lo + t * (hi - lo)
        if self.p.step and not self._log:
            st = float(self.p.step)
            v = lo + round((v - lo) / st) * st
        return self.p.coerce(v)

    # ------------------------------------------------------------------ 값
    def value(self) -> Any:
        return self._value

    def set_value(self, v: Any) -> None:
        try:
            v = self.p.coerce(v)
        except (ValueError, TypeError):
            return
        self._value = v
        self._block = True
        try:
            k = self.kind
            if k in ("int", "float"):
                if not self.slider.isSliderDown():
                    self.slider.setValue(self._to_pos(v))
                self.spin.setValue(v)
            elif k == "bool":
                self.check.setChecked(bool(v))
            elif k == "choice":
                i = self.combo.findData(v)
                if i < 0:
                    for j in range(self.combo.count()):
                        if str(self.combo.itemData(j)) == str(v):
                            i = j
                self.combo.setCurrentIndex(max(0, i))
            else:
                self.edit.setText(str(v))
        finally:
            self._block = False

    def set_pending(self, on: bool) -> None:
        """'재시작 필요' 표시 (구조 값을 바꿨지만 아직 재시작하지 않음)."""
        self.is_pending = bool(on)
        self.label.setText(self._label_text())
        self.label.setStyleSheet(f"color: {WARN}" if on else "")

    def _commit(self, v: Any) -> None:
        if self._block:
            return
        try:
            v = self.p.coerce(v)
        except (ValueError, TypeError):
            return
        self._value = v
        self.committed.emit(self.p.name, v)

    def _slider_moved(self, pos: int) -> None:
        if self._block:
            return
        v = self._from_pos(pos)
        self._block = True
        try:
            self.spin.setValue(v)
        finally:
            self._block = False
        if not self.slider.isSliderDown():  # 키보드·클릭으로 옮긴 경우 바로 확정
            self._commit(v)

    def _slider_released(self) -> None:
        self._commit(self._from_pos(self.slider.value()))

    def _spin_changed(self, v) -> None:
        if self._block:
            return
        self._block = True
        try:
            self.slider.setValue(self._to_pos(v))
        finally:
            self._block = False
        self._commit(v)

    def user_set(self, v: Any) -> None:
        """시험·단축키용: 사용자가 바꾼 것처럼 값을 넣고 확정한다."""
        self.set_value(v)
        self._commit(self._value)


# ---------------------------------------------------------------------- 조정값 전체
class ParamsPanel(QtWidgets.QWidget):
    """cls.params 전부를 group 별로 묶는다. live 는 바로 ``live_changed``, 아니면 '재시작 필요' 로 모은다."""

    live_changed = QtCore.Signal(str, object)
    pending_changed = QtCore.Signal(dict)
    restart_clicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll_area, 1)
        self.restart_btn = QtWidgets.QPushButton("재시작")
        self.restart_btn.setToolTip("↻ 표시 조정값(구조가 바뀌는 값)은 재시작해야 적용됩니다")
        self.restart_btn.clicked.connect(self.restart_clicked)
        outer.addWidget(self.restart_btn)
        self.controls: dict[str, ParamControl] = {}
        self.params: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.pending: dict[str, Any] = {}
        self.inflight: dict[str, int] = {}  # 조정값 → 마지막으로 보낸 명령 순번

    def build(self, params) -> None:
        self.controls = {}
        self.params = {p.name: p for p in params}
        self.pending = {}
        self.inflight = {}
        inner = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 0, 0)
        groups: dict[str, list] = {}
        for p in params:
            groups.setdefault(p.group or "일반", []).append(p)
        for g, ps in groups.items():
            box = QtWidgets.QGroupBox(g)
            form = QtWidgets.QVBoxLayout(box)
            form.setSpacing(4)
            for p in ps:
                c = ParamControl(p)
                c.committed.connect(self._on_commit)
                form.addWidget(c)
                self.controls[p.name] = c
            v.addWidget(box)
        v.addStretch(1)
        old = self.scroll_area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.scroll_area.setWidget(inner)
        self._update_restart()

    def _on_commit(self, name: str, value: Any) -> None:
        p = self.params[name]
        if p.live:
            self.live_changed.emit(name, value)
        else:
            if name in self.config and self.config[name] == value:
                self.pending.pop(name, None)
            else:
                self.pending[name] = value
            self.controls[name].set_pending(name in self.pending)
            self._update_restart()
            self.pending_changed.emit(dict(self.pending))

    def set_config(self, cfg: dict, ack: int = 0) -> None:
        """워커가 알려 준 현재 설정으로 맞춘다 (되감기·재시작 뒤 포함). 아직 처리 안 된 변경과 재시작 대기 값은 둔다."""
        self.config = dict(cfg)
        for name, c in self.controls.items():
            if name not in cfg or name in self.pending:
                continue
            if self.inflight.get(name, 0) > ack:
                continue
            c.set_value(cfg[name])

    def clear_pending(self) -> None:
        for name in list(self.pending):
            self.controls[name].set_pending(False)
        self.pending = {}
        self._update_restart()
        self.pending_changed.emit({})

    def _update_restart(self) -> None:
        n = len(self.pending)
        if n:
            self.restart_btn.setText(f"재시작해서 적용 ({n}개 바뀜)")
            self.restart_btn.setObjectName("restartPending")
        else:
            self.restart_btn.setText("재시작")
            self.restart_btn.setObjectName("")
        self.restart_btn.style().unpolish(self.restart_btn)
        self.restart_btn.style().polish(self.restart_btn)

    def effective_config(self) -> dict:
        cfg = dict(self.config)
        cfg.update(self.pending)
        return cfg


# ---------------------------------------------------------------------- 도구 팔레트
class FlowLayout(QtWidgets.QLayout):
    """폭이 모자라면 다음 줄로 넘기는 배치 (도구가 많은 실험용)."""

    def __init__(self, parent=None, spacing: int = 4):
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        return self._do_layout(QtCore.QRect(0, 0, w, 0), True)

    def setGeometry(self, rect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        size = QtCore.QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect, test: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = r.x(), r.y(), 0
        sp = max(0, self.spacing())
        for it in self._items:
            hint = it.sizeHint()
            nx = x + hint.width() + sp
            if nx - sp > r.right() + 1 and line_h > 0:
                x = r.x()
                y += line_h + sp
                nx = x + hint.width() + sp
                line_h = 0
            if not test:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x = nx
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


class ToolPalette(QtWidgets.QWidget):
    """[들여다보기] + 실험의 도구들 + 붓 반경 + 돌연변이율 (+ 따라가기·전체 보기)."""

    tool_changed = QtCore.Signal(object)       # None = 들여다보기
    radius_changed = QtCore.Signal(int)
    show_all = QtCore.Signal()

    def __init__(self, follow_action: QtGui.QAction, parent=None):
        super().__init__(parent)
        self.follow_action = follow_action
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(4, 2, 4, 2)
        self.lay.setSpacing(2)
        row1w = QtWidgets.QWidget()
        self.row1 = FlowLayout(row1w)
        self.row2 = QtWidgets.QHBoxLayout()
        self.lay.addWidget(row1w)
        self.lay.addLayout(self.row2)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.group.idClicked.connect(self._on_tool)
        self.buttons: dict[str, QtWidgets.QToolButton] = {}
        self.tools: list[str] = []
        self.radius = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.radius.setRange(0, 16)
        self.radius.setValue(2)
        self.radius.setMinimumWidth(80)
        self.radius_label = QtWidgets.QLabel("2")
        self.radius_label.setMinimumWidth(22)
        self.radius.valueChanged.connect(self._on_radius)
        self.mutation: ParamControl | None = None

    def build(self, tools: list[tuple[str, str]], mutation_param=None, world_size: int = 64) -> None:
        for lay in (self.row1, self.row2):
            while lay.count():
                it = lay.takeAt(0)
                w = it.widget()
                if w is not None and w not in (self.radius, self.radius_label):
                    w.deleteLater()
        for b in self.group.buttons():
            self.group.removeButton(b)
        self.buttons = {}
        self.tools = [INSPECT_TOOL] + [t for t, _ in tools]
        labels = {INSPECT_TOOL: "들여다보기"} | dict(tools)
        self.row1.addWidget(QtWidgets.QLabel("도구"))
        for i, t in enumerate(self.tools):
            b = QtWidgets.QToolButton()
            b.setText(labels[t])
            b.setCheckable(True)
            b.setToolTip("세계 화면을 눌러 개체를 들여다봅니다" if t == INSPECT_TOOL else
                         f"{labels[t]}: 세계 화면을 누르거나 끌어서 적용 (가운데 버튼으로 화면 이동)")
            self.group.addButton(b, i)
            self.row1.addWidget(b)
            self.buttons[t] = b
        self.buttons[INSPECT_TOOL].setChecked(True)
        sep = QtWidgets.QLabel("·")
        sep.setObjectName("muted")
        self.row1.addWidget(sep)
        fb = QtWidgets.QToolButton()
        fb.setDefaultAction(self.follow_action)
        self.row1.addWidget(fb)
        allb = QtWidgets.QToolButton()
        allb.setText("전체 보기")
        allb.setToolTip("세계 전체가 보이게 (오른쪽 클릭도 같음)")
        allb.clicked.connect(self.show_all)
        self.row1.addWidget(allb)
        self.row1.invalidate()
        self.radius.setRange(0, max(4, min(32, world_size // 4)))
        self.row2.addWidget(QtWidgets.QLabel("붓 반경"))
        self.row2.addWidget(self.radius, 1)
        self.row2.addWidget(self.radius_label)
        self.row2.addSpacing(12)
        self.mutation = None
        if mutation_param is not None:
            self.mutation = ParamControl(mutation_param)
            self.mutation.label.setText("돌연변이율")
            self.mutation.label.setMinimumWidth(60)
            self.row2.addWidget(self.mutation, 2)
        else:
            self.row2.addStretch(2)
        self.tool_changed.emit(None)

    def select(self, tool: str | None) -> None:
        t = tool or INSPECT_TOOL
        b = self.buttons.get(t)
        if b is not None:
            b.click()

    def _on_tool(self, idx: int) -> None:
        t = self.tools[idx]
        self.tool_changed.emit(None if t == INSPECT_TOOL else t)

    def _on_radius(self, v: int) -> None:
        self.radius_label.setText(str(v))
        self.radius_changed.emit(int(v))


# ---------------------------------------------------------------------- 사건 기록
class EventLog(QtWidgets.QWidget):
    seek_requested = QtCore.Signal(int)
    MAX_ROWS = 5000

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        top = QtWidgets.QHBoxLayout()
        self.show_iv = QtWidgets.QCheckBox("개입 포함")
        self.show_iv.setChecked(True)
        self.show_all = QtWidgets.QCheckBox("모든 사건")
        self.show_all.setToolTip("알림이 아닌 사건(세대 끝 등)도 보여줍니다")
        self.count = QtWidgets.QLabel("")
        self.count.setObjectName("muted")
        top.addWidget(self.show_iv)
        top.addWidget(self.show_all)
        top.addStretch(1)
        top.addWidget(self.count)
        lay.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["스텝", "세대", "종류", "내용"])
        hh = self.table.horizontalHeader()
        RM = QtWidgets.QHeaderView.ResizeMode
        hh.setSectionResizeMode(0, RM.ResizeToContents)
        hh.setSectionResizeMode(1, RM.ResizeToContents)
        hh.setSectionResizeMode(2, RM.Interactive)
        hh.setSectionResizeMode(3, RM.Stretch)
        self.table.setColumnWidth(2, 96)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.cellClicked.connect(self._clicked)
        self.table.setToolTip("줄을 누르면 그 시점으로 갑니다")
        lay.addWidget(self.table)
        self.kind_labels: dict[str, str] = {}
        self.rows: list[dict] = []
        self._all: list[dict] = []
        self._n_notify = 0
        from .model import EventCursor

        self._cursor = EventCursor()
        self.show_iv.toggled.connect(lambda _: self.rebuild(self._all))
        self.show_all.toggled.connect(lambda _: self.rebuild(self._all))

    def sync(self, model) -> None:
        """화면 모델에서 새로 덧붙은 사건만 줄로 더한다 (분기·재시작이면 다시 만든다)."""
        reset, new = self._cursor.take(model)
        if reset:
            self.rebuild(model.events)
        elif new:
            self.append(new)

    def _keep(self, e: dict) -> bool:
        if e["notify"]:
            return True
        if e.get("intervention"):
            return self.show_iv.isChecked()
        return self.show_all.isChecked()

    def rebuild(self, events: list[dict]) -> None:
        """events = 화면 모델의 사건 목록 (참조로 들고 있고, append 때마다 늘어난 것을 센다)."""
        self._all = events
        self.rows = []
        self._n_notify = 0
        self.table.setRowCount(0)
        self.append(list(events))

    def append(self, events: list[dict]) -> None:
        self._n_notify += sum(1 for e in events if e["notify"])
        new = [e for e in events if self._keep(e)][-self.MAX_ROWS:]
        if not new:
            self._update_count()
            return
        t = self.table
        t.setUpdatesEnabled(False)
        try:
            for e in new:
                r = t.rowCount()
                t.insertRow(r)
                kind = "개입" if e.get("intervention") else self.kind_labels.get(e["kind"], e["kind"])
                vals = (f"{e['step']:,}", str(e["generation"]), kind, e["message"])
                for c, txt in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(txt)
                    it.setToolTip(f"{kind}: {e['message']}")
                    if e["notify"]:
                        it.setForeground(QtGui.QColor(kind_color(e["kind"])) if c == 2 else QtGui.QColor("#ffffff"))
                    elif e.get("intervention"):
                        it.setForeground(QtGui.QColor(MUTED))
                    t.setItem(r, c, it)
                self.rows.append(e)
            over = t.rowCount() - self.MAX_ROWS
            if over > 0:
                for _ in range(over):
                    t.removeRow(0)
                del self.rows[:over]
        finally:
            t.setUpdatesEnabled(True)
        t.scrollToBottom()
        self._update_count()

    def _update_count(self) -> None:
        self.count.setText(f"알림 {self._n_notify}개 · 전체 {len(self._all)}개")

    def _clicked(self, row: int, col: int) -> None:
        if 0 <= row < len(self.rows):
            self.seek_requested.emit(int(self.rows[row]["step"]))


# ---------------------------------------------------------------------- 분기
class BranchList(QtWidgets.QWidget):
    switch_requested = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        help_ = QtWidgets.QLabel("타임라인을 끌어 과거로 간 뒤 다시 돌리면 갈라진 기록(분기)이 생깁니다. "
                                 "줄을 누르면 그 기록으로 옮겨 갑니다.")
        help_.setWordWrap(True)
        help_.setObjectName("muted")
        lay.addWidget(help_)
        self.list = QtWidgets.QListWidget()
        self.list.itemClicked.connect(self._clicked)
        lay.addWidget(self.list, 1)
        self.memory = QtWidgets.QLabel("")
        lay.addWidget(self.memory)
        self._sig = None

    def set_branches(self, branches: list[dict], current: int) -> None:
        sig = (tuple((b["id"], b["head"]) for b in branches), current)
        if sig == self._sig:
            return
        self._sig = sig
        self.list.clear()
        for b in branches:
            txt = f"{b['label']}   · 스텝 {b['fork_step']:,} → {b['head']:,}"
            if b["parent"] is not None:
                txt += f"   (부모: {'원본' if b['parent'] == 0 else '분기 ' + str(b['parent'])})"
            it = QtWidgets.QListWidgetItem(txt)
            it.setData(Qt.ItemDataRole.UserRole, b["id"])
            if b["id"] == current:
                f = it.font()
                f.setBold(True)
                it.setFont(f)
                it.setText("▸ " + txt)
            self.list.addItem(it)

    def set_memory(self, used: int, limit: int) -> None:
        self.memory.setText(f"되감기 저장 메모리: {used / 2 ** 20:,.1f} MB / {limit / 2 ** 20:,.0f} MB")

    def _clicked(self, it: QtWidgets.QListWidgetItem) -> None:
        self.switch_requested.emit(int(it.data(Qt.ItemDataRole.UserRole)))
