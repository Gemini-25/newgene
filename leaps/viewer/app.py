"""메인 창과 진입점.

    leaps gui [실험] [--preset 이름] [--seed N]   →   main(exp_id, preset, seed)

화면 구성
    위 도구 막대  : 실험 선택 · 프리셋 · 프리셋 저장 · 시드 · 재시작
    가운데        : 도구 팔레트 + 세계 화면(알림 토스트 겹침)
    아래          : 재생 조작(재생/일시정지 · 한 스텝 · 1~16배속 · 최대 · 다음 사건까지) + 타임라인
    왼쪽 도크     : 조정값 (group 별)
    오른쪽 도크   : 그래프(패널) / 들여다보기 · 사건 기록 · 분기
    상태 표시줄   : 스텝 · 세대 · 초당 스텝 · 분기 · 되감기 메모리 · 연산 장치

시뮬레이션은 백그라운드 프로세스(SimClient)에서 돌고, 이 창은 60fps 타이머로 최신 프레임만 그린다.
"""
from __future__ import annotations

import os
import re
import sys
import time
from typing import Any

from .style import setup_application  # noqa: F401  (PYQTGRAPH_QT_LIB 설정을 먼저)

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from .client import SimClient  # noqa: E402
from .controls import BranchList, EventLog, ParamsPanel, ToolPalette  # noqa: E402
from .inspector import Inspector  # noqa: E402
from .model import ViewModel  # noqa: E402
from .panels import PanelArea  # noqa: E402
from .protocol import SPEEDS, speed_label  # noqa: E402
from .style import DANGER, MUTED, WARN  # noqa: E402
from .timeline import Timeline  # noqa: E402
from .world import WorldPane  # noqa: E402

Qt = QtCore.Qt
FRAME_MS = 16
LINE_INTERVAL = 0.1
STATUS_INTERVAL = 0.25
SEEK_THROTTLE_MS = 40


class FatalDialog(QtWidgets.QDialog):
    """워커가 죽었을 때 트레이스백을 보여주고 재시작을 묻는다."""

    def __init__(self, parent, traceback_text: str, phase: str = "run"):
        super().__init__(parent)
        self.setWindowTitle("시뮬레이션 오류")
        self.restart_requested = False
        lay = QtWidgets.QVBoxLayout(self)
        what = "실험을 불러오지 못했습니다." if phase == "load" else "시뮬레이션 워커가 오류로 멈췄습니다."
        head = QtWidgets.QLabel(f"<b style='color:{DANGER}'>{what}</b><br>"
                                "아래 트레이스백을 확인하세요. '재시작' 을 누르면 같은 설정으로 워커를 다시 띄웁니다.")
        head.setWordWrap(True)
        lay.addWidget(head)
        self.text = QtWidgets.QPlainTextEdit(traceback_text)
        self.text.setReadOnly(True)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.text.setFont(mono)
        self.text.setMinimumSize(720, 360)
        self.text.moveCursor(QtGui.QTextCursor.MoveOperation.End)  # 마지막 줄(오류 내용)이 보이게
        self.text.ensureCursorVisible()
        lay.addWidget(self.text, 1)
        btns = QtWidgets.QDialogButtonBox()
        self.restart_btn = btns.addButton("재시작", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self.copy_btn = btns.addButton("복사", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
        self.close_btn = btns.addButton("닫기", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        self.restart_btn.clicked.connect(self._restart)
        self.close_btn.clicked.connect(self.reject)
        self.copy_btn.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(traceback_text))
        lay.addWidget(btns)

    def _restart(self) -> None:
        self.restart_requested = True
        self.accept()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, exp_id: str | None = None, preset: str | None = "default", seed: int = 0,
                 inprocess: bool = False, autoplay: bool = True, memory_mb: float = 512.0):
        super().__init__()
        setup_application(QtWidgets.QApplication.instance())
        self.setWindowTitle("생명의 도약")
        self.inprocess = bool(inprocess)
        self.autoplay = autoplay
        self.model = ViewModel()
        self.kind_labels: dict[str, str] = {"intervention": "개입"}
        self.errors: list[tuple[str, str]] = []
        self.notes_seen: list[dict] = []
        self.toasts_shown: list[dict] = []
        self.fatal: dict | None = None
        self.fatal_dialog: FatalDialog | None = None
        self.error_dialog: QtWidgets.QMessageBox | None = None
        self.registry_items: dict[str, dict] = {}
        self.user_presets: dict[str, dict] = {}
        self.selected_id: Any = None
        self.selected_track = False
        self.selected_pos: tuple[int, int] | None = None
        self._seek_pending: int | None = None
        self._seek_sent: int | None = None   # 한 번의 끌기 안에서 같은 스텝을 거듭 보내지 않기 위한 기준
        self._transport_seq = 0
        self._branches_gate = 0              # 이 순번의 명령이 처리되기 전에는 분기 목록을 비워 둔다
        self._last_line = 0.0
        self._last_status = 0.0
        self._loading: str | None = exp_id
        self._hello = False
        self._requested = {"exp_id": exp_id, "preset": preset, "seed": int(seed)}

        self._build_ui()
        self.seed_spin.setValue(int(seed))
        self.status_msg("시뮬레이션 워커를 띄우는 중…", 0)
        self.client = SimClient(exp_id, preset=preset, seed=seed, inprocess=self.inprocess, autoplay=autoplay,
                                memory_mb=memory_mb)
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._seek_timer = QtCore.QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(SEEK_THROTTLE_MS)
        self._seek_timer.timeout.connect(self._flush_seek)

    # ================================================================== 화면 만들기
    def _build_ui(self) -> None:
        self.resize(1520, 940)
        self.setDockOptions(QtWidgets.QMainWindow.DockOption.AllowTabbedDocks |
                            QtWidgets.QMainWindow.DockOption.AnimatedDocks)
        self.follow_action = QtGui.QAction("따라가기", self)
        self.follow_action.setCheckable(True)
        self.follow_action.setToolTip("선택한 개체를 카메라가 따라갑니다")
        self.follow_action.toggled.connect(self._on_follow)

        # ---- 위 도구 막대
        tb = QtWidgets.QToolBar("실행")
        tb.setObjectName("toolbar_run")
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        tb.addWidget(QtWidgets.QLabel(" 실험 "))
        self.exp_combo = QtWidgets.QComboBox()
        self.exp_combo.setMinimumWidth(230)
        self.exp_model = QtGui.QStandardItemModel(self)
        self.exp_combo.setModel(self.exp_model)
        self.exp_combo.activated.connect(self._on_exp_activated)
        tb.addWidget(self.exp_combo)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" 프리셋 "))
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.setMinimumWidth(150)
        self.preset_combo.activated.connect(self._on_preset_activated)
        tb.addWidget(self.preset_combo)
        self.save_preset_btn = QtWidgets.QPushButton("프리셋 저장")
        self.save_preset_btn.setToolTip("지금 조정값을 내 프리셋으로 저장합니다 (~/.leaps/presets)")
        self.save_preset_btn.clicked.connect(self._on_save_preset)
        tb.addWidget(self.save_preset_btn)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" 시드 "))
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 2 ** 31 - 1)
        self.seed_spin.setToolTip("재시작할 때 쓰는 난수 시드 (같은 시드 + 설정 = 같은 결과)")
        tb.addWidget(self.seed_spin)
        self.restart_btn = QtWidgets.QPushButton("재시작")
        self.restart_btn.setToolTip("지금 설정(+ 재시작 필요 값)과 시드로 처음부터 다시")
        self.restart_btn.clicked.connect(self.restart)
        tb.addWidget(self.restart_btn)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.exp_desc = QtWidgets.QLabel("")
        self.exp_desc.setObjectName("muted")
        tb.addWidget(self.exp_desc)
        self._build_exp_combo()

        # ---- 가운데: 도구 팔레트 + 세계
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(2, 2, 2, 2)
        cl.setSpacing(2)
        self.toolpal = ToolPalette(self.follow_action)
        self.toolpal.tool_changed.connect(self._on_tool)
        self.toolpal.radius_changed.connect(lambda r: self.world.set_radius(r))
        self.toolpal.show_all.connect(lambda: self.world.show_all())
        cl.addWidget(self.toolpal)
        self.world_pane = WorldPane()
        self.world = self.world_pane.view
        self.world.clicked.connect(self._on_world_click)
        self.world.stroke.connect(self._on_stroke)
        self.world_pane.toast_clicked.connect(self.goto_event_step)
        cl.addWidget(self.world_pane, 1)
        self.setCentralWidget(central)

        # ---- 아래: 재생 조작 + 타임라인 (창 너비 전체)
        bar = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(6, 2, 6, 2)
        st = self.style()
        SP = QtWidgets.QStyle.StandardPixmap
        self.play_btn = QtWidgets.QToolButton()
        self.play_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.play_btn.setIcon(st.standardIcon(SP.SP_MediaPlay))
        self.play_btn.setText("재생")
        self.play_btn.setToolTip("재생 / 일시정지 (스페이스)")
        self.play_btn.setMinimumWidth(96)
        self.play_btn.clicked.connect(self.toggle_play)
        self.step_btn = QtWidgets.QToolButton()
        self.step_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.step_btn.setIcon(st.standardIcon(SP.SP_MediaSeekForward))
        self.step_btn.setText("한 스텝")
        self.step_btn.setToolTip("한 스텝만 진행 (.)")
        self.step_btn.clicked.connect(self.step_once)
        bl.addWidget(self.play_btn)
        bl.addWidget(self.step_btn)
        self.speed_group = QtWidgets.QButtonGroup(self)
        self.speed_group.setExclusive(True)
        self.speed_buttons: dict[int, QtWidgets.QToolButton] = {}
        for i, mult in enumerate(SPEEDS):
            b = QtWidgets.QToolButton()
            b.setText("최대" if mult == 0 else f"{mult}×")
            b.setCheckable(True)
            b.setToolTip(speed_label(mult) + ("" if mult == 0 else " (1배속 = 실험의 기본 속도)"))
            self.speed_group.addButton(b, i)
            self.speed_buttons[mult] = b
            bl.addWidget(b)
        self.speed_buttons[1].setChecked(True)
        self.speed_group.idClicked.connect(lambda i: self.set_speed(SPEEDS[i]))
        self.ff_btn = QtWidgets.QToolButton()
        self.ff_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.ff_btn.setIcon(st.standardIcon(SP.SP_MediaSkipForward))
        self.ff_btn.setText("다음 사건까지")
        self.ff_btn.setToolTip("다음 알림 사건이 날 때까지 최대 속도로 빨리 감기 (N)")
        self.ff_btn.clicked.connect(self.fast_forward)
        bl.addWidget(self.ff_btn)
        bl.addSpacing(10)
        self.tl_now = QtWidgets.QLabel("0")
        self.tl_now.setMinimumWidth(70)
        self.tl_now.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.timeline = Timeline()
        self.timeline.seek_requested.connect(self.request_seek)
        self.timeline.seek_finished.connect(self._on_seek_finished)
        self.timeline.event_clicked.connect(self.goto_event_step)
        self.tl_head = QtWidgets.QLabel("0")
        self.tl_head.setMinimumWidth(70)
        bl.addWidget(self.tl_now)
        bl.addWidget(self.timeline, 1)
        bl.addWidget(self.tl_head)
        bottom = QtWidgets.QDockWidget("타임라인", self)
        bottom.setObjectName("dock_timeline")
        bottom.setWidget(bar)
        bottom.setTitleBarWidget(QtWidgets.QWidget())
        bottom.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom)

        # ---- 도크들
        self.params = ParamsPanel()
        self.params.live_changed.connect(self.set_live_param)
        self.params.restart_clicked.connect(self.restart)
        self.params.pending_changed.connect(self._on_pending)
        self.params_dock = self._dock("조정값", self.params, Qt.DockWidgetArea.LeftDockWidgetArea, "dock_params")
        self.panels = PanelArea()
        self.panels_dock = self._dock("그래프", self.panels, Qt.DockWidgetArea.RightDockWidgetArea, "dock_panels")
        self.inspector = Inspector(self.follow_action)
        self.inspector.clear_requested.connect(self.clear_selection)
        self.inspector_dock = self._dock("들여다보기", self.inspector, Qt.DockWidgetArea.LeftDockWidgetArea,
                                         "dock_inspector")
        self.event_log = EventLog()
        self.event_log.seek_requested.connect(self.goto_event_step)
        self.events_dock = self._dock("사건 기록", self.event_log, Qt.DockWidgetArea.LeftDockWidgetArea,
                                      "dock_events")
        self.branches = BranchList()
        self.branches.switch_requested.connect(self.switch_branch)
        self.branches_dock = self._dock("분기", self.branches, Qt.DockWidgetArea.LeftDockWidgetArea,
                                        "dock_branches")
        # 왼쪽: 조정값 | 들여다보기 | 사건 기록 | 분기 (탭), 오른쪽: 그래프 (세로 전체)
        self.tabifyDockWidget(self.params_dock, self.inspector_dock)
        self.tabifyDockWidget(self.inspector_dock, self.events_dock)
        self.tabifyDockWidget(self.events_dock, self.branches_dock)
        self.params_dock.raise_()
        self.resizeDocks([self.params_dock, self.panels_dock], [340, 480], Qt.Orientation.Horizontal)

        # ---- 상태 표시줄
        sb = self.statusBar()
        self.sb_step = QtWidgets.QLabel("스텝 0")
        self.sb_gen = QtWidgets.QLabel("세대 0")
        self.sb_sps = QtWidgets.QLabel("0 스텝/초")
        self.sb_speed = QtWidgets.QLabel("")
        self.sb_branch = QtWidgets.QLabel("분기: 원본")
        self.sb_mem = QtWidgets.QLabel("")
        self.sb_backend = QtWidgets.QLabel("연산: –")
        self.sb_world = QtWidgets.QLabel("")
        for w, mw in ((self.sb_step, 110), (self.sb_gen, 80), (self.sb_sps, 110), (self.sb_speed, 70),
                      (self.sb_branch, 200), (self.sb_mem, 120), (self.sb_world, 110), (self.sb_backend, 130)):
            w.setMinimumWidth(mw)
            sb.addPermanentWidget(w)

        # ---- 단축키
        for key, fn in (("Space", self.toggle_play), (".", self.step_once), ("N", self.fast_forward),
                        ("Ctrl+R", self.restart), ("Escape", lambda: self.toolpal.select(None))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(fn)

    def _dock(self, title: str, widget: QtWidgets.QWidget, area, name: str) -> QtWidgets.QDockWidget:
        d = QtWidgets.QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
                      QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_exp_combo(self) -> None:
        from leaps.core.registry import EXPERIMENTS, GROUPS

        m = self.exp_model
        m.clear()
        seen = set()
        groups = [(g, [i for i in ids if i in EXPERIMENTS]) for g, ids in GROUPS]
        rest = [i for i in EXPERIMENTS if not any(i in ids for _, ids in GROUPS)]
        if rest:
            groups.append(("기타", rest))
        for g, ids in groups:
            if not ids:
                continue
            head = QtGui.QStandardItem(f"── {g} ──")
            head.setFlags(Qt.ItemFlag.NoItemFlags)
            head.setForeground(QtGui.QColor(MUTED))
            m.appendRow(head)
            for i in ids:
                if i in seen:
                    continue
                seen.add(i)
                it = QtGui.QStandardItem(f"   {i}")
                it.setData(i, Qt.ItemDataRole.UserRole)
                m.appendRow(it)

    def _exp_item(self, exp_id: str) -> QtGui.QStandardItem | None:
        for r in range(self.exp_model.rowCount()):
            it = self.exp_model.item(r)
            if it.data(Qt.ItemDataRole.UserRole) == exp_id:
                return it
        return None

    def _select_exp_in_combo(self, exp_id: str | None) -> None:
        it = self._exp_item(exp_id) if exp_id else None
        if it is not None:
            self.exp_combo.setCurrentIndex(it.row())

    # ================================================================== 프레임 처리
    def _tick(self) -> None:
        if self.inprocess:
            self.client.pump(0.010)
        for m in self.client.poll():
            if m.get("type") == "fatal":
                self._on_fatal(m)
            else:
                self._on_frame(m)
        self._refresh()

    def _on_frame(self, m: dict) -> None:
        for n in m.get("notes", ()):
            self.notes_seen.append(n)
            try:
                self._on_note(n)
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc()
        if not self._hello:
            return
        self.model.apply(m)

    def _on_note(self, n: dict) -> None:
        t = n["type"]
        if t == "hello":
            self._on_hello(n)
        elif t == "registry":
            self._on_registry(n["items"])
        elif t == "restarted":
            self.model.reset_run()
            self._drop_seek()
            self._clear_run_views()
            self._select_preset_in_combo(n.get("preset"))
            self.status_msg(f"재시작했습니다 (시드 {n.get('seed')})")
        elif t == "event":
            self._toast(n["event"])
        elif t == "ff_done":
            e = n["event"]
            self.status_msg(f"다음 사건까지 왔습니다: 스텝 {e['step']:,} · {e['message']}")
        elif t == "ff_none":
            self.status_msg(f"{n['steps']:,} 스텝을 가도 알림 사건이 없어 멈췄습니다")
        elif t == "inspect":
            self._on_inspect(n)
        elif t == "intervened":
            if n.get("message"):
                self.status_msg(f"개입: {n['message']} (스텝 {n['step']:,})")
            else:
                self.status_msg("이 자리에는 도구가 한 일이 없습니다")
        elif t == "error":
            self._on_error(n.get("message", "오류"), n.get("traceback", ""))
        elif t == "load_failed":
            self._loading = None
            self._on_error(f"실험 '{n.get('exp_id')}' 을(를) 불러오지 못했습니다: {n.get('message')}",
                           n.get("traceback", ""))
            self._select_exp_in_combo(self.model.exp_id)

    def _on_hello(self, n: dict) -> None:
        info = n["info"]
        self._hello = True
        self._loading = None
        self.model.reset_all()
        self._drop_seek()
        self._branches_gate = 0  # 새 Runner: 이 프레임의 상태부터는 새 실행의 분기 목록이다
        self.model.info = info
        self.model.exp_id = info["id"]
        self.model.preset = n.get("preset")
        self.model.seed = n.get("seed", 0)
        self.kind_labels = {"intervention": "개입", **info["event_kinds"]}
        self.setWindowTitle(f"생명의 도약 — {info['name']}")
        self.exp_desc.setText(info.get("description", "")[:90])
        self.exp_desc.setToolTip(info.get("description", ""))
        it = self._exp_item(info["id"])
        if it is not None:
            it.setText(f"   {info['name']}  ({info['id']})")
        self._select_exp_in_combo(info["id"])
        self.seed_spin.setValue(int(n.get("seed", 0)))
        self.params.build(info["params"])
        mp = None
        if info.get("mutation_param"):
            mp = next((p for p in info["params"] if p.name == info["mutation_param"]), None)
        self.toolpal.build(info["tools"], mp)
        if self.toolpal.mutation is not None:
            self.toolpal.mutation.committed.connect(self.set_live_param)
        self.panels.build(info["panels"], self.kind_labels)
        self.event_log.kind_labels = self.kind_labels
        self._reload_presets(select=n.get("preset"))
        self._clear_run_views()
        self.world.shape = None
        self.status_msg(f"{info['name']} 을(를) 열었습니다", 4000)

    def _clear_run_views(self) -> None:
        self.clear_selection(send=False)
        self.event_log.sync(self.model)
        self.timeline.sync(self.model, self.kind_labels)
        self.timeline.set_range(0)
        self.timeline.set_value(0)
        self.branches.set_branches([], 0)
        self.params.clear_pending()

    def _on_registry(self, items: dict) -> None:
        self.registry_items = dict(items)
        for exp_id, d in items.items():
            it = self._exp_item(exp_id)
            if it is None:
                continue
            if d["ok"]:
                it.setText(f"   {d['name']}  ({exp_id})")
                it.setEnabled(True)
                it.setToolTip("")
            else:
                it.setText(f"   {exp_id}  (불러오기 실패)")
                it.setEnabled(False)
                it.setForeground(QtGui.QColor("#5d626b"))
                it.setToolTip(d.get("error", ""))

    # ================================================================== 화면 갱신
    def _refresh(self) -> None:
        m = self.model
        if not self._hello:
            return
        now = time.perf_counter()
        if m.image_dirty and m.image is not None:
            first = self.world.shape is None
            self.world.set_image(m.image)
            m.image_dirty = False
            if first:
                h, w = m.image.shape[:2]
                self.toolpal.radius.setMaximum(max(4, min(32, max(h, w) // 4)))
        self.timeline.set_range(m.head)
        self.timeline.set_value(m.step)
        if m.events_dirty:
            self.event_log.sync(m)
            self.timeline.sync(m, self.kind_labels)
        if m.config_dirty:
            self.params.set_config(m.config, m.ack)
            mc = self.toolpal.mutation
            if mc is not None and mc.p.name in m.config and self.params.inflight.get(mc.p.name, 0) <= m.ack:
                mc.set_value(m.config[mc.p.name])
            m.config_dirty = False
        if (m.series_dirty or m.events_dirty) and now - self._last_line >= LINE_INTERVAL:
            self.panels.update_from(m, lines=True, others=False)
            m.series_dirty = False
            self._last_line = now
        m.events_dirty = False
        if m.panels_dirty:
            self.panels.update_from(m, lines=False, others=True)
            m.panels_dirty = False
        if m.status_dirty:
            self._show_branches()
            self.branches.set_memory(m.status.get("memory", 0), m.status.get("memory_limit", 0))
            m.status_dirty = False
        if m.selection_dirty:
            self._on_selection(m.selection)
            m.selection_dirty = False
        if now - self._last_status >= STATUS_INTERVAL:
            self._last_status = now
            self._update_status()
        self._sync_transport()

    def _update_status(self) -> None:
        m = self.model
        self.sb_step.setText(f"스텝 {m.step:,}")
        self.sb_gen.setText(f"세대 {m.generation:,}")
        self.sb_sps.setText(f"{m.sps:,.1f} 스텝/초" if 0 < m.sps < 10 else f"{m.sps:,.0f} 스텝/초")
        self.sb_speed.setText(speed_label(m.speed))
        past = " · 과거 보는 중" if m.past else ""
        self.sb_branch.setText(f"분기: {m.branch_label()}{past}")
        self.sb_branch.setStyleSheet(f"color: {WARN}" if m.past else "")
        st = m.status
        if st.get("memory_limit"):
            self.sb_mem.setText(f"되감기 {st['memory'] / 2 ** 20:,.1f} MB")
        self.sb_backend.setText(f"연산: {st.get('backend') or '–'}")
        self.tl_now.setText(f"{m.step:,}")
        self.tl_head.setText(f"{m.head:,}")
        self._show_branches()
        if m.image is not None:
            gl = " · OpenGL" if self.world.gl else ""
            self.sb_world.setText(f"세계 {m.image.shape[1]}×{m.image.shape[0]}{gl}")

    def _show_branches(self) -> None:
        m = self.model
        if m.ack < self._branches_gate:
            return  # 재시작·실험 전환이 아직 처리 안 됨: 모델의 상태는 옛 실행의 것이다
        self.branches.set_branches(m.status.get("branches", []), m.branch)

    def _forget_branches(self, seq: int) -> None:
        """옛 실행의 분기 목록을 바로 비운다 (사라질 분기를 누르지 못하게). 순번 seq 의 명령이 처리된
        프레임이 와야 다시 채운다."""
        self._branches_gate = int(seq)
        self.branches.set_branches([], 0)

    def _sync_transport(self) -> None:
        m = self.model
        if m.ack < self._transport_seq:
            return
        running = m.mode in ("play", "ff")
        SP = QtWidgets.QStyle.StandardPixmap
        want = "일시정지" if running else "재생"
        if self.play_btn.text() != want:
            self.play_btn.setText(want)
            self.play_btn.setIcon(self.style().standardIcon(SP.SP_MediaPause if running else SP.SP_MediaPlay))
        b = self.speed_buttons.get(m.speed)
        if b is not None and not b.isChecked():
            b.setChecked(True)
        self.ff_btn.setDown(m.mode == "ff")

    # ================================================================== 알림·오류
    def status_msg(self, text: str, ms: int = 5000) -> None:
        self.statusBar().showMessage(text, ms)

    def _toast(self, e: dict) -> None:
        if not self._hello:
            return
        self.toasts_shown.append(e)
        self.world_pane.show_toast(e, self.kind_labels.get(e["kind"], e["kind"]))

    def _on_error(self, message: str, tb: str = "") -> None:
        self.errors.append((message, tb))
        self.status_msg(message, 8000)
        if tb:
            if self.error_dialog is None:
                self.error_dialog = QtWidgets.QMessageBox(self)
                self.error_dialog.setIcon(QtWidgets.QMessageBox.Icon.Warning)
                self.error_dialog.setWindowTitle("실험 코드 오류")
                self.error_dialog.setModal(False)
            self.error_dialog.setText(message)
            self.error_dialog.setDetailedText(tb)
            self.error_dialog.show()

    def _on_fatal(self, m: dict) -> None:
        self.fatal = m
        self._loading = None
        self.status_msg("시뮬레이션 워커가 멈췄습니다 — 오류 창을 확인하세요", 0)
        if self.fatal_dialog is not None:
            self.fatal_dialog.close()
        dlg = FatalDialog(self, m.get("traceback", ""), m.get("phase", "run"))
        dlg.finished.connect(lambda _r, d=dlg: self.respawn() if d.restart_requested else None)
        self.fatal_dialog = dlg
        dlg.open()

    def respawn(self, exp_id: str | None = None) -> None:
        """죽은 워커를 같은 설정(또는 다른 실험)으로 다시 띄운다."""
        same = exp_id is None or exp_id == self.model.exp_id
        exp = exp_id or self.model.exp_id or self._requested["exp_id"]
        preset = self.model.preset if same and self.model.exp_id else "default"
        overrides = self.params.effective_config() if same and self.model.exp_id else None
        self.fatal = None
        self._hello = False
        self._loading = exp
        self.model.reset_all()
        self._reset_worker_views()
        self.status_msg("워커를 다시 띄우는 중…", 0)
        self.client.restart_worker(exp, preset, self.seed_spin.value(), overrides, autoplay=False)

    def _reset_worker_views(self) -> None:
        """새 워커를 띄우기 전: 옛 워커 기준의 순번·되감기 기준·분기 목록을 잊는다.
        새 워커는 멈춘(또는 autoplay) 1배속으로 시작하고, 그 ack 는 지금까지 쓴 순번에서 이어진다."""
        self._transport_seq = 0
        self._drop_seek()
        self._forget_branches(self.client.last_seq)

    # ================================================================== 재생 조작
    def toggle_play(self) -> None:
        if self.model.mode in ("play", "ff"):
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        self._end_seek()
        self._transport_seq = self.client.send("play")
        self.model.mode = "play"

    def pause(self) -> None:
        self._transport_seq = self.client.send("pause")
        self.model.mode = "pause"

    def step_once(self) -> None:
        self._end_seek()
        self._transport_seq = self.client.send("step", n=1)
        self.model.mode = "pause"

    def set_speed(self, mult: int) -> None:
        self._transport_seq = self.client.send("speed", mult=int(mult))
        self.model.speed = int(mult)

    def fast_forward(self) -> None:
        self._end_seek()
        self._transport_seq = self.client.send("ff")
        self.model.mode = "ff"
        self.status_msg("다음 알림 사건까지 빨리 감는 중… (일시정지로 멈춤)", 0)

    # ================================================================== 되감기·분기
    def request_seek(self, step: int) -> None:
        """타임라인 끌기: 일시정지하고 그 스텝으로 (너무 잦은 요청은 솎는다)."""
        if self.model.mode != "pause":
            self.pause()
        self._seek_pending = int(step)
        if not self._seek_timer.isActive():
            self._flush_seek()
            self._seek_timer.start()

    def _flush_seek(self) -> None:
        s = self._seek_pending
        self._seek_pending = None  # 보낸(또는 같아서 건너뛴) 요청은 솎기 타이머가 다시 보내지 않는다
        if s is None or s == self._seek_sent:
            return
        self._seek_sent = s
        self.client.send("seek", step=int(s))

    def _on_seek_finished(self, step: int) -> None:
        """타임라인을 놓음: 마지막 위치를 보내고 끌기를 끝낸다."""
        self._seek_pending = int(step)
        self._end_seek()

    def _end_seek(self) -> None:
        """한 번의 끌기를 끝낸다: 남은 요청을 보내고 중복 제거 기준을 잊는다.
        (같은 스텝으로 다시 끌어도 — 재생·한 스텝 등으로 워커가 그 사이 움직였을 수 있으므로 — 다시 보낸다.)"""
        self._flush_seek()
        self._seek_timer.stop()
        self._seek_sent = None

    def _drop_seek(self) -> None:
        """재시작·실험 전환·재기동: 옛 실행 기준의 되감기 요청은 버린다."""
        self._seek_pending = None
        self._seek_sent = None
        timer = getattr(self, "_seek_timer", None)
        if timer is not None:
            timer.stop()

    def goto_event_step(self, step: int) -> None:
        """사건 표시·알림·사건 기록을 누르면 그 시점으로 간다."""
        if self.model.mode != "pause":
            self.pause()
        self._seek_pending = int(step)
        self._seek_sent = None
        self._flush_seek()
        self.timeline.set_value(int(step))
        self.status_msg(f"스텝 {int(step):,} 으로 갑니다. 여기서 재생하면 새 분기가 생깁니다.")

    def switch_branch(self, branch_id: int) -> None:
        if self.model.mode != "pause":
            self.pause()
        self._seek_sent = None
        self.client.send("switch_branch", id=int(branch_id))

    # ================================================================== 조정값·프리셋·재시작
    def set_live_param(self, name: str, value: Any) -> None:
        seq = self.client.send("set_param", name=name, value=value)
        self.params.inflight[name] = seq
        # 같은 조정값을 보여주는 다른 손잡이(도구 팔레트의 돌연변이율 등)도 맞춘다
        c = self.params.controls.get(name)
        if c is not None and c.value() != value:
            c.set_value(value)
        mc = self.toolpal.mutation
        if mc is not None and mc.p.name == name and mc.value() != value:
            mc.set_value(value)

    def _on_pending(self, pending: dict) -> None:
        n = len(pending)
        if n:
            self.restart_btn.setText(f"재시작 ({n})")
            self.restart_btn.setObjectName("restartPending")
            self.status_msg(f"재시작해야 적용되는 값이 {n}개 바뀌었습니다", 4000)
        else:
            self.restart_btn.setText("재시작")
            self.restart_btn.setObjectName("")
        self.restart_btn.style().unpolish(self.restart_btn)
        self.restart_btn.style().polish(self.restart_btn)

    def _mark_all_inflight(self, seq: int) -> None:
        for name in self.params.controls:
            self.params.inflight[name] = seq

    def restart(self) -> None:
        """지금 설정 + 재시작 대기 값 + 시드로 처음부터."""
        if not self.client.alive:
            self.respawn()
            return
        ov = dict(self.params.pending)
        self._drop_seek()
        seq = self.client.send("restart", overrides=ov, seed=self.seed_spin.value())
        self._forget_branches(seq)
        self._mark_all_inflight(seq)
        self.params.clear_pending()

    def _reload_presets(self, select: str | None = None) -> None:
        from leaps.core import io

        info = self.model.info
        if info is None:
            return
        try:
            self.user_presets = io.load_user_presets(info["id"])
        except Exception:  # noqa: BLE001
            self.user_presets = {}
        c = self.preset_combo
        c.blockSignals(True)
        c.clear()
        for name in info["presets"]:
            c.addItem(name, ("class", name))
        if self.user_presets:
            c.insertSeparator(c.count())
            for name in self.user_presets:
                c.addItem(f"★ {name}", ("user", name))
        c.blockSignals(False)
        self._select_preset_in_combo(select)

    def _select_preset_in_combo(self, name: str | None, user: bool = False) -> None:
        if name is None:
            return
        want = ("user" if user else "class", name)
        for i in range(self.preset_combo.count()):
            if self.preset_combo.itemData(i) == want:
                self.preset_combo.setCurrentIndex(i)
                return

    def _on_preset_activated(self, idx: int) -> None:
        data = self.preset_combo.itemData(idx)
        if not data:
            return
        self.apply_preset(data[1], user=data[0] == "user")

    def apply_preset(self, name: str, user: bool = False) -> None:
        """프리셋으로 재시작한다. 내 프리셋은 기본값 위에 저장된 조정값을 덮어쓴다."""
        self._drop_seek()
        if user:
            params = dict(self.user_presets.get(name, {}))
            known = set(self.params.controls)
            ov = {k: v for k, v in params.items() if k in known}
            seq = self.client.send("preset", name="", overrides=ov, seed=self.seed_spin.value())
        else:
            seq = self.client.send("preset", name=name, seed=self.seed_spin.value())
        self._forget_branches(seq)
        self._mark_all_inflight(seq)
        self.params.clear_pending()
        self._select_preset_in_combo(name, user=user)
        self.status_msg(f"프리셋 '{name}' 으로 다시 시작합니다")

    def _on_save_preset(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "프리셋 저장", "프리셋 이름:")
        if ok and name.strip():
            self.save_preset(name)

    def save_preset(self, name: str) -> str | None:
        from leaps.core import io

        info = self.model.info
        if info is None:
            return None
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip().strip(".")
        if not name:
            return None
        params = self.params.effective_config()
        path = io.save_user_preset(info["id"], name, params)
        self._reload_presets()
        self._select_preset_in_combo(name, user=True)
        self.status_msg(f"프리셋 '{name}' 을(를) 저장했습니다: {path}", 6000)
        return str(path)

    # ================================================================== 실험 전환
    def _on_exp_activated(self, idx: int) -> None:
        it = self.exp_model.item(idx)
        exp_id = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if not exp_id:
            self._select_exp_in_combo(self.model.exp_id)
            return
        if exp_id == self.model.exp_id and self.client.alive:
            return
        self.load_experiment(exp_id)

    def load_experiment(self, exp_id: str, preset: str = "default") -> None:
        self._loading = exp_id
        self.status_msg(f"'{exp_id}' 을(를) 불러오는 중…", 0)
        if self.client.alive:
            self._drop_seek()
            seq = self.client.send("load", exp_id=exp_id, preset=preset, seed=self.seed_spin.value())
            self._forget_branches(seq)  # 불러오기에 실패하면 ack 가 넘어간 뒤 옛 목록으로 돌아온다
        else:
            self.fatal = None
            self._hello = False
            self.model.reset_all()
            self._reset_worker_views()
            self.client.restart_worker(exp_id, preset, self.seed_spin.value(), None, autoplay=self.autoplay)

    # ================================================================== 들여다보기·개입
    def _on_tool(self, tool: str | None) -> None:
        self.world.set_tool(tool)
        if tool is not None:
            self.status_msg(f"도구: {self._tool_label(tool)} — 세계 화면을 누르거나 끌어서 적용합니다", 4000)

    def _tool_label(self, tool: str) -> str:
        info = self.model.info or {}
        return dict(info.get("tools", [])).get(tool, tool)

    def _on_world_click(self, x: int, y: int) -> None:
        self.client.send("inspect", x=int(x), y=int(y))

    def _on_stroke(self, x: int, y: int, first: bool) -> None:
        tool = self.world.tool
        if tool is None:
            return
        self.client.send("intervene", tool=tool, x=int(x), y=int(y), radius=int(self.world.radius))

    def _on_inspect(self, n: dict) -> None:
        d = n.get("insp")
        if d is None:
            self.status_msg(f"({n['x']}, {n['y']}) 에는 들여다볼 개체가 없습니다", 3000)
            return
        self.selected_id = d["id"]
        self.selected_track = bool(n.get("track"))
        self.selected_pos = d.get("pos")
        self.inspector.show_inspection(d, track=self.selected_track, alive=True)
        self.inspector_dock.raise_()
        self.world.set_marker(self.selected_pos)
        if self.follow_action.isChecked() and self.selected_pos is not None:
            self.world.center_on(*self.selected_pos)

    def _on_selection(self, sel: dict | None) -> None:
        if sel is None or self.selected_id is None or sel.get("id") != self.selected_id:
            return
        pos = sel.get("pos")
        alive = sel.get("alive")
        if "insp" in sel:
            if sel["insp"] is not None:
                self.inspector.show_inspection(sel["insp"], alive=True)
                pos = pos or sel["insp"].get("pos")
            else:
                self.inspector.set_alive(False)
        elif alive is False:
            self.inspector.set_alive(False)
        if pos is not None:
            self.selected_pos = tuple(pos)
            self.world.set_marker(self.selected_pos)
            if self.follow_action.isChecked():
                self.world.center_on(*self.selected_pos)
        elif alive is False or (self.selected_track and sel.get("insp", 1) is None):
            self.world.set_marker(self.selected_pos, dead=True)

    def _on_follow(self, on: bool) -> None:
        self.client.send("follow", on=bool(on))
        if on:
            if self.selected_pos is not None and self.world.shape is not None:
                h, w = self.world.shape
                self.world.center_on(*self.selected_pos, window=max(12.0, min(h, w) / 4.0))
            elif self.selected_id is None:
                self.status_msg("먼저 세계 화면에서 개체를 누르세요 (들여다보기 도구)", 4000)

    def clear_selection(self, send: bool = True) -> None:
        if send and self.selected_id is not None:
            self.client.send("select", id=None)
        self.selected_id = None
        self.selected_pos = None
        self.inspector.clear()
        self.world.set_marker(None)
        if self.follow_action.isChecked():
            self.follow_action.setChecked(False)

    # ================================================================== 닫기
    def closeEvent(self, ev):  # noqa: N802
        self.shutdown()
        super().closeEvent(ev)

    def shutdown(self) -> None:
        try:
            self.timer.stop()
        except RuntimeError:
            pass
        client = getattr(self, "client", None)
        if client is not None:
            client.stop()


def main(exp_id: str | None = None, preset: str = "default", seed: int = 0, inprocess: bool | None = None) -> int:
    """화면 진입점 (``leaps gui``). exp_id 가 없으면 e1, 없으면 목록의 첫 실험, 그것도 없으면 demo."""
    import multiprocessing as mp

    mp.freeze_support()
    if inprocess is None:
        inprocess = os.environ.get("LEAPS_INPROCESS", "").lower() in ("1", "true", "yes")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("생명의 도약")
    setup_application(app)
    win = MainWindow(exp_id, preset=preset, seed=seed, inprocess=inprocess)
    win.show()
    return int(app.exec())


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(*(sys.argv[1:2] or [None])))
