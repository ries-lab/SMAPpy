"""The scanned beam calibration window: a scanning microscope's bead scans, fitted, side by side.

The plugin *Scanned beam calibration* (`plugins/scanned_beam.py`) fits one scan from settings; this is the
window its button opens, shaped as the PSF calibration window is (`psf_window`): the scans and the settings on
the left, the scans as recorded (*Scans*, `stack_browser`) and one fit's pages on the right, and below them a
table with a row per fitted scan, so the day's scans -- a Gaussian, a top-hat, the two half-moons -- are read
against each other.  A window of its own rather than the plugin's panel and a figure window: a day is several
scans, and the comparison is the point (decided with Jonas, 2026-12-08).

**Fits run only on *Fit*.**  A fit takes minutes; adding a scan, changing a setting or selecting a row never
starts one.  *Fit* fits the scans selected in the list, all of them when none is.  The settings are the same for
every scan; the pattern on *auto* is each scan's own, from its SLM label.

**A file of several scans.**  An Abberior `.msr` holds several z stacks, each a field of beads, where a fit
takes one bead: it is listed as an entry per bead of every lit stack (`scanned_beam.entries_of`), kept and
fitted by its entry (`scan_entry`: the path, the stack, the bead), and *Scans* shows the whole field with its
beads ringed and numbered, the entry's own in blue.

**The beam shared between patterns.**  The beam before the SLM does not change with the pattern the SLM shows,
so a Gaussian scan's fit -- NA, iris, fill, aberrations -- can be held in the pattern scans' fits, which then
learn only their pattern, bead and detector (*beam from*, `scan_beads.beam_of`).  *Hold this beam in the
others* puts the selected fit's saved result into that field.

Only widgets: the fit, the numbers and the saving are the plugin module's (`fit_one`, `open_saved`), the
figures uipsf's (`uipsf.diagnostics.scan_figures`), and torch is imported only in the worker.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..gui import folders
from ..gui.params import SettingsForm
from ..gui.widgets import CollapsibleSection
from ..plugins.scanned_beam import (
    BEAM_FILTER,
    COLUMNS,
    CONTRASTED,
    FIGURES,
    SAME_CONTRAST,
    TIFF_FILTER,
    ScannedBeamSettings,
    key_numbers,
    entries_of,
    entry_label,
    scan_entry,
    split_entry,
    table_row,
)

#: the figure pages' tab titles, by figure
TITLES = {name: name.capitalize() for name in FIGURES}
class _Worker(QObject):
    done = Signal(str, object)
    progress = Signal(object)

    def __init__(self, kind, function):
        super().__init__()
        self.kind, self.function = kind, function

    def run(self):
        from .. import resources
        from .psf_window import release_memory
        try:
            with resources.job():                        # limited by *limit resources*
                value = self.function(self.progress.emit)
        except Exception as error:                       # shown, never fatal
            value, self.kind = error, "error"
        release_memory()
        self.done.emit(self.kind, value)


class ScannedBeamWindow(QMainWindow):
    """Scans and settings on the left; the scans, one fit's pages and the table of fits on the right."""

    def __init__(self, settings: Optional[ScannedBeamSettings] = None, parent=None):
        super().__init__(parent)
        from ..gui.help_window import attach_help
        attach_help(self, "Panels/Scanned beam calibration")
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("SMAPpy - Scanned beam calibration")
        self.setAcceptDrops(True)
        self.paths: List[str] = []
        self.results: Dict[str, object] = {}       # path -> `scanned_beam.Fitted`, in the order fitted
        self.shown: Optional[str] = None           # the fit whose pages are shown
        self.drawn: Dict[str, bool] = {}           # page -> drawn for the fit shown
        self.units = "nm"                          # the aberrations' units the pages are drawn in
        self.busy = False
        self._thread = None
        self._cancel = threading.Event()
        self._started = 0.0
        self.stack_viewer = None
        # a job the assistant started fails into the status line and `last_error`, never a modal box
        self.quiet_job = False
        self.last_error = ""

        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self._controls())
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(430)

        from .stack_browser import StackBrowser
        self.tabs = QTabWidget()
        self.tabs.setElideMode(Qt.ElideNone)
        self.stack_browser = StackBrowser()
        self.stack_browser.reader = self._browse
        self.stack_browser.label = entry_label
        self._fields: Dict[tuple, tuple] = {}     # (path, stack) -> (BeadStack, beads): *Scans*' fields
        self.tabs.addTab(self.stack_browser, "Scans")
        self.numbers = QPlainTextEdit(readOnly=True)
        self.tabs.addTab(self.numbers, "Numbers")
        self.canvases = {}
        self.same_contrast: Dict[str, QCheckBox] = {}   # page -> its tick, on the pages of data beside model
        from matplotlib.figure import Figure

        from ..gui.canvas import canvas_class, toolbar_class
        for name in FIGURES:
            figure = Figure(figsize=(9, 6), layout="tight")
            canvas = canvas_class()(figure)
            holder = QWidget()
            lay = QVBoxLayout(holder)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)
            if name in CONTRASTED:
                tick = QCheckBox(SAME_CONTRAST)
                tick.setToolTip("off: data and model of each plane on that plane's own contrast, so that its "
                                "shape shows; on: one contrast for all, so that how the light falls off with z "
                                "shows")
                tick.toggled.connect(lambda _, name=name: self._redraw_page(name))
                self.same_contrast[name] = tick
                lay.addWidget(tick)
            lay.addWidget(toolbar_class()(canvas, holder))
            lay.addWidget(canvas, 1)
            self.canvases[name] = (figure, canvas)
            self.tabs.addTab(holder, TITLES[name])
        self.tabs.currentChanged.connect(lambda _: self.redraw())

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(120)
        self.table.itemSelectionChanged.connect(self._row_chosen)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.tabs)
        below = QWidget()
        blayout = QVBoxLayout(below)
        blayout.setContentsMargins(2, 2, 2, 2)
        blayout.addWidget(QLabel("fitted scans: select one to show its pages"))
        blayout.addWidget(self.table)
        row = QHBoxLayout()
        self.browse_button = QPushButton("Browse stacks...")
        self.browse_button.setToolTip("the scan beside the model and the residual, slice by slice in any "
                                      "direction, in its own window")
        self.browse_button.clicked.connect(self.browse_stack)
        self.hold_button = QPushButton("Hold this beam in the others")
        self.hold_button.setToolTip("the selected fit's NA, iris, fill and aberrations held in the next fits "
                                    "(beam from): a Gaussian scan's beam for the day's pattern scans")
        self.hold_button.clicked.connect(self.hold_beam)
        self.open_button = QPushButton("Open result...")
        self.open_button.setToolTip("a saved result (_beam.json) drawn again with its scan, without fitting")
        self.open_button.clicked.connect(lambda: self.open_result())
        self.report_button = QPushButton("Save report...")
        self.report_button.setToolTip("one PDF of the selected rows, all when none is: the comparison table, "
                                      "then each scan's numbers, warnings, settings and figures")
        self.report_button.clicked.connect(lambda: self.save_report())
        self.export_button = QPushButton("Export model...")
        self.export_button.setToolTip("the selected fit as a model file (_beam.h5): its parameters and errors, "
                                      "the input field at the back aperture and the focal intensity, for SimuFLUX")
        self.export_button.clicked.connect(lambda: self.export_model())
        for button in (self.browse_button, self.hold_button, self.open_button, self.report_button,
                       self.export_button):
            row.addWidget(button)
        row.addStretch(1)
        blayout.addLayout(row)
        right.addWidget(below)
        right.setSizes([640, 200])

        whole = QSplitter(Qt.Horizontal)
        whole.addWidget(scroll)
        whole.addWidget(right)
        whole.setSizes([390, 1000])
        self.setCentralWidget(whole)
        self.status_bar = self.statusBar()
        self.resize(1400, 900)
        if settings is not None:
            self.take_settings(settings)
        self._refresh_files()
        self._update_buttons()

    # ------------------------------------------------------------ controls
    def _controls(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        files = QWidget()
        flayout = QVBoxLayout(files)
        flayout.setContentsMargins(0, 0, 0, 0)
        self.file_list = QListWidget()
        self.file_list.setToolTip("the bead scans; drop files here to add them.  Fit fits the selected ones, "
                                  "all when none is selected")
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMaximumHeight(140)
        self.file_list.itemSelectionChanged.connect(self._files_chosen)
        for key in (Qt.Key_Delete, Qt.Key_Backspace):
            shortcut = QShortcut(QKeySequence(key), self.file_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.remove_paths)
        flayout.addWidget(self.file_list)
        brow = QHBoxLayout()
        from ..gui.add_button import AddButton
        self.add_button = AddButton("Bead scans", TIFF_FILTER)
        self.add_button.chosen.connect(self.add_dropped)
        brow.addWidget(self.add_button)
        for label, slot in (("Remove", self.remove_paths), ("Clear", self.clear_paths)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            brow.addWidget(button)
        brow.addStretch(1)
        flayout.addLayout(brow)
        layout.addWidget(CollapsibleSection("bead scans", files, expanded=True))

        self.form = SettingsForm(ScannedBeamSettings)
        self.form.set_shown({"path": False})
        self.form.changed.connect(self._describe)
        self.form.changed.connect(self._units_changed)
        layout.addWidget(self.form)
        self.notice = QLabel(wordWrap=True)
        from ..gui.widgets import note_style
        self.notice.setStyleSheet(note_style())
        layout.addWidget(self.notice)

        row = QHBoxLayout()
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip("fit the selected scans, all of them when none is selected: a few minutes "
                                   "each")
        self.fit_button.clicked.connect(lambda: self.fit())
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.fit_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        layout.addStretch(1)
        return panel

    def settings(self, path: str = "") -> ScannedBeamSettings:
        """The form's settings for the scan at ``path``, an entry of the list (`scan_entry`)."""
        file, stack, bead = split_entry(path)
        return dataclasses.replace(self.form.value(), path=str(file), stack=stack, bead=bead)

    def take_settings(self, settings: ScannedBeamSettings) -> None:
        """The plugin's settings into the form, its scan added to the list (the plugin's button)."""
        self.form.set(settings)
        self.form.set_shown({"path": False, "stack": False, "bead": False})
        if settings.path:
            self.add_paths([scan_entry(settings.path, settings.stack, settings.bead)
                            if settings.stack or settings.bead else settings.path])
        self._describe()

    def _describe(self) -> None:
        """What the plugin's `describe` says of the settings, for the scan selected (or the first)."""
        from ..plugins.scanned_beam import ScannedBeamCalibration
        chosen = self.chosen_paths()
        try:
            state = ScannedBeamCalibration().describe(None, self.settings(chosen[0] if chosen else ""))
        except Exception as error:                       # a field mid-edit: said, not fatal
            self.notice.setText(f"{type(error).__name__}: {error}")
            return
        self.form.set_hints(state.hints)
        self.form.set_active(state.active)
        self.form.set_titles(state.titles)
        shown = dict(state.shown, path=False, stack=False, bead=False)
        self.form.set_shown(shown)
        self.notice.setText(state.notice.text if state.notice is not None else "")

    # ---------------------------------------------------------------- files
    def _refresh_files(self) -> None:
        self.file_list.blockSignals(True)
        chosen = set(self.chosen_paths(selected_only=True))
        self.file_list.clear()
        for path in self.paths:
            done = path in self.results
            self.file_list.addItem(("✓ " if done else "") + entry_label(path))
            item = self.file_list.item(self.file_list.count() - 1)
            item.setToolTip(path)
            item.setData(Qt.UserRole, path)
            item.setSelected(path in chosen)
        self.file_list.blockSignals(False)
        self.stack_browser.set_paths(self.paths)
        self._ring_beads()
        self._describe()

    def chosen_paths(self, selected_only: bool = False) -> List[str]:
        """The scans selected in the list; all of them when none is (unless ``selected_only``)."""
        chosen = [item.data(Qt.UserRole) for item in self.file_list.selectedItems()]
        return chosen or ([] if selected_only else list(self.paths))

    def add_paths(self, paths) -> None:
        """Add files or entries; an .msr as an entry per bead of each lit stack (`entries_of`)."""
        for path in (str(p) for p in paths):
            try:
                found = [path] if split_entry(path)[1] or split_entry(path)[2] else entries_of(path)
            except Exception as error:                   # a file that cannot be read: said, the others added
                self.error(error)
                continue
            for entry in found:
                if entry not in self.paths:
                    self.paths.append(entry)
        self._refresh_files()

    def _field(self, path: str, stack: str):
        """An .msr stack's whole field and its beads (`find_beads`), read once."""
        key = (path, stack)
        if key not in self._fields:
            from . import scanned
            from .input import BeadStack
            import dataclasses

            from ..plugins.scanned_beam import optics
            settings = dataclasses.replace(self.form.value(), path=path, stack=stack)
            box = settings.scan.box_um
            if scanned.is_msr(path):
                scan = scanned._read_msr(path, None, None, stack)
            else:                                        # a TIFF that does not say its step is still shown
                try:
                    scan = scanned._read_tiff(path, optics(settings)[0]["nm_per_v"], None, None)
                except ValueError:
                    scan = scanned._read_tiff(path, None, 1.0, 1.0)
            beads = scanned.find_beads(scan.stack, scan.step_nm, box)
            self._fields[key] = (BeadStack(scan.stack, np.asarray(scan.z_nm, float)), beads)
        return self._fields[key]

    def _browse(self, entry: str) -> list:
        """*Scans*' reading of an entry: the whole field it is cut from."""
        path, stack, _ = split_entry(entry)
        return [self._field(path, stack)[0]]

    def _ring_beads(self) -> None:
        """*Scans*' rings: each entry's field's beads, numbered as `find_beads` numbers them, its own in blue."""
        positions, states = [], {}
        for a, entry in enumerate(self.paths):
            path, stack, bead = split_entry(entry)
            if not bead:
                continue
            try:
                _, beads = self._field(path, stack)
            except Exception:                            # unreadable: *Scans* says so when it is shown
                continue
            for k, b in enumerate(beads, start=1):
                key = f"{a}:{k}"
                positions.append((a, b.x, b.y, key))
                states[key] = "used" if k == bead else "found"
        self.stack_browser.box_px = 2 * max((b.half_px for _, beads in self._fields.values() for b in beads),
                                            default=7) + 1
        self.stack_browser.set_marks(positions, (), states)

    def add_dropped(self, paths) -> None:
        """Files chosen by *Add...* or dropped on the window; a folder adds the TIFFs in it."""
        paths = [Path(p) for p in paths]
        if not paths:
            return
        folders.remember([str(p) for p in paths], stack=True)
        found = []
        for p in paths:
            if p.is_dir():
                found += sorted(str(q) for q in p.iterdir() if not q.name.startswith(".")
                                and q.suffix.lower() in (".tif", ".tiff", ".msr", ".obf"))
            else:
                found.append(str(p))
        self.add_paths(found)
        self.status_bar.showMessage(f"{len(found)} scan{'s' if len(found) != 1 else ''} added")

    def dragEnterEvent(self, event) -> None:
        from ..gui import drops
        if drops.accepts(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        from ..gui import drops
        paths = drops.local_paths(event.mimeData())
        event.acceptProposedAction()
        self.add_dropped(paths)

    def remove_paths(self) -> None:
        for path in self.chosen_paths(selected_only=True):
            self.paths.remove(path)
        self._refresh_files()

    def clear_paths(self) -> None:
        self.paths.clear()
        self._refresh_files()

    def _files_chosen(self) -> None:
        """A scan selected in the list: shown on *Scans*, its fit's pages if it has one."""
        chosen = self.chosen_paths(selected_only=True)
        if chosen:
            if chosen[0] in self.paths:
                self.stack_browser.file_slider.setValue(self.paths.index(chosen[0]))
            if chosen[0] in self.results and chosen[0] != self.shown:
                self.show_result(chosen[0])
        self._describe()

    # ----------------------------------------------------------------- work
    def error(self, exc) -> None:
        self.last_error = f"{type(exc).__name__}: {exc}"
        self.status_bar.showMessage(self.last_error)
        if not self.quiet_job:
            QMessageBox.warning(self, "Scanned beam calibration", self.last_error)

    def _update_buttons(self) -> None:
        self.fit_button.setEnabled(not self.busy and bool(self.paths))
        self.stop_button.setEnabled(self.busy)
        self.open_button.setEnabled(not self.busy)
        has = self.shown is not None
        self.browse_button.setEnabled(has)
        self.hold_button.setEnabled(has and not self.busy)
        self.report_button.setEnabled(bool(self.results) and not self.busy)
        self.export_button.setEnabled(has and not self.busy)

    def _work(self, kind: str, function) -> None:
        if self.busy:
            return
        self.busy = True
        self.last_error = ""
        self._cancel.clear()
        self._started = time.time()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setVisible(True)
        self._update_buttons()
        if self._thread is not None and self._thread.isRunning():   # its `done` came before its loop quit
            self._thread.quit()
            self._thread.wait()
        self._thread = QThread()
        self._thread.setStackSize(32 * 1024 * 1024)
        self._worker = _Worker(kind, function)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._progress)
        self._worker.done.connect(self._finished)
        self._worker.done.connect(self._thread.quit)
        from ..gui.activity import while_running  # the control window's running mark
        while_running(self._thread, "Scanned beam calibration")
        self._thread.start()

    def fit(self, paths: Optional[List[str]] = None) -> None:
        """Fit ``paths`` (the selected scans, all when none is), one after another, each shown as it is done."""
        paths = list(paths) if paths is not None else self.chosen_paths()
        if not paths:
            self.error(ValueError("add a bead scan first"))
            return
        try:
            settings = [self.settings(p) for p in paths]
        except Exception as error:                       # a field that does not parse
            self.error(error)
            return
        cancel = self._cancel

        def work(emit):
            from uipsf.solve.stop import Cancelled

            from ..plugins.scanned_beam import fit_one
            done = []
            for i, s in enumerate(settings):
                name = entry_label(scan_entry(s.path, s.stack, s.bead))

                def progress(fraction, text, i=i, name=name):
                    emit({"fraction": (i + fraction) / len(settings), "text": f"{name}: {text}"})
                try:
                    fitted = fit_one(s, progress, cancel)
                except Cancelled:
                    return done, True
                emit({"fitted": fitted})
                done.append(fitted)
            return done, False
        self._work("fit", work)

    def stop(self) -> None:
        self._cancel.set()
        self.status_bar.showMessage("stopping after the next step...")

    def open_result(self, path: Optional[str] = None) -> None:
        """A saved result drawn again with its scan (`scanned_beam.open_saved`): a day's fits compared without
        fitting them again."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open a scanned beam result", folders.start(),
                                                  BEAM_FILTER)
            if not path:
                return

        def work(emit):
            from ..plugins.scanned_beam import open_saved
            return [open_saved(path)], False
        self._work("open", work)

    def _progress(self, entry) -> None:
        if "fitted" in entry:
            self._take(entry["fitted"])
            return
        fraction = float(entry.get("fraction", 0.0))
        self.progress_bar.setValue(int(round(1000 * fraction)))
        elapsed = time.time() - self._started
        if fraction > 0.02:
            from .psf_methods import duration
            self.progress_bar.setFormat(f"%p% - about {duration(elapsed * (1 - fraction) / fraction)} left")
        self.status_bar.showMessage(entry.get("text", ""))

    def _finished(self, kind: str, value) -> None:
        self.busy = False
        self.progress_bar.setVisible(False)
        quiet, self.quiet_job = self.quiet_job, False
        if kind == "error":
            self.quiet_job = quiet
            self.error(value)
            self.quiet_job = False
            self._update_buttons()
            return
        done, stopped = value
        if kind == "open":
            for fitted in done:
                self._take(fitted)
        names = ", ".join(f.name for f in done)
        self.status_bar.showMessage(("stopped; " if stopped else "") +
                                    (f"{'opened' if kind == 'open' else 'fitted'}: {names}" if done else
                                     "nothing fitted"))
        self._update_buttons()

    def _take(self, fitted) -> None:
        """A fit done or opened: kept, listed in the table, and shown."""
        entry = fitted.entry
        self.results.pop(entry, None)
        self.results[entry] = fitted
        if entry not in self.paths:
            self.paths.append(entry)
        self._refresh_files()
        self.refresh_table()
        self.show_result(entry)

    # -------------------------------------------------------------- results
    def refresh_table(self) -> None:
        self.table.blockSignals(True)
        order = list(self.results)
        self.table.setRowCount(len(order))
        for i, path in enumerate(order):
            fitted = self.results[path]
            try:
                values = table_row(fitted)
            except Exception as error:                   # a row that cannot be read: said in it
                values = [fitted.name, f"{type(error).__name__}: {error}"]
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if j == 0:
                    item.setToolTip(path)
                    if fitted.warnings:
                        item.setText("⚠ " + item.text())
                        item.setToolTip("\n".join(fitted.warnings))
                self.table.setItem(i, j, item)
            if path == self.shown:
                self.table.selectRow(i)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def _row_chosen(self) -> None:
        rows = {index.row() for index in self.table.selectedIndexes()}
        if rows:
            path = list(self.results)[min(rows)]
            if path != self.shown:
                self.show_result(path)

    def chosen_results(self) -> list:
        """The fits of the table's selected rows, in its order; all of them when none is selected."""
        order = list(self.results)
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        return [self.results[order[r]] for r in rows if r < len(order)] or list(self.results.values())

    def save_report(self, path: Optional[str] = None) -> Optional[Path]:
        """One PDF of the selected rows (`scanned_beam.write_report`): the comparison table, then each scan's
        pages.  Asks where unless ``path`` is given; written here, a few seconds a scan."""
        chosen = self.chosen_results()
        if not chosen:
            self.error(ValueError("fit or open a scan first"))
            return None
        if path is None:
            from ..plugins.scanned_beam import report_path
            start = report_path(chosen[0].path, chosen[0].tag) if len(chosen) == 1 else \
                Path(chosen[0].path).with_name("scanned_beam_report.pdf")
            path, _ = QFileDialog.getSaveFileName(self, "Save a scanned beam report", str(start),
                                                  "PDF (*.pdf)")
            if not path:
                return None
        from ..plugins.scanned_beam import write_report
        try:
            written = write_report(chosen, path, units=self.units)
        except Exception as error:                       # said, never fatal
            self.error(error)
            return None
        self.status_bar.showMessage(f"report of {len(chosen)} scan{'s' if len(chosen) != 1 else ''}: {written}")
        return written

    def export_model(self, path: Optional[str] = None) -> Optional[Path]:
        """The fit shown as a model file (`scanned_beam.export_model`).  Asks where unless ``path`` is given."""
        if self.shown is None:
            self.error(ValueError("fit or open a scan first"))
            return None
        from ..plugins.scanned_beam import export_model, model_path
        fitted = self.results[self.shown]
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export a scanned beam model", str(model_path(fitted.path, fitted.tag)),
                                                  "Model file (*.h5)")
            if not path:
                return None
        try:
            written = export_model(fitted, path)
        except Exception as error:                       # said, never fatal
            self.error(error)
            return None
        self.status_bar.showMessage(f"model of {fitted.name}: {written}")
        return written

    def show_result(self, path: str) -> None:
        """The fit of ``path`` on the pages: its numbers at once, its figures when their page is in front."""
        self.shown = path
        self.drawn = {}
        fitted = self.results[path]
        self._show_numbers(fitted)
        if self.tabs.currentIndex() == 0:
            self.tabs.setCurrentIndex(1)
        order = list(self.results)
        self.table.blockSignals(True)
        self.table.selectRow(order.index(path))
        self.table.blockSignals(False)
        self._update_buttons()
        self.redraw()

    def _show_numbers(self, fitted) -> None:
        """The fit's text on *Numbers*, its key numbers in the units the form asks (the rest as the fit said)."""
        lines = fitted.text.split("\n")
        n = len(key_numbers(fitted.fit.row, fitted.settings.units))
        lines = [f"{what}: {value}" for what, value in key_numbers(fitted.fit.row, self.units)] + lines[n:]
        warnings = "".join(f"\n⚠ {w}" for w in fitted.warnings)
        self.numbers.setPlainText(f"{fitted.name}\n\n" + "\n".join(lines) + (f"\n{warnings}" if warnings else ""))

    def _units_changed(self) -> None:
        """*aberration units* changed: the numbers and the pupil page in them, no fit."""
        try:
            units = self.form.value().units
        except Exception:                                # noqa: BLE001 -- a field mid-edit
            return
        if units == self.units:
            return
        self.units = units
        if self.shown is not None:
            self._show_numbers(self.results[self.shown])
        self._redraw_page("pupil")

    def _redraw_page(self, name: str) -> None:
        """``name``'s page drawn again for the fit shown, now if it is in front, else when it comes to be."""
        self.drawn.pop(name, None)
        self.redraw()

    def redraw(self) -> None:
        """The figure page in front drawn for the fit shown, once."""
        name = self._page_in_front()
        if self.shown is None or name not in self.canvases or self.drawn.get(name):
            return
        from ..plugins.scanned_beam import _DRAW
        fit = self.results[self.shown].fit
        figure, canvas = self.canvases[name]
        try:
            figure.clear()
            tick = self.same_contrast.get(name)
            _DRAW[name](figure, fit, same_contrast=tick is not None and tick.isChecked(), units=self.units)
        except Exception as error:
            self.status_bar.showMessage(f"could not draw {name}: {type(error).__name__}: {error}")
            return
        self.drawn[name] = True
        if canvas.toolbar is not None:
            canvas.toolbar.update()
        canvas.draw_idle()

    def _page_in_front(self) -> str:
        """The figure in front, by its name in `FIGURES`; "" for *Scans* and *Numbers*."""
        text = self.tabs.tabText(self.tabs.currentIndex())
        return next((name for name, title in TITLES.items() if title == text), "")

    def browse_stack(self) -> None:
        """The scan beside the model and the residual (`stack_view`), on the planes as fitted."""
        if self.shown is None:
            return
        import numpy as np

        from .model_views import ModelViews
        from .stack_view import StackViewer
        fit = self.results[self.shown].fit
        data = np.where(fit.keep, fit.stack, fit.mu)          # the masked pixels as the model has them
        views = ModelViews(data=[data], model=[np.asarray(fit.mu, float)], z_nm=np.asarray(fit.z_nm, float),
                           titles=[""])
        if self.stack_viewer is None:
            self.stack_viewer = StackViewer(views.data, None, views.titles, None, self, views=views)
        else:
            self.stack_viewer.set_views(views)
        self.stack_viewer.setWindowTitle(f"SMAPpy - {self.results[self.shown].name}: scan and model")
        self.stack_viewer.show()
        self.stack_viewer.raise_()

    def hold_beam(self) -> None:
        """The selected fit's beam held in the next fits: its saved result put in *beam from* (saved now if
        it was not)."""
        if self.shown is None:
            return
        fitted = self.results[self.shown]
        saved = fitted.saved
        if saved is None:
            from ..plugins.scanned_beam import save_result
            saved = save_result(fitted.path, fitted.fit.row, fitted.settings, fitted.fit.p, fitted.tag)
            fitted.saved = saved
        self.form.set_values({"beam.beam_from": str(saved)})
        self._describe()
        row = fitted.fit.row
        self.status_bar.showMessage(f"the next fits hold the beam of {fitted.name} (NA {row['na']:.3f}): select "
                                    "the pattern scans and press Fit")

    def window_image(self):
        """What Edit > Copy window as image takes from here: the page in front."""
        from ..gui.figures import figure_image, window_image
        name = self._page_in_front()
        if name in self.canvases and self.drawn.get(name):
            return figure_image(self.canvases[name][0])
        return window_image(self.tabs.currentWidget())

