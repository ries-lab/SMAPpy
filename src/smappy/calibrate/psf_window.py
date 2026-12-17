"""The PSF calibration window: one place to make a PSF calibration, by the method chosen.

Only widgets.  The methods are entries in `psf_methods` -- *bead average*
(the bead calibration's) and *pupil model (uiPSF)* -- each saying which of
the sections below it reads, how it runs, its pages and its bead table; the
window shows the chosen one's and knows none of them (`docs/uipsf/plan.md` §7.5).

The *sample* comes first, and the method box offers what fits it (`psf_methods.SAMPLE_METHODS`):
beads in a z stack (bead average, pupil model, elliptical Gaussian); molecules on the coverslip in a z
stack (pupil model, elliptical Gaussian: `psf_methods.MoleculeStack`, `MoleculeElliptical`, their section
*molecules*); blinking molecules in the sample, in situ (the pupil model, `psf_methods.InSitu`, its section
*in situ*).  The mode box offers the modes the method has (`for_mode`).  The molecules' methods find
*molecules*, ring them on their frames, and count them by state in the table.  The elliptical Gaussian
makes no PSF: the curves of an elliptical Gaussian's widths in z, for Astigmatic z, from its own section;
its *Use* button and the `calibrated` signal hand them to that plugin, and it is never listed for the
fitters.

What every method shares is the window's: the stacks and their *Stacks*
page (`stack_browser`), *mode* (single channel or dual colour), the two steps
*Detect beads* and *Calibrate* with a progress bar and the time left, *save
model* -- saved beside the stacks under the bead calibration's name and
handed to the fitter -- *Save as...*, the bead table with its marks for the
next *Calibrate*, the stack browser (`stack_view`, data beside the model)
and the worker thread.

torch is imported only by the pupil model's run: without it the window opens,
the pupil model says how to install it, and the bead average works as ever.
"""
from __future__ import annotations

import sys
import threading
from dataclasses import fields, replace
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QEvent, QObject, Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
                               QListWidget, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..gui import folders
from ..gui.params import SettingsForm
from ..gui.widgets import CollapsibleSection
from .core import CalibrationSettings
from .dual import DualColorSettings, bead_specs
from .elliptical import EllipticalCalibrationSettings
from .input import acquisition_kind, discover_acquisitions, is_fourpi_scan
from .psf_methods import (AVERAGE_ONLY, METHODS, SAMPLES, LearningProgress, duration, for_mode, methods_of, modes_of,
                          sample_of)
from .insitu import InSituSettings
from .insitu_run import InSituModelSettings
from .molecule_stack import MoleculeStackSettings
from .pupil import BeadSettings, OpticsSettings, RunSettings, SplineSettings
from .medium import FIELDS as MEDIUM_FIELDS


def torch_missing():
    """What the pupil model lacks, with the command that brings it; None when a usable torch is here."""
    from .. import torch_install
    problem = torch_install.problem()
    if problem is None:
        return None
    return (f"The pupil model needs PyTorch: {problem}.  Install PyTorch puts {torch_install.described()} "
            f"into this Python; or, in a terminal:\n{shell_line(torch_install.command())}")


def torch_slow():
    """What the window says when torch works but leaves the NVIDIA card unused (`torch_install.replacement`),
    with the command that brings the card's build; None otherwise."""
    from .. import torch_install
    reason = torch_install.replacement()
    if reason is None:
        return None
    return (f"{reason}.  Install PyTorch replaces it with the build for the card; or, in a terminal:\n"
            f"{shell_line(torch_install.command(replace=True))}")


def _learnt_with(inputs):
    """A method's inputs without where they are learnt: *run on* moves no number, so a run from the last fit
    can go to a host, or come back."""
    if not inputs or "run" not in inputs:
        return inputs
    return {**inputs, "run": replace(inputs["run"], run_on="here")}


def learning_device() -> str:
    """"on the graphics card (…)", "on Apple's GPU" or "on the CPU" (`uipsf.device.describe`); empty where torch
    cannot be loaded, which the notice says already."""
    try:
        from uipsf.device import describe
        return describe()
    except Exception:
        return ""


def shell_line(parts, windows: Optional[bool] = None) -> str:
    """``parts`` as a line to paste into a terminal.

    Joined with spaces, a Python under ``C:\\Program Files`` was cut at the
    space and the command found no ``C:\\Program``: cmd's quoting on Windows,
    the shell's elsewhere.  On Windows a part with ``>`` is quoted as well,
    which `subprocess.list2cmdline` leaves bare: ``torch>=2.4`` is a
    redirection in cmd and in PowerShell alike.
    """
    import shlex
    import subprocess
    if not (sys.platform.startswith("win") if windows is None else windows):
        return shlex.join(parts)
    quoted = []
    for part in parts:
        text = subprocess.list2cmdline([part])
        if not text.startswith('"') and any(c in text for c in "<>|&^"):
            text = f'"{text}"'
        quoted.append(text)
    return " ".join(quoted)


def _chosen(box):
    """A page control's value: a tick's state or a choice's text."""
    return box.isChecked() if isinstance(box, QCheckBox) else box.currentText()


# what the control window's running mark calls each job of this window's
PSF_WORK = {"detected": "PSF calibration: detect", "result": "PSF calibration",
            "halves": "PSF calibration: halves"}


class _Worker(QObject):
    done = Signal(str, object)
    progress = Signal(object)

    def __init__(self, kind, function):
        super().__init__()
        self.kind, self.function = kind, function

    def run(self):
        from .. import resources
        try:
            with resources.job():                        # limited by *limit resources*
                value = self.function(self.progress.emit)
        except Exception as error:                       # shown, never fatal
            value, self.kind = error, "error"
        release_memory()
        self.done.emit(self.kind, value)


def _with_steps(detected, paths, wanted: bool):
    """``detected`` with the stacks' own z steps (`psf_methods.file_z_steps`), read in the worker."""
    if wanted and detected is not None and hasattr(detected, "z_steps_nm"):
        from .psf_methods import file_z_steps
        detected.z_steps_nm = file_z_steps(paths)
    return detected


def release_memory() -> None:
    """What torch's allocators kept from a run handed back to the system, where torch is loaded at all
    (`uipsf.device.release_memory`): after a calibration Apple's GPU kept 3-4 GB and the next run swapped."""
    if "torch" not in sys.modules:
        return
    try:
        from uipsf.device import release_memory as release
        release()
    except Exception as error:                           # noqa: BLE001 -- tidying, never a reason to fail a run
        print(f"releasing memory: {error}", file=sys.stderr)


class PSFCalibrationWindow(QMainWindow):
    """Files and settings on the left; the method's pages and the bead table on the right."""

    # the saved calibration's path and whether it is dual colour: which fitter it goes to
    calibrated = Signal(str, bool)

    def __init__(self, paths=(), parent=None):
        super().__init__(parent)
        from ..gui.help_window import attach_help
        attach_help(self, "Panels/PSF calibration")
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("SMAPpy - PSF calibration")
        self.setAcceptDrops(True)           # stacks dropped on it are added (`add_dropped`)
        self.paths: List[str] = [str(p) for p in paths]
        self.chosen = methods_of(SAMPLES[0])[0]     # as the method box names it
        self.method = self.chosen                   # what runs: the chosen method in the chosen mode (`for_mode`)
        self.run_result = None
        self.detected = None                # what Detect beads found, until a setting it read changes
        self.marks: dict = {}
        self.busy = False
        self._thread = None
        # a job the assistant started (`gui/window_actions.py`) fails into the status line and
        # `last_error`, never a modal box: one would hold the assistant's queue on the GUI thread
        self.quiet_job = False
        self._job_quiet = False
        self.last_error = ""
        self._cancel = threading.Event()
        self.stack_viewer = None
        self.pages: list = []
        self.choices: list = []                    # per page, its choices' boxes (`Page.controls`)

        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self._controls())
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(430)

        from .stack_browser import StackBrowser
        self.tabs = QTabWidget()
        self.tabs.setElideMode(Qt.ElideNone)
        self.tabs.currentChanged.connect(lambda _: self.redraw())
        # the first page, always there: the stacks as recorded, the detected beads ringed on them
        self.stack_browser = StackBrowser()
        self.stack_browser.on_pick = self._select_bead
        from ..plugins import ShapeEdit
        self.region_edit = ShapeEdit("region.shapes", panel=0, shapes=[], on_change=self._region_drawn)
        self.stack_browser.set_region(self.region_edit)
        self._region_marked = set()         # beads marked out because the region leaves them out
        self.tabs.addTab(self.stack_browser, "Stacks")
        self.bead_table = QTableWidget(0, 0)
        self.bead_table.verticalHeader().setVisible(False)
        self.bead_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.bead_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.bead_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bead_table.setMinimumHeight(140)
        self.bead_table.itemSelectionChanged.connect(self._selection_changed)
        toggle = QShortcut(QKeySequence(Qt.Key_Space), self)
        toggle.setContext(Qt.WindowShortcut)
        toggle.activated.connect(self.toggle_beads)

        right = QSplitter(Qt.Vertical)
        right.addWidget(self.tabs)
        table_side = QWidget()
        tlayout = QVBoxLayout(table_side)
        tlayout.setContentsMargins(2, 2, 2, 2)
        self.table_hint = QLabel()
        tlayout.addWidget(self.table_hint)
        tlayout.addWidget(self.bead_table)
        row = QHBoxLayout()
        self.toggle_button = QPushButton("Exclude / include")
        self.toggle_button.clicked.connect(self.toggle_beads)
        self.browse_button = QPushButton("Browse stacks...")
        self.browse_button.setToolTip("the beads beside the model and the residual, the average or one bead at "
                                      "a time, slice by slice in any direction, in its own window")
        self.browse_button.clicked.connect(self.browse_stack)
        self.halves_button = QPushButton("Uncertainty from halves...")
        self._halves_tip = ("learn the calibration again on random halves of its used beads, each from the "
                            "run's own start, and show how far they disagree beside the CRLB: an error bar "
                            "that bead-to-bead differences are in too")
        self.halves_button.setToolTip(self._halves_tip)
        self.halves_button.clicked.connect(lambda: self.halves())   # not clicked(bool) as the splits
        row.addWidget(self.toggle_button)
        row.addWidget(self.browse_button)
        row.addWidget(self.halves_button)
        row.addStretch(1)
        tlayout.addLayout(row)
        right.addWidget(table_side)
        right.setSizes([620, 220])

        whole = QSplitter(Qt.Horizontal)
        whole.addWidget(scroll)
        whole.addWidget(right)
        whole.setSizes([390, 1000])
        self.setCentralWidget(whole)
        self.status_bar = self.statusBar()
        self.resize(1400, 900)
        self._refresh_files()
        self._show_method()
        for form in (*self.detection_forms.values(), self.insitu_detection_form, self.molecule_form):
            form.changed.connect(self._detection_changed)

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
        self.file_list.setToolTip("the bead stacks; drop files or folders here (several at once) to add them")
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMaximumHeight(120)
        # Delete (Backspace on a Mac keyboard) removes the selection and selects the next entry, so
        # pressing it again and again empties the list; a widget shortcut, so the window's other keys
        # and a focused field's own Backspace are left alone.
        for key in (Qt.Key_Delete, Qt.Key_Backspace):
            shortcut = QShortcut(QKeySequence(key), self.file_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.remove_paths)
        flayout.addWidget(self.file_list)
        brow = QHBoxLayout()
        from ..gui.add_button import AddButton
        self.add_button = AddButton("Bead stacks", "Image stacks (*.tif *.tiff *.ome.tif *.dcimg *.mat);;"
                                                   "All files (*)")
        self.add_button.chosen.connect(self.add_dropped)
        brow.addWidget(self.add_button)
        for label, slot in (("Remove", self.remove_paths), ("Clear", self.clear_paths)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            brow.addWidget(button)
        flayout.addLayout(brow)
        self.subdirectories = QCheckBox("search subdirectories")
        self.subdirectories.setChecked(True)
        flayout.addWidget(self.subdirectories)
        self.files_section = CollapsibleSection("bead stacks", files, expanded=True)
        layout.addWidget(self.files_section)

        def choice(label, items, slot):
            line = QHBoxLayout()
            line.addWidget(QLabel(label))
            box = QComboBox()
            box.addItems(items)
            box.currentTextChanged.connect(slot)
            line.addWidget(box, 1)
            layout.addLayout(line)
            return box
        # what was imaged, first; the method box offers what fits it, the mode box what the method has
        self.sample_box = choice("sample", list(SAMPLES), self.sample_changed)
        self.sample_box.setToolTip("what the files show: beads stepped through focus, single molecules on the "
                                   "coverslip stepped through focus, or a blinking sample imaged at one focus")
        self.method_box = choice("method", [m.label for m in methods_of(SAMPLES[0])], self.method_changed)
        self.mode_box = choice("mode", list(modes_of(methods_of(SAMPLES[0])[0])), self.mode_changed)

        # one RunSettings, two forms: *start from* is a choice of the model, *save model* of the run
        self.run_form = SettingsForm(RunSettings)
        self.run_form.set_shown({"start_from": False})
        self.run_form.field_changed.connect(lambda *_: self._run_changed())
        layout.addWidget(self.run_form)
        self.start_form = SettingsForm(RunSettings)
        self.start_form.set_shown({"save_model": False, "run_on": False})
        # the microscope control (`gui.microscope_form`): the first stack's microscope in one
        # line, its values a button away, locked until unlocked
        from ..gui.microscope_form import MicroscopeForm
        self.optics_form = MicroscopeForm(OpticsSettings)
        self.optics_form.field_changed.connect(self._optics_changed)
        self.optics_form.set_shown({name: False for name in MEDIUM_FIELDS})
        self.optics_camera = None
        # the sample's index (`calibrate.medium`): the optics' fields, shown at the head of the model where it
        # is seen, not in the microscope control, locked and folded -- it is the sample's, not the microscope's
        from ..plugins import param_specs
        specs = param_specs(OpticsSettings)
        self.medium_form = SettingsForm(OpticsSettings, {name: specs[name] for name in MEDIUM_FIELDS})
        self.medium_form.field_changed.connect(self._medium_changed)
        self.model_form = SettingsForm(BeadSettings)
        self.model_form.changed.connect(self._show_model)       # the magnitude decides the SAF damping's row
        model = QWidget()
        mlayout = QVBoxLayout(model)
        mlayout.setContentsMargins(0, 0, 0, 0)
        mlayout.addWidget(self.medium_form)
        mlayout.addWidget(self.start_form)
        mlayout.addWidget(self.model_form)
        self.spline_form = SettingsForm(SplineSettings)
        holder = QWidget()
        hlayout = QVBoxLayout(holder)
        hlayout.setContentsMargins(0, 0, 0, 0)
        self.detection_forms = {}
        for cls in (CalibrationSettings, DualColorSettings):
            form = SettingsForm(cls, bead_specs(cls))
            hlayout.addWidget(form)
            self.detection_forms[cls] = form
        # in situ: its own choices (the focus, the start, the coverslip, the rounds) and, under more, how the
        # molecules are found and chosen
        self.insitu_form = SettingsForm(InSituModelSettings)
        self.insitu_form.changed.connect(self._show_astigmatism)
        self.start_form.changed.connect(self._show_astigmatism)
        self.insitu_detection_form = SettingsForm(InSituSettings)
        insitu = QWidget()
        ilayout = QVBoxLayout(insitu)
        ilayout.setContentsMargins(0, 0, 0, 0)
        ilayout.addWidget(self.insitu_form)
        ilayout.addWidget(self.insitu_detection_form)
        # molecules on the coverslip in z sweeps: how many, and under more how they are found and their height
        self.molecule_form = SettingsForm(MoleculeStackSettings)
        # elliptical Gaussian: the fit box and the curves' terms
        self.elliptical_form = SettingsForm(EllipticalCalibrationSettings)
        # 4Pi beads: where the channels are, the scan's z step and mirror steps, the model's order
        from .fourpi_beads import FourPiBeadSettings
        self.fourpi_form = SettingsForm(FourPiBeadSettings)
        # *γ held* is the beads' and the molecules' (`pupil.hold_gamma`); 4Pi learns its own γ
        from .pupil import MAGNITUDES
        self.fourpi_form.set_choices({"psf.magnitude": [c for c in MAGNITUDES if c[0] != "held"]})
        self.fourpi_form.changed.connect(self._show_fourpi)
        # 4Pi in situ: the bead model it starts from, the movie's fit with it, which molecules and how
        from .fourpi_insitu import FourPiInSituSettings
        self.fourpi_insitu_form = SettingsForm(FourPiInSituSettings)
        self.fourpi_insitu_form.changed.connect(self._show_fourpi_insitu)
        # where spots are used: drawn on the Stacks page (`gui.region_editor`), as the fitters' fit region on
        # their Preview; the form keeps the shapes, a count and *clear*, and *use the region*
        from ..drawn_region import RegionSettings
        self.region_form = SettingsForm(RegionSettings)
        self.region_form.changed.connect(self._region_form_changed)
        self.sections = {"microscope": CollapsibleSection("microscope", self.optics_form, expanded=False),
                         "model": CollapsibleSection("model", model, expanded=True),
                         "in situ": CollapsibleSection("in situ", insitu, expanded=True),
                         "molecules": CollapsibleSection("molecules", self.molecule_form, expanded=True),
                         "elliptical": CollapsibleSection("elliptical Gaussian", self.elliptical_form,
                                                          expanded=True),
                         "4Pi": CollapsibleSection("4Pi", self.fourpi_form, expanded=True),
                         "4Pi in situ": CollapsibleSection("4Pi in situ", self.fourpi_insitu_form, expanded=True),
                         "beads": CollapsibleSection("beads", holder, expanded=True),
                         "region": CollapsibleSection("fit region", self.region_form, expanded=False),
                         "spline": CollapsibleSection("spline", self.spline_form, expanded=False)}
        for section in self.sections.values():
            layout.addWidget(section)

        self.notice = QLabel(torch_missing() or "")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.notice)
        self.install_button = QPushButton("Install PyTorch")
        self.install_button.setToolTip("install PyTorch into the Python running SMAPpy; pip's progress shows "
                                       "below, and pressing again stops it")
        self.install_button.clicked.connect(self.install_torch)
        layout.addWidget(self.install_button)
        from ..gui.installer import Installer
        self._installer = Installer(self)
        self._installer.line.connect(lambda text: self.status_bar.showMessage(text))
        self._installer.done.connect(self._installer_finished)
        self._device = None                 # where the pupil model learns, found once (`learning_device`)

        self.detect_button = QPushButton("Detect beads")
        self.detect_button.setToolTip("find the beads, ring them on the Stacks page and say how long "
                                      "calibrating them will take")
        self.detect_button.clicked.connect(self.detect)
        self.run_button = QPushButton("Calibrate")
        self.run_button.setToolTip("calibrate from the detected beads (detecting them first if they are not); "
                                   "the fit quality and the model against the data follow")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("stop the pupil model's learning within seconds; nothing is saved")
        self.stop_button.clicked.connect(self._cancel.set)
        self.found_label = QLabel("")
        self.found_label.setWordWrap(True)
        self.found_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # what a run found wrong with itself (`Run.extra["warning"]`): a 4Pi pupil model whose fringe is
        # not its beads' -- a line that stays, where the status bar's summary is gone at the next message
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.warning_label.setStyleSheet("color: #c06000")
        self.warning_label.setVisible(False)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setVisible(False)
        self.save_as_button = QPushButton("Save as...")
        self.save_as_button.setToolTip("save this calibration somewhere else, or when save model was off")
        self.save_as_button.clicked.connect(self.save_as)
        self.use_button = QPushButton("Use in the Spline 3D fitter")
        self.use_button.setToolTip("put the saved calibration into the fitter's calibration field")
        self.use_button.clicked.connect(self._use_in_fitter)
        self.keep_button = QPushButton("Add to microscope...")
        self.keep_button.setToolTip("keep this model's pupil -- its phase, γ or magnitude, and blur -- with "
                                    "the microscope, for the state of its 3D lens: in situ learning starts "
                                    "from it")
        self.keep_button.clicked.connect(self._keep_pupil)
        self.open_button = QPushButton("Open calibration...")
        self.open_button.setToolTip("a saved calibration's pages and bead table again, with its settings, and "
                                    "its bead stacks where they are found")
        self.open_button.clicked.connect(lambda: self.open_calibration())   # not clicked(bool) as the path
        steps = QHBoxLayout()
        steps.addWidget(self.detect_button)
        steps.addWidget(self.run_button)
        steps.addWidget(self.stop_button)
        layout.addLayout(steps)
        layout.addWidget(self.found_label)
        layout.addWidget(self.warning_label)
        layout.addWidget(self.progress_bar)
        for button in (self.save_as_button, self.use_button, self.keep_button, self.open_button):
            layout.addWidget(button)
        layout.addStretch(1)
        return panel

    @property
    def is_dual(self) -> bool:
        return self.mode_box.currentText() == "Dual colour"

    @property
    def detection_form(self) -> SettingsForm:
        return self.detection_forms[DualColorSettings if self.is_dual else CalibrationSettings]

    def _show_method(self) -> None:
        """Show what the chosen method reads, and only that."""
        reads = self.method.sections
        insitu = reads.get("in situ", False)
        for name in ("model", "spline"):
            self.sections[name].setVisible(reads[name])
        # every method reads the camera and the pixel; a model the optics too (`_show_optics`)
        self.sections["microscope"].setVisible(True)
        if hasattr(self, "paths"):
            self._show_optics()
        self.sections["in situ"].setVisible(insitu)
        molecules = reads.get("molecules", False)
        self.sections["molecules"].setVisible(molecules)
        self.molecule_form.set_shown({"registration": self.is_dual, "channels": self.is_dual})
        self.sections["elliptical"].setVisible(reads.get("elliptical", False))
        fourpi = reads.get("4Pi", False)
        self.sections["4Pi"].setVisible(fourpi)
        self._show_fourpi()
        self._show_model()
        # 4Pi finds its beads on channel 0 by itself, and its channels are its section's
        fourpi_insitu = reads.get("4Pi in situ", False)
        self.sections["4Pi in situ"].setVisible(fourpi_insitu)
        self._show_fourpi_insitu()
        self.sections["beads"].setVisible(not insitu and not fourpi and not molecules and not fourpi_insitu)
        self.files_section.button.setText(getattr(self.method, "files", "bead stacks"))
        self.detect_button.setText(f"Detect {getattr(self.method, 'finds', 'beads')}")
        # z sweeps are read as movies are, frame by frame, each molecule ringed on its own frame
        files = getattr(self.method, "files", "")
        self.stack_browser.set_movie(files in ("movies", "z sweeps"), sweeps=files == "z sweeps")
        self.start_form.setVisible(reads["start from"])
        # where it is learnt, of the methods uipsf learns; the hosts read again, as Preferences has them now
        self.run_form.refresh()
        self.run_form.set_shown({"start_from": False, "run_on": getattr(self.method, "remote", False)})
        wanted = DualColorSettings if self.is_dual else CalibrationSettings
        shared = {f.name for f in fields(CalibrationSettings)}
        for cls, form in self.detection_forms.items():
            form.setVisible(cls is wanted)
            form.set_shown({name: reads["averaging"] for name in AVERAGE_ONLY if name in shared})
        pupil = self.method.key in ("pupil", "insitu", "molecules") or getattr(self.method, "needs_torch", False)
        missing = torch_missing()
        # a CPU build on a machine with an NVIDIA card works, slowly: said and offered, never blocking
        note = missing or torch_slow()
        self.notice.setText(note or "")
        self.notice.setVisible(pupil and note is not None)
        # shown only while torch is missing, too old or the CPU's beside a card: nothing to press once it is right
        self.install_button.setVisible(pupil and (note is not None or self._installer.running))
        self.stop_button.setVisible(pupil)
        self.browse_button.setVisible(self.method.has_stack)
        self.toggle_button.setVisible(getattr(self.method, "marks", True))
        self.halves_button.setVisible(getattr(self.method, "has_halves", False))
        self.table_hint.setText("beads - space marks a used bead to be excluded"
                                + (" or a rejected one to be included" if self.method.marks_include else "")
                                + ", then Calibrate")
        self.use_button.setText(getattr(self.method, "use_label", None) or (
            "Use in the Spline 3D 2C fitter" if self.is_dual else "Use in the Spline 3D fitter"))
        self._update_buttons()

    def _show_fourpi(self) -> None:
        """The typed corners only while the channels are typed, the magnitude modes only for a Zernike
        magnitude, the SAF damping only for a buffer typed below the NA, the mirror steps only for scans that
        have them (`fourpi_beads.fourpi_shown`); and the z step the scans' record gives on *auto*."""
        from .fourpi_beads import fourpi_shown, scan_facts
        try:
            settings = self.fourpi_form.value()
        except ValueError:                           # a field that does not read: leave the form as it is
            return
        try:
            optics = self._optics()
            na = optics.resolved(self.optics_camera)["NA"] if self.optics_camera is not None else optics.NA
            ring = na is not None and self._sample_index(optics, True) < na
        except Exception:                            # no stacks, or values that do not read: index-matched
            ring = False
        # once per list of files, and only where the form is shown: a folder of scans is looked through
        if self.sections["4Pi"].isHidden():
            facts = {"step": None, "phases": 1}
        else:
            key = tuple(self.paths)
            if getattr(self, "_fourpi_facts", (None,))[0] != key:
                self._fourpi_facts = (key, scan_facts(key))
            facts = self._fourpi_facts[1]
        self.fourpi_form.set_hints({"z_step_nm": facts["step"], "min_distance_px": "by light"})
        self.fourpi_form.set_shown(fourpi_shown(settings, ring, facts["phases"]))
        self.fourpi_form.set_titles({"channels": settings.channels.title(),
                                     "registration": settings.registration.title()})

    def _forget(self, message: str) -> None:
        """A change of method or mode makes the result another calibration's: dropped, settings kept."""
        if self.busy:
            return
        self.run_result = None
        self.marks = {}
        self._clear_pages()
        self.bead_table.setRowCount(0)
        self._undetect(None)
        self._show_method()
        self.status_bar.showMessage(message)

    def _detection_changed(self) -> None:
        self.stack_browser.set_paths(self.paths, self._dz_nm())
        self._undetect("detection settings changed")
        self._show_optics()               # a dual's main half chooses the pixel and the emission

    def _undetect(self, why) -> None:
        """Drop what Detect beads found: the files or a setting it read changed.  A calibration made from
        it stays, with its table; only its rings go from the Stacks page until the next detection."""
        if self.busy or self.detected is None:
            return
        self.detected = None
        self._show_z_steps(())
        self.found_label.setText(f"{why}: detect again" if why else "")
        if self.run_result is None:
            self.marks = {}                       # they named beads of that detection
            self.stack_browser.set_marks([])
            self.refresh_table()
            self._update_buttons()
    @property
    def is_fourpi(self) -> bool:
        return self.mode_box.currentText() == "4Pi"

    def sample_changed(self, sample: str) -> None:
        """A sample chosen: the method box offers its methods, the one of the same name kept where it has one
        (the pupil model), else its first."""
        labels = [m.label for m in methods_of(sample)]
        self._fill(self.method_box, labels, self.chosen.label)
        self._choose(self.method_box.currentText(), "sample changed; files and settings kept - calibrate again")

    def method_changed(self, label: str) -> None:
        """A method chosen: the mode box offers its modes, the current one kept where it has it."""
        self._choose(label, "method changed; files and settings kept - calibrate again")

    def _choose(self, label: str, message: str) -> None:
        sample = self.sample_box.currentText()
        self.chosen = next(m for m in methods_of(sample) if m.label == label)
        self._fill(self.mode_box, list(modes_of(self.chosen)), self.mode_box.currentText())
        self.method = for_mode(self.chosen, self.mode_box.currentText())
        self._forget(message)
        self._show_optics()

    @staticmethod
    def _fill(box, items, keep) -> None:
        """``box`` offering ``items``, ``keep`` chosen if it is one, else the first; no signal."""
        box.blockSignals(True)
        box.clear()
        box.addItems(items)
        box.setCurrentText(keep if keep in items else items[0])
        box.blockSignals(False)

    def choose(self, sample: str, method: Optional[str] = None, mode: Optional[str] = None) -> None:
        """Set the three boxes at once, as a script or a test says them: ``method`` by its label or key."""
        self.sample_box.setCurrentText(sample)
        if method is not None:
            found = next(m for m in methods_of(sample) if method in (m.label, m.key))
            self.method_box.setCurrentText(found.label)
        if mode is not None:
            self.mode_box.setCurrentText(mode)

    def mode_changed(self, mode: str) -> None:
        """A mode chosen: the method in it (the mode box offers only the modes it has)."""
        if not mode:
            return
        self.method = for_mode(self.chosen, mode)
        self._forget("mode changed; files and settings kept - calibrate again")
        self._show_optics()

    def _optics_changed(self, name: str) -> None:
        """A microscope, a camera or a camera number chosen: the stacks read again, the beads found
        before dropped (their photons and pixel may change)."""
        if name in ("microscope", "camera", "conversion", "offset", "emgain", "pixel_x_nm", "pixel_y_nm"):
            self._undetect("the microscope changed")
            self._show_optics()
        elif name in ("n_immersion", "n_coverslip", "NA"):   # the coverslip's rows, the SAF damping's
            self._show_optics()

    def _medium_changed(self, name: str) -> None:
        """The sample's index chosen: the number dropped when it leaves *typed* (`medium.cleared`), and the
        SAF damping's row and the hints shown again."""
        from .medium import cleared
        try:
            value = self.medium_form.value()
        except ValueError:
            return
        drop = cleared(name, value.medium, value.n_medium, "medium", "n_medium")
        if drop:
            self.medium_form.set_values(drop)
        self._show_optics()

    def _optics(self) -> OpticsSettings:
        """The microscope control's values with the sample's index from its own form (`medium_form`); on *auto*
        there, the control's own, which a script that set the control whole (`optics_form.set`) gave it."""
        sample, optics = self.medium_form.value(), self.optics_form.value()
        if sample.medium == "" and sample.n_medium is None:
            return optics
        return replace(optics, medium=sample.medium, n_medium=sample.n_medium)

    def _sample_form(self) -> SettingsForm:
        """The form of the sample being calibrated: the one whose *channels* part a dual calibration reads."""
        return self.molecule_form if getattr(self.method, "sections", {}).get("molecules") else self.detection_form

    def _main_half(self):
        """The dual calibration's main half as chosen, or None on the microscope's (`OpticsSettings`
        then reads the entry's)."""
        from .psf_run import main_half
        return main_half(self.method, self.is_dual, self._part)

    def _show_channels(self) -> None:
        """A dual sample's *channels* part as the fitters' is: one line on the microscope's
        (`dual.arrangement_line`), the main channel and the split only for a layout chosen by hand."""
        from .dual import arrangement_line, arrangement_shown, main_channel_choices
        if not self.is_dual:
            return
        for form in (self.detection_form, self.molecule_form):
            try:
                channels = form.value().channels
            except (ValueError, AttributeError):
                continue
            form.set_shown({f"channels.{k}": v for k, v in arrangement_shown(channels).items()})
            scope = getattr(self.optics_camera, "microscope", None)
            try:
                form.set_choices({"channels.main_channel": main_channel_choices(channels, scope)})
                line = arrangement_line(channels, scope)
            except Exception:
                line = None
            form.set_titles({"channels": f"channels: {line or channels.layout}"})

    def _stacks_camera(self, require: bool = False):
        """The first stack's camera, resolved with the microscope and the camera chosen here and the
        camera numbers typed here -- what every run of this window uses (`psf_run.stacks_camera`)."""
        from .psf_run import stacks_camera
        try:
            optics = self._optics()
        except ValueError:
            optics = OpticsSettings()
        return stacks_camera(self.paths, optics, require)

    def _show_optics(self) -> None:
        """The first stack's camera and microscope (`microscope_db`): the line, the optics on *auto*
        greyed in the window, and only the rows the method uses."""
        from ..microscope_db import one_line
        self.optics_camera = None
        hints, details = {}, {"line": "microscope: no stacks", "status": "ok"}
        channels = 2 if self.is_dual else 1
        if self.paths:
            try:
                camera = self.optics_camera = self._stacks_camera()
                hints = OpticsSettings().hints(camera, channels, self._main_half())
                hints.update({k: getattr(camera, k) for k in ("conversion", "offset", "emgain")})
                hints["camera"] = camera.camera_name or None
                scope = camera.microscope
                missing = self._optics_missing(camera)
                status = ("missing" if missing else "fallback" if scope and scope.get("fallback")
                          else "unrecognised" if not scope else "ok")
                details = {"line": one_line(scope) if scope else "no microscope recognised",
                           "status": status, "values": self._optics_sentence(hints, missing),
                           "sources": {"microscope": (f"recognised: {scope['name']}" if scope and
                                                      not scope.get("fallback") else
                                                      "the last one used" if scope else "none")}}
            except Exception as error:               # a file that cannot be read says so when it is run
                print(f"PSF calibration: the stacks' camera: {error}")
                details = {"line": f"the stacks cannot be read: {error}", "status": "missing"}
        # the sample's index on auto: water's, or the immersion's for 4Pi (`OpticsSettings.sample_index`); the
        # number in grey what the choice stands for
        fourpi = bool(getattr(self, "method", None) is not None and self.method.sections.get("4Pi", False))
        try:
            medium = self.medium_form.value().medium
        except ValueError:
            medium = "typed"
        stands = OpticsSettings(medium="" if medium == "typed" else medium)
        self.medium_form.set_hints({"medium": "matched" if fourpi else "water",
                                    "n_medium": stands.sample_index(fourpi, hints.get("n_immersion"))})
        self.optics_form.set_hints({name: hints.get(name) for name in
                                    ("NA", "n_immersion", "wavelength_nm", "wavelength2_nm",
                                     "n_coverslip", "coverslip_um",
                                     "pixel_x_nm", "pixel_y_nm", "conversion", "offset", "emgain",
                                     "camera")})
        self.optics_form.set_details(details)
        self._show_astigmatism()
        optics = self.method.sections.get("microscope", False)      # a model: the optics too
        layered = optics and self._coverslip_matters()
        self.optics_form.set_shown({"NA": optics, "n_immersion": optics, "wavelength_nm": optics,
                                    "wavelength2_nm": optics and self.is_dual, "medium": False, "n_medium": False,
                                    "n_coverslip": optics, "coverslip_um": layered,
                                    "emgain": bool(self.optics_camera is not None
                                                   and self.optics_camera.is_em)})
        self._show_model()
        self._show_channels()

    def _show_fourpi_insitu(self) -> None:
        """*4Pi in situ*'s fields for fitting the movie here -- the frames, the channels -- only while no
        localizations are given: a given fit brings its own layout."""
        if not hasattr(self, "fourpi_insitu_form"):
            return
        try:
            given = bool(self.fourpi_insitu_form.value().localizations)
        except ValueError:
            given = False
        self.fourpi_insitu_form.set_shown({"fit_frames": not given, "channels": not given})

    def _show_model(self) -> None:
        """The model's fields the method reads, and only those (`pupil.model_shown`): in situ without the
        beads' own, the SAF damping only for a minimal magnitude over a sample below the NA, the tilt only
        where the coverslip is a layer of its own; 4Pi's sample is taken as index-matched, so it has no SAF
        damping."""
        from .pupil import model_shown
        if not hasattr(self, "method") or not hasattr(self, "fourpi_form"):     # still being built
            return
        in_situ = self.method.sections.get("in situ", False)
        kind = "insitu" if in_situ else "molecules" if self.method.sections.get("molecules", False) else "beads"
        try:
            optics = self._optics()
            na = optics.resolved(self.optics_camera)["NA"] if self.optics_camera is not None else optics.NA
        except Exception:                            # no stacks, or values that do not read: the ring shown
            optics, na = None, None
        fourpi = self.method.sections.get("4Pi", False)
        ring = optics is None or na is None or self._sample_index(optics, fourpi) < na
        try:
            magnitude = self.model_form.value().psf.magnitude
        except ValueError:
            magnitude = "minimal"
        layered = self.method.sections.get("microscope", False) and self._coverslip_matters()
        self.model_form.set_shown(model_shown(kind, magnitude, self.is_dual, layered, ring))
        self._show_bead_size(kind == "beads" and not fourpi and self.method.sections.get("model", False))
        self._show_fourpi()

    def _show_bead_size(self, beads: bool) -> None:
        """*bead diameter* red, the reason in its tooltip, while beads are learnt from with it at 0
        (`pupil.bead_size_warning`): no default fits both 40 and 100 nm beads, but 0 is rarely right."""
        from .pupil import bead_size_warning
        label = self.model_form.labels.get("bead_diameter_nm")
        if label is None:
            return
        try:
            warning = bead_size_warning(self.model_form.value()) if beads else None
        except ValueError:
            warning = None
        label.setStyleSheet("color: #e0453a; font-weight: bold" if warning else "")
        label.setToolTip(warning or "")

    def _sample_index(self, optics, fourpi: bool) -> float:
        """The sample's index the method reads: typed, or its mode's *auto* (`OpticsSettings.sample_index`)."""
        n_imm = optics.n_immersion
        if n_imm is None and self.optics_camera is not None:
            n_imm = optics.resolved(self.optics_camera)["n_immersion"]
        return optics.sample_index(fourpi, n_imm or 1.518)

    def _coverslip_matters(self) -> bool:
        """Whether the coverslip is a layer of its own for these stacks, with the indices as typed or found."""
        try:
            optics = self._optics()
        except ValueError:
            return False
        try:
            return optics.coverslip_matters(self.optics_camera)
        except Exception:                            # no stacks, or a camera that cannot be read
            return optics.n_coverslip is not None and optics.n_coverslip != (optics.n_immersion or 1.518)

    def _show_astigmatism(self) -> None:
        """In situ's start astigmatism: the microscope entry's for its 3D lens, as the field's *auto*, under
        *more*; gone with *start from*, whose model starts instead; and *more* opened, the label orange, when
        neither gives one -- a microscope the database does not know -- since the run then needs it typed
        (`insitu_run.start_astigmatism`)."""
        from .insitu_run import start_astigmatism
        try:
            start_from = self.start_form.value().start_from
            typed = self.insitu_form.value().astigmatism_nm
        except ValueError:
            return
        found, why = start_astigmatism(InSituModelSettings(), self.optics_camera)
        self.insitu_form.set_hints({"astigmatism_nm": found})
        self.insitu_form.set_shown({"astigmatism_nm": not start_from})
        # said only once there are movies to judge: before, nothing is known to be missing
        needed = bool(getattr(self, "paths", None)) and not start_from and found is None and typed is None
        label = self.insitu_form.labels.get("astigmatism_nm")
        if label is not None:
            label.setStyleSheet("color: #c07000" if needed else "")
            label.setToolTip(f"needed: {why}" if needed else (f"found: {why}" if found is not None else ""))
        if needed and self.insitu_form.more_section is not None:
            self.insitu_form.more_section.set_expanded(True)

    def _optics_missing(self, camera) -> list:
        if not self.method.sections.get("microscope", False):
            return []
        try:
            optics = self._optics()
        except ValueError:
            return []
        return optics.missing(camera, 2 if self.is_dual else 1, self._main_half())

    def _optics_sentence(self, hints: dict, missing: list) -> str:
        bits = []
        if self.method.sections.get("microscope", False):
            for key, text in (("NA", "NA {:g}"), ("n_immersion", "immersion {:g}"),
                              ("wavelength_nm", "emission {:g} nm"), ("wavelength2_nm", "2nd {:g} nm")):
                if hints.get(key) is not None and (key != "wavelength2_nm" or self.is_dual):
                    bits.append(text.format(hints[key]))
        if hints.get("pixel_x_nm") is not None:
            x, y = hints["pixel_x_nm"], hints.get("pixel_y_nm", hints["pixel_x_nm"])
            bits.append(f"pixel {x:g} nm" if x == y else f"pixel {x:g}\u00d7{y:g} nm")
        if hints.get("conversion") is not None:
            bits.append(f"{hints['conversion']:g} e-/ADU")
        if missing:
            bits.append("missing: " + ", ".join(missing))
        return ", ".join(bits)

    def _update_buttons(self) -> None:
        ready = not ((self.method.key in ("pupil", "insitu", "molecules") or getattr(self.method, "needs_torch", False))
                     and torch_missing() is not None)
        done = self.run_result is not None
        loaded = done and self.run_result.extra.get("loaded", False)
        self.toggle_button.setEnabled((done and not loaded) or self.detected is not None)
        self.detect_button.setEnabled(ready and not self.busy)
        self.run_button.setEnabled(ready and not self.busy)
        self.stop_button.setEnabled(self.busy)
        self.save_as_button.setEnabled(done and not self.busy)
        self.browse_button.setEnabled(done and self.run_result.extra.get("views") is not None)
        self.open_button.setEnabled(not self.busy)
        why = self.entry.halves_needed(self.run_result) if done and getattr(self.entry, "has_halves", False) else None
        self.halves_button.setEnabled(done and not self.busy and why is None)
        self.halves_button.setToolTip(why or self._halves_tip)
        self.use_button.setEnabled(done and not self.busy and self.run_result.saved is not None)
        learnt = done and self._learnt() is not None
        self.keep_button.setVisible(learnt)
        self.keep_button.setEnabled(learnt and not self.busy)

    @property
    def entry(self):
        """The method entry that answers for the run shown: a run opened from its file has its own
        (`saved_run.ENTRY`), whatever method made it; every other run its method's."""
        from .saved_run import entry_of
        return entry_of(self.method, self.run_result)

    def _columns(self) -> tuple:
        if self.run_result is not None and self.run_result.extra.get("loaded"):
            return self.entry.columns_of(self.run_result)
        return tuple(getattr(self.method, "columns", ()))

    def _learnt(self):
        """The uipsf model of the last run -- a pupil model's or in situ's -- or None (a bead average)."""
        result = getattr(self.run_result, "result", None)
        try:
            cal = getattr(result, "cal", None)
        except Exception:
            return None
        return cal if cal is not None and hasattr(cal, "shared") else None

    def _keep_pupil(self) -> None:
        """*Add to microscope...*: the run's pupil kept with the microscope the beads were taken on, for
        the state of its 3D lens and the colour it was learnt in (`microscope_db.keep_pupil`), after
        saying what and where."""
        from .. import microscope_db
        from .pupil import objective_pupil
        cal = self._learnt()
        scope = getattr(getattr(self, "optics_camera", None), "microscope", None) or {}
        if cal is None:
            return
        source = str(self.run_result.saved or (self.paths[0] if self.paths else ""))
        pupil = objective_pupil(cal, source=Path(source).name)
        entry = microscope_db.database().get(str(scope.get("name") or ""))
        key = (entry.pupil_key(scope.get("states") or {},
                               pupil.get("wavelength_nm") or microscope_db.emission_of(scope))
               if entry is not None else "?")
        before = entry.pupils.get(key) if entry is not None else None
        magnitude = (f"γ {pupil['gamma']:.3f}" if pupil.get("kind") == "minimal"
                     else f"{len(pupil.get('magnitude') or {})} magnitude Zernikes")
        text = (f"Keep this pupil with {scope.get('name') or 'no microscope'}, for {key}: "
                f"{len(pupil['phase_nm'])} phase Zernikes and {magnitude}, "
                f"learnt at {pupil['wavelength_nm']:g} nm.  In situ learning holds and starts from it."
                + (f"\n\nIt replaces the one from {before.get('source') or '?'} ({before.get('date')}), "
                   f"for older files too: a pupil is the objective's, whatever the day." if before else ""))
        if self._confirm(text) != QMessageBox.Ok:
            return
        try:
            key, path = microscope_db.keep_pupil(scope, pupil)
        except Exception as error:
            self.error(error)
            return
        self.status_bar.showMessage(f"{scope.get('name')}: pupil for {key} kept in {path}")

    def _confirm(self, text: str):
        """Ask before a change to the user's microscope file (a test answers it)."""
        return QMessageBox.question(self, "Add to microscope", text, QMessageBox.Ok | QMessageBox.Cancel)

    # --------------------------------------------------------------- files
    def _refresh_files(self) -> None:
        self.file_list.clear()
        for path in self.paths:
            self.file_list.addItem(path)
        self.stack_browser.set_paths(self.paths, self._dz_nm())
        self._undetect("the files changed")
        self._show_optics()

    def _box_px(self) -> int:
        try:
            return int(self.detection_form.value().roi_size)
        except ValueError:
            return self.stack_browser.box_px

    def _dz_nm(self):
        """The detection's z step for the Stacks page; the files' own while the field is being typed in."""
        try:
            return self.detection_form.value().dz_nm
        except ValueError:
            return self.stack_browser.dz_nm

    def add_paths(self, paths) -> None:
        new = []
        for path in paths:
            if path and str(path) not in self.paths:
                self.paths.append(str(path))
                new.append(str(path))
        self._check_kind(new)
        self._refresh_files()

    def _check_kind(self, paths) -> None:
        """A movie added to a bead method, or a bead z-stack to in situ: said at once, with the method that
        reads it offered (`input.acquisition_kind`).  A movie read as a bead stack read every page into
        memory and ended in a refusal long enough to widen the window.  4Pi scans (DCIMG, quadrant .mat)
        switch the window to the 4Pi mode, the only one that reads them."""
        if paths and not self.is_fourpi and all(is_fourpi_scan(p) for p in paths):
            if "4Pi" not in modes_of(self.chosen):
                self.choose(SAMPLES[0], "pupil")
            self.mode_box.setCurrentText("4Pi")
            return
        movies = getattr(self.method, "files", "") == "movies"
        wrong = []
        for path in paths:
            kind, n = acquisition_kind(path)
            if kind == ("stack" if movies else "movie"):
                wrong.append((path, n))
        if not wrong:
            return
        names = "\n".join(Path(p).name for p, _ in wrong[:5]) + ("\n..." if len(wrong) > 5 else "")
        # a movie for in situ; z stacks for beads (or molecules: which, the user says by the sample box)
        other = next(m for m in METHODS if m.key == ("pupil" if movies else "insitu"))
        what = ("bead z-stacks, not blinking movies" if movies else
                f"blinking movies ({wrong[0][1]} frames, no z steps), not bead z-stacks")
        box = QMessageBox(QMessageBox.Warning, "PSF calibration",
                          f"{'This looks like' if len(wrong) == 1 else 'These look like'} {what}:\n\n{names}\n\n"
                          f"{self.method.label} cannot learn from {'it' if len(wrong) == 1 else 'them'}.", parent=self)
        switch = box.addButton(f"Use {sample_of(other)}", QMessageBox.AcceptRole)
        remove = box.addButton("Remove", QMessageBox.DestructiveRole)
        box.addButton("Keep", QMessageBox.RejectRole)
        box.setDefaultButton(switch)
        self._ask(box)
        if box.clickedButton() is switch:
            self.sample_box.setCurrentText(sample_of(other))
        elif box.clickedButton() is remove:
            for path, _ in wrong:
                self.paths.remove(path)

    def _ask(self, box) -> None:
        """Show a question and wait (a test replaces it with a click)."""
        box.exec()

    def add_dropped(self, paths) -> None:
        """Files and folders dropped on the window or chosen by *Add...* (`gui.add_button`), several at
        once.  Each is searched for acquisitions (`datasets.find`: a folder that is a stack is that stack;
        *search subdirectories* goes deeper); one in which nothing is found is added as it is, for the
        detection to say what is wrong with it."""
        paths = [str(p) for p in paths]
        if not paths:
            return
        folders.remember(paths, stack=True)
        found = []
        for path in paths:
            try:
                hits = [str(p) for p in discover_acquisitions([path], recursive=self.subdirectories.isChecked())]
            except Exception as error:
                self.error(error)
                return
            found += hits or [path]
        self.add_paths(found)
        self.status_bar.showMessage(f"{len(found)} stack{'s' if len(found) != 1 else ''} added from "
                                    f"{len(paths)} dropped")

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
        """Remove the selected entries and select the one after them (the last, at the end)."""
        rows = sorted(self.file_list.row(item) for item in self.file_list.selectedItems())
        if not rows:
            return
        for item in self.file_list.selectedItems():
            if item.text() in self.paths:
                self.paths.remove(item.text())
        self._refresh_files()
        if self.paths:
            self.file_list.setCurrentRow(min(rows[0], len(self.paths) - 1))

    def clear_paths(self) -> None:
        if self.paths:
            self.paths.clear()
            self._refresh_files()

    # ---------------------------------------------------------------- work
    def error(self, exc, quiet: bool = False) -> None:
        self.last_error = f"{type(exc).__name__}: {exc}"
        self.status_bar.showMessage(self.last_error)
        if not (quiet or self.quiet_job):
            QMessageBox.warning(self, "PSF calibration", self.last_error)

    def _work(self, kind: str, function) -> None:
        if self.busy:
            return
        self.busy = True
        self._job_quiet, self.quiet_job = self.quiet_job, False
        self.last_error = ""
        self._cancel.clear()
        self._tracker = LearningProgress()
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setVisible(True)
        self._update_buttons()
        # the last job's thread may still be winding down (its `done` comes before its loop has
        # quit): replacing a QThread still running aborts the program, as the DECODE training
        # window did after every prefit (`train_window.TrainWindow._work`)
        if self._thread is not None and self._thread.isRunning():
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
        from ..gui.activity import while_running   # the control window's running mark
        while_running(self._thread, PSF_WORK.get(kind, "PSF calibration"))
        self._thread.start()

    def _progress(self, entry) -> None:
        fraction, left, text = self._tracker.update(entry)
        if "detected" in entry:                          # Calibrate detected first: shown at once
            self._show_detected(entry["detected"])
        if fraction is None:
            self.progress_bar.setRange(0, 0)             # busy, no fraction yet
        else:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(round(1000 * fraction)))
            self.progress_bar.setFormat("%p%" + ("" if left is None or left < 1 else f" - about {duration(left)} left"))
        self.status_bar.showMessage(text)

    def _finished(self, kind: str, value) -> None:
        self.busy = False
        quiet, self._job_quiet = self._job_quiet, False
        self.progress_bar.setVisible(False)
        if kind == "error":
            self._update_buttons()
            self.error(value, quiet)
            return
        if kind == "halves":
            self._update_buttons()
            if value is None:
                self.status_bar.showMessage("stopped: no uncertainty from halves")
                return
            self._keep_run()                          # the halves' numbers are in its model file now
            self.status_bar.showMessage(f"uncertainty from {value.n_splits} splits into halves"
                                        + (f"; saved into {self.run_result.saved.name}"
                                           if self.run_result.saved is not None else ""))
            self._show_result(focus=next((t for t in (self.tabs.tabText(i) for i in range(self.tabs.count()))
                                          if t.startswith("Pupil and Zernikes")), None))
            return
        if kind == "detected":
            self._show_detected(value)
            self._update_buttons()
            self.status_bar.showMessage(value.text)
            return
        self.run_result = value
        self.marks = self.method.initial_marks(value)
        self._keep_run()
        self._show_result()
        if value.saved is not None:
            self._list_calibration(value.saved, value.dual)
            self.calibrated.emit(str(value.saved), value.dual)

    def _list_calibration(self, path, dual: bool) -> None:
        """Add a saved calibration to the list the fitters' *auto* chooses from (`psf_run.list_calibration`),
        described by the beads' microscope as this window resolved it."""
        from .psf_run import list_calibration
        list_calibration(path, self.method, dual, self.paths, getattr(self, "optics_camera", None))

    def _part(self, name: str):
        """One part of the settings, by the name `psf_run.inputs` asks for it: its form's value."""
        if name == "run":
            run = self.run_form.value()
            run.start_from = self.start_form.value().start_from
            return run
        if name == "microscope":
            return self._optics()
        return {"beads": self.detection_form, "in situ": self.insitu_form,
                "in situ detection": self.insitu_detection_form, "molecules": self.molecule_form,
                "elliptical": self.elliptical_form, "4Pi": self.fourpi_form,
                "4Pi in situ": self.fourpi_insitu_form, "region": self.region_form,
                "model": self.model_form, "spline": self.spline_form}[name].value()

    def _inputs(self) -> dict:
        """The method's inputs from the forms (`psf_run.inputs`, which the plugin's run calls too)."""
        from .psf_run import inputs
        return inputs(self.method, self.is_dual, self.paths, self._part)

    def _show_detected(self, detected) -> None:
        """A new detection: its beads in the table, ringed on the Stacks page.  A calibration from an
        earlier one is dropped -- its files stay on disk -- since the table can only hold one set of beads."""
        if self.run_result is not None:
            self.run_result = None
            self._clear_pages()
        marks_of = getattr(self.method, "detected_marks", None)
        self.marks = dict(marks_of(detected)) if marks_of else {}
        self._region_marked = set()
        self.detected = detected
        self._show_z_steps(getattr(detected, "z_steps_nm", ()))
        self._show_detected_text()
        sources = getattr(detected.found, "sources", None) or []
        self.stack_browser.box_px = self._box_px()
        self.stack_browser.set_marks(detected.positions, sources, self._ring_states())
        self.refresh_table()
        self._update_buttons()

    # ------------------------------------------------------------------ the region
    def _region_drawn(self, shapes) -> None:
        """Shapes drawn on the Stacks page: into the form, which the next detection reads."""
        from ..drawn_region import normalise
        self.region_form.set_values({"shapes": normalise(shapes)})
        self._region_form_changed()

    def _region_form_changed(self) -> None:
        """The region changed, drawn or in the form (*clear*, *use the region*): the Stacks page shows it,
        and beads found already are marked by it (`_mark_by_region`)."""
        try:
            region = self.region_form.value()
        except ValueError:
            return
        if list(region.shapes) != list(self.region_edit.shapes):
            self.region_edit.shapes[:] = list(region.shapes)
            self.stack_browser.draw()
        self._mark_by_region(region)

    def _mark_by_region(self, region) -> None:
        """A region drawn after *Detect beads*: the beads it leaves out marked out at once -- dashed on the
        Stacks page, ``exclude on Calibrate`` in the table -- and let in again when it no longer does, so
        *Calibrate* honours it without detecting again; the next detection leaves them out where they are
        found.  A bead of a pair is out when all its rings are.  Marks set by hand are the user's: a bead
        marked before is left as it is.  A method that marks nothing (in situ) says to detect again."""
        if self.detected is None or self.run_result is not None or self.busy:
            return
        if getattr(self.method, "marks", True) is False:
            self.found_label.setText("the region changed: Detect again to use it")
            return
        import numpy as np

        from ..drawn_region import keep
        beads = {}
        for position in self.detected.positions or ():
            _, x, y, bead = position[:4]
            beads.setdefault(bead, []).append((x, y))
        out = set()
        if region.active():
            for bead, points in beads.items():
                xy = np.asarray(points, float)
                if not keep(xy[:, 0], xy[:, 1], region).any():
                    out.add(bead)
        for bead in self._region_marked - out:
            if self.marks.get(bead) == "exclude":
                del self.marks[bead]
        newly = {b for b in out - self._region_marked if b not in self.marks}
        for bead in newly:
            self.marks[bead] = "exclude"
        self._region_marked = (self._region_marked & out) | newly
        self._show_detected_text()
        self.stack_browser.set_states(self._ring_states())
        self.refresh_table()

    def _steps_wanted(self) -> bool:
        """Whether a detection should read the stacks' own z step: *z step* on auto, in a method that
        shows it."""
        if self.sections["beads"].isHidden():          # in situ, molecules, 4Pi: no z step field
            return False
        try:
            return self.detection_form.value().dz_nm is None
        except ValueError:
            return False

    def _show_z_steps(self, steps) -> None:
        """*z step* on auto says what the stacks gave once they were detected (several, if they differ)."""
        text = ", ".join(f"{s:g}" for s in steps) or None
        for form in self.detection_forms.values():
            form.set_hints({"dz_nm": text})

    def _run_changed(self) -> None:
        """*run on* changes what the detection's line says of the time, and nothing of what was found."""
        if getattr(self, "detected", None) is not None and self.run_result is None:
            self._show_detected_text()

    def changeEvent(self, event) -> None:
        """Back from Preferences, where a training host may have been added: *run on*'s list read again."""
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "run_form"):
            self.run_form.refresh()
        super().changeEvent(event)

    def _show_detected_text(self) -> None:
        """The detection's line, with the time calibrating the beads as marked takes where the method knows
        it (`detected_text`): excluding beads shortens it."""
        text_of = getattr(self.method, "detected_text", None)
        text = text_of(self.detected, self.marks) if text_of else self.detected.text
        if self.method.key in ("pupil", "insitu", "molecules") or getattr(self.method, "needs_torch", False):
            from .remote import HERE
            run_on = self.run_form.value().run_on if getattr(self.method, "remote", False) else HERE
            if self._device is None:
                self._device = learning_device()
            if run_on != HERE:
                # the time was measured here: a host's GPU is another, usually many times faster
                text += f"; that is the time on this computer, but it is learnt on {run_on}"
            elif self._device:
                text += f"; learnt {self._device}"
        self.found_label.setText(text)

    def detect(self) -> None:
        """Find the beads and say how many and how long calibrating them will take; nothing is learnt."""
        if not self.paths:
            QMessageBox.information(self, "no stacks", "add bead stacks first")
            return
        try:
            inputs = self._inputs()
        except ValueError as error:
            self.error(error)
            return
        method, paths, dual, steps = self.method, list(self.paths), self.is_dual, self._steps_wanted()
        self.status_bar.showMessage("detecting beads...")
        self._work("detected", lambda progress: _with_steps(method.detect(paths, dual, inputs, progress),
                                                             paths, steps))

    def run(self) -> None:
        """Calibrate with the settings as they are: from the detected beads, detecting them first if
        they are not (a setting detection reads drops them, `_undetect`), with the marks made on them, then
        `Method.finish`.

        One button for a first calibration and every one after it: a separate *Recalculate* reused the
        last run's beads whatever the settings said, and which of the two to press was a question.
        What it had over a new run is kept -- with every setting as the last run's and the same beads,
        only the marks changed, the learning starts from the last fit (`previous`), which is quicker."""
        if not self.paths:
            QMessageBox.information(self, "no stacks", "add bead stacks first")
            return
        try:
            inputs = self._inputs()
        except ValueError as error:
            self.error(error)
            return
        method, paths, dual, detected = self.method, list(self.paths), self.is_dual, self.detected
        steps = self._steps_wanted()
        # the marks name beads of this detection; detecting again would number the beads anew
        marks = dict(self.marks) if detected is not None else {}
        last = self.run_result
        again = (last is not None and detected is not None and last.dual == dual
                 and _learnt_with(last.extra.get("inputs")) == _learnt_with(inputs))
        self.status_bar.showMessage("calibrating again from the last fit, with your marks..." if again else
                                    "calibrating..." if detected else "detecting beads...")

        def work(progress):
            found = detected
            if found is None:
                found = _with_steps(method.detect(paths, dual, inputs, progress), paths, steps)
                progress({"message": found.text, "detected": found})
                progress({"restart": True})        # one bar for the calibration; detection had its own
            run = method.run(paths, dual, inputs, progress, self._cancel, detected=found, marks=marks or None,
                             previous=last if again else None)
            run.extra["inputs"] = inputs           # what the next Calibrate compares its settings with
            run.extra["paths"] = paths             # kept with the saved file, to find the stacks again
            return method.finish(run, progress)
        self._work("result", work)

    def halves(self, splits=None) -> None:
        """*Uncertainty from halves*: how many splits, with what it will cost, then 2 x splits cold fits
        in the worker (`Method.halves`), *Stop* as for a calibration.  ``splits`` given (a test, a
        script) asks nothing."""
        run = self.run_result
        if run is None or not getattr(self.entry, "has_halves", False) or self.busy:
            return
        why = self.method.halves_needed(run)
        if why:
            self.error(ValueError(why))
            return
        try:
            inputs = self._inputs()
        except ValueError as error:
            self.error(error)
            return
        if splits is None:
            from PySide6.QtWidgets import QInputDialog
            per = self.method.halves_seconds(run, run.extra.get("inputs", inputs))
            cost = f"about {duration(per)} a split, " if per else ""
            used = len(run.result.cal.beads.used)
            splits, ok = QInputDialog.getInt(
                self, "Uncertainty from halves",
                f"Splits of the {used} used beads into two halves, each half learnt from the run's own start "
                f"({cost}two fits each).\n3 gives the error bar to about ±40 %, 5 to about ±30 %.", 3, 2, 10)
            if not ok:
                return
        method = self.method
        self.status_bar.showMessage(f"learning {2 * splits} halves...")
        self._work("halves", lambda progress: method.halves(run, inputs, int(splits), progress, self._cancel))

    # -------------------------------------------------------------- results
    def _clear_pages(self) -> None:
        """Every result page goes; the Stacks page stays."""
        self.tabs.blockSignals(True)
        while self.tabs.count() > 1:
            widget = self.tabs.widget(1)
            self.tabs.removeTab(1)
            widget.deleteLater()
        self.tabs.blockSignals(False)
        self.pages = []
        self.choices = []
        self.warning_label.setText("")
        self.warning_label.setVisible(False)

    def _table_page(self, page) -> QWidget:
        """A page that is a table (`Page.table`): numbers to read, and *Copy* puts them on the clipboard
        tab-separated, as a spreadsheet takes them."""
        columns, rows, *colours = page.table()
        colours = colours[0] if colours else [None] * len(rows)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        table = QTableWidget(len(rows), len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        def text(value):
            if isinstance(value, float):
                return "" if value != value else f"{value:.4g}"      # NaN: nothing there, blank
            return str(value)
        from PySide6.QtGui import QColor
        for i, (row, colour) in enumerate(zip(rows, colours)):
            for j, value in enumerate(row):
                item = QTableWidgetItem(text(value))
                if colour:                       # a row the figure marks, in its colour
                    tint = QColor(colour)
                    tint.setAlpha(70)
                    item.setBackground(tint)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        copy = QPushButton("Copy")
        copy.setToolTip("the whole table to the clipboard, tab-separated")

        def to_clipboard():
            from PySide6.QtWidgets import QApplication
            lines = ["\t".join(columns)] + ["\t".join(text(v) for v in row) for row in rows]
            QApplication.clipboard().setText("\n".join(lines))
            self.status_bar.showMessage(f"{len(rows)} rows copied")
        copy.clicked.connect(to_clipboard)
        line = QHBoxLayout()
        line.addWidget(copy)
        line.addStretch(1)
        layout.addLayout(line)
        layout.addWidget(table, 1)
        holder.table = table
        return holder

    def _page_widget(self, canvas, page) -> tuple:
        """The canvas under matplotlib's toolbar (zoom, pan, and a house button that goes to the full range
        where a page opens zoomed, `canvas.toolbar_class`), with the page's choices (`Page.controls`) in a
        row above it; (widget, boxes)."""
        from ..gui.canvas import toolbar_class
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(toolbar_class()(canvas, holder))
        if not page.controls:
            layout.addWidget(canvas, 1)
            return holder, {}
        row = QHBoxLayout()
        boxes = {}
        for label, choices in page.controls.items():
            if isinstance(choices, bool):
                box = QCheckBox(label)
                box.setChecked(choices)
                box.toggled.connect(lambda _: self.redraw())
            else:
                row.addWidget(QLabel(label))
                box = QComboBox()
                box.addItems(list(choices))
                box.currentTextChanged.connect(lambda _: self.redraw())
            row.addWidget(box)
            boxes[label] = box
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(canvas, 1)
        return holder, boxes

    def _show_result(self, focus=None) -> None:
        from matplotlib.figure import Figure

        from ..gui.canvas import canvas_class
        current = focus or (self.tabs.tabText(self.tabs.currentIndex()) if self.tabs.count() > 1 else None)
        if current in (None, "Stacks"):
            current = "Model vs data"
        chosen = {page.title: {k: _chosen(b) for k, b in boxes.items()}
                  for (_, _, page), boxes in zip(self.pages, self.choices)}
        self._clear_pages()
        self.tabs.blockSignals(True)
        for page in self.entry.pages(self.run_result):
            if page.table is not None:
                self.tabs.addTab(self._table_page(page), page.title)
                self.pages.append((None, None, page))
                self.choices.append({})
                continue
            figure = Figure(figsize=(9, 6), constrained_layout=True)
            canvas = canvas_class()(figure)
            canvas.mpl_connect("pick_event", self.pick_pair)
            widget, boxes = self._page_widget(canvas, page)
            for label, value in chosen.get(page.title, {}).items():      # the choices survive a new Calibrate
                if label in boxes:
                    box = boxes[label]
                    box.setChecked(value) if isinstance(box, QCheckBox) else box.setCurrentText(value)
            self.tabs.addTab(widget, page.title)
            self.pages.append((figure, canvas, page))
            self.choices.append(boxes)
        titles = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        if current in titles:
            self.tabs.setCurrentIndex(titles.index(current))
        self.tabs.blockSignals(False)
        self.stack_browser.set_marks(self.detected.positions if self.detected else self._positions(),
                                     self._sources(), self._ring_states())
        self.refresh_table()
        self._update_buttons()
        self.redraw()
        saved = self.run_result.saved
        self.status_bar.showMessage(self.entry.summary(self.run_result) + (
            f"; saved {saved.name}" if saved else "; not saved (save model is off)"))
        warning = self.run_result.extra.get("warning")
        self.warning_label.setText(warning or "")
        self.warning_label.setVisible(bool(warning))
        if self.stack_viewer is not None and self.stack_viewer.isVisible():
            self.browse_stack()

    def _positions(self) -> list:
        from .psf_methods import _positions
        own = getattr(self.entry, "positions", None)
        if own is not None:
            return own(self.run_result)
        records = getattr(getattr(self.run_result.result, "rois", None), "records", None)
        if records is None:
            records = self.run_result.result.beads.records
        return _positions(records)

    def _sources(self) -> list:
        result = self.run_result.result if self.run_result is not None else None
        found = self.detected.found if self.detected is not None else (
            getattr(result, "rois", None) or getattr(result, "beads", None))
        return list(getattr(found, "sources", None) or [])

    def _ring_states(self) -> dict:
        """Each bead's state for its ring (`stack_browser.ring_style`): the run's, or before one the
        detection's -- found, or red for too dim and a double -- read from the table's state column, a
        mark not yet applied (``state -> exclude on Calibrate``) dashed.  A method whose table counts
        rather than lists (in situ) says them itself."""
        from .stack_browser import MARKED
        if self.run_result is None and self.detected is None:
            return {}
        own = getattr(self.entry, "states" if self.run_result is not None else "detected_states", None)
        if own is not None:
            return own(self.run_result if self.run_result is not None else self.detected)
        columns = self._columns()
        if "state" not in columns:
            return {}
        rows = (self.entry.rows(self.run_result, self.marks) if self.run_result is not None
                else self.method.detected_rows(self.detected, self.marks))
        column = columns.index("state")
        states = {}
        for i, (values, _) in enumerate(rows):
            state, _, wish = str(values[column]).split(":")[0].partition(" -> ")
            if wish:
                wish = wish.split()[0]
                # a bead left out by hand: grey where it would be used, its red kept where it is rejected
                state = ({"exclude": "excluded" if state in ("found", "used") else state,
                          "include": "used"}.get(wish, state) + MARKED)
            states[i] = state
        return states

    def _page_index(self) -> int:
        """The result page in front, an index into ``pages``; -1 for the Stacks page."""
        return self.tabs.currentIndex() - 1

    def window_image(self):
        """What Edit > Copy window as image takes from here: the page in front -- its figure drawn again
        at twice the screen's resolution, a table or the Stacks page as shown (`figures.window_image`).
        Not ``clipboard_image``: Cmd+C here is the selected text's."""
        from ..gui.figures import figure_image, window_image
        index = self._page_index()
        figure = self.pages[index][0] if 0 <= index < len(self.pages) else None
        if figure is not None:
            return figure_image(figure)
        return window_image(self.tabs.currentWidget())

    def redraw(self) -> None:
        """Draw the page in front, with the table's selection and marks."""
        index = self._page_index()
        if self.run_result is None or not 0 <= index < len(self.pages):
            return
        figure, canvas, page = self.pages[index]
        if figure is None:                       # a table: filled when made
            return
        excluded = {b for b, wish in self.marks.items() if wish == "exclude"}
        try:
            figure.clear()
            if page.controls:
                chosen = {k: _chosen(b) for k, b in self.choices[index].items()}
                message = page.draw(figure, self.selected_beads(), excluded, chosen)
            else:
                message = page.draw(figure, self.selected_beads(), excluded)
        except Exception as error:
            self.status_bar.showMessage(f"could not draw: {type(error).__name__}: {error}")
            return
        if isinstance(message, str) and message:
            self.status_bar.showMessage(message)
        if canvas.toolbar is not None:          # its views were of the axes just cleared
            canvas.toolbar.update()
        canvas.draw_idle()

    def _selection_changed(self) -> None:
        self.stack_browser.select(self.selected_beads())
        index = self._page_index()
        if 0 <= index < len(self.pages) and self.pages[index][2].follows_selection:
            self.redraw()

    def _select_bead(self, bead: int) -> None:
        """A ring clicked on the Stacks page: its bead selected in the table, if there is one yet."""
        if bead < self.bead_table.rowCount():
            self.bead_table.selectRow(bead)

    def refresh_table(self) -> None:
        """The calibration's beads, or before one the beads detected (`Method.detected_rows`)."""
        if self.run_result is None and self.detected is None:
            self.bead_table.setRowCount(0)
            return
        chosen = self.selected_beads()
        rows = (self.entry.rows(self.run_result, self.marks) if self.run_result is not None
                else self.method.detected_rows(self.detected, self.marks))
        columns = self._columns()
        self.bead_table.blockSignals(True)
        self.bead_table.setColumnCount(len(columns))
        self.bead_table.setHorizontalHeaderLabels(list(columns))
        self.bead_table.setRowCount(len(rows))
        for i, (values, greyed) in enumerate(rows):
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if greyed:
                    item.setForeground(Qt.gray)
                self.bead_table.setItem(i, column, item)
        self.bead_table.resizeColumnsToContents()
        self.bead_table.blockSignals(False)
        for i in chosen:
            if i < self.bead_table.rowCount():
                self.bead_table.selectRow(i)

    def selected_beads(self) -> List[int]:
        return sorted({index.row() for index in self.bead_table.selectionModel().selectedRows()})

    def toggle_beads(self) -> None:
        """Mark the selected beads for the next Calibrate (`Method.mark`): to be left out, or for the pupil
        model a rejected one to be let in; pressed again, unmark them."""
        if self.run_result is None and self.detected is None:
            return
        for bead in self.selected_beads():
            if bead in self.marks:
                del self.marks[bead]
            else:
                self.marks[bead] = ("exclude" if self.run_result is None
                                    else self.entry.mark(self.run_result, bead))
        if self.run_result is None:
            self._show_detected_text()
        self.stack_browser.set_states(self._ring_states())
        self.refresh_table()
        self.redraw()

    def pick_pair(self, event) -> None:
        ids = getattr(event.artist, "pair_ids", None)
        if ids is None or not len(ids):
            return
        # a scatter of several beads says which point was hit; a curve is one bead
        hit = getattr(event, "ind", None)
        index = int(ids[hit[0]] if hit is not None and len(hit) and len(ids) > 1 else list(ids)[0])
        if index < self.bead_table.rowCount():
            self.bead_table.selectRow(index)

    def browse_stack(self) -> None:
        if self.run_result is None or not self.method.has_stack:
            return
        from .stack_view import StackViewer
        views, calibration = self.entry.stacks(self.run_result)
        if views is None:                  # a 4Pi run opened from its file keeps no beads' boxes
            self.status_bar.showMessage("the beads' frames come back with the scans: calibrate again from them")
            return
        if self.stack_viewer is None:
            self.stack_viewer = StackViewer(views.data, calibration, views.titles, views.mirror_axis, self,
                                            views=views)
        else:
            self.stack_viewer.calibration = calibration
            self.stack_viewer.set_views(views)
        self.stack_viewer.show()
        self.stack_viewer.raise_()

    # ------------------------------------------------------- installing torch
    def install_torch(self) -> None:
        """pip, in a process of its own: the window stays usable, its output is the progress, and a second
        press stops it (`gui.installer`).  torch was never imported here, so what pip installs is used without a
        restart."""
        if self._installer.running:
            self._installer.stop()
            return
        from .. import torch_install
        self._replacing = torch_install.cpu_build_on_nvidia()
        self.install_button.setText("Stop installing")
        self.status_bar.showMessage("installing " + torch_install.described() + "...")
        self._installer.start(torch_install.command(replace=self._replacing), "installing PyTorch")

    def _installer_finished(self, code) -> None:
        self.install_button.setText("Install PyTorch")
        missing = torch_missing()
        if missing is not None:
            self.status_bar.showMessage(f"the install stopped (exit code {code}); {missing.splitlines()[0]}")
        elif getattr(self, "_replacing", False) and "torch" in sys.modules:
            # the CPU build is loaded in this process already: the card's is used from the next start
            self.status_bar.showMessage("PyTorch for the card is installed: restart SMAPpy to learn on it")
        else:
            self.status_bar.showMessage("PyTorch is installed: the pupil model is ready")
        self._show_method()

    # ------------------------------------------------------------- saving
    def save_as(self) -> None:
        if self.run_result is None:
            return
        from .pupil import default_save_path
        start = self.run_result.saved or default_save_path(self.paths, self.run_result.dual)
        path, _ = QFileDialog.getSaveFileName(self, "Save calibration", str(start), "Calibration (*.h5)")
        if not path:
            return
        try:
            self.save_to(path)
        except Exception as error:
            self.error(error)

    def save_to(self, path) -> str:
        """Save the calibration at ``path``, list it and hand it to its fitter: *Save as...* after its
        dialog, and the assistant's *Save as* (`gui/window_actions.py`), which raises what went wrong."""
        saved = self.entry.save_as(self.run_result, path)
        self.run_result.saved = Path(saved)
        self._keep_run()
        self._update_buttons()
        self.status_bar.showMessage(f"saved {saved}")
        self._list_calibration(saved, self.run_result.dual)
        self.calibrated.emit(str(saved), self.run_result.dual)
        return str(saved)

    def _keep_run(self) -> None:
        """The run shown kept in its saved file (`saved_run.write`): pages, table, settings and where its
        stacks are, for *Open calibration...*; and how the microscope was set for them
        (`psf_run.keep_conditions`), for any method.  Never a failure of the calibration: said, and the
        file stays one the fitters read."""
        from . import saved_run
        from .psf_run import keep_conditions
        run = self.run_result
        if run is None or run.saved is None:
            return
        said = keep_conditions(run.saved, run.extra.get("paths", self.paths), getattr(self, "optics_camera", None))
        if said and said not in (run.extra.get("warning") or ""):
            run.extra["warning"] = "  ".join(w for w in (run.extra.get("warning"), said) if w)
        try:
            saved_run.write(self.method, run, run.extra.get("paths", self.paths))
        except Exception as error:
            self.status_bar.showMessage(f"the run could not be kept in {Path(run.saved).name}: "
                                        f"{type(error).__name__}: {error}")

    def open_calibration(self, path=None, folder=None, ask: bool = True, quiet: bool = False) -> bool:
        """*Open calibration...*: a saved calibration's run (`saved_run.load`) shown again -- its pages, its
        bead table, its settings in the forms -- and its bead stacks into the file list where they are found:
        where they were, beside the calibration as they were, or, asked, in a folder the user picks
        (``folder``: a script's or a test's pick; ``ask`` False asks nothing, ``quiet`` puts an error in the
        status line only, for the assistant).  Not all found, the run is shown from
        the file alone, and no stacks are added: *Calibrate* would make another calibration from a part of
        them.  False where nothing was opened."""
        from . import saved_run
        if self.busy:
            return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open calibration", folders.start(),
                                                  "Calibration (*.h5)")
            if not path:
                return False
        try:
            run = saved_run.load(path)
        except Exception as error:
            self.error(error, quiet)
            return False
        record = run.result.record
        # the method, then the settings: choosing a method drops the run shown and keeps the forms
        self.choose(record["sample"], record["method"], record["mode"])
        self._restore(saved_run.settings_of(record))
        found = saved_run.find_sources(record, path)
        missing = [s["name"] for s, hit in zip(record.get("sources", []), found, strict=True) if hit is None]
        if missing and folder is None and ask and self._ask_folder(missing):
            folder = self._chosen_folder
        if missing and folder is not None:
            found = saved_run.find_sources(record, path, folder)
            missing = [s["name"] for s, hit in zip(record.get("sources", []), found, strict=True) if hit is None]
        self.paths = [] if missing else list(found)
        self._refresh_files()
        if not missing:
            for source, hit in zip(run.result.sources, found, strict=True):
                source["path"] = hit             # the rings follow the stacks where they are now
        self.detected = None
        self.marks = {}
        self.run_result = run
        self._show_result()
        names = ", ".join(missing[:3]) + (", ..." if len(missing) > 3 else "")
        self.status_bar.showMessage(
            self.entry.summary(run) + ("; its stacks restored: Calibrate makes it again" if not missing and found
                                       else f"; {len(missing)} of {len(found)} stacks not found ({names}): shown "
                                            f"from the file alone" if missing else ""))
        return True

    _chosen_folder = None

    def _ask_folder(self, missing) -> bool:
        """Whether to look for the stacks not found in a folder the user picks (`_chosen_folder`)."""
        names = "\n".join(missing[:5]) + ("\n..." if len(missing) > 5 else "")
        box = QMessageBox(QMessageBox.Question, "Open calibration",
                          f"{len(missing)} of the calibration's bead stacks are not where they were:\n\n{names}\n\n"
                          "Select the folder they are in now?  Cancel shows the calibration from its file "
                          "alone, without its stacks.", parent=self)
        select = box.addButton("Select folder...", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(select)
        self._ask(box)
        if box.clickedButton() is not select:
            return False
        chosen = QFileDialog.getExistingDirectory(self, "The folder with the bead stacks",
                                                  folders.start())
        self._chosen_folder = chosen or None
        return bool(chosen)

    def _restore(self, settings: dict) -> None:
        """The forms set to a kept run's settings (`saved_run.settings_of`), each part only where it was
        kept: the rest keep what they hold."""
        if "run" in settings:
            # where to learn is this computer's matter now, not the kept run's: its host may not be one here
            self.run_form.set(replace(settings["run"], run_on=self.run_form.value().run_on))
            self.start_form.set(settings["run"])
        if "optics" in settings:
            self.optics_form.set(settings["optics"])
            self.medium_form.set(settings["optics"])
        for name, form in (("model", self.model_form), ("spline", self.spline_form), ("fourpi", self.fourpi_form)):
            if name in settings:
                form.set(settings[name])
        if "detection" in settings:
            self.detection_forms[type(settings["detection"])].set(settings["detection"])
            # the region a run kept with its beads' settings, an old one's box as a rectangle
            from ..drawn_region import RegionSettings, normalise
            shapes = normalise(getattr(settings["detection"], "region", None))
            if shapes:
                self.region_form.set(RegionSettings(shapes=shapes))
        self._show_optics()

    def _use_in_fitter(self) -> None:
        if self.run_result is None or self.run_result.saved is None:
            return
        self.calibrated.emit(str(self.run_result.saved), self.run_result.dual)
        fitter = ("Spline 4Pi fitter" if self.method.key.startswith("fourpi") else
                  "Astigmatic z" if not getattr(self.method, "listed", True) else
                  "Spline 3D 2C fitter" if self.run_result.dual else "Spline 3D fitter")
        self.status_bar.showMessage(f"the {fitter} now uses {Path(self.run_result.saved).name}")


def show_psf_calibration(paths=(), dual: bool = False):
    """Open the window, making a QApplication if there is none (`smappy-calibrate` without --out)."""
    from PySide6.QtWidgets import QApplication

    from ..gui import make_app
    standalone = QApplication.instance() is None
    app = make_app()
    window = PSFCalibrationWindow(paths)
    if dual:
        window.mode_box.setCurrentText("Dual colour")
    window.show()
    if standalone:
        app.exec()
    return window
