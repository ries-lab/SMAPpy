"""The windows: a render view, and a compact control window with tabs."""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PySide6.QtCore import QElapsedTimer, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog, QHBoxLayout, QMenuBar,
                               QMessageBox, QPushButton,
                               QLabel, QLineEdit,
                               QMainWindow, QMenu, QScrollArea, QSizePolicy, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from .. import config, plugins, workspace as workspace_module
from ..io.formats import (csv_columns, guess_csv_mapping, load as load_any,
                          name_filter, reader_for)
from . import drops, folders
from .dialogs import CsvMappingDialog
from ..session import Session, read_localizations
from ..workspace import Workspace
from .plugin_tab import PluginTab
from .preferences import PreferencesDialog
from .render_tab import RenderTab
from .roi_tab import ROIHeader
from .render_view import RenderToolBar, RenderView
from .widgets import CONTROL_WIDTH, place_beside
from .errors import ERROR_STYLE, details_window, message_of
from .merging import merger_for
from . import make_app
from . import identity
from . import restore as restore_module
from .identity import install_identity


# The main window's tabs where the menu bar is in the window (not a Mac's):
# framed, a gap under the menu bar, and the current one marked by a bar in the
# highlight colour, which keeps its width where bold text would not.
TAB_STYLE = """
QTabBar::tab {
    margin-top: 4px; padding: 3px 8px;
    border: 1px solid palette(mid); border-bottom: none;
    border-top-left-radius: 4px; border-top-right-radius: 4px;
    background: palette(button);
}
QTabBar::tab:selected {
    background: palette(base);
    border-top: 2px solid palette(highlight);
}
QTabBar::tab:!selected:hover { background: palette(light); }
"""


class HandoffTask(QThread):
    """Take a session another instance handed over (`smappy.handoff`) off the
    GUI thread, and merge its blinks there if a layer shows them -- `LoadTask`
    for a table that comes through shared memory instead of a file."""

    progress = Signal(str)
    loaded = Signal(object, object, object)      # locs, state, grouped or None
    failed = Signal(str, str)                    # the message; the traceback

    def __init__(self, path: str, group_settings, parent=None):
        super().__init__(parent)
        self.path, self.group_settings = path, group_settings

    def run(self) -> None:
        from .. import handoff
        try:
            self.loaded.emit(*handoff.take(self.path, self.group_settings,
                                           progress=self.progress.emit))
        except Exception as e:
            self.failed.emit(message_of(e), traceback.format_exc())


def open_filter() -> str:
    """*File > Open*'s filter: the readers' tables and the images it takes."""
    images = "*.tif *.tiff *.png"
    tables, *rest = name_filter().split(";;")
    every = tables[tables.index("(") + 1:-1]
    return ";;".join([f"Localizations and images ({every} {images})", tables,
                      f"Images ({images})"] + rest)


class LoadTask(QThread):
    """Read a file off the GUI thread.

    Reading is slow enough to freeze a window on a real dataset -- 31 s of
    gzip on a 57 M localization ``_sml.mat`` -- and does not touch Qt or the
    session, so it belongs here.  What comes back is plain data; the session
    is only ever changed on the main thread, in `_loaded`.  The blinks are
    not merged here: the file opens on its localizations and is merged in the
    background after (`gui.merging`), so the window has it at once.
    """

    progress = Signal(str)
    loaded = Signal(object, object)              # locs, info
    failed = Signal(str, str)                    # the message; the traceback

    def __init__(self, path: str, args: dict, parent=None):
        super().__init__(parent)
        self.path, self.args = path, args

    def run(self) -> None:
        try:
            self.loaded.emit(*read_localizations(self.path, progress=self.progress.emit,
                                                 **self.args))
        except Exception as e:                   # a bad file is not a crash
            self.failed.emit(message_of(e), traceback.format_exc())


TUTORIALS_URL = "https://ries-lab.github.io/SMAPpy/"


def _keys(standard, fallback: str):
    """The platform's standard sequence, plus the fallback if it is different
    (a duplicate would make the shortcut ambiguous and dead)."""
    keys = [QKeySequence(standard), QKeySequence(fallback)]
    unique, seen = [], set()
    for k in keys:
        if k.toString() and k.toString() not in seen:
            unique.append(k)
            seen.add(k.toString())
    return unique


def _add_menu(parent, title: str, owner: QWidget) -> QMenu:
    """``parent.addMenu(title)``, but with a menu that Qt owns.

    PySide6 6.10 hands the menu that ``addMenu(str)`` makes to Python, so it
    is deleted with the last reference to it: the File and Tools menus died
    when ``__init__`` returned, and the Plugins submenus with
    ``_fill_plugins_menu``.  A parent keeps it for as long as the window.
    """
    menu = QMenu(title, owner)
    parent.addMenu(menu)
    return menu


def _same_file(a, b) -> bool:
    """Whether paths ``a`` and ``b`` name one file, however they are spelt."""
    try:
        return Path(str(a)).expanduser().resolve() == Path(str(b)).expanduser().resolve()
    except OSError:
        return False


def _copy_selected_text(widget) -> bool:
    """Let a text widget with something selected copy it itself."""
    if widget is None or not hasattr(widget, "copy"):
        return False
    if hasattr(widget, "hasSelectedText"):            # line edits, labels
        selected = widget.hasSelectedText()
    elif hasattr(widget, "textCursor"):               # text edits and browsers
        selected = widget.textCursor().hasSelection()
    else:
        return False
    if selected:
        widget.copy()
    return selected


def quit_app() -> None:
    """Quit, having asked about unsaved changes first.  Qt 6's `quit`
    closes the windows one by one and is called off when one refuses --
    the main window, asking Save / Discard / Cancel -- so a quit cancelled
    there had already closed the windows before it: ROI results, with its
    *draw its figures* (2026-11, seen in the focus log).  Asked first, a
    Cancel leaves every window as it was."""
    app = QApplication.instance()
    for window in app.topLevelWidgets():
        # a main window closed already has nothing to ask about
        if (isinstance(window, ControlWindow) and window.isVisible()
                and not getattr(window, "leaving", False)):
            try:
                go = window.may_close()
            except Exception:                 # a question that fails must not
                traceback.print_exc()         # keep the program open for good
                go = True
            if not go:
                return
            window.leaving = True             # asked: its closeEvent asks no more
    app.quit()


def window_shortcuts(window: QWidget, with_quit: bool = True) -> None:
    """Cmd/Ctrl+W closes this window, Cmd/Ctrl+Q quits: on every window."""
    close = QAction("Close window", window, triggered=window.close)
    close.setShortcuts(_keys(QKeySequence.Close, "Ctrl+W"))
    actions = [close]
    if with_quit:
        quit_ = QAction("Quit", window, triggered=quit_app)
        quit_.setShortcuts(_keys(QKeySequence.Quit, "Ctrl+Q"))
        actions.append(quit_)
    for action in actions:
        action.setShortcutContext(Qt.WindowShortcut)
        window.addAction(action)


class ControlWindow(QMainWindow):
    def __init__(self, session: Session, render: "RenderWindow"):
        super().__init__()
        self.session = session
        self.render_window = render
        # the message drawn elided, whole on hover, the last ones a click away
        from .status_bar import MessageBar
        self.setStatusBar(MessageBar(self))
        # merges a large table's blinks in the background, after it opens
        # and whenever a layer asks for them again (`gui.merging`)
        self.merger = merger_for(session, self)
        self.merger.message.connect(lambda text, ms: self.statusBar().showMessage(text, ms))
        self.setProperty(identity.OWN_TITLE, True)      # names the session itself
        # the GUI last saved or loaded, or the shipped one: never one written
        # behind anybody's back (see `workspace`)
        self.workspace = workspace_module.load_startup()
        missing = self.workspace.prune(list(plugins.refs()))
        self.session.apply_default_filters(self.workspace.filters)
        if missing:
            print("workspace: dropped pins for plugins that are not installed: "
                  + ", ".join(sorted(set(missing))))
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        # more tabs than the column is wide: arrows to scroll through them,
        # names whole.  Without, a Mac's style widened the window to fit them
        # all, and the control column is meant to stay narrow
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.ElideNone)
        if sys.platform != "darwin":
            # Elsewhere the menu bar is in the window, straight above the
            # tabs, and Windows draws both as flat words in a row: File, Edit,
            # View over Render, Analysis, Regions read as one menu of two
            # lines.  So the menu bar gets a rule and the tabs look like tabs.
            # A Mac's menu is at the top of the screen and needs neither.
            self.menuBar().setStyleSheet(
                "QMenuBar { border-bottom: 1px solid palette(mid); }")
            self.tabs.setStyleSheet(TAB_STYLE)
        self.plugin_tabs: List[PluginTab] = []
        self._tab_pages: List[QWidget] = []        # every tab's page (`tab_page`)
        self._tab_windows: Dict[str, "TabWindow"] = {}   # detached tabs' windows
        self.roi_tab: Optional[ROIHeader] = None
        # a tab's right click: rename, move, detach, remove, add, show and
        # hide (`tab_menu`), the place the tabs are edited -- Preferences
        # had a page of them
        bar = self.tabs.tabBar()
        bar.setContextMenuPolicy(Qt.CustomContextMenu)
        bar.customContextMenuRequested.connect(self._tab_menu)
        self.build_tabs()
        self._update_title()
        # under the tabs, shown only after a file failed to open: what went
        # wrong in red, and the traceback behind *details…* -- as a plugin's
        # panel says a failed run, rather than a box to click away
        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.tabs, 1)
        self.load_error = QWidget()
        row = QHBoxLayout(self.load_error)
        row.setContentsMargins(6, 2, 6, 2)
        self.load_error_text = QLabel("")
        self.load_error_text.setWordWrap(True)
        self.load_error_text.setStyleSheet(ERROR_STYLE)
        self.load_error_text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.load_error_details = QToolButton()
        self.load_error_details.setText("details\u2026")
        self.load_error_details.setToolTip("the whole error, and a bug report")
        self.load_error_details.clicked.connect(self.show_load_error)
        dismiss = QToolButton()
        dismiss.setText("\u00d7")
        dismiss.setToolTip("hide this message")
        dismiss.clicked.connect(self.load_error.hide)
        row.addWidget(self.load_error_text, 1)
        row.addWidget(self.load_error_details)
        row.addWidget(dismiss)
        column.addWidget(self.load_error)
        self.load_error.hide()
        self._load_failure: Optional[tuple] = None
        self._load_error_window = None
        self.setCentralWidget(central)
        self.setAcceptDrops(True)          # a file dropped here: `open_dropped`
        # tall on purpose: with a file open the Render tab's own content wants
        # some 700 px, and scrolling for the display settings every time is
        # what one notices.  Capped so it still fits a laptop screen.
        screen = QApplication.primaryScreen()
        height = screen.availableGeometry().height() - 60 if screen else 900
        self.resize(self._tabs_width(), max(640, min(1000, height)))

        # Loading runs in a LoadTask; these hold its state.  `_load_locked` is
        # everything that would change the table under a running one.
        self._queue: List[tuple] = []
        self._pending_images: List[Path] = []     # dropped, opened once loading ends
        self._task: Optional[LoadTask] = None
        self._loading_name = ""
        self._loading = False
        self._loading_stage = ""
        self._elapsed = QElapsedTimer()
        self._elapsed.start()
        self._ticker = QTimer(self)
        self._ticker.timeout.connect(self._tick)
        # what runs -- this load, any plugin's run -- in a coloured, turning
        # indicator at the bar's right, where the grey message is not enough
        from .activity import ActivityIndicator
        self.activity_indicator = ActivityIndicator(self)
        self.statusBar().addPermanentWidget(self.activity_indicator)
        # all of the computer, or a share that leaves an acquisition room (`resources`)
        from .share_switch import ShareChip
        self.share_switch = ShareChip(self)
        self.statusBar().addPermanentWidget(self.share_switch)

        menu = _add_menu(self.menuBar(), "File", self)
        # one Open for tables, images and stacks, sorted as a drop is; whether
        # a table replaces the open ones or joins them is asked when there are
        # any -- an Add file... and an Open image... beside it were three
        # entries for one thing, and the wrong one replaced a table
        open_ = self._action(menu, "Open...", QKeySequence.Open, lambda: self.open())
        # filled as it opens, as Workspace > Recent is: a file moved since is
        # left out rather than offered and refused
        self.recent_files_menu = _add_menu(menu, "Open recent", self)
        self.recent_files_menu.setToolTipsVisible(True)
        self.recent_files_menu.aboutToShow.connect(self._fill_recent_files)
        # a saved file's whole session -- tabs, layers, views, windows -- on
        # request only: Open stays one click and leaves the windows alone
        # (`gui.restore`).  One entry for the open file and for another: an
        # *Open and restore* beside a *Restore saved session* were two names
        # for one thing, told apart only by whether the file was open yet
        restore = self._action(menu, "Restore saved session...", None,
                               lambda: self.restore_session())
        restore.setToolTip("a smappy HDF5 file opened with the session it was saved "
                           "with: tabs, layers, views, windows")
        menu.addSeparator()
        save = self._action(menu, "Save", QKeySequence.Save, self.save)
        save_as = self._action(menu, "Save as...", QKeySequence.SaveAs, self.save_as)
        menu.addSeparator()
        self._action(menu, "Session name...", None, self.rename_session)
        self._action(menu, "File properties...", None, self.edit_file_properties).setToolTip(
            "the open files' frame times, which turn frames into seconds, and "
            "their methods: what was done to them, with the papers to cite")
        # a lambda: `triggered` hands on `checked` (False), which would land
        # in `start` and make the offer without starting anything to take it
        self.new_window_action = self._action(menu, "Open in a new window",
                                              "Ctrl+Shift+N",
                                              lambda: self.open_in_new_window())
        self.new_window_action.setToolTip("the session as it is now -- table, layers, "
                                    "filters, ROIs -- in a new instance of the "
                                    "program; a live fit carries on here")
        # the tabs, their plugins and their values (`smappy.workspace`), in
        # View (attached there below): how the program is laid out, not the
        # data -- a "Save GUI" beside Save, and then a Workspace submenu in
        # File, left one guessing which of them kept the data
        self.workspace_menu = QMenu("Workspace", self)
        self.workspace_menu.setToolTipsVisible(True)
        for text, slot, tip in (
                ("Save", self.save_gui, "overwrite the workspace file that is loaded"),
                ("Save as...", self.save_gui_as,
                 "the tabs, their plugins and their values, to a new file"),
                ("Open...", self.load_gui,
                 "a saved workspace: its tabs and values replace these"),
                ("Recent", None, None),
                ("Reset", self.load_default_gui,
                 "the shipped workspace, now and at the next start"),
                ("Tabs", None, None),
                (None, None, None),
                # a lambda: `triggered`'s checked would arrive as the path
                ("From data file...", lambda: self.restore_state_from_file(),
                 "the workspace a localization file was saved with")):
            if text is None:
                self.workspace_menu.addSeparator()
            elif slot is None and text == "Tabs":
                # a tick per tab, and the shipped tab sets (`workspace.tab_sets`)
                # beside the tabs one has: a technique's plugins without
                # losing one's own -- the same as a tab's right click
                self.tabs_menu = _add_menu(self.workspace_menu, text, self)
                self.tabs_menu.setToolTipsVisible(True)
                self.tabs_menu.aboutToShow.connect(
                    lambda: self.fill_tabs_menu(self.tabs_menu))
            elif slot is None:
                # filled as it opens: a file saved in another window, or
                # deleted since, is right without anything to keep in step
                self.recent_gui_menu = _add_menu(self.workspace_menu, text, self)
                self.recent_gui_menu.setToolTipsVisible(True)
                self.recent_gui_menu.aboutToShow.connect(self._fill_recent_guis)
            else:
                self._action(self.workspace_menu, text, None, slot).setToolTip(tip)
        menu.addSeparator()
        self._action(menu, "Preferences...", QKeySequence.Preferences,
                     self.open_preferences).setMenuRole(QAction.PreferencesRole)
        menu.addSeparator()
        quit_ = self._action(menu, "Quit", None, quit_app)
        quit_.setShortcuts(_keys(QKeySequence.Quit, "Ctrl+Q"))
        window_shortcuts(self, with_quit=False)
        edit = _add_menu(self.menuBar(), "Edit", self)
        self.edit_menu = edit
        self._front_now: Optional[QWidget] = None       # `_note_front`
        self._front_before: Optional[QWidget] = None
        self._front_since = 0.0
        self._menu_front: Optional[QWidget] = None
        self._menu_hidden_at = 0.0
        edit.aboutToShow.connect(self._edit_menu_shown)
        edit.aboutToHide.connect(self._edit_menu_hidden)
        self.undo_action = self._action(edit, "Undo", QKeySequence.Undo,
                                        lambda: self.session.undo())
        self.undo_menu = _add_menu(edit, "Undo steps", edit)
        self.redo_action = self._action(edit, "Redo", None, lambda: self.session.redo())
        self.redo_action.setShortcuts(_keys(QKeySequence.Redo, "Ctrl+Shift+Z"))
        self.redo_menu = _add_menu(edit, "Redo steps", edit)
        # Ctrl+Z undoes from the picture too, which is where one sees what to
        # undo; not from every window -- in the batch or calibration window
        # it would take back a step of a table that window is not about
        render.addAction(self.undo_action)
        render.addAction(self.redo_action)
        render.dropped = self.open_dropped      # the picture takes files too
        self._offers: list = []            # sessions handed to new instances
        self._offer_timer = QTimer(self, interval=500)
        self._offer_timer.timeout.connect(self._check_offers)
        self._load_locked = [open_, self.recent_files_menu.menuAction(), restore,
                             save, save_as,
                             self.new_window_action,
                             self.undo_action,
                             self.redo_action, self.undo_menu.menuAction(),
                             self.redo_menu.menuAction()]
        edit.addSeparator()
        self.copy_action = self._action(edit, "Copy", QKeySequence.Copy, self.copy)
        self.copy_action.setToolTip("the selected text, else the picture of the "
                                    "window in front: the render, the 3D view, "
                                    "the ROI manager or a figure")
        # application-wide, so Ctrl+C in a figure window copies the figure.  A
        # text field still copies its own text: Qt offers it the key first
        self.copy_action.setShortcutContext(Qt.ApplicationShortcut)
        self._action(edit, "Copy rendered image", None,
                     lambda: self.copy(self.render_window))
        # Apart from Copy, so that Cmd+C stays the selected text's in a window
        # that is not a picture: the bead table, a form
        copy_window = self._action(edit, "Copy window as image", QKeySequence("Ctrl+Shift+C"),
                                   lambda: self.copy_window_image())
        copy_window.setToolTip("the window last in front as a picture: its page or figure, "
                               "drawn sharp, else the window as it is shown")
        copy_window.setShortcutContext(Qt.ApplicationShortcut)
        edit.addSeparator()
        copy_settings = self._action(edit, "Copy settings", QKeySequence("Ctrl+Alt+C"),
                                     lambda: self._copy_settings_asked())
        copy_settings.setToolTip(
            "the settings of what is in front, as text on the clipboard: the layers "
            "with the Render tab, else the open plugin section or the plugin's window")
        copy_settings.setShortcutContext(Qt.ApplicationShortcut)
        paste = self._action(edit, "Paste settings", QKeySequence("Ctrl+Alt+V"),
                             lambda: self._paste_settings_asked())
        paste.setToolTip("copied settings, in this window or another: layers onto the "
                         "layers, a plugin's into that plugin, wherever it is")
        paste.setShortcutContext(Qt.ApplicationShortcut)
        self._load_locked.append(paste)
        edit.setToolTipsVisible(True)
        # the window Copy means when it is chosen from this menu, which makes
        # the control window the active one: the last picture that was
        self._picture_window: Optional[QWidget] = None
        self._last_window: Optional[QWidget] = None      # any, for Copy window as image
        QApplication.instance().focusWindowChanged.connect(self._on_focus_window)
        view = _add_menu(self.menuBar(), "View", self)
        self.view3d_window = None
        self.psf_calibration_window = None
        self.scanned_beam_window = None
        self.decode_training_window = None
        # who opened it last, settings and how to set its fields: *Use this model*'s model goes there
        self._training_asker = None
        # the render window, brought to the front; Ctrl+2 beside the 3D
        # view's Ctrl+3.  Reset view is its button, Ctrl+0 its key from either
        # window (`RenderToolBar`); a menu item as well said it twice
        self._action(view, "2D view", "Ctrl+2", self.show_2d)
        self._action(view, "3D view", "Ctrl+3", self.toggle_3d)
        render.toolbar.view3d_button.clicked.connect(self.toggle_3d)
        self.plugins_menu = _add_menu(self.menuBar(), "Plugins", self)
        self._plugin_windows: dict = {}
        # From the scan rather than from imports, so the menu costs nothing at
        # start; again when it is opened, so a plugin dropped into the folder
        # is in it without a restart.  Filled now as well: a Mac leaves an
        # empty menu out of the menu bar, and this one was never seen there.
        self.batch_window = None
        self._fill_plugins_menu()
        self.plugins_menu.aboutToShow.connect(self._fill_plugins_menu)
        # The per-region steps and the PSF calibration are not in this menu:
        # each has one way in where it is used (the Regions tab; the Localize
        # tab's section).  The ROI manager is a window one looks at, as the 3D
        # view is, so it is in View beside it; Ctrl+R from this window and
        # the picture.
        manager = QAction("ROI manager", self, triggered=self._open_manager)
        manager.setShortcut("Ctrl+R")
        manager.setShortcutContext(Qt.WindowShortcut)
        view.addAction(manager)
        self.addAction(manager)
        render.addAction(manager)
        view.addSeparator()
        view.addMenu(self.workspace_menu)
        # a plugin that would change a table a fit is still appending to
        # offers to run in a new instance instead (`PluginPanel._ask_live`)
        session.window_openers["new window"] = \
            lambda run=None: self.open_in_new_window(run=run)
        # *PSF calibration*: uipsf's pupil model, a window of its own (`calibrate.psf_window`)
        session.window_openers["psf calibration"] = \
            lambda settings=None: self.open_psf_calibration()
        # *Scanned beam calibration*: a scanning microscope's bead scans (`calibrate.scanned_window`)
        session.window_openers["scanned beam calibration"] = \
            lambda settings=None: self.open_scanned_beam(settings)
        # *Train DECODE* and the DECODE fitter's *Train a model...* (`gui/train_window.py`): handed the
        # fitter's settings, its movie, camera and calibration the start of a job
        # The fitter or workflow that asked is told which model *Use this model* chose (``sets_values``)
        def decode_training(settings=None, set_values=None):
            self.open_decode_training(settings, set_values)
        decode_training.sets_values = True
        session.window_openers["decode training"] = decode_training
        # the DECODE fitter's *Model info...*: what the model file says, against the data
        session.window_openers["decode model"] = self.open_decode_model
        # the DECODE fitter's and the training window's *Training hosts...*: Preferences on that page
        session.window_openers["training hosts"] = \
            lambda settings=None: self.open_preferences("Training hosts")
        # the File tab's Load line (`Plugin.window`): File > Open, or Add
        # *Load*'s two buttons (`plugins.file.Open`): each says what it does,
        # so neither asks, as File > Open does
        # and their *columns*, how every file of this opening is read
        session.window_openers["open files"] = \
            lambda settings=None: self.open(append=False,
                                            columns=getattr(settings, "columns", None))
        session.window_openers["add files"] = \
            lambda settings=None: self.open(append=True,
                                            columns=getattr(settings, "columns", None))
        # a fitter whose file's camera is not in the database offers this
        # (`Plugin.describe`), opened on the file that fitter is set to
        session.window_openers["camera editor"] = self.open_camera_editor
        # what a file opener's found microscope offers (`gui.microscope_view`)
        session.window_openers["microscope manager"] = \
            lambda settings=None: self.open_microscope_manager()
        # *Pixel size calibration*'s notice after a run: the manager showing the entry with the
        # pixel measured, for the state the beads were taken in, to be saved by hand
        session.window_openers["pixel size entry"] = self.show_measured_pixel
        # a written simulation offers this (`Simulate.describe`), with the
        # file's path: into a fitter as a dropped stack goes
        session.window_openers["fit file"] = self.fit_file
        session.window_openers["fit simulation"] = self.fit_simulation
        # Line Profile with no line ROI offers this (`LineProfile.describe`):
        # the render window, drawing a line
        session.window_openers["draw line"] = lambda settings=None: self.draw_line()
        # the 3D window's *Make a movie of this...*: its rock or spin as the
        # Render tab's player's view path (`ScanPlayer.take_path`)
        session.window_openers["view path"] = self.open_view_path
        # *Save stack*'s *Play*: its settings in the player, which is its
        # preview; and the player's *Save as stack...* back into Save stack
        session.window_openers["player"] = self.open_player
        session.window_openers["save stack"] = self.open_save_stack
        # Transform with given settings: Register layers' *apply*, with the
        # named transformation it measured (`transform.settings_for`)
        session.window_openers["transform"] = self.open_transform
        # a plugin that needs seconds the files cannot give (`frame_time_notice`)
        session.window_openers["file properties"] = \
            lambda settings=None: self.edit_file_properties()
        # the picture windows' *Save image...*: Export Image, set to the
        # window it was asked from (`plugins.file.image_settings_for`)
        session.window_openers["export image"] = self.open_export_image
        # a plugin that chooses beads (`Plugin.bead_view`): its notice's
        # *Select beads...*; the window answers into the panel that opened it
        def open_bead_selector(settings=None, plugin=None, reply=None):
            self.open_bead_selector(settings, plugin, reply)
        open_bead_selector.replies = True
        session.window_openers["bead selector"] = open_bead_selector
        # an AI assistant in the user's own client, reaching this session
        # through `smappy-mcp --attach` (`assistant_server`, `assistant_pane`):
        # nothing of it is imported until it is asked for, and it listens only
        # when allowed.  Everyday it is the render toolbar's button; the menu
        # is for starting it and its settings
        assistant = _add_menu(self.menuBar(), "Assistant", self)
        assistant.setToolTipsVisible(True)
        self.assistant_controls = None
        self._action(assistant, "Start assistant", "Ctrl+Shift+A",
                     lambda: self._assistant().start()).setToolTip(
            "start the assistant chosen in the settings, connected to this session, "
            "beside the picture")
        self.allow_assistant = self._action(
            assistant, "Allow connections", None,
            lambda on: self._assistant().allow(on))
        self.allow_assistant.setCheckable(True)
        self.allow_assistant.setToolTip("let an assistant you start yourself use this "
                                        "session (smappy-mcp --attach)")
        self._action(assistant, "Proposals", None,
                     lambda: self._assistant().show_proposals()).setToolTip(
            "what the assistant proposed, under its button in the picture's window")
        self._action(assistant, "Guide", None,
                     lambda: self._assistant().guides.open_window()).setToolTip(
            "the steps the assistant wrote for a task, for you to make one by one")
        settings = self._action(assistant, "Settings...", None,
                                lambda: self._assistant().show_settings())
        settings.setToolTip("which assistant to start and where, the folder it may "
                            "write into")
        # left where it is: a Mac's Qt moves an item called "Settings..." into
        # the application menu as its Preferences, where nobody looked for the
        # assistant's -- and where File > Preferences... belongs
        settings.setMenuRole(QAction.NoRole)
        from .assistant_pane import AssistantButton
        self.assistant_button = AssistantButton(self._assistant, host=render.view)
        render.toolbar.add_right(self.assistant_button)
        help_ = _add_menu(self.menuBar(), "Help", self)
        self._action(help_, "Plugin documentation", None, self.show_plugin_docs)
        # the tutorials are videos on the published site, rebuilt from the
        # program on every push (`.github/workflows/tutorials.yml`): in the
        # system's browser, which plays them, not in the Help window
        self._action(help_, "Tutorials", None, self.show_tutorials).setToolTip(
            f"short videos of the program in use, in your browser ({TUTORIALS_URL})")
        help_.addSeparator()
        self._action(help_, "Save a bug report...", None, self.save_bug_report)
        self._action(help_, "Show the log folder", None, self.show_log_folder)
        # what the assistant tried and which pages were read, for the developers
        # (`smappy.usage_log`): its settings and *Send now* are in Preferences
        self._action(help_, "Send usage log...", None,
                     lambda: self.open_preferences("Usage log")).setToolTip(
            "the usage log's settings: whether it is kept, where it goes, and Send now")
        help_.addSeparator()
        from .updates import Updates
        self.updates = Updates(self)     # started by `main`, so no test asks PyPI
        self._action(help_, "Check for updates...", None, self.updates.check_now)
        help_.addSeparator()
        # AboutRole: on a Mac Qt moves it into the application's own menu
        # (*SMAPpy > About SMAPpy*), where a Mac user looks for it
        about = self._action(help_, "About SMAPpy", None, self.show_about)
        about.setMenuRole(QAction.AboutRole)
        if sys.platform == "darwin":
            # A Mac has one menu bar, the front window's: with the picture in
            # front -- most of the time -- it was empty, and the Plugins menu
            # was nowhere to be found.  A menu bar with no parent is the one
            # shown for a window without its own; the same menus go in it.
            self._shared_menus = QMenuBar(None)
            for action in self.menuBar().actions():
                if action.menu() is not None:
                    self._shared_menus.addMenu(action.menu())
        QApplication.instance().aboutToQuit.connect(self.stop_loading)
        QApplication.instance().aboutToQuit.connect(self.release_offers)
        QApplication.instance().aboutToQuit.connect(self._stop_assistant)
        session.gui_state_provider = self.plugin_state
        session.session_block_provider = lambda: restore_module.session_block(self)
        self._restore_pending: Optional[Path] = None   # `open_and_restore`
        session.on_change(self._on_session)
        self._on_session("locs")

    #: tabs the window keeps room for though the GUI may not have them yet
    #: (off in the shipped one, for now), so turning one on does not bring
    #: the scroll arrows back
    ROOM_FOR_TABS = ("Process",)

    def _tabs_width(self) -> int:
        """The control column's width, or wider if its tabs and those of
        `ROOM_FOR_TABS` it lacks would not fit side by side: six names at
        CONTROL_WIDTH on Windows and Linux, wider on a Mac's own tabs."""
        bar = self.tabs.tabBar()
        names = [bar.tabText(i) for i in range(bar.count())]
        width = sum(bar.tabSizeHint(i).width() for i in range(bar.count()))
        metrics = bar.fontMetrics()
        if names:
            # a tab's padding and frame: what its width has beyond its name
            frame = max(bar.tabSizeHint(i).width() - metrics.horizontalAdvance(n)
                        for i, n in enumerate(names))
            width += sum(metrics.horizontalAdvance(n) + frame
                         for n in self.ROOM_FOR_TABS if n not in names)
        return max(CONTROL_WIDTH, width + 8)

    def show_2d(self) -> None:
        """The render window shown and in front, wherever it was."""
        window = self.render_window
        if window.isMinimized():
            window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()

    def _assistant(self):
        """The assistant's controls, made the first time they are asked for."""
        if self.assistant_controls is None:
            from .assistant_pane import AssistantControls
            from .assistant_server import AssistantServer, RenderViewer
            server = AssistantServer(self.session, RenderViewer(self.render_window.view), self)
            controls = AssistantControls(
                self.session, server, self, open_plugin=self.open_plugin_window,
                load=lambda paths, append: self.load_paths(paths, append=append),
                beside=self.render_window)
            server.assistant.windows = self._assistant_windows()
            # the menus' and buttons' clicks, asked for at each call
            from .assistant_actions import actions_of
            server.assistant.actions = lambda: actions_of(self)
            # what every tab, panel and window shows, read and set by name
            from .gui_read import GuiAccess
            server.assistant.gui = GuiAccess(self)
            controls.find_panel = self._assistant_panel
            controls.saved_bounds = self.saved_terminal
            controls.changed.connect(
                lambda: self.allow_assistant.setChecked(server.listening))
            self.assistant_button.attach(controls)
            self.assistant_controls = controls
        return self.assistant_controls

    def _assistant_panel(self, path: str):
        """The panel of ``path`` where it is pinned -- its tab in front, its
        section open -- for the assistant's run to be seen where the user
        would make it; None if it is pinned nowhere."""
        pinned = self._pinned(path)
        if pinned is None:
            return None
        index, tab, instance = pinned
        self.show_tab(index)
        tab.open_section(instance.id)
        slot = tab.slots.get(instance.id)
        return slot.ensure() if slot is not None else None

    def _assistant_windows(self) -> dict:
        """The windows the assistant's `open_window` opens, by the names the
        menus give them; each takes an ROI's id (only the ROI manager uses
        it).  Not *Preferences* or *File properties*: modal dialogs, which
        would hold the call until they were closed."""
        def roi_manager(roi_id=None):
            self._open_manager()
            manager = getattr(self.roi_tab, "manager", None)
            if roi_id is not None and manager is not None:
                manager.select(roi_id)
        return {"ROI manager": roi_manager,
                "3D view": lambda roi_id=None: self.show_3d(),
                "batch window": lambda roi_id=None: self.open_batch(),
                "PSF calibration": lambda roi_id=None: self.open_psf_calibration(),
                "Scanned beam calibration": lambda roi_id=None: self.open_scanned_beam(),
                "DECODE training": lambda roi_id=None: self.open_decode_training(),
                "microscope manager": lambda roi_id=None: self.open_microscope_manager(),
                "camera editor": lambda roi_id=None: self.open_camera_editor(),
                "help": lambda roi_id=None: self.show_plugin_docs(),
                "region results": lambda roi_id=None: self.open_region_results()}

    def open_region_results(self, source: Optional[str] = None):
        """The table of what was measured per region (`gui.region_results_window`)."""
        if self.roi_tab is not None:
            return self.roi_tab.open_results(source)
        return None

    def colour_by_region(self, field: str) -> None:
        """The Render tab's layer coloured by a region value, and the tab in
        front: the results window's *Colour localizations by this*."""
        for index, page in enumerate(self._tab_pages):
            if isinstance(page, RenderTab):
                self.show_tab(index)
                page.colour_by_region(field)
                return

    def listen_if_asked(self) -> None:
        """*allow connections when SMAPpy starts*, from the settings."""
        from .assistant_pane import preferences
        if preferences()["allow_at_start"]:
            self._assistant().allow(True)

    def _stop_assistant(self) -> None:
        if self.assistant_controls is not None:
            self.assistant_controls.server.stop()
            # the assistant's terminal, closed with the last window that allows
            # connections (`launch.close_terminal`): left open it held up an
            # update or a restart.  While another listens the assistant goes
            # there by itself.
            from .assistant_pane import preferences
            if preferences()["close_terminal"]:
                from .. import config
                from ..assistant import attach, launch
                try:
                    if not attach.others():
                        launch.close_terminal(config.config_dir() / "assistant")
                except Exception:
                    traceback.print_exc()

    def show_about(self) -> None:
        from .about import show_about
        show_about(self)

    def show_tutorials(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl(TUTORIALS_URL))

    def show_plugin_docs(self) -> None:
        from .help_window import show_help
        show_help(None, self)

    def open_batch(self) -> None:
        """The batch window: a chain over many files, run as a subprocess.

        Kept once made, so a job being assembled survives closing the window;
        a result it produced can be opened in this session.
        """
        if self.batch_window is None:
            from .batch_window import BatchWindow
            self.batch_window = BatchWindow(
                open_result=lambda path: self.load_paths([path], reset_view=True),
                parent=self)
        self.batch_window.refresh_chains()
        self.batch_window.show()
        self.batch_window.raise_()

    # --------------------------------------------------------------- tabs
    def header_for(self, name: str) -> Optional[QWidget]:
        """A "special" tab is an ordinary one with controls above the list.

        Which is why ROImanager and Localize need no class of their own.
        """
        if name == "roi":
            self.roi_tab = ROIHeader(self.session, self.render_window.view,
                                     colour_by=self.colour_by_region)
            return self.roi_tab
        if name == "analysis":
            # the batch window, where an analysis is looked for: under Plugins
            # alone it was hard to find
            button = QPushButton("Batch processing...")
            button.setToolTip("run a chain of plugins over many files, headless, "
                              "from a window of its own (also Plugins > Batch...)")
            button.clicked.connect(self.open_batch)
            return button
        # the Localize tab has no header: the camera is part of each fitter's microscope
        # control (`gui.microscope_form`), the camera editor a button of the microscope manager
        return None

    def open_camera_parameters(self) -> None:
        """Show the camera behind the fit that is set up in this tab.

        Hidden until asked for: the camera is normally recognised and its
        numbers are its own.  This is for when a conversion looks wrong, or
        nothing was recognised at all -- and a wrong conversion is invisible
        in the result, so the only way to see it is to look at where it came
        from.
        """
        from .camera_view import open_for
        panel = self._fitting_panel()
        if panel is None:
            QMessageBox.information(
                self, "Camera parameters",
                "open a fitter in the Localize tab first: the camera is read "
                "from the acquisition it is set to fit.")
            return
        try:
            settings = panel.form.value()
        except ValueError as error:
            QMessageBox.information(self, "Camera parameters",
                                    f"the fitter's settings do not read: {error}")
            return
        self._camera_window = open_for(panel.plugin, settings, self,
                                       getattr(self, "_camera_window", None))
        self._camera_window.open_editor = self.edit_camera
        self._camera_window.open_manager = self.open_microscope_manager

    def open_microscope_manager(self) -> None:
        """The microscope manager, made once; a saved entry is read again by every fitter, as a
        saved camera is."""
        from .microscope_editor import MicroscopeManager
        if getattr(self, "_microscope_manager", None) is None:
            self._microscope_manager = MicroscopeManager(parent=self)
            self._microscope_manager.saved.connect(lambda name: self._camera_saved(name))
        self._microscope_manager.show()
        self._microscope_manager.raise_()

    def show_measured_pixel(self, settings=None) -> None:
        """The microscope manager on the entry *Pixel size calibration* measured a pixel for
        (`plugins.pixel_size.last_entry`), with the pixel in its parameters for the state the
        beads were taken in -- shown, not saved: the manager's Save keeps it, as for any edit."""
        from ..plugins.pixel_size import last_entry
        self.open_microscope_manager()
        manager = self._microscope_manager
        try:
            entry, words = last_entry(settings)
        except ValueError as error:
            manager.message.setText(str(error))
            return
        manager.show_entry(entry)
        manager.message.setText(f"measured: {words} -- Save keeps it")

    def open_camera_editor(self, settings=None) -> None:
        """The camera editor, on the file a fitter is set to.

        `settings` are the fitter's that asked (`Plugin.describe`); without them
        the first open fitter's are used, and without a fitter the editor
        opens on no file at all, for typing an entry in by hand.
        """
        if settings is None:
            panel = self._fitting_panel()
            if panel is not None:
                try:
                    settings = panel.form.value()
                except ValueError:
                    settings = None
        resolved = None
        if settings is not None:
            from ..plugins.fit import camera_resolution
            resolved = camera_resolution(settings)
        if resolved is None:
            self.edit_camera({}, None)
        else:
            self.edit_camera(resolved.metadata, resolved.camera)

    def edit_camera(self, metadata, camera=None) -> None:
        """Show the camera editor on these tags, starting from `camera`."""
        from .camera_editor import open_editor
        window = getattr(self, "_camera_editor", None)
        self._camera_editor = open_editor(metadata, camera, self, window)
        if window is None:
            self._camera_editor.saved.connect(self._camera_saved)

    def _camera_saved(self, name: str) -> None:
        """A camera went into the database: what read the old one reads again."""
        for tab in self.plugin_tabs:
            for panel in tab.panels():
                panel.refresh_derived()
        window = getattr(self, "_camera_window", None)
        if window is not None and window.isVisible():
            window.refresh()
        psf = getattr(self, "psf_calibration_window", None)
        if psf is not None:
            psf._show_optics()                  # a saved microscope changes what its stacks resolve to

    def _fitting_panel(self):
        """The first open panel that knows how to resolve a camera."""
        for tab in self.plugin_tabs:
            for panel in tab.panels():
                if hasattr(panel.plugin, "resolution"):
                    return panel
        return None

    def build_tabs(self) -> None:
        """(Re)build the tab strip from the workspace.

        Every tab of the workspace has its place in the strip, hidden or
        detached ones too (`setTabVisible`), so a place in the strip is a
        place in `workspace.tabs`; a detached tab's place holds an empty
        stand-in and its page is in a `TabWindow` -- `tab_page` is the page
        wherever it is, `show_tab` brings it forward wherever it is.
        """
        current = self.tabs.tabText(self.tabs.currentIndex()) if self.tabs.count() else ""
        for tab in self.plugin_tabs:                # keep the values before the
            tab.save_values()                       # widgets go
        self._close_tab_windows(keep_places=True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        self.plugin_tabs = []
        self._tab_pages = []
        for tab in self.workspace.tabs:
            if tab.kind == "render":
                widget = RenderTab(self.session, self.render_window.view)
            else:
                # a GUI saved before the Analysis tab had its header gets it too
                header = tab.header or ("analysis" if tab.name == "Analysis" else "")
                widget = PluginTab(tab, self.session, header=self.header_for(header))
                self.plugin_tabs.append(widget)
            self._tab_pages.append(widget)
            if tab.detached and not tab.hidden:
                index = self.tabs.addTab(QWidget(), tab.name)
                self._float_tab(tab.name, widget)
            else:
                index = self.tabs.addTab(widget, tab.name)
            self.tabs.setTabVisible(index, not (tab.hidden or tab.detached))
        # a rebuild keeps the tab one is on; a start is on File, whatever
        # tab the GUI was saved from -- or the first shown, if that one is not
        wanted = current or "File"
        shown = [i for i in range(self.tabs.count()) if self.tabs.isTabVisible(i)]
        found = [i for i in shown if self.tabs.tabText(i) == wanted]
        if found or shown:
            self.tabs.setCurrentIndex((found or shown)[0])
        saved = self.workspace.layout.get("open", {})
        for tab, widget in zip(self.workspace.tabs, self._tab_widgets()):
            if not isinstance(widget, PluginTab):
                continue
            # a tab nobody has opened a section of starts with all folded:
            # *Load*'s Open and Add are in its title bar
            # (`Plugin.buttons_in_title`), and unfolded it showed only its
            # *columns*, which few need before a file is open
            opened = saved.get(tab.name)
            if opened:
                widget.open_section(opened)

    # ------------------------------------------------- a tab's right click
    def tab_menu(self, index: int) -> QMenu:
        """What a right click on tab ``index`` offers: rename, move, detach,
        remove, a new tab after it and *Tabs*, which shows and hides them.
        Each changes the workspace and rebuilds the strip."""
        menu = QMenu(self)
        name = self.workspace.tabs[index].name
        menu.addAction("Rename...", lambda: self.rename_tab(index))
        menu.addAction("Move left", lambda: self.move_tab(index, -1)).setEnabled(
            self._neighbour(index, -1) is not None)
        menu.addAction("Move right", lambda: self.move_tab(index, 1)).setEnabled(
            self._neighbour(index, 1) is not None)
        menu.addAction("Detach", lambda: self.detach_tab(index)).setEnabled(
            len(self._in_strip()) > 1)
        menu.addAction(f"Remove {name}...", lambda: self.remove_tab(index)).setEnabled(
            len(self._in_strip()) > 1)
        menu.addSeparator()
        menu.addAction("New tab...", lambda: self.new_tab(index + 1))
        save = menu.addAction("Save tab to Tabs list...", lambda: self.save_tab_to_list(index))
        save.setEnabled(self.workspace.tabs[index].kind == "plugins")
        save.setToolTip("kept in your own settings: Tabs offers it in any workspace")
        tabs = menu.addMenu("Tabs")
        tabs.setToolTipsVisible(True)
        self.fill_tabs_menu(tabs)
        return menu

    def fill_tabs_menu(self, menu: QMenu) -> None:
        """A tick per tab, which shows or hides it, then the shipped tab sets
        not added yet (`workspace.tab_sets`), unticked: ticking one adds it,
        then likewise the tabs the user saved (`workspace.user_tab_sets`),
        and *Delete saved tab*.  A hidden tab keeps its plugins and values;
        the last tab in the strip cannot be hidden."""
        menu.clear()
        strip = self._in_strip()
        for i, tab in enumerate(self.workspace.tabs):
            action = menu.addAction(tab.name)
            action.setCheckable(True)
            action.setChecked(not tab.hidden)
            if tab.detached and not tab.hidden:
                action.setToolTip("in a window of its own")
            action.setEnabled(tab.hidden or strip != [i])
            action.toggled.connect(lambda on, n=tab.name: self.show_tab_named(n, on))
        have = {tab.name for tab in self.workspace.tabs}
        saved = workspace_module.user_tab_sets()
        shipped = [n for n in workspace_module.shipped_tab_sets()
                   if n not in have and n not in saved]
        mine = [n for n in saved if n not in have]
        for names, tip in ((shipped, "a tab of the {} plugins beside these tabs"),
                           (mine, "your saved tab {}, beside these tabs")):
            if names:
                menu.addSeparator()
            for name in names:
                action = menu.addAction(name)
                action.setCheckable(True)
                action.setToolTip(tip.format(name))
                action.toggled.connect(lambda on, n=name: on and self.add_tab_set(n))
        if saved:
            menu.addSeparator()
            delete = menu.addMenu("Delete saved tab")
            for name in saved:
                delete.addAction(f"{name}...", lambda n=name: self.delete_saved_tab(n))

    def save_tab_to_list(self, index: int, ask: bool = True) -> Optional[Path]:
        """Tab ``index`` -- its plugins, labels and values as they are now --
        saved to the user's Tabs list (`workspace.save_tab_set`), after a
        question when a saved tab of its name would be replaced.  The file."""
        self.collect_workspace()
        tab = self.workspace.tabs[index]
        if ask and tab.name in workspace_module.user_tab_sets():
            question = (f"Replace your saved tab {tab.name} with this one?")
            if QMessageBox.question(self, "Save tab", question) != QMessageBox.Yes:
                return None
        path = workspace_module.save_tab_set(tab)
        self.statusBar().showMessage(
            f"Saved the {tab.name} tab: Tabs offers it in any workspace "
            "where no tab has its name.", 8000)
        return path

    def delete_saved_tab(self, name: str, ask: bool = True) -> bool:
        """The saved tab ``name`` off the Tabs list, after a question; a tab
        of that name in the workspace stays."""
        if ask:
            question = (f"Delete your saved tab {name}?\n\nIt is no longer offered "
                        "under Tabs.  A tab of that name in this workspace stays.")
            if QMessageBox.question(self, "Delete saved tab", question) != QMessageBox.Yes:
                return False
        workspace_module.delete_tab_set(name)
        return True

    def _in_strip(self) -> List[int]:
        """The places of the tabs shown in the strip: not hidden, not detached."""
        return [i for i, t in enumerate(self.workspace.tabs)
                if not (t.hidden or t.detached)]

    def _neighbour(self, index: int, by: int) -> Optional[int]:
        """The place of the next tab in the strip to the left (-1) or right
        (1) of ``index``, or None: a hidden tab is passed over."""
        strip = [i for i in self._in_strip() if (i - index) * by > 0]
        return (max(strip) if by < 0 else min(strip)) if strip else None

    def tab_page(self, index: int) -> QWidget:
        """Tab ``index``'s page, in the strip or in a window of its own."""
        return self._tab_pages[index]

    def show_tab(self, index: int) -> QWidget:
        """Tab ``index`` in front, wherever it is: shown if it was hidden,
        its window raised if it is detached.  Its page."""
        tab = self.workspace.tabs[index]
        if tab.hidden:
            self.show_tab_named(tab.name, True)
        window = self._tab_windows.get(tab.name)
        if window is not None:
            window.show()
            window.raise_()
            window.activateWindow()
        else:
            self.tabs.setCurrentIndex(index)
        return self._tab_pages[index]

    def reveal(self, widget: QWidget) -> bool:
        """``widget`` in front, if one of this window's tabs holds it: the tab
        shown (`show_tab`), the sections around it unfolded and scrolled to,
        this window raised.  Whether a tab held it -- what a failed run's mark
        in the status bar opens (`plugin_panel.reveal`)."""
        from .widgets import CollapsibleSection
        index = next((i for i, page in enumerate(self._tab_pages)
                      if page is widget or page.isAncestorOf(widget)), None)
        if index is None:
            return False
        page = self.show_tab(index)
        parent = widget.parentWidget()
        while parent is not None and parent is not page.parentWidget():
            if isinstance(parent, CollapsibleSection):
                parent.set_expanded(True)
            elif isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(widget)
            parent = parent.parentWidget()
        window = page.window()
        window.show()
        window.raise_()
        window.activateWindow()
        return True

    def show_tab_named(self, name: str, shown: bool = True) -> bool:
        """The tab ``name`` shown or hidden; whether anything changed.  A
        hidden tab keeps its plugins and values, and comes back as it was;
        the last tab in the strip is not hidden."""
        index = _tab_place(self.workspace, name)
        tab = self.workspace.tabs[index]
        if tab.hidden == (not shown):
            return False
        if not shown and self._in_strip() == [index]:
            return False
        self.collect_workspace()
        tab.hidden = not shown
        self.build_tabs()
        if shown and not tab.detached:
            self.tabs.setCurrentIndex(index)
        return True

    def detach_tab(self, index: int) -> bool:
        """Tab ``index`` in a window of its own; closing the window puts it
        back.  Not the last tab in the strip."""
        tab = self.workspace.tabs[index]
        if tab.detached or tab.hidden or len(self._in_strip()) <= 1:
            return False
        self.collect_workspace()
        tab.detached = True
        self.build_tabs()
        return True

    def attach_tab(self, name: str) -> bool:
        """A detached tab back in the strip, and in front."""
        index = _tab_place(self.workspace, name)
        tab = self.workspace.tabs[index]
        window = self._tab_windows.get(name)
        if window is not None:               # its place, for the next detach
            self.workspace.windows[f"tab:{name}"] = bytes(
                window.saveGeometry().toBase64()).decode()
        if not tab.detached:
            return False
        self.collect_workspace()
        tab.detached = False
        self.build_tabs()
        self.tabs.setCurrentIndex(index)
        return True

    def _close_tab_windows(self, keep_places: bool = False) -> None:
        """The detached tabs' windows closed quietly, the tabs still detached;
        ``keep_places``: where each was, for the tab's next window."""
        for name, window in list(self._tab_windows.items()):
            if keep_places:
                self.workspace.windows[f"tab:{name}"] = bytes(
                    window.saveGeometry().toBase64()).decode()
            window.quiet = True
            window.close()
            window.deleteLater()
        self._tab_windows = {}

    def _float_tab(self, name: str, page: QWidget) -> None:
        """``page`` in a window of its own, where it was last, else beside
        this window at its size."""
        window = TabWindow(name, page, self)
        window.closed.connect(lambda n=name: QTimer.singleShot(0, lambda: self._attach_later(n)))
        self._tab_windows[name] = window
        if self.workspace.windows.get(f"tab:{name}"):
            self._place(f"tab:{name}", window)
        else:
            window.resize(self.tabs.width() or CONTROL_WIDTH, self.height())
            place_beside(window, self)
        window.show()

    def _attach_later(self, name: str) -> None:
        # out of the window's closeEvent, which `build_tabs` would delete it
        # in; a singleShot callable must not raise (CLAUDE.md)
        try:
            if any(t.name == name for t in self.workspace.tabs):
                self.attach_tab(name)
        except Exception:
            traceback.print_exc()

    def _tab_menu(self, at) -> None:
        index = self.tabs.tabBar().tabAt(at)
        if 0 <= index < len(self.workspace.tabs) and self.tabs.isTabVisible(index):
            self.tab_menu(index).exec(self.tabs.tabBar().mapToGlobal(at))

    def _changed_tabs(self) -> None:
        """Rebuild the strip after an edit of the workspace's tabs, values,
        open sections and all kept (`collect_workspace` first)."""
        self.collect_workspace()
        self.build_tabs()

    def rename_tab(self, index: int, name: Optional[str] = None) -> bool:
        """Tab ``index`` called ``name``; None asks.  Refused for a name another tab has."""
        from PySide6.QtWidgets import QInputDialog
        tab = self.workspace.tabs[index]
        asked = name is None
        if name is None:
            name, ok = QInputDialog.getText(self, "Rename tab", "Name:", text=tab.name)
            if not ok:
                return False
        name = name.strip()
        if not name or name == tab.name:
            return False
        if any(t.name == name for t in self.workspace.tabs):
            if asked:                        # said to whoever typed it
                QMessageBox.warning(self, "Rename tab", f"There is already a tab called {name}.")
            return False
        self.collect_workspace()
        opened = self.workspace.layout.get("open", {})
        if tab.name in opened:               # its open section goes with it
            opened[name] = opened.pop(tab.name)
        # the strip is on this tab, and stays on it under its new name
        self.tabs.setTabText(index, name)
        tab.name = name
        self.build_tabs()
        return True

    def move_tab(self, index: int, by: int) -> bool:
        """Tab ``index`` moved past the next tab in the strip, -1 left and 1
        right: hidden and detached tabs, not in the strip, are passed over."""
        tabs = self.workspace.tabs
        j = self._neighbour(index, by)
        if j is None:
            return False
        self.collect_workspace()
        tabs.insert(j, tabs.pop(index))
        self.build_tabs()
        return True

    def remove_tab(self, index: int, ask: bool = True) -> bool:
        """Tab ``index`` gone, with what is pinned in it, after a question when
        there is something pinned.  The last tab stays."""
        tabs = self.workspace.tabs
        if self._in_strip() == [index]:
            return False
        tab = tabs[index]
        if ask and tab.instances:
            question = (f"Remove the {tab.name} tab?\n\n{len(tab.instances)} pinned "
                        "plugin(s) go with it.  To put it away and keep them, "
                        "untick it under Tabs instead.  Tabs brings a technique's "
                        "tab back as shipped; Plugins has every plugin.")
            if QMessageBox.question(self, "Remove tab", question) != QMessageBox.Yes:
                return False
        self.collect_workspace()
        tabs.pop(index)
        self.build_tabs()
        return True

    def new_tab(self, at: int, name: Optional[str] = None) -> bool:
        """An empty tab at place ``at``, called ``name`` (None asks), and shown:
        its + pins plugins."""
        from PySide6.QtWidgets import QInputDialog
        from ..workspace import Tab
        asked = name is None
        if name is None:
            name, ok = QInputDialog.getText(self, "New tab", "Name:")
            if not ok:
                return False
        name = name.strip()
        if not name:
            return False
        if any(t.name == name for t in self.workspace.tabs):
            if asked:                        # said to whoever typed it
                QMessageBox.warning(self, "New tab", f"There is already a tab called {name}.")
            return False
        self.collect_workspace()
        self.workspace.tabs.insert(max(0, min(at, len(self.workspace.tabs))), Tab(name=name))
        self.build_tabs()
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == name:
                self.tabs.setCurrentIndex(i)
        return True

    def _tab_widgets(self) -> List[QWidget]:
        """Every tab's page, in the order of the workspace's tabs, wherever
        it is (`tab_page`)."""
        return list(self._tab_pages)

    def save_bug_report(self) -> None:
        """The log, the crash stacks and what is open, zipped for an issue."""
        from .errors import save_bug_report
        save_bug_report(self, self.session)

    def show_log_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from .. import diagnostics
        folder = diagnostics.log_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_user_plugins(self) -> None:
        """The user's plugin folder, made ready (`user_plugins.ensure`)."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from .. import user_plugins
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(user_plugins.ensure())))

    def new_user_plugin(self) -> None:
        """A plugin of the user's own, copied from the template, and its folder.

        The folder is shown rather than the file opened: a ``.py`` opened by
        the system is run, on some of them, not edited.
        """
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        from .. import plugins, user_plugins
        title, ok = QInputDialog.getText(
            self, "New plugin", "What the plugin is called (for example: cluster sizes):")
        if not ok or not title.strip():
            return
        try:
            path = user_plugins.new(title)
        except (FileExistsError, ValueError) as error:
            QMessageBox.warning(self, "New plugin", str(error))
            return
        plugins.discover(force=True)
        QMessageBox.information(
            self, "New plugin",
            f"{path.name} is in your plugin folder, a working example to change "
            "into what you need: by hand, or by describing it to an AI assistant "
            "started in that folder.\n\nIt is in the Plugins menu under User, and "
            "a tab's + pins it.  Help > Plugin documentation, \"Your own plugins\", "
            "says more.")
        self.show_user_plugins()

    def open_preferences(self, page: Optional[str] = None) -> None:
        """Preferences, opened on ``page`` (a tab's title) when given."""
        dialog = PreferencesDialog(self.workspace, self)
        if isinstance(page, str):          # the menu's action passes its checked state
            dialog.show_page(page)
        dialog.exec()

    # ---------------------------------------------------------- workspace
    def plugin_state(self) -> dict:
        """What goes into a localization file's `gui` group: the GUI as a
        file would have it, without where the windows were -- that belongs
        to this screen, not to the data."""
        state = self.collect_workspace().to_dict()
        state.pop("windows", None)
        return state

    def restore_state_from_file(self, path=None) -> Optional[list]:
        """Take the tabs and their parameters from a file that carries them;
        ``path`` None asks for it.  The plugins it names that are not
        installed here, or None if nothing was restored.

        Not done automatically on open: rearranging someone's tabs because they
        looked at a colleague's dataset would be a surprise.  What is restored
        has no file of its own, so *Workspace > Save* asks where to put it.
        """
        from ..io.hdf5 import load_gui_state
        asked = path is None
        if asked:
            start = str(self.session.path) if self.session.path else folders.start()
            path, _ = QFileDialog.getOpenFileName(self, "Workspace from data file",
                                                  start, name_filter())
            if not path:
                return None
        state = load_gui_state(path)
        if not state:
            if not asked:                  # the assistant's call: an answer, no box
                raise ValueError(f"{Path(path).name} carries no workspace")
            QMessageBox.information(self, "Workspace from data file",
                                    "that file carries no workspace")
            return None
        missing = self.apply_workspace_state(state, f"from {Path(path).name}")
        if missing and asked:
            QMessageBox.information(
                self, "Workspace from data file",
                "restored, without plugins that are not installed here:\n"
                + "\n".join(sorted(set(missing))))
        return missing

    def apply_workspace_state(self, state: dict, label: str) -> list:
        """The tabs and values of a file's `gui` group in place of these;
        the plugins it names that are not installed here."""
        self._close_tab_windows()        # the old workspace's
        self.workspace = Workspace.from_dict(state)
        missing = self.workspace.prune(list(plugins.refs()))
        self.build_tabs()
        self.session.apply_default_filters(self.workspace.filters)
        self._update_title(label)
        return list(missing or [])

    # ------------------------------------------------ restoring a session
    def open_and_restore(self, path=None) -> None:
        """*File > Restore saved session* for a file not open: open it in place of
        what is open, and once it is read, bring back its session
        (`gui.restore`)."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Restore saved session",
                                                  folders.start(), name_filter())
            if not path:
                return
        self._restore_pending = Path(path)
        self.load_paths([str(path)], append=False)

    def restore_session(self, path=None) -> None:
        """*File > Restore saved session...*: a smappy HDF5 file's session.

        The dialog starts on the open file: chosen as it is, its session goes
        back onto the table already here (`restore_open_file`, nothing read
        again); another file is opened in place of what is open first
        (`open_and_restore`).  One entry for both, so nobody has to know
        which of two to pick before the dialog shows the file.
        """
        if path is None:
            here = self.session.path
            start = (str(here) if here and Path(here).suffix.lower() in (".h5", ".hdf5")
                     else folders.start())
            path, _ = QFileDialog.getOpenFileName(self, "Restore saved session",
                                                  start, "smappy HDF5 (*.h5 *.hdf5)")
            if not path:
                return
        here = self.session.path
        if here is not None and _same_file(path, here):
            self.restore_open_file()
        else:
            self.open_and_restore(path)

    def restore_open_file(self) -> None:
        """The open file's saved session, onto its table."""
        path = self.session.path
        if not path or Path(path).suffix.lower() not in (".h5", ".hdf5"):
            QMessageBox.information(self, "Restore saved session",
                                    "the open file is not a smappy HDF5 file: "
                                    "only those carry a session")
            return
        self.restore_from(Path(path))

    def restore_from(self, path: Path) -> None:
        """Bring back the session ``path`` was saved with; the table it
        applies to must be that file's, already open."""
        from ..io.hdf5 import load_gui_state, load_session_block
        state, block = load_gui_state(path), load_session_block(path)
        if not state and not block:
            QMessageBox.information(self, "Restore saved session",
                                    f"{path.name} was saved without its session")
            return
        missing = restore_module.restore(self, path, state, block)
        self.statusBar().showMessage(
            f"restored the session of {path.name}"
            + ("" if block else " (its tabs: the file is older than the rest)"), 8000)
        if missing:
            QMessageBox.information(
                self, "Restore saved session",
                "restored, without plugins that are not installed here:\n"
                + "\n".join(sorted(set(missing))))

    def _restore_if_pending(self) -> None:
        """After the loads of `open_and_restore`: the restore, if the file
        that was asked for is the one open (it may have failed to load)."""
        path, self._restore_pending = self._restore_pending, None
        if path is None:
            return
        try:
            if self.session.path and Path(self.session.path).resolve() == path.resolve():
                self.restore_from(path)
        except Exception as e:            # the file is open; the rest is a convenience
            traceback.print_exc()
            QMessageBox.warning(self, "Restore saved session",
                                f"the file is open, its session could not be restored:\n{e}")

    def collect_workspace(self) -> Workspace:
        """The workspace as it stands: values, order, and which section is open.

        Not which tab is in front, nor where the window is: a GUI starts on
        File, and the geometry belongs to the screen, not to the GUI.
        """
        opened = {}
        for tab, widget in zip(self.workspace.tabs, self._tab_widgets()):
            if isinstance(widget, PluginTab):
                widget.save_values()
                which = widget.open_instance()
                if which:
                    opened[tab.name] = which
        self.workspace.layout = {"open": opened}
        # the filters as they stand (`Session.carried_bounds`), so a GUI
        # opens the next file filtered as this one is
        self.workspace.filters = {f: list(b) for f, b in
                                  self.session.carried_bounds().items()}
        return self.workspace

    def _update_title(self, name: Optional[str] = None) -> None:
        """Say whose workspace this is, so nobody saves over somebody else's --
        and, once named, which session this is (`identity`)."""
        if name is not None:
            self._gui_name = name
        gui = getattr(self, "_gui_name", None) or \
            workspace_module.display_name(self.workspace.path)
        app = f"{identity.unsaved(self.session)}SMAPpy"
        if self.session.name or self.session.colour:
            text = identity.title(self.session, app)
            self.setWindowTitle(f"{text} (workspace: {gui})")
        else:
            self.setWindowTitle(f"{app} \u2014 {gui}")
        colour = identity.colour_hex(self.session)
        # a stripe as well as the circle: seen from across the room, and on a
        # title font that draws the circle in black
        self.statusBar().setStyleSheet(
            f"QStatusBar {{ border-top: 4px solid {colour}; }}" if colour else "")

    # ------------------------------------------------ settings, copied
    # What is in front is what is copied, and nothing else: copying a
    # fitter's settings must not also change the other window's picture.
    # The system clipboard is shared between instances, which is the point:
    # many datasets, each in a window of its own, set up once.
    def _settings_in_front(self, front: Optional[QWidget] = None):
        """What *Copy settings* takes: ``("layers",)`` for the Render tab or
        the picture, ``("plugin", path, panel, instance, where)`` for an open
        section or a plugin's window, else None.  ``front`` is the window
        meant, when it is known better than by which one is active."""
        from .plugin_panel import PluginPanel
        active = front if front is not None else QApplication.activeWindow()
        tabs = list(zip(self.workspace.tabs, self._tab_widgets()))
        index = self.tabs.currentIndex()
        if isinstance(active, TabWindow) and active.page in self._tab_pages:
            # a detached tab: what is in front of it, as of the strip's
            index, active = self._tab_pages.index(active.page), None
        if active is not None and active is not self:
            if active is self.render_window or active is self.view3d_window:
                return ("layers",)
            for path, window in self._plugin_windows.items():
                if window is active and isinstance(window.panel, PluginPanel):
                    return ("plugin", path, window.panel, None, "its window")
            # a section detached into a window of its own
            for tab, widget in tabs:
                if not isinstance(widget, PluginTab):
                    continue
                for instance in widget.tab.instances:
                    slot = widget.slots.get(instance.id)
                    if slot is not None and isinstance(slot.panel, PluginPanel) \
                            and slot.window() is active:
                        return ("plugin", instance.plugin, slot.panel, instance,
                                f"the {tab.name} tab")
            return None
        if not 0 <= index < len(tabs):
            return None
        tab, widget = tabs[index]
        if isinstance(widget, RenderTab):
            return ("layers",)
        if isinstance(widget, PluginTab):
            opened = widget.open_instance()
            for instance in widget.tab.instances:
                slot = widget.slots.get(instance.id)
                if instance.id == opened and slot is not None \
                        and isinstance(slot.panel, PluginPanel):
                    return ("plugin", instance.plugin, slot.panel, instance,
                            f"the {tab.name} tab")
        return None

    def _source_of_panel(self, panel):
        """Where ``panel`` is, as `_settings_in_front` says it, or None."""
        for path, window in self._plugin_windows.items():
            if window.panel is panel:
                return ("plugin", path, panel, None, "its window")
        for tab, widget in zip(self.workspace.tabs, self._tab_widgets()):
            if isinstance(widget, PluginTab):
                for instance in widget.tab.instances:
                    slot = widget.slots.get(instance.id)
                    if slot is not None and slot.panel is panel:
                        return ("plugin", instance.plugin, panel, instance,
                                f"the {tab.name} tab")
        return None

    def copy_panel_settings(self, panel) -> Optional[str]:
        """A plugin's own right-click menu: its settings on the clipboard,
        whatever is in front."""
        source = self._source_of_panel(panel)
        return None if source is None else self._copy_source(source)

    def copy_layer_settings(self) -> str:
        """The Render tab's right-click menu: the layers on the clipboard."""
        return self._copy_source(("layers",))

    def _clipboard_layers(self) -> Optional[Dict]:
        from .. import handoff
        settings = handoff.parse_view_settings(QApplication.clipboard().text())
        if settings is None or not isinstance(settings.get("layers"), list):
            return None
        return settings

    def cannot_paste_layers(self) -> Optional[str]:
        """Why the Render tab's *Paste settings* is greyed, or None."""
        if self._clipboard_layers() is None:
            return ("the clipboard holds no layers: Copy settings with the "
                    "Render tab in front first")
        return None

    def paste_layers(self) -> Optional[str]:
        """The Render tab's *Paste settings*: the clipboard's layers alone."""
        from .. import handoff
        settings = self._clipboard_layers()
        if settings is None:
            return None
        handoff.apply_view_settings(self.session, settings)
        n = len(settings["layers"])
        said = f"pasted: {n} layer{'s' if n != 1 else ''} and the merging of blinks"
        self.statusBar().showMessage(said, 10000)
        return said

    def _clipboard_values(self, path: str) -> Optional[Dict]:
        from .. import handoff
        settings = handoff.parse_view_settings(QApplication.clipboard().text())
        for entry in (settings or {}).get("plugins") or []:
            if entry.get("plugin") == path:
                return entry.get("values") or {}
        return None

    def cannot_paste_into(self, panel) -> Optional[str]:
        """Why a plugin's own *Paste settings* is greyed, or None."""
        source = self._source_of_panel(panel)
        if source is None:
            return "this panel is not one of this window's"
        if self._clipboard_values(source[1]) is None:
            return (f"the clipboard holds no settings of {self._plugin_title(source[1])}: "
                    "Copy settings in its menu or with it in front first")
        return None

    def paste_into_panel(self, panel) -> Optional[str]:
        """A plugin's own *Paste settings*: the clipboard's settings of that
        plugin into this panel only -- two instances of one plugin are set
        apart this way, where the Edit menu's paste reaches every place."""
        source = self._source_of_panel(panel)
        values = None if source is None else self._clipboard_values(source[1])
        if values is None:
            return None
        _, path, panel, instance, where = source
        panel.form.restore(values)
        panel.refresh_derived()
        if instance is not None:
            instance.values = panel.form.values()
        said = f"pasted: {self._plugin_title(path)} into {where}"
        self.statusBar().showMessage(said, 10000)
        return said

    def add_panel_to_batch(self, panel) -> Optional[str]:
        """A plugin's own menu, *Add to batch*: the plugin with its settings as they stand, as a step
        at the end of the batch window's chain, opened; a chain's steps, as its panel shows them."""
        from .batch_window import plugin_step
        from .chain_panel import ChainPanel
        source = self._source_of_panel(panel)
        if source is None:
            return None
        _, path, panel, instance, _ = source
        holder = panel.parentWidget()
        while holder is not None and not isinstance(holder, ChainPanel):
            holder = holder.parentWidget()
        if instance is not None and instance.chain and holder is not None:
            steps = holder.current_spec().steps
        else:
            steps = [plugin_step(path, panel.form.values())]
        self.open_batch()
        self.batch_window.add_steps(steps)
        said = f"added to the batch: {self._plugin_title(path)}"
        self.statusBar().showMessage(said, 10000)
        return said

    def _plugin_title(self, path: str) -> str:
        ref = plugins.refs().get(path)
        return ref.name if ref is not None else path.rsplit("/", 1)[-1]

    def copy_settings(self, front: Optional[QWidget] = None) -> str:
        """*Edit > Copy settings*: the settings of what is in front, as text
        on the clipboard -- the layers with the Render tab in front, else
        the open section's plugin or the plugin window's.  What was copied,
        said in the status line and returned; ValueError when nothing is."""
        from .. import handoff
        source = self._settings_in_front(front)
        if source is None:
            raise ValueError("nothing to copy: bring the Render tab, a plugin's "
                             "open section or a plugin's window to the front")
        return self._copy_source(source)

    def _copy_source(self, source) -> str:
        from .. import handoff
        if source[0] == "layers":
            settings = handoff.view_settings(self.session)
            n = len(settings["layers"])
            said = f"copied: {n} layer{'s' if n != 1 else ''} and the merging of blinks"
        else:
            _, path, panel, instance, where = source
            values = panel.form.values()
            settings = handoff.plugin_settings(
                [(path, values, instance.id if instance is not None else "")])
            said = f"copied: {self._plugin_title(path)}, from {where}"
        QApplication.clipboard().setText(handoff.settings_text(settings))
        self.statusBar().showMessage(said, 10000)
        return said

    def paste_settings(self, text: Optional[str] = None) -> str:
        """*Edit > Paste settings*: what the clipboard (or ``text``) holds,
        put where it belongs whatever is in front -- the layers onto the
        session, a plugin's settings into its pinned section and its open
        window.  What was pasted, said and returned; ValueError when the
        text holds no settings or nothing here takes them."""
        from .. import handoff
        if text is None:
            text = QApplication.clipboard().text()
        settings = handoff.parse_view_settings(text)
        if settings is None:
            raise ValueError("the clipboard holds no settings: Edit > Copy "
                             "settings in a window first")
        said, missing = [], []
        if isinstance(settings.get("layers"), list):
            handoff.apply_view_settings(self.session, settings)
            n = len(settings["layers"])
            said.append(f"{n} layer{'s' if n != 1 else ''} and the merging of blinks")
        for entry in settings.get("plugins") or []:
            path, values = entry.get("plugin", ""), entry.get("values") or {}
            places = self._paste_plugin(path, entry.get("id", ""), values)
            name = self._plugin_title(path)
            if places:
                said.append(f"{name} into {' and '.join(places)}")
            else:
                missing.append(name)
        if not said:
            names = ", ".join(missing)
            raise ValueError(f"pasted nothing: {names} is pinned to no tab here and "
                             f"has no window open -- pin it with a tab's + or open it "
                             f"from the Plugins menu, then paste again")
        line = "pasted: " + "; ".join(said)
        if missing:
            line += f" -- not {', '.join(missing)}: pinned to no tab and no window open"
        self.statusBar().showMessage(line, 10000)
        return line

    def _paste_plugin(self, path: str, ident: str, values: Dict) -> List[str]:
        """``values`` into the pinned instance of ``path`` -- the same one
        (``ident``), else the open section, else the first -- and into its
        window if one is open.  Where they went."""
        from .plugin_panel import PluginPanel
        places = []
        candidates = []                    # (tab, widget, instance)
        for tab, widget in zip(self.workspace.tabs, self._tab_widgets()):
            if isinstance(widget, PluginTab):
                candidates += [(tab, widget, i) for i in widget.tab.instances
                               if i.plugin == path and not i.chain]
        chosen = next((c for c in candidates if ident and c[2].id == ident), None) \
            or next((c for c in candidates if c[1].open_instance() == c[2].id), None) \
            or (candidates[0] if candidates else None)
        if chosen is not None:
            tab, widget, instance = chosen
            slot = widget.slots.get(instance.id)
            if slot is not None and isinstance(slot.panel, PluginPanel):
                slot.panel.form.restore(values)
                slot.panel.refresh_derived()
                instance.values = slot.values()
            else:                          # never opened: used when it is
                instance.values = {**instance.values, **values}
            places.append(f"the {tab.name} tab")
        window = self._plugin_windows.get(path)
        if window is not None and window.isVisible() \
                and isinstance(window.panel, PluginPanel):
            window.panel.form.restore(values)
            window.panel.refresh_derived()
            places.append("its window")
        return places

    # On Windows and Linux only this window has the menu bar, and a click on
    # it makes this window the active one: chosen from the menu, Copy settings
    # would always mean this window's tab.  The same press activates the
    # window and opens the menu, milliseconds apart, so the window that was
    # in front until just before the menu opened is the one meant; from the
    # keyboard this window was active already and nothing is read into it.
    MENU_CLICK_S = 0.5           # activated this long before the menu opened

    def _note_front(self, widget: QWidget) -> None:
        """A real window came to the front (`_on_focus_window`)."""
        if widget is not self._front_now:
            self._front_before, self._front_now = self._front_now, widget
            self._front_since = time.monotonic()

    def _edit_menu_shown(self) -> None:
        self._menu_front = None
        before = self._front_before
        if self._front_now is self and before is not None \
                and time.monotonic() - self._front_since < self.MENU_CLICK_S:
            try:
                if before.isVisible():
                    self._menu_front = before
            except RuntimeError:                  # closed and deleted since
                pass

    def _edit_menu_hidden(self) -> None:
        self._menu_hidden_at = time.monotonic()

    def _front_from_menu(self) -> Optional[QWidget]:
        """The window the Edit menu was opened over, if Copy settings comes
        from that menu -- an action is triggered just after its menu hides;
        a shortcut pressed later must not find it."""
        front, self._menu_front = self._menu_front, None
        if front is None or self.edit_menu.isVisible() \
                or time.monotonic() - self._menu_hidden_at > 1.0:
            return None
        return front

    def _copy_settings_asked(self, front: Optional[QWidget] = None) -> None:
        try:
            self.copy_settings(front if front is not None else self._front_from_menu())
        except ValueError as e:
            self.statusBar().showMessage(str(e), 10000)

    def _paste_settings_asked(self) -> None:
        try:
            self.paste_settings()
        except ValueError as e:
            QMessageBox.information(self, "Paste settings", str(e))
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Paste settings",
                                f"the settings could not be applied:\n{e}")

    # ------------------------------------------------- a new instance
    def open_in_new_window(self, start: bool = True, run=None) -> Optional[object]:
        """Hand the session as it is now to a new instance (`smappy.handoff`).

        The copy is named and coloured as one -- and this session gets a
        colour too if it has none, so the two can be told apart at a glance.
        ``start=False`` makes the offer without starting the program, for a
        test to take.  ``run`` is ``(plugin, settings)`` for the new instance
        to run once it has the session (`PluginPanel`, during a live fit).
        Returns the offer, or None if there was nothing to hand.
        """
        from .. import handoff
        if not len(self.session.locs):
            QMessageBox.information(self, "Open in a new window",
                                    "there are no localizations to hand on")
            return None
        if not self.session.colour:
            self.session.rename(self.session.name, colour="blue")
        name, colour = handoff.snapshot_identity(self.session)
        view = self.render_window.view.view.viewRange()
        try:
            offer = handoff.offer(self.session, name=name, colour=colour,
                                  gui_state=self.plugin_state(), view=view,
                                  run=run)
        except Exception as e:
            QMessageBox.warning(self, "Open in a new window",
                                f"the session could not be handed on:\n{e}")
            return None
        self._offers.append(offer)
        self._offer_timer.start()
        if start:
            try:
                handoff.launch(offer.path)
            except OSError as e:
                offer.release()
                self._offers.remove(offer)
                QMessageBox.warning(self, "Open in a new window",
                                    f"the new window could not be started:\n{e}")
                return None
            self.statusBar().showMessage(f"opening {name} in a new window...", 8000)
        return offer

    def _check_offers(self) -> None:
        """Free each handed-over block once it is taken, or has waited too long."""
        try:
            for offer in list(self._offers):
                if offer.taken or offer.expired:
                    if not offer.taken:
                        self.statusBar().showMessage(
                            "the new window did not start; nothing was handed on", 8000)
                    offer.release()
                    self._offers.remove(offer)
            if not self._offers:
                self._offer_timer.stop()
        except Exception:                    # a timer slot must never raise
            traceback.print_exc()

    def release_offers(self) -> None:
        for offer in self._offers:
            offer.release()
        self._offers.clear()

    def take_handoff(self, path: str) -> None:
        """Open a session another instance handed over: what *Open in a new
        window* there starts this one with."""
        self._set_loading(True)
        self._loading_name = "the handed-over session"
        self._task = HandoffTask(str(path), self.session.group_settings, self)
        self._task.progress.connect(self._loading_progress)
        self._task.loaded.connect(self._took_handoff)
        self._task.failed.connect(self._load_failed)
        self._task.finished.connect(self._task_finished)
        self._elapsed.restart()
        self._loading_progress("taking over")
        self._task.start()

    def _took_handoff(self, locs, state, grouped) -> None:
        from .. import handoff
        handoff.apply_state(self.session, locs, state, grouped)
        gui = state.get("gui_state")
        if gui:
            self._close_tab_windows()        # the old workspace's
            self.workspace = Workspace.from_dict(gui)
            self.workspace.prune(list(plugins.refs()))
            # for files to come: the layers came over as they were
            self.session.default_filters = self.workspace.filters
            self.build_tabs()
            self._update_title("handed over")
        view = state.get("view")
        if view:
            from PySide6.QtCore import QRectF
            (x0, x1), (y0, y1) = view
            self.render_window.view.view.setRange(QRectF(x0, y0, x1 - x0, y1 - y0),
                                                  padding=0)
            self.render_window.view.schedule()
        else:
            self.render_window.view.reset()
        run = state.get("run")
        if run:
            # after the event loop has shown the session: the run's preflight
            # may ask something, and should ask it over the right picture
            QTimer.singleShot(0, lambda: self._run_handed_over(run))

    def _run_handed_over(self, run: dict) -> None:
        """Run what the other instance could not apply during its live fit."""
        try:
            from .. import plugins as registry
            window = self.open_plugin_window(run["plugin"])
            if window is None:
                return
            cls = registry.get(run["plugin"])
            window.panel.form.set(registry.settings_from(cls.Settings,
                                                         run.get("values") or {}))
            window.panel.start_run()
        except Exception:                    # a singleShot callable must not raise
            traceback.print_exc()

    def edit_file_properties(self) -> None:
        """The open files' frame times and methods (`dialogs.FilePropertiesDialog`)."""
        from .dialogs import FilePropertiesDialog
        if not self.session.files:
            QMessageBox.information(self, "File properties", "no file is open")
            return
        dialog = FilePropertiesDialog(self.session, self)
        if dialog.exec():
            dialog.apply()

    def rename_session(self) -> None:
        """Ask for the session's name and colour (`identity.NameDialog`)."""
        answer = identity.NameDialog.ask(self, self.session)
        if answer is not None:
            self.session.rename(*answer)

    def save_gui_to(self, path) -> Path:
        """Write the GUI to ``path``, make it the loaded one and the next start.

        The windows' places go with it: the one time they are kept.
        """
        workspace = self.collect_workspace()
        workspace.windows = self.window_geometries()
        written = workspace.save(path)
        workspace_module.remember(written)
        self._update_title()
        return written

    def save_gui(self) -> None:
        """Overwrite the loaded GUI file; with none loaded, ask for one.

        The shipped default is never written into: it lives in the package,
        which may be read-only and is the same for everybody.
        """
        if self.workspace.path is None:
            self.save_gui_as()
            return
        self._write_gui(self.workspace.path)

    def save_gui_as(self) -> None:
        start = self.workspace.path or (workspace_module.guis_dir()
                                        / f"my{workspace_module.GUI_SUFFIX}")
        start.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save workspace", str(start),
                                              "Workspace (*.yaml)")
        if path:
            self._write_gui(path)

    def _write_gui(self, path) -> None:
        try:
            self.save_gui_to(path)
        except OSError as e:
            QMessageBox.warning(self, "Save workspace", f"could not write {path}:\n{e}")

    def load_gui(self) -> None:
        start = self.workspace.path.parent if self.workspace.path else \
            workspace_module.guis_dir()
        path, _ = QFileDialog.getOpenFileName(self, "Open workspace", str(start),
                                              "Workspace (*.yaml)")
        if path:
            self.load_gui_from(path)

    def load_gui_from(self, path) -> None:
        """Replace the tabs and values with those of a GUI file.

        A file that does not read gives the shipped default, and is not
        remembered, so the next start is not a broken one.
        """
        self._close_tab_windows()        # the old workspace's
        self.workspace = workspace_module.load(path)
        missing = self.workspace.prune(list(plugins.refs()))
        self.tabs.clear()               # start on File, not on the tab one was on
        self.build_tabs()
        self.session.apply_default_filters(self.workspace.filters)
        workspace_module.remember(self.workspace.path)
        self._update_title()
        self.apply_windows()
        if path and self.workspace.path is None:
            QMessageBox.information(self, "Open workspace",
                                    f"{path} is not a workspace file; the default is loaded")
        elif missing:
            QMessageBox.information(
                self, "Open workspace",
                "loaded, without plugins that are not installed here:\n"
                + "\n".join(sorted(set(missing))))

    def _fill_recent_files(self) -> None:
        """The localization files last opened or saved, newest first; one
        opens as File > Open does, asking to replace or add when a table is
        open."""
        menu = self.recent_files_menu
        menu.clear()
        paths = config.recent_files()
        names = [p.name for p in paths]
        for path, name in zip(paths, names):
            if names.count(name) > 1:          # two "locs.h5" in different runs
                name = f"{name} ({path.parent.name})"
            action = menu.addAction(name)
            action.setToolTip(str(path))
            action.triggered.connect(lambda _=False, p=path: self.open_dropped([str(p)]))
        if not paths:
            menu.addAction("(none yet)").setEnabled(False)
            return
        menu.addSeparator()
        # a lambda: `triggered` hands on `checked`, which forget would refuse
        menu.addAction("Clear the list").triggered.connect(
            lambda _=False: config.forget_recent_files())

    def _fill_recent_guis(self) -> None:
        """The workspaces last saved or loaded, newest first, one click each."""
        menu = self.recent_gui_menu
        menu.clear()
        paths = workspace_module.recent()
        names = [workspace_module.display_name(p) for p in paths]
        for path, name in zip(paths, names):
            if names.count(name) > 1:          # two "my" in different folders
                name = f"{name} ({path.parent.name})"
            action = menu.addAction(name)
            action.setToolTip(str(path))
            action.triggered.connect(lambda _=False, p=path: self.load_gui_from(p))
        if not paths:
            menu.addAction("(none saved yet)").setEnabled(False)

    def add_tab_set(self, name: str) -> List[str]:
        """The tab set ``name`` (`workspace.tab_sets`) beside the tabs there
        are, and shown; a tab of that name already here is shown -- as it was
        left -- instead of added twice.  The tabs added."""
        sets = workspace_module.tab_sets()
        if name not in sets:
            raise ValueError(f"no tab set {name!r}: there are {', '.join(sets)}")
        extra = workspace_module.load(sets[name])
        extra.prune(list(plugins.refs()))
        self.collect_workspace()
        added = self.workspace.add_tabs(extra)       # shows one that was hidden
        self.build_tabs()
        wanted = added[0] if added else (extra.tabs[0].name if extra.tabs else "")
        names = [t.name for t in self.workspace.tabs]
        if wanted in names:
            self.show_tab(names.index(wanted))
        return added

    def load_default_gui(self) -> None:
        """The shipped GUI, and the shipped GUI at the next start too."""
        self.load_gui_from(None)

    def _windows(self) -> Dict[str, QWidget]:
        """The windows whose places a workspace keeps, by name."""
        windows = {"control": self, "render": self.render_window}
        if self.view3d_window is not None:
            windows["3d"] = self.view3d_window
        windows.update({f"tab:{name}": w for name, w in self._tab_windows.items()})
        return windows

    def window_geometries(self) -> Dict[str, str]:
        """Where the windows are now; the 3D view only once it was opened,
        the assistant's terminal while it is open and can be asked (a Mac's
        Terminal, `launch.terminal_bounds`), as "left,top,right,bottom"."""
        from ..assistant import launch
        geometries = {name: bytes(window.saveGeometry().toBase64()).decode()
                      for name, window in self._windows().items()}
        terminal = launch.terminal_bounds()
        if terminal is not None:
            geometries["terminal"] = ",".join(str(v) for v in terminal)
        return geometries

    def apply_windows(self) -> None:
        """Put the windows where the loaded workspace had them; a workspace
        saved without them leaves them where they are.  The terminal is put
        there when it is started, and moved there if it is open now."""
        for name, window in self._windows().items():
            self._place(name, window)
        terminal = self.saved_terminal()
        if terminal is not None:
            from ..assistant import launch
            launch.set_terminal_bounds(terminal)

    def saved_terminal(self):
        """The loaded workspace's place of the assistant's terminal, (left,
        top, right, bottom), or None."""
        try:
            values = tuple(int(v) for v in self.workspace.windows.get("terminal", "").split(","))
        except ValueError:
            return None
        return values if len(values) == 4 else None

    def _place(self, name: str, window: QWidget) -> None:
        geometry = self.workspace.windows.get(name)
        if geometry:
            from PySide6.QtCore import QByteArray
            window.restoreGeometry(QByteArray.fromBase64(geometry.encode()))

    def _open_manager(self) -> None:
        if self.roi_tab is not None:
            self.roi_tab.open_manager()

    # ------------------------------------------------------------ plugins
    def _fill_plugins_menu(self) -> None:
        """The whole plugin tree as nested menus; picking one opens a window.

        Built from `PluginRef`s, as the chooser is, so opening the menu
        imports no plugin.  Rebuilt on every show rather than cached: the scan
        is cheap and a stale menu is worse than a rebuilt one.
        """
        from .. import plugins as registry

        menu = self.plugins_menu
        # clear() leaves the submenus, which the menu owns: the last show's
        # would pile up, one tree per opening
        for old in menu.findChildren(QMenu, options=Qt.FindDirectChildrenOnly):
            old.deleteLater()
        menu.clear()
        self._action(menu, "Find a plugin...", "Ctrl+Shift+P", self.choose_plugin_window)
        menu.actions()[-1].setToolTip("search every plugin by its name or a word "
                                      "from its documentation, and open it in a window")
        menu.setToolTipsVisible(True)
        # a chain over many files: beside the plugins it runs, not in a Tools
        # menu of its own that held nothing else
        self._action(menu, "Batch...", None, self.open_batch)
        # the microscope database, beside the other windows that are tools
        # rather than plugins; File held it, where it read as a file of the data
        self._action(menu, "Microscope manager...", None,
                     lambda: self.open_microscope_manager()).setToolTip(
            "the microscope entries: which devices set the pixel and the optics; "
            "EMU configurations to start them from")
        # the user's own plugins (`smappy.user_plugins`): where they are
        # written, by hand or by an assistant, and appear under User
        self._action(menu, "New plugin...", None, self.new_user_plugin)
        menu.actions()[-1].setToolTip("start a plugin of your own from an example, "
                                      "in your plugin folder")
        self._action(menu, "Show my plugin folder", None, self.show_user_plugins)
        menu.actions()[-1].setToolTip("the folder whose plugins appear under User; "
                                      "an AI assistant started there knows how to "
                                      "write one (its AGENTS.md)")
        menu.addSeparator()
        groups = {"": menu}

        def group_for(path: str):
            if path in groups:
                return groups[path]
            head, _, leaf = path.rpartition("/")
            parent = group_for(head)
            groups[path] = _add_menu(parent, leaf, parent)
            return groups[path]

        # forced: a file saved into a plugin folder since the last opening is
        # in the menu without a restart, and the scan parses, never imports
        registry.discover(force=True)
        # a plugin maintained in a package of its own and not installed
        # (`optional_plugins`) at the place it will have, to install there
        from .. import optional_plugins
        items = sorted([*registry.refs().items(),
                        *((f"{e.group}/{e.name}", e) for e in optional_plugins.missing())],
                       key=lambda item: item[0])
        for path, ref in items:
            if isinstance(ref, optional_plugins.OptionalPlugin):
                action = group_for(ref.group).addAction(f"{ref.name} (not installed)")
                action.setToolTip(f"{ref.description}; opens a window to install it")
                action.triggered.connect(lambda _=False, e=ref: self.open_optional_install(e))
                continue
            if ref.chain_only:           # done by hand elsewhere (`Plugin.chain_only`)
                continue
            action = group_for(ref.group).addAction(ref.name)
            action.setToolTip(ref.description or path)
            action.triggered.connect(lambda _=False, p=path: self.open_plugin_window(p))
        if len(groups) == 1:
            menu.addAction("no plugins found").setEnabled(False)

    def open_optional_install(self, entry):
        """The install window of an optional plugin (`gui.optional_install`),
        one per plugin: a second click brings it forward, an install in it
        still running."""
        from .optional_install import OptionalInstallWindow
        windows = getattr(self, "_install_windows", None)
        if windows is None:
            windows = self._install_windows = {}
        window = windows.get(entry.name)
        if window is None:
            window = windows[entry.name] = OptionalInstallWindow(entry, self)
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def choose_plugin_window(self) -> None:
        from .chooser import choose_plugin
        path = choose_plugin(self, title="Open a plugin")
        if path:
            self.open_plugin_window(path)

    def open_transform(self, settings=None) -> None:
        """*Transform* in its window, set to ``settings`` when given."""
        from ..plugins.transform import PATH
        window = self.open_plugin_window(PATH)
        if window is not None and settings is not None:
            window.panel.form.set(settings)

    def open_export_image(self, settings=None) -> None:
        """*Export Image* in its window, for the picture window ``settings``
        names.  Opened the first time it takes them whole; after that it
        keeps what was chosen in it -- what to save, the bars, the pixel --
        and takes only the window, and the file if it had none."""
        from ..plugins.file import IMAGE_PATH
        fresh = IMAGE_PATH not in self._plugin_windows
        window = self.open_plugin_window(IMAGE_PATH)
        if window is None or settings is None:
            return
        if not fresh:
            current = window.panel.form.value()
            current.view = settings.view
            current.path = current.path or settings.path
            settings = current
        window.panel.form.set(settings)

    def open_plugin_window(self, path: str):
        """One plugin in a window of its own, without pinning it to a tab.

        Kept, so that reopening finds the settings that were typed into it.
        """
        from .. import plugins as registry
        from .plugin_panel import PluginWindow

        window = self._plugin_windows.get(path)
        try:
            cls = registry.get(path)
        except Exception as e:
            QMessageBox.warning(self, "plugin", f"{path} could not be opened:\n{e}")
            return None
        if window is not None and type(window.panel.plugin) is not cls:
            # the file changed and was imported again (a user's plugin being
            # written): a window of the old class would run the old code
            window.close()
            window.deleteLater()
            window = None
        if window is None:
            try:
                window = PluginWindow(cls, self.session, self)
            except Exception as e:
                QMessageBox.warning(self, "plugin", f"{path} could not be opened:\n{e}")
                return None
            window_shortcuts(window)
            self._plugin_windows[path] = window
        window.show()
        window.raise_()
        return window

    def _action(self, menu, text, shortcut, slot) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # ---------------------------------------------------------------- copy
    def _on_focus_window(self, window) -> None:
        """Remember the last window that has a picture to copy, and the last
        window other than this one, for Copy window as image -- not a menu,
        a tooltip or a dialog, which take the focus on their way."""
        widget = next((w for w in QApplication.topLevelWidgets()
                       if window is not None and w.windowHandle() == window), None)
        if widget is not None and hasattr(widget, "clipboard_image"):
            self._picture_window = widget
        if widget is not None and widget is not self and widget.windowType() == Qt.Window:
            self._last_window = widget
        if widget is not None and widget.windowType() in (Qt.Window, Qt.Dialog) \
                and not isinstance(widget, QMenu):
            self._note_front(widget)

    def _copy_window(self) -> QWidget:
        """The window Copy is about: the one in front if it has a picture,
        else the last one that did, else the render window."""
        active = QApplication.activeWindow()
        if active is not None and active is not self:
            return active
        last = self._picture_window
        try:
            if last is not None and last.isVisible():
                return last
        except RuntimeError:                      # closed and deleted since
            self._picture_window = None
        return self.render_window

    def copy(self, window: Optional[QWidget] = None) -> bool:
        """Copy what is in front: selected text, else that window's picture.

        Any window can take part by having a ``clipboard_image()`` that
        returns a QImage, or None when it has nothing to show.  Any window at
        all is Copy window as image's (`copy_window_image`).  The picture
        is put on the clipboard as an image, to paste into a slide or a
        notebook; saving it at a chosen pixel size is the Save menus' job.
        Returns whether anything was copied.
        """
        if window is None:
            focus = QApplication.focusWidget()
            if _copy_selected_text(focus):
                return True
            window = self._copy_window()
        grab = getattr(window, "clipboard_image", None)
        image = grab() if grab is not None else None
        if image is None or image.isNull():
            self.statusBar().showMessage("Nothing to copy here", 3000)
            return False
        QApplication.clipboard().setImage(image)
        self.statusBar().showMessage(
            f"Copied {window.windowTitle() or 'the picture'} "
            f"({image.width()} x {image.height()} px)", 3000)
        return True

    def copy_window_image(self, window: Optional[QWidget] = None) -> bool:
        """Copy a window as a picture: the one in front, else the last one
        other than this.  What the window says (``window_image()``, else
        ``clipboard_image()``), else its figure in view drawn sharp, else the
        window as it is shown (`figures.window_image`).  Returns whether
        anything was copied."""
        from .figures import window_image
        if window is None:
            active = QApplication.activeWindow()
            window = active if active is not None and active is not self else self._last_window
            try:
                if window is None or not window.isVisible():
                    window = self.render_window
            except RuntimeError:                  # closed and deleted since
                window = self.render_window
        own = getattr(window, "window_image", None) or getattr(window, "clipboard_image", None)
        image = own() if own is not None else None
        if image is None or image.isNull():
            image = window_image(window)
        if image is None or image.isNull():
            return False
        QApplication.clipboard().setImage(image)
        self.statusBar().showMessage(
            f"Copied {window.windowTitle() or 'the window'} "
            f"({image.width()} x {image.height()} px)", 3000)
        return True

    def _refresh_undo(self) -> None:
        """The menu says what it would undo, and lists the steps behind it.

        Word's arrangement: one entry for the last step, and a submenu where
        picking the n-th undoes n steps at once.  A plain menu cannot
        highlight the run above the cursor the way Word's dropdown does, so
        the labels carry the count instead.
        """
        loading = self._loading
        for action, menu, steps, verb, go in (
                (self.undo_action, self.undo_menu, self.session.undo_entries(),
                 "Undo", self.session.undo),
                (self.redo_action, self.redo_menu, self.session.redo_entries(),
                 "Redo", self.session.redo)):
            ready = bool(steps) and not loading
            action.setText(f"{verb} {steps[0].label}" if steps else verb)
            action.setToolTip(steps[0].text if steps else "")
            action.setEnabled(ready)
            menu.clear()
            menu.setToolTipsVisible(True)     # the plugin's own line, on hover
            menu.setEnabled(ready)
            for n, edit in enumerate(steps, start=1):
                entry = menu.addAction(edit.label if n == 1
                                       else f"{edit.label}  ({n})")
                entry.setToolTip(edit.text)
                # the count is bound here, as a default argument: a lambda
                # closing over the loop variable would undo the whole list
                # whichever entry was picked
                entry.triggered.connect(lambda checked=False, count=n, run=go: run(count))

    def open_view_path(self, path) -> None:
        """The Render tab in front, its player open on ``path``."""
        for index, widget in enumerate(self._tab_widgets()):
            if isinstance(widget, RenderTab):
                self.show_tab(index)
                widget.show_view_path(path)
                self.show()
                self.raise_()
                return

    def open_player(self, settings=None) -> None:
        """The Render tab in front, its player playing *Save stack*'s
        ``settings`` (`ScanPlayer.take_stack`)."""
        for index, widget in enumerate(self._tab_widgets()):
            if isinstance(widget, RenderTab):
                self.show_tab(index)
                widget.show_stack(settings)
                self.show()
                self.raise_()
                return

    def open_save_stack(self, settings=None) -> None:
        """*Save stack* in its window, set to ``settings`` when given: the
        player's *Save as stack...* (`plugins.file.stack_settings_for_scan`)."""
        from ..plugins.file import STACK_PATH
        window = self.open_plugin_window(STACK_PATH)
        if window is not None and settings is not None:
            window.panel.form.set(settings)

    def draw_line(self) -> None:
        """Start drawing a line ROI on the picture, which comes to the front."""
        self.render_window.show()
        self.render_window.raise_()
        self.render_window.activateWindow()
        self.render_window.view.start_drawing("line")

    def open_bead_selector(self, settings=None, plugin=None, reply=None) -> None:
        """The bead window (`gui.bead_window`) for ``plugin`` with ``settings``;
        one, reused, so that it opens where it was left."""
        if plugin is None or settings is None:
            return
        from .bead_window import BeadWindow
        window = getattr(self, "bead_window", None)
        if window is None:
            self.bead_window = window = BeadWindow(
                self.session, plugin, settings, reply,
                centre=self.render_window.view.center_on, parent=self)
            window.setWindowFlag(Qt.Window, True)
        else:
            window.open_for(plugin, settings, reply)
        window.show()
        window.raise_()

    def open_psf_calibration(self) -> None:
        """The PSF calibration window, made once and opened as it was left; what it saves goes to the
        fitter it belongs to."""
        from ..calibrate.psf_window import PSFCalibrationWindow
        if self.psf_calibration_window is None:
            self.psf_calibration_window = PSFCalibrationWindow(parent=self)
            self.psf_calibration_window.calibrated.connect(self.use_calibration)
            self.psf_calibration_window.open_manager = self.open_microscope_manager
        self.psf_calibration_window.show()
        self.psf_calibration_window.raise_()

    def open_scanned_beam(self, settings=None) -> None:
        """The scanned beam calibration window, made once and opened as it was left; the plugin's settings,
        when its button opened it, into its form and its scan into the list."""
        from ..calibrate.scanned_window import ScannedBeamWindow
        if self.scanned_beam_window is None:
            self.scanned_beam_window = ScannedBeamWindow(settings, parent=self)
        elif settings is not None:
            self.scanned_beam_window.take_settings(settings)
        self.scanned_beam_window.show()
        self.scanned_beam_window.raise_()

    def open_decode_training(self, settings=None, set_values=None) -> None:
        """The DECODE training window, made once and opened as it was left; a model it is asked to use
        goes to the fitter or workflow that last opened it (``set_values``), else to a pinned fitter of its
        kind (`use_decode_model`)."""
        from .train_window import TrainWindow
        if set_values is not None:
            self._training_asker = (settings, set_values)
        if self.decode_training_window is None:
            self.decode_training_window = TrainWindow(
                settings, parent=self, open_hosts=lambda: self.open_preferences("Training hosts"))
            self.decode_training_window.model_chosen.connect(self.use_decode_model)
        elif settings is not None:
            self.decode_training_window.take_fitter(settings)
        self.decode_training_window.show()
        self.decode_training_window.raise_()

    def open_decode_model(self, settings=None) -> None:
        """*Model info...*: the DECODE fitter's model as its file describes it -- what it was
        trained on and for, how far, how well -- with how the data's conditions differ first."""
        from html import escape

        from PySide6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout

        from ..plugins import fit_decode
        path = getattr(getattr(settings, "model", None), "path", "")
        try:
            meta = fit_decode.read_model(path)
        except ValueError as error:
            QMessageBox.information(self, "Model info", str(error))
            return
        data = fit_decode.DecodeFit().data_conditions(settings) if settings is not None else None
        rows = fit_decode.model_summary(meta, data)
        cells = "".join(
            f"<tr><td style='padding-right:12px'><b>{escape(k)}</b></td><td"
            + (" style='color:#e0453a'" if k == "differs from the data" else "") + f">{escape(str(v))}</td></tr>"
            for k, v in rows)
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        dialog.setWindowTitle(f"Model info: {Path(path).name}")
        text = QTextBrowser()
        text.setHtml(f"<p>{escape(path)}</p><table>{cells}</table>")
        QVBoxLayout(dialog).addWidget(text)
        dialog.resize(620, 460)
        dialog.show()

    def use_decode_model(self, path: str) -> None:
        """Put a trained model into the fitter that asked for it, as `use_calibration` puts a calibration into
        Spline 3D: a tracking model (trained with *molecules move*) into *Fit moving spots (network)* -- the
        second colour's when its job is a split camera's other half (`train_window.write_jobs`) -- or a
        workflow's step of it, any other into the DECODE fitter."""
        from ..plugins.fit_tracks_net import tracking_model_problem
        tracking = tracking_model_problem(path) is None
        field = "model.path_2" if tracking and Path(path).parent.name.endswith("_other") else "model.path"
        which = "second colour's model" if field.endswith("_2") else "model"
        asked, set_values = getattr(self, "_training_asker", None) or (None, None)
        if set_values is not None and hasattr(getattr(asked, "tracks", None), "still_memory") == tracking:
            try:
                set_values({field: str(path)})
                self.statusBar().showMessage(f"{Path(path).name} is now the {which} of the fitter that asked "
                                             "for it", 8000)
                return
            except RuntimeError:          # that panel is gone (its tab closed, its chain rebuilt)
                self._training_asker = None
        if tracking:
            self._use_model_in("Localize/Track fit network", field, path, "Fit moving spots (network)", which)
        else:
            self._use_model_in("Localize/DECODE", field, path, "DECODE fitter", which)

    def _use_model_in(self, plugin: str, field: str, path: str, name: str, which: str) -> None:
        """The first pinned ``plugin`` gets the model at ``path`` in ``field``, its tab and section shown."""
        for index in range(self.tabs.count()):
            tab = self.tab_page(index)
            slots = getattr(tab, "slots", None)
            if not slots:
                continue
            for instance in tab.tab.instances:
                if instance.plugin != plugin:
                    continue
                panel = slots[instance.id].ensure()
                if panel is None:
                    break
                self.show_tab(index)
                tab.open_section(instance.id)
                panel.form.set_values({field: str(path)})
                self.statusBar().showMessage(f"the {name} now uses {Path(path).name} as its {which}", 8000)
                return
        self.statusBar().showMessage(f"{Path(path).name} is trained, but no {name} is pinned to a tab - "
                                     "add one with + and set its model", 12000)

    def use_calibration(self, path: str, dual: bool = False) -> None:
        """Put a fresh calibration into the fitter it belongs to.

        A dual-colour calibration is no use to the single-channel fitter, so
        which one gets it follows from the mode it was built in; an
        elliptical Gaussian's curves go to Gaussian 2D, *elliptical* ticked
        and its *after the fit* turning the widths into z.  The panel is
        built and its section opened on the way: a tab imports a plugin only
        when it is first looked at, and a calibration that lands in a plugin
        nobody has opened yet would land nowhere.
        """
        from ..astigmatic_z import is_calibration
        from ..fourpi import is_fourpi_calibration
        if is_fourpi_calibration(path):
            # a 4Pi model: its maps between the channels come with it
            wanted, values, name = ("Localize/Spline 4Pi", {
                "model.source": "file", "model.calibration": str(path), "model.registration.source": "model"},
                "Spline 4Pi fitter")
        elif is_calibration(path):
            # the elliptical Gaussian's curves: for the fit that measures the
            # widths, which turns them into z once it is done
            from ..plugins.fit import WIDE_BOX
            wanted, values, name = (ASTIGMATIC_FITTER, {
                "model.elliptical": True, "fit.roisize": WIDE_BOX, "finish.astigmatic_z": True,
                "finish.astigmatic.calibration": "file",
                "finish.astigmatic.path": str(path)}, "Gaussian 2D fitter")
        else:
            wanted = "Localize/Spline 3D 2C" if dual else "Localize/Spline 3D"
            values = {"model.source": "file", "model.start_from": "", "model.calibration": str(path)}
            name = f"{wanted.split('/')[-1]} fitter"
        for index in range(self.tabs.count()):
            tab = self.tab_page(index)
            slots = getattr(tab, "slots", None)
            if not slots:
                continue
            for instance in tab.tab.instances:
                if instance.plugin != wanted:
                    continue
                panel = slots[instance.id].ensure()
                if panel is None:
                    break
                self.show_tab(index)
                tab.open_section(instance.id)
                panel.form.set_values(values)
                self.statusBar().showMessage(f"the {name} now uses {Path(path).name}", 8000)
                return
        self.statusBar().showMessage(
            f"{Path(path).name} was saved, but no {name} is pinned to a tab - "
            "add one with + and set its calibration", 12000)

    def show_3d(self) -> None:
        if self.view3d_window is None:
            from .view3d import View3DWindow
            self.view3d_window = View3DWindow(self.session)
            window_shortcuts(self.view3d_window)
            QApplication.instance().aboutToQuit.connect(self.view3d_window.view.shutdown)
            # the button follows the window, however it was closed
            self.view3d_window.shown.connect(
                self.render_window.toolbar.view3d_button.setChecked)
            self.view3d_window.toolbar.set_border(identity.colour_hex(self.session))
            # beside the 2D picture, not over it: the two are looked at together
            place_beside(self.view3d_window, self.render_window)
            self._place("3d", self.view3d_window)   # where the workspace had it
        self.view3d_window.show()
        self.view3d_window.raise_()

    def toggle_3d(self) -> None:
        """Show the 3D view, or hide it if it is showing.  Hidden, not closed
        for good: the window is kept, so the view comes back as it was left."""
        if self.view3d_window is not None and self.view3d_window.isVisible():
            self.view3d_window.close()
        else:
            self.show_3d()


    def _on_session(self, what: str) -> None:
        if what == "scan":
            # the player's step: nothing here changes, and the counts and
            # the restyled toolbars cost the player a few ms a step
            return
        if what in ("layer", "layers", "locs", "roi") and not self.render_window.isVisible():
            self.render_window.show()      # closed by accident: a change wants it back
        self._refresh_undo()
        names = self.session.file_names()
        name = (names[0] if len(names) == 1 else f"{len(names)} files") if names else "no file"
        n = len(self.session.locs)
        shown = self._shown_text()
        meta = self.session.locs.metadata
        # x_nm on a scale nobody gave: worth seeing whenever the table is
        assumed = (f"; nm on an assumed {meta.get('pixelsize_nm', 0):g} nm pixel"
                   if meta.get("pixelsize_assumed") else "")
        self.statusBar().showMessage(f"{name}: {n} localizations"
                                     + (f", {shown}" if shown else "") + assumed)
        if what in ("name", "locs", "unsaved"):
            self._update_title()
        if self.session.name or self.session.colour:
            name = self.session.display_name or name
        self.render_window.setWindowTitle(
            f"{identity.mark(self.session)} {identity.unsaved(self.session)}"
            f"SMAPpy - {name}".strip()
            + (f" - {shown}" if shown else ""))
        colour = identity.colour_hex(self.session)
        self.render_window.toolbar.set_border(colour)
        if self.view3d_window is not None:
            self.view3d_window.toolbar.set_border(colour)

    def _shown_text(self) -> str:
        """What the render window actually draws: kept by each visible layer.

        The table's length says what was fitted, not what is on screen -- the
        filter and the grouping both stand between them, and a picture that
        looks empty needs the number that explains it.  Per layer when there
        are several, since two layers over one table would otherwise count
        the same localizations twice.
        """
        layers = [l for l in self.session.layers if not l.is_image and l.visible]
        if not layers or not len(self.session.locs):
            return ""

        def one(layer) -> str:
            kept, of = len(layer.filter), len(layer.locs)
            if layer.state.waiting:
                return "merging blinks"
            text = f"{kept:,} of {of:,}" + (" blinks" if layer.grouped else "") + " shown"
            hidden = 1.0 - kept / of if of else 0.0
            # said in so many words: a bound set long ago hides data silently
            return text + (f", filters hide {hidden:.0%}" if hidden >= 0.005 else "")

        if len(layers) == 1:
            return one(layers[0])
        return "; ".join(f"{l.name}: {one(l)}" for l in layers)

    def open(self, append: Optional[bool] = None, columns: Optional[str] = None) -> None:
        """*File > Open*: localization tables, images and stacks, sorted by
        `open_dropped` as a drop is -- a table loads, an image is a layer, a
        long stack goes to a fitter.  ``append`` None asks, when a table is
        open, whether the new ones replace it or join it.

        The reading and the linking happen in a `LoadTask`, one file at a time,
        so the window stays alive and says what it is doing.  Anything that
        would change the session underneath a running task is disabled while it
        runs; everything else -- panning, the filters, the other windows --
        keeps working on the file that is already open.

        ``columns`` is how the tables are read (`import_columns`); None takes
        the File tab's *Load* line's (`columns_policy`).
        """
        paths, _ = QFileDialog.getOpenFileNames(self, "Add" if append else "Open",
                                                folders.start(), open_filter())
        if paths:
            self.open_dropped(paths, append=append, columns=columns)

    def columns_policy(self) -> str:
        """How a localization file is read (`import_columns`): the *columns*
        of the *Load* line pinned to a tab, as its form shows it now, or the
        default when none is pinned.  One setting for every way of opening --
        the line's buttons, File > Open, a drop, the command line."""
        from ..import_columns import STANDARD
        found = self._pinned("File/Load/Load")
        if found is None:
            return STANDARD
        _, tab, instance = found
        slot = tab.slots.get(instance.id)
        values = slot.values() if slot is not None else instance.values
        return str((values or {}).get("columns") or STANDARD)

    def _columns_args(self, path, policy: str) -> Optional[dict]:
        """``{"columns": ...}`` for reading ``path`` under ``policy``, asking
        in `ColumnsDialog` when the plan says to; None if that was cancelled."""
        from ..import_columns import plan
        try:
            chosen = plan(path, policy)
        except Exception as e:           # noqa: BLE001 -- the reader will say what is wrong
            print(f"columns of {Path(path).name}: {e}")
            return {}
        if not chosen.ask:
            return {"columns": chosen.columns}
        from .columns_dialog import ColumnsDialog
        dialog = ColumnsDialog(chosen.found, chosen.why, chosen.available, self)
        if dialog.exec() != QDialog.Accepted:
            return None
        return {"columns": dialog.columns()}

    def load_paths(self, paths, append: bool = False, reset_view: bool = False,
                   columns: Optional[str] = None, ask: bool = True) -> None:
        """Queue files for the loader.  ``reset_view`` frames the first one,
        which is what starting with a file on the command line wants;
        ``columns`` is how they are read, the *Load* line's if None.  Without
        ``ask`` -- the assistant, which cannot answer a dialog -- a file too
        large for its standard columns is read with them, unasked."""
        folders.remember(paths)      # however it came: dialog, drop, command line
        if paths:
            self.load_error.hide()   # the last failure is old news
        policy = columns or self.columns_policy()
        queued = 0
        for path in paths:
            loads = [{}]
            if not self._needs_parts(path):
                chosen = (self._columns_args(path, policy) if ask
                          else {"columns": "all" if policy == "all" else "standard"})
                if chosen is None:                   # cancelled: this file only
                    continue
                loads = [chosen]
            if self._needs_mapping(path):
                dialog = CsvMappingDialog(path, self)
                if dialog.exec() != QDialog.Accepted:
                    continue
                loads = [{**loads[0], **dialog.reader_args()}]
            elif self._needs_parts(path):
                loads = self._ask_parts(path)
                if loads is None:
                    continue
            config.remember_file(path)        # File > Open recent
            for args in loads:
                self._queue.append((str(path), args, append or queued > 0,
                                    reset_view and queued == 0))
                queued += 1
        self._start_next()

    @staticmethod
    def _needs_parts(path: str) -> bool:
        """A file that holds more than one thing to open: an `.msr`."""
        try:
            return "measurements" in reader_for(path).needs
        except ValueError:
            return False

    def _ask_parts(self, path):
        """Which measurements and images of an `.msr` (`MsrImportDialog`):
        the loader's arguments, one per file to open; None if cancelled.
        The images are opened once the files are."""
        from .msr_import import MsrImportDialog
        from ..io import msr
        try:
            dialog = MsrImportDialog(path, self)
        except Exception as e:                   # a damaged file is not a crash
            self._loading_name = Path(path).name
            self._load_failed(message_of(e), traceback.format_exc())
            return None
        if dialog.exec() != QDialog.Accepted:
            return None
        choice = dialog.choice()
        for im in choice["images"]:
            try:
                self._pending_images.append(msr.image(path, im))
            except Exception as e:
                self._loading_name = f"{Path(path).name}: {im.name}"
                self._load_failed(message_of(e), traceback.format_exc())
        if not choice["loads"] and self._task is None and not self._queue:
            self._open_pending_images()
        return choice["loads"]

    def _start_next(self) -> None:
        if self._task is not None:            # one at a time: each one replaces
            return                            # or appends to what the last left
        if not self._queue:
            self._set_loading(False)
            self._on_session("locs")          # back to "name: N localizations"
            self._open_pending_images()
            self._restore_if_pending()
            return
        path, args, append, reset_view = self._queue.pop(0)
        self._set_loading(True)
        self._loading_name = Path(path).name
        self._task = LoadTask(path, args, self)
        self._task.progress.connect(self._loading_progress)
        self._task.loaded.connect(
            lambda l, i, a=append, r=reset_view: self._loaded(l, i, a, r))
        self._task.failed.connect(self._load_failed)
        self._task.finished.connect(self._task_finished)
        self._elapsed.restart()
        self._loading_progress("loading")
        self._task.start()

    def _set_loading(self, on: bool) -> None:
        """While a file is being read, nothing may change the table under it."""
        self._loading = on
        for action in self._load_locked:
            action.setEnabled(False if on else True)
        from .activity import activity
        if on:
            self._ticker.start(500)
            activity().begin(("load", id(self)), "loading")
        else:
            self._ticker.stop()
            activity().end(("load", id(self)))
            self._refresh_undo()

    def _loading_progress(self, text: str) -> None:
        self._loading_stage = text
        self._tick()

    def _tick(self) -> None:
        """The stage plus a clock -- linking reports once and then runs for
        minutes, and a status bar that never changes reads as a hung window.

        The stage and the clock come first and the file name last, elided to
        whatever room is left: this window is 380 px wide, and with the name
        in front a long one filled the bar on its own, so the half that moves
        was cut off and the load looked stuck.
        """
        seconds = self._elapsed.elapsed() // 1000
        clock = f"{seconds // 60}:{seconds % 60:02d}"
        message = f"{self._loading_stage}... ({clock})"
        bar = self.statusBar()
        if self._loading_name:
            metrics = bar.fontMetrics()
            # the room the message has: the bar less the mark and the chip at
            # its right, which the bar's whole width had counted in
            width = bar.message_room() if hasattr(bar, "message_room") else bar.width() - 24
            room = width - metrics.horizontalAdvance(message + "  ")
            name = metrics.elidedText(self._loading_name, Qt.ElideMiddle, max(room, 0))
            if name:
                message = f"{message}  {name}"
        bar.showMessage(message)

    def _loaded(self, locs, info, append: bool, reset_view: bool) -> None:
        self.session.add_file(locs, info, append=append)
        if reset_view:
            self.render_window.view.reset()
        from .activity import activity
        activity().finish(f"open {self._loading_name}", "done",
                          self._elapsed.elapsed() // 1000, f"{len(locs):,} localizations")

    def _load_failed(self, message: str, details: str = "") -> None:
        """Say it under the tabs, in red, with the traceback behind
        *details…*; a modal box here held up every file queued after it."""
        print(details or message)
        name = self._loading_name
        self._load_failure = (f"could not open {name}: {message}", details or message)
        self.load_error_text.setText(self._load_failure[0])
        self.load_error_text.setToolTip(self._load_failure[0])
        self.load_error.show()
        from .activity import activity
        activity().finish(f"open {name}", "failed", self._elapsed.elapsed() // 1000,
                          message, self.show_load_error)

    def show_load_error(self) -> None:
        if self._load_failure is None:
            return
        message, details = self._load_failure
        if self._load_error_window is not None:
            self._load_error_window.close()
        self._load_error_window = details_window(self, "could not open", message,
                                                 details, self.session)

    def _task_finished(self) -> None:
        self._task = None
        self._start_next()

    def stop_loading(self) -> None:
        """Quitting with a load running.  The queue is dropped and the task is
        given a moment to end on its own; a link that is minutes from finishing
        is cut instead, which is safe here because the process is going away
        and the only file it holds is open for reading."""
        self._queue.clear()
        task, self._task = self._task, None
        if task is not None and task.isRunning():
            if not task.wait(2000):
                task.terminate()
                task.wait(2000)

    @staticmethod
    def _needs_mapping(path: str) -> bool:
        """A csv whose headers do not say where x and y are, and that no
        saved conversion knows (`io.conversions`)."""
        from ..io.conversions import conversion_for
        try:
            if "mapping" not in reader_for(path).needs:
                return False
        except ValueError:
            return False
        headers = csv_columns(Path(path))[0]
        conv = conversion_for(headers)
        guessed = set(guess_csv_mapping(headers).values()) \
            | set((conv.mapping if conv else {}).values())
        return not {"x_nm", "y_nm"} <= guessed

    # ---------------------------------------------------------------- drops
    def dragEnterEvent(self, event) -> None:
        if drops.accepts(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        _drop(event, self.open_dropped)

    def open_dropped(self, paths, append: Optional[bool] = None,
                     open_as: str = "auto", ask: bool = True,
                     columns: Optional[str] = None) -> List[str]:
        """Files dropped on either main window, sorted by `drops.kind_of`.

        Localization files go to `load_paths` together, which is *File >
        Open* with all of them chosen at once: the first replaces the table,
        the rest are added to it.  A short TIFF (`drops.MAX_IMAGE_FRAMES`
        frames or fewer) or a PNG is an image, a source for an image layer.  A
        long stack goes into a fitter's *file* (`fit_file`); only one can, so
        the first.  A TIFF whose count could mean either (`drops.ASK_FRAMES`)
        is asked about, with ``ask`` (`image_or_stack`); without it -- the
        assistant, which cannot answer a dialog -- the count decides.
        ``open_as`` says which a TIFF is and nothing is asked.  Anything else
        is refused in the status bar -- a dialog for a stray file would be out
        of proportion.  Returns what the count decided unasked, a line per file.
        """
        tables, images, stacks, refused = [], [], [], []
        decided: List[str] = []
        for path in map(Path, paths):
            chosen = open_as
            frames = drops.undecided(path) if open_as == "auto" else None
            if frames is not None and ask:
                chosen = self.image_or_stack(path, frames)
                if chosen is None:                       # cancelled: this file only
                    continue
            kind = drops.kind_of(path, chosen)
            if frames is not None and not ask:
                decided.append(f"{path.name}: {frames} frames, taken as "
                               f"{'an image' if kind == drops.IMAGE else 'raw data to fit'}")
            (tables if kind == drops.LOCS else images if kind == drops.IMAGE else
             stacks if kind == drops.STACK else refused).append(path)
        if stacks:
            self.fit_file(stacks[0])
        if tables:
            if self._loading:
                # what File > Open says by being disabled: one load at a time
                self.statusBar().showMessage(
                    f"still loading {self._loading_name}; drop "
                    f"{tables[0].name} again when it is done", 8000)
            else:
                if append is None:
                    append = self.replace_or_add(tables)
                if append is not None:
                    self.load_paths([str(p) for p in tables], append=append,
                                    columns=columns, ask=ask)
        # after the tables, which load on a thread: a table opened after the
        # image would replace the session the image was added to
        self._pending_images.extend(images)
        if not self._loading:
            self._open_pending_images()
        if refused:
            more = f" (and {len(refused) - 1} more)" if len(refused) > 1 else ""
            self.statusBar().showMessage(
                f"cannot open {refused[0].name}: not a localization file or an "
                f"image stack{more}", 8000)
        return decided

    def image_or_stack(self, path: Path, frames: int) -> Optional[str]:
        """Ask whether a TIFF of ``frames`` frames is an image to show or raw
        data to fit: "image", "stack", or None if cancelled.  The default is
        what the count alone would say (`drops.MAX_IMAGE_FRAMES`)."""
        box = QMessageBox(QMessageBox.Question, "Image or raw data?",
                          f"{path.name} has {frames} frames.", parent=self)
        box.setInformativeText(
            "An image is shown beside the localizations -- a widefield picture, "
            "a time-lapse, a z-stack.  Raw data is a movie of blinking "
            "molecules, for a fitter to localize.")
        image = box.addButton("Image", QMessageBox.AcceptRole)
        stack = box.addButton("Raw data to fit", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(image if frames <= drops.MAX_IMAGE_FRAMES else stack)
        box.exec()
        clicked = box.clickedButton()
        return "image" if clicked is image else "stack" if clicked is stack else None

    def replace_or_add(self, paths) -> Optional[bool]:
        """Whether tables opened now join the open ones (True), replace them
        (False), or are not opened (None).  Asked only when a table is open:
        with none there is nothing to choose between."""
        if not len(self.session.locs):
            return False
        box = QMessageBox(self)
        box.setWindowTitle("Open")
        what = paths[0].name if len(paths) == 1 else f"{len(paths)} files"
        box.setText(f"Replace the open localizations with {what}, or add "
                    f"{'it' if len(paths) == 1 else 'them'} as "
                    f"{'one more file' if len(paths) == 1 else 'more files'}?")
        replace = box.addButton("Replace", QMessageBox.AcceptRole)
        add = box.addButton("Add", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(replace)     # what Open did before it asked
        box.exec()
        clicked = box.clickedButton()
        return True if clicked is add else False if clicked is replace else None

    def _fitter_for_file(self):
        """``(tab index, tab, instance)`` of the fitter a dropped stack goes to.

        The fitter open on the Localize tab, if one is -- which is the one
        last used, since the open section is kept with the GUI -- else the
        Gaussian 2D fitter, on whichever tab it is pinned to.  None if
        neither is there.
        """
        tabs = [(i, w) for i, w in enumerate(self._tab_widgets())
                if isinstance(w, PluginTab)]
        # the Localize tab by its header, so a renamed one is still found
        tabs.sort(key=lambda item: item[1].tab.header != "localize")
        if tabs and tabs[0][1].tab.header == "localize":
            index, tab = tabs[0]
            opened = tab.open_instance()
            slot = tab.slots.get(opened) if opened else None
            if slot is not None and _takes_a_stack(slot.panel):
                instance = tab.tab.instances[tab.tab.index_of(opened)]
                return index, tab, instance
        for index, tab in tabs:
            for instance in tab.tab.instances:
                if instance.plugin == DROP_FITTER:
                    return index, tab, instance
        return None

    def _pinned(self, plugin: str):
        """``(tab index, tab, instance)`` of the first instance of ``plugin``
        pinned to a tab, or None."""
        for index, tab in enumerate(self._tab_widgets()):
            if isinstance(tab, PluginTab):
                for instance in tab.tab.instances:
                    if instance.plugin == plugin:
                        return index, tab, instance
        return None

    def fit_simulation(self, settings) -> bool:
        """*Simulate*'s *Fit this*: the recipe written from ``settings`` as
        they are now -- never a file an earlier run left -- and handed to a
        fitter (`fit_file`)."""
        from ..plugins.simulate import astigmatic_note, astigmatic_values, recipe_of
        from ..simulate.source import write_recipe
        try:
            path = write_recipe(settings, recipe_of(settings))
        except (OSError, ValueError) as e:
            from .activity import activity
            activity().finish("Fit this", "failed",
                              detail=f"the simulation could not be written: {e}",
                              open=lambda e=e: QMessageBox.warning(
                                  self, "Fit this", f"the simulation could not be written: {e}"))
            return False
        return self.fit_file(path, elliptical=astigmatic_note(settings),
                             after=astigmatic_values(settings))

    def fit_file(self, path, elliptical: Optional[str] = None,
                 after: Optional[dict] = None) -> bool:
        """Set a fitter's *file* to ``path`` as if it had been picked with the
        field's own button: the fitter hears of it (`react` fills the camera
        and the output, the hints follow), and nothing is fitted.

        ``elliptical`` -- astigmatic frames, simulated: Gaussian 2D with
        *elliptical* ticked, whose widths Astigmatic z turns into z, and this
        line, saying so, in the status bar; ``after``, the values of its
        *after the fit* that do it (`simulate.astigmatic_values`).

        Returns whether a fitter took it.
        """
        path = Path(path)
        found = self._fitter_for_file()
        from ..simulate.source import recipe_calibration, recipe_transform
        if recipe_transform(path) is not None:
            # a simulated split camera: the two-colour fitter, wherever it is
            found = self._pinned(TWO_COLOUR_FITTER) or found
        drawn = recipe_calibration(path)
        if drawn is not None:
            # drawn with a PSF calibration: the spline fitter of its kind,
            # which takes it -- for a split camera that replaces the above
            found = self._pinned({"dual": DUAL_SPLINE_FITTER, "fourpi": FOURPI_FITTER}
                                 .get(drawn[0], SPLINE_FITTER)) or found
        elif elliptical:
            found = self._pinned(DROP_FITTER) or found
        panel = None
        if found is not None:
            index, tab, instance = found
            panel = tab.slots[instance.id].ensure()      # imports the plugin
        if not _takes_a_stack(panel):
            self.statusBar().showMessage(
                f"{path.name} is an image stack, but no fitter is pinned to a "
                "tab - add one to the Localize tab with +", 12000)
            return False
        self.show_tab(index)
        tab.open_section(instance.id)
        field = panel.form.fields["source"].fields["path"]
        field.set(str(path))
        folders.remember(path, stack=True)
        field.changed.emit()                  # -> PluginPanel._react
        edit = getattr(field, "widget", None)
        if hasattr(edit, "setCursorPosition"):
            edit.setCursorPosition(len(edit.text()))   # show the file's name
        model = panel.form.fields.get("model")
        if elliptical and "elliptical" in getattr(model, "fields", {}):
            from ..plugins.fit import WIDE_BOX
            panel.form.set_values({"model.elliptical": True, "fit.roisize": WIDE_BOX, **(after or {})})
            panel.refresh_derived()               # the after-the-fit steps it now shows
            self.statusBar().showMessage(
                f"{instance.title(panel.plugin.name)}: file set to {path.name}, elliptical; "
                f"Run fits it -- {elliptical}", 15000)
            return True
        self.statusBar().showMessage(
            f"{instance.title(panel.plugin.name)}: file set to {path.name}; "
            "Run fits it", 8000)
        return True

    def _open_pending_images(self) -> None:
        images, self._pending_images = self._pending_images, []
        for path in images:
            self.open_image_path(path)

    def open_image_path(self, path) -> None:
        """An image kept as a source -- each channel one -- for an image
        layer to choose, asking its pixel size and what its planes are if the
        file does not say.  It is not shown: opening a widefield picture beside
        a fit is not a decision about the layers, which *+ > image layer* and
        the layer's *source* are.  An image already read -- an `.msr`'s -- the same."""
        from ..images import ImageData
        if isinstance(path, ImageData):
            self.session.add_source(path)
            return
        from .dialogs import read_image_file
        images = read_image_file(str(path), parent=self)
        for image in images or ():
            self.session.add_source(image)
        if images:
            self.statusBar().showMessage(
                f"{Path(str(path)).name} opened as an image: on the Render tab, "
                "+ > image layer and its source show it", 10000)

    def save(self) -> None:
        from ..io.formats import writer_for
        if self.session.path is None or self.session.is_protected(self.session.path):
            return self.save_as()
        try:
            writer_for(self.session.path)
        except ValueError:
            # opened from another program's format: saving over it would
            # replace that file with HDF5, so ask where instead
            return self.save_as()
        self._save_to(None)

    def save_as(self) -> None:
        start = str(self.session.path) if self.session.path else folders.start()
        if self.session.is_protected(start):
            here = Path(start)          # offer a new name beside the kept file
            start = str(here.with_name(f"{here.stem}_edited{here.suffix}"))
        path, _ = QFileDialog.getSaveFileName(self, "Save localizations", start,
                                              "HDF5 (*.h5 *.hdf5)")
        if path:
            folders.remember(path)
            if not self._save_to(path):
                return
            config.remember_file(path)            # File > Open recent
            self._on_session("locs")

    def _save_to(self, path) -> bool:
        """Save the session (to ``path``, or where it came from), its outcome
        the status bar's mark: a proper action, as a run is.  A failure in red
        there and in a box -- a file that is not written must not pass by."""
        from .activity import activity
        name = Path(str(path or self.session.path)).name
        clock = QElapsedTimer()
        clock.start()
        try:
            self.session.save(path) if path else self.session.save()
        except (OSError, ValueError) as error:
            activity().finish(f"save {name}", "failed", detail=str(error),
                              open=lambda e=str(error): QMessageBox.warning(self, "Not saved", e))
            QMessageBox.warning(self, "Not saved", str(error))
            return False
        activity().finish(f"save {name}", "done", clock.elapsed() // 1000,
                          str(self.session.path))
        self.statusBar().showMessage(f"saved {self.session.path}", 10000)
        return True

    # ------------------------------------------------------------ quitting
    def closeEvent(self, event) -> None:              # noqa: N802 (Qt's name)
        """Closing this window, and quitting -- Qt 6's `quit` closes every
        window first and is called off when one refuses -- asks about a
        changed table, when the preference says to."""
        try:
            leave = self.may_close()
        except Exception:                 # a question that fails must not
            traceback.print_exc()         # keep the window open for good
            leave = True
        if not leave:
            event.ignore()
            return
        super().closeEvent(event)

    def may_close(self) -> bool:
        """Whether to go: always, unless the table has changed since it was
        saved or opened and the preference asks (`config.ask_before_quit`);
        then Save (and go only if it was saved), Discard, or Cancel."""
        from .. import config
        if getattr(self, "leaving", False):       # *Update and restart* asked already
            return True
        if not self.session.unsaved or not config.ask_before_quit():
            return True
        answer = self._ask_unsaved()
        if answer == "save":
            self.save()
            return not self.session.unsaved      # a cancelled Save as stays
        return answer == "discard"

    def _ask_unsaved(self) -> str:
        """"save", "discard" or "cancel"."""
        name = self.session.display_name or "the localizations"
        box = QMessageBox(QMessageBox.Warning, "Unsaved changes",
                          f"{name} changed since it was saved or opened.",
                          QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                          self)
        box.setInformativeText("Save the table before quitting?")
        box.setDefaultButton(QMessageBox.Save)
        box.exec()
        chosen = box.standardButton(box.clickedButton()) if box.clickedButton() else None
        if chosen == QMessageBox.Save:
            return "save"
        return "discard" if chosen == QMessageBox.Discard else "cancel"


class RenderWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.view = RenderView(session)
        self.setCentralWidget(self.view)
        self.toolbar = RenderToolBar(self.view)
        self.addToolBar(self.toolbar)
        # the count under the picture, where a readout is looked for
        self.statusBar().addWidget(self.toolbar.counts)
        self.statusBar().setSizeGripEnabled(False)
        self.setProperty(identity.OWN_TITLE, True)      # names the session itself
        self.resize(900, 900)
        window_shortcuts(self)
        # Files dropped on the picture go where those dropped on the control
        # window go (`ControlWindow.open_dropped`), which sets this.  The
        # graphics view accepts drops by default and its scene then refuses
        # them, which would make the picture -- most of this window -- a
        # place the cursor says nothing can be dropped; so it does not take
        # them and they come up to the window.
        self.dropped = None
        self.setAcceptDrops(True)
        for widget in (self.view.graphics, self.view.graphics.viewport()):
            widget.setAcceptDrops(False)

    def createPopupMenu(self):                      # noqa: N802 (Qt's name)
        """No menu of toolbars on a right-click: its one item hid the
        toolbar, and nothing in the window could bring it back."""
        return None

    def dragEnterEvent(self, event) -> None:
        if self.dropped is not None and drops.accepts(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self.dropped is not None:
            _drop(event, self.dropped)

    def clipboard_image(self):
        """What Edit > Copy puts on the clipboard: the view as displayed."""
        return self.view.qimage()


MIN_RENDER_WIDTH = 400       # narrower than this, the picture overlaps the control window instead
DROP_FITTER = "Localize/Gaussian 2D"      # a dropped stack's fitter, by default
SPLINE_FITTER = "Localize/Spline 3D"            # a simulation drawn with a calibration
DUAL_SPLINE_FITTER = "Localize/Spline 3D 2C"    # ... a split one, with a dual-colour one
FOURPI_FITTER = "Localize/Spline 4Pi"           # ... a 4Pi camera, with its model
TWO_COLOUR_FITTER = "Localize/Gaussian 2D 2C"   # a simulated split camera's
ASTIGMATIC_FITTER = "Localize/Gaussian 2D"     # where an elliptical Gaussian calibration goes


def _takes_a_stack(panel) -> bool:
    """A built panel with a fitter's *file* in it (`plugins.fit.SourceSettings`)."""
    fields = getattr(getattr(panel, "form", None), "fields", {})
    return (hasattr(getattr(panel, "plugin", None), "resolution")
            and "source" in fields and "path" in getattr(fields["source"], "fields", {}))


def _drop(event, handler) -> None:
    """Take a drop, and open what it carried once the drop is over.

    Not inside the event: opening may ask something (a csv's columns), and a
    dialog during a drop holds the program it was dragged from until it is
    answered.  The deferred call must never raise (a `QTimer.singleShot`
    callable that does crashes PySide), so it prints instead.
    """
    paths = drops.local_paths(event.mimeData())
    event.acceptProposedAction()

    def open_them():
        try:
            handler(paths)
        except Exception:
            traceback.print_exc()

    if paths:
        QTimer.singleShot(0, open_them)


def _start_log() -> None:
    """The diagnostic log (`smappy.diagnostics`), and Qt's own warnings in it.

    Never the reason the GUI does not start: a read-only home directory costs
    the log, not the program.
    """
    from .. import diagnostics
    try:
        diagnostics.start("smappy-gui")
    except OSError as e:
        print(f"no diagnostic log: {e}")
        return
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    levels = {QtMsgType.QtDebugMsg: 10, QtMsgType.QtInfoMsg: 20,
              QtMsgType.QtWarningMsg: 30, QtMsgType.QtCriticalMsg: 40,
              QtMsgType.QtFatalMsg: 50}

    def qt_message(kind, context, text):
        diagnostics.logger.log(levels.get(kind, 30), "(qt) %s", text)
        if sys.__stderr__ is not None and kind != QtMsgType.QtDebugMsg:
            sys.__stderr__.write(text + "\n")      # where Qt would have put it

    qInstallMessageHandler(qt_message)


def start_with(control: "ControlWindow", files: Sequence[str] = (),
               handoff: Optional[str] = None, workspace: Optional[str] = None,
               restore: bool = False, open_plugins: Sequence[str] = ()) -> None:
    """What the command line asked for, done as the menus do it, in the
    windows `main` has shown."""
    if workspace:                # before the files: a workspace's filters apply to them
        control.load_gui_from(workspace)
    if handoff:                  # started by *Open in a new window* elsewhere
        control.take_handoff(handoff)
    if restore:                  # the one file, and once read, its session
        control.open_and_restore(files[0])
    elif files:
        control.load_paths(list(files), reset_view=True)
    for path in open_plugins:
        control.open_plugin_window(path)


def main(argv: Optional[List[str]] = None, files: Sequence[str] = (),
         handoff: Optional[str] = None, workspace: Optional[str] = None,
         restore: bool = False, open_plugins: Sequence[str] = ()) -> int:
    """The windows.  The options are `cli.gui`'s, checked there: ``argv``
    is Qt's alone, so no file name is ever taken for one of its flags."""
    argv = sys.argv[:1] if argv is None else argv
    app = make_app(argv)
    _start_log()
    # an error in a button's or a menu's code that nobody caught: in red in
    # the status bar, not only in the terminal (`activity.install_excepthook`)
    from .activity import install_excepthook
    install_excepthook()
    session = Session()
    install_identity(app, session)
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    # the control window at the top left, the picture against its right
    # edge and as tall, the assistant's terminal beside that when started
    # (`assistant_pane.terminal_column`); shown first, so its frame -- the
    # title bar included -- is known and the picture goes against that
    screen = app.primaryScreen().availableGeometry()
    control.move(screen.left(), screen.top())
    control.show()
    frame = control.frameGeometry()
    room = screen.right() + 1 - (frame.right() + 1)
    render.resize(max(MIN_RENDER_WIDTH, min(render.width(), room)), control.height())
    render.move(min(frame.right() + 1, screen.right() + 1 - render.width()), frame.top())
    control.apply_windows()      # where the workspace keeps them, if it does
    render.show()
    control.raise_()             # in front, as before, with the focus
    control.activateWindow()
    # after the windows: a big file takes minutes, and says so as it goes
    start_with(control, files, handoff, workspace, restore, open_plugins)
    control.updates.start()      # once a day at most, and a few seconds in
    if handoff is None:          # the desktop icon, asked once at the first start
        from .desktop_icon import FirstStartOffer, start_repair
        control.desktop_icon = FirstStartOffer(control)
        control.desktop_icon.start()
        start_repair()           # and renewed where its Python has gone
    from .. import usage_log     # every few days, if the user asked for it
    usage_log.send_in_background(
        lambda sent, error: error is not None and print(f"usage log not sent: {error}"))
    control.listen_if_asked()    # the assistant's, if its settings say so
    from . import warmup         # scipy and matplotlib before the first click
    warmup.start_later()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())


def _tab_place(workspace, name: str) -> int:
    """The place of the tab called ``name``; a ValueError naming the tabs there are."""
    names = [tab.name for tab in workspace.tabs]
    if name not in names:
        raise ValueError(f"no tab {name!r}: the tabs are {', '.join(names)}")
    return names.index(name)


class TabWindow(QWidget):
    """A detached tab's page in a window of its own (*Detach* on a tab's
    right click); closing it puts the tab back in the strip, unless the
    strip is being rebuilt (``quiet``), which makes the window again."""

    closed = Signal()

    def __init__(self, name: str, page: QWidget, parent: QWidget):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(name)
        self.page = page
        self.quiet = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(page)

    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        if not self.quiet:
            self.closed.emit()
