"""Preferences: the folders scanned for plugins, light or dark,
whether quitting asks about unsaved changes and whether startup looks for
updates, how much of the computer SMAPpy may use, the workstations DECODE trains on, and the usage log and where it
is sent.

Both are things the user names on purpose.  One plugin folder is scanned
without being named, the user's own (`config.user_plugin_dir`), and no tab
appears because a stray directory exists -- but a plugin that no tab shows is
still one click from being pinned, so nothing is unreachable.  The tabs are
edited where they are, by a right click on one (`app.MainWindow.tab_menu`).
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QListWidget, QLineEdit, QMessageBox, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from .. import config, plugins, updates
from ..workspace import Workspace
from . import theme
from .widgets import note_style

_GUIDE = None                     # the open *How to connect a workstation* window (`HostsPage.show_guide`)


def _buttons(*pairs) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    for label, slot in pairs:
        button = QPushButton(label)
        button.clicked.connect(slot)
        row.addWidget(button)
    row.addStretch(1)
    return row


class RootsPage(QWidget):
    """The extra folders to scan.  The shipped ones and the user's own folder
    are always scanned."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        about = QLabel("Folders scanned for plugins. A plugin's place in the tree "
                       "comes from where its file sits: Analysis/Drift/comet.py "
                       "becomes Analysis/Drift/Comet.")
        about.setWordWrap(True)
        about.setStyleSheet("color: gray")
        layout.addWidget(about)
        own = QLabel(f"Always scanned, your own folder (Plugins > Show my plugin "
                     f"folder): {config.user_plugin_dir()}")
        own.setWordWrap(True)
        own.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(own)
        self.list = QListWidget()
        self.list.addItems([str(p) for p in config.plugin_roots()])
        layout.addWidget(self.list, 1)
        layout.addLayout(_buttons(("Add folder...", self.add), ("Remove", self.remove)))
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.refresh()

    def roots(self) -> List[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def add(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Folder with plugins")
        if chosen and chosen not in self.roots():
            self.list.addItem(chosen)
            self.apply()

    def remove(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self.apply()

    def apply(self) -> None:
        """Save and rescan now, so the count below is the truth."""
        config.set_plugin_roots(self.roots())
        plugins.discover(force=True)
        self.refresh()

    def refresh(self) -> None:
        found = plugins.refs()
        trouble = plugins.problems()
        text = f"{len(found)} plugins found"
        if trouble:
            text += f"; {len(trouble)} file(s) could not be read"
            self.status.setToolTip("\n".join(str(d) for d in trouble))
        self.status.setText(text)
        self.status.setStyleSheet("color: #c06000" if trouble else "color: gray")


class GeneralPage(QWidget):
    """Light or dark, and what the program does on its own: whether quitting
    asks, and whether it looks for a newer version."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("appearance"))
        self.appearance = QComboBox()
        for name, text in (("system", "as the system"), ("light", "light"),
                           ("dark", "dark")):
            self.appearance.addItem(text, name)
        self.appearance.setCurrentIndex(max(0, self.appearance.findData(theme.theme())))
        self.appearance.setToolTip("light or dark windows; as the system follows "
                                   "the operating system's setting as it changes")
        # at once, in every open window: the choice is seen, not imagined
        self.appearance.currentIndexChanged.connect(
            lambda _: theme.set_theme(self.appearance.currentData()))
        row.addWidget(self.appearance)
        row.addStretch(1)
        layout.addLayout(row)
        self.ask_quit = QCheckBox("ask before quitting with unsaved changes")
        self.ask_quit.setToolTip("closing the control window or quitting with a "
                                 "table changed since it was saved or opened "
                                 "(* in the title) offers to save it first")
        self.ask_quit.setChecked(config.ask_before_quit())
        self.ask_quit.toggled.connect(config.set_ask_before_quit)
        layout.addWidget(self.ask_quit)
        self.check_updates = QCheckBox("check for a newer SMAPpy once a day")
        self.check_updates.setToolTip("at startup, ask PyPI for the newest version (a "
                                      "checkout: git for new commits) and "
                                      "say so if it is newer; nothing is installed, "
                                      "and Help > Check for updates asks at any time")
        self.check_updates.setChecked(updates.automatic())
        self.check_updates.toggled.connect(updates.set_automatic)
        layout.addWidget(self.check_updates)
        # the switch between all of the computer and a share for an acquisition,
        # the profiles under *more* (`share_switch`, `resources`)
        from .share_switch import ProfilesEditor
        self.resources = ProfilesEditor()
        layout.addWidget(self.resources)
        # pip cannot make it (`gui.desktop_icon`): here for whoever said no at
        # the first start, or lost it
        row = QHBoxLayout()
        self.desktop_icon = QPushButton("Make desktop icon")
        self.desktop_icon.setToolTip("put an icon on the desktop that starts SMAPpy, with "
                                     "SMAPpy's picture (an older one is replaced)")
        self.desktop_icon.clicked.connect(self._make_desktop_icon)
        row.addWidget(self.desktop_icon)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)

    def _make_desktop_icon(self) -> None:
        from .desktop_icon import OFFERED, make_icon
        if make_icon(self):
            config.set(OFFERED, True)


class HostsPage(QWidget):
    """The workstations the DECODE training window trains on and the PSF calibration learns on
    (`training.jobs.Host`): reached with ``ssh`` without a password, the work done there by its command."""

    FIELDS = (("name", "name", "what the training window calls it"),
              ("ssh", "ssh", "what ssh is given: an alias of ~/.ssh/config or user@host; it must log in "
                             "without a password (a key)"),
              ("folder", "folder there", "where job folders go on it"),
              ("command", "command", "what trains there: smappy-decode where SMAPpy is installed with its "
                                     "decode extra, or a python -m decode_smlm.cli"))

    def __init__(self, parent=None):
        super().__init__(parent)
        from ..training import jobs
        layout = QVBoxLayout(self)
        about = QLabel("Workstations DECODE trains on (Localize > Train DECODE) and the PSF calibration "
                       "learns on (its run on): a computer with a GPU that ssh reaches without a "
                       "password.  Your movies are not copied there.")
        about.setWordWrap(True)
        about.setStyleSheet(note_style())
        layout.addWidget(about)
        # the steps from nothing to a workstation that answers Test, for someone who never used ssh
        self.guide_button = QPushButton("How to connect a workstation...")
        self.guide_button.setToolTip("step by step: the address, a key so no password is asked, "
                                     "SMAPpy there, and what to type here -- or an AI assistant's help")
        self.guide_button.clicked.connect(self.show_guide)
        row = QHBoxLayout()
        row.addWidget(self.guide_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.hosts = jobs.hosts()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.show_host)
        layout.addWidget(self.list, 1)
        form = QFormLayout()
        self.edits = {}
        for key, label, tip in self.FIELDS:
            edit = QLineEdit()
            edit.setToolTip(tip)
            edit.editingFinished.connect(self.apply)
            form.addRow(label, edit)
            self.edits[key] = edit
        self.other_version = QCheckBox("train jobs another SMAPpy version prepared")
        self.other_version.setToolTip("a job records the SMAPpy that wrote it, and a training refuses "
                                      "another version unless this is on: for a workstation a version "
                                      "behind or ahead of this computer.  A PSF calibration run there "
                                      "asks the same of its code")
        self.other_version.toggled.connect(lambda _: self.apply())
        form.addRow("", self.other_version)
        layout.addLayout(form)
        layout.addLayout(_buttons(("Add", self.add), ("Remove", self.remove), ("Test", self.test)))
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.refresh()

    def show_guide(self) -> None:
        """The page *Training hosts* in a help window above Preferences.  Preferences is modal, so
        the main window's Help window could not be scrolled while it is open; this one is modal
        itself, in front until closed.  It has no parent and is kept by the module, not by this
        page: a window made a child of the dialog was deleted with it while macOS still handed
        it focus, and SMAPpy crashed when Preferences closed."""
        from .help_window import HelpWindow
        global _GUIDE
        guide = HelpWindow()
        guide.setAttribute(Qt.WA_DeleteOnClose, True)
        guide.setWindowModality(Qt.ApplicationModal)
        guide.show_page("Panels/Training hosts")
        guide.resize(760, 820)
        _GUIDE = guide
        guide.show()
        guide.raise_()
        guide.activateWindow()

    def refresh(self, select: int = 0) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems([f"{h.name}: {h.ssh}" for h in self.hosts])
        self.list.blockSignals(False)
        if self.hosts:
            self.list.setCurrentRow(min(select, len(self.hosts) - 1))
        self.show_host(self.list.currentRow())

    def show_host(self, row: int) -> None:
        h = self.hosts[row] if 0 <= row < len(self.hosts) else None
        for key, edit in self.edits.items():
            edit.setEnabled(h is not None)
            edit.setText("" if h is None else str(getattr(h, key)))
        self.other_version.blockSignals(True)
        self.other_version.setEnabled(h is not None)
        self.other_version.setChecked(bool(h and h.allow_other_version))
        self.other_version.blockSignals(False)

    def add(self) -> None:
        from ..training import jobs
        name = "workstation"
        taken = {h.name for h in self.hosts}
        k = 2
        while name in taken:
            name, k = f"workstation {k}", k + 1
        self.hosts.append(jobs.Host(name, ""))
        jobs.set_hosts(self.hosts)
        self.refresh(len(self.hosts) - 1)
        self.edits["ssh"].setFocus()

    def remove(self) -> None:
        from ..training import jobs
        row = self.list.currentRow()
        if 0 <= row < len(self.hosts):
            del self.hosts[row]
            jobs.set_hosts(self.hosts)
            self.refresh(row)

    def apply(self) -> None:
        """The fields into the chosen host, saved at once."""
        from dataclasses import replace

        from ..training import jobs
        row = self.list.currentRow()
        if not 0 <= row < len(self.hosts):
            return
        values = {key: edit.text().strip() for key, edit in self.edits.items()}
        values = {k: v for k, v in values.items() if v or k == "ssh"}
        self.hosts[row] = replace(self.hosts[row], allow_other_version=self.other_version.isChecked(), **values)
        jobs.set_hosts(self.hosts)
        self.list.item(row).setText(f"{self.hosts[row].name}: {self.hosts[row].ssh}")

    def test(self) -> None:
        """ssh to the chosen host and ask its command (`training.remote.check`)."""
        from ..training import remote
        self.apply()
        row = self.list.currentRow()
        if not 0 <= row < len(self.hosts):
            return
        self.status.setText(f"asking {self.hosts[row].name}...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.status.setText(remote.check(self.hosts[row]))
            self.status.setStyleSheet("")
        except remote.RemoteError as error:
            self.status.setText(str(error))
            self.status.setStyleSheet("color: #e0453a")
        finally:
            QApplication.restoreOverrideCursor()


class UsageLogPage(QWidget):
    """Whether SMAPpy keeps a log of how it is used, and where it sends it
    (`smappy.usage_log`): an upload-only cloud link, kept until cleared."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from .. import usage_log
        state = usage_log.settings()
        layout = QVBoxLayout(self)
        about = QLabel("A log for SMAPpy's developers of what the AI assistant tried, which "
                       "plugins ran, which help pages were read and how updates went: it "
                       "shows what is hard to find or missing.  The assistant's conversations "
                       "go with it: those in "
                       "its folder, and Claude Code's elsewhere that called SMAPpy's tools "
                       "(only those).  Pictures and localizations are never in it; file "
                       "names are.  Nothing is sent without a link.")
        about.setWordWrap(True)
        about.setStyleSheet(note_style())
        layout.addWidget(about)
        self.enabled = QCheckBox("keep a usage log")
        self.enabled.setToolTip("the assistant's tool calls, the help pages opened and the "
                                "update checks, written in the configuration folder; the "
                                "plugin runs are "
                                "in the program's log already")
        self.enabled.setChecked(bool(state["enabled"]))
        self.enabled.toggled.connect(lambda on: self._save(enabled=on))
        layout.addWidget(self.enabled)
        form = QFormLayout()
        self.link = QLineEdit(state["link"])
        self.link.setPlaceholderText("https://ucloud.univie.ac.at/index.php/s/...")
        self.link.setToolTip("an upload-only share link of a cloud folder (Nextcloud's "
                             "file drop, as u:cloud makes): kept until you clear it")
        self.link.editingFinished.connect(lambda: self._save(link=self.link.text().strip()))
        form.addRow("send to", self.link)
        self.password = QLineEdit(state["password"])
        self.password.setEchoMode(QLineEdit.Password)
        self.password.setToolTip("the link's password, if it has one; kept in the "
                                 "configuration file as it is typed")
        self.password.editingFinished.connect(lambda: self._save(password=self.password.text()))
        form.addRow("password", self.password)
        self.name = QLineEdit(state["name"])
        self.name.setToolTip("put in the sent files' names, so the developers know whose "
                             "they are; empty, a random name for this computer")
        self.name.editingFinished.connect(lambda: self._save(name=self.name.text().strip()))
        form.addRow("your name", self.name)
        layout.addLayout(form)
        self.automatic = QCheckBox(f"send it every {usage_log.AUTOMATIC_DAYS} days, at startup")
        self.automatic.setToolTip("what is new since the last send, in the background; "
                                  "otherwise only when Send now is pressed")
        self.automatic.setChecked(bool(state["automatic"]))
        self.automatic.toggled.connect(lambda on: self._save(automatic=on))
        layout.addWidget(self.automatic)
        layout.addLayout(_buttons(("Send now", self.send_now),
                                  ("Save a copy...", self.save_copy)))
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.refresh()

    def _save(self, **values) -> None:
        from .. import usage_log
        usage_log.save_settings(**values)
        self.refresh()

    def refresh(self) -> None:
        from .. import usage_log
        state = usage_log.settings()
        on = bool(state["enabled"])
        for widget in (self.link, self.password, self.name, self.automatic):
            widget.setEnabled(on)
        self.status.setText(usage_log.describe_since(state) if on else "off")
        self.status.setStyleSheet("color: #c06000" if state["last_error"] else note_style())

    def send_now(self) -> None:
        """What is new since the last send, uploaded now, the window waiting."""
        from .. import usage_log
        usage_log.save_settings(link=self.link.text().strip(), password=self.password.text(),
                                name=self.name.text().strip())
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            sent = usage_log.send()
        except (OSError, ValueError) as error:
            sent, problem = None, error
        else:
            problem = None
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh()
        if problem is not None:
            QMessageBox.warning(self, "Usage log", f"Not sent: {problem}")
        elif sent["count"] == 0:
            self.status.setText("nothing new since the last send")
        else:
            parts = ", ".join(f"{n} {part}" for part, n in sent["parts"].items())
            self.status.setText(f"sent {sent['bytes'] // 1024} kB: {parts}")

    def save_copy(self) -> None:
        """Everything the log holds, as a zip to look into: what would go."""
        from .. import usage_log
        path, _ = QFileDialog.getSaveFileName(self, "Save the usage log",
                                              usage_log.bundle_name(), "zip (*.zip)")
        if path:
            made = usage_log.bundle(Path(path))
            self.status.setText(f"saved {made['count']} parts to {path}")


class PreferencesDialog(QDialog):
    """Plugin folders, general settings, training hosts and the usage log.

    The tabs are not here: a tab's right click renames, moves, removes and
    adds them where they are (`app.MainWindow.tab_menu`)."""

    def __init__(self, workspace: Workspace, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.workspace = workspace
        layout = QVBoxLayout(self)
        self.pages = QTabWidget()
        self.roots = RootsPage()
        self.general = GeneralPage()
        self.training_hosts = HostsPage()
        self.usage_log = UsageLogPage()
        self.pages.addTab(self.roots, "Plugin folders")
        self.pages.addTab(self.general, "General")
        self.pages.addTab(self.training_hosts, "Training hosts")
        self.pages.addTab(self.usage_log, "Usage log")
        layout.addWidget(self.pages)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.resize(460, 420)

    def show_page(self, title: str) -> None:
        """The tab called ``title`` in front (the DECODE windows' *Training hosts...*)."""
        for index in range(self.pages.count()):
            if self.pages.tabText(index) == title:
                self.pages.setCurrentIndex(index)
                return
