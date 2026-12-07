"""The window behind a Plugins menu item *(not installed)*: what the plugin
is, what it brings, and an *Install* button (`smappy.optional_plugins`).

pip runs in a process of its own (`gui.installer`), so the window stays
usable; a second press stops it.  Once the package is in, its plugins are in
the Plugins menu at the next opening: the menu scans the roots each time it
opens, and `Installer` clears the import caches that would have hidden the
new package's folder.  Not a window the assistant opens (`open_window`): an
install runs a package's code and is the user's to start.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from ..optional_plugins import OPTIONAL_PLUGINS, OptionalPlugin, install_command, installed
from .installer import Installer
from .widgets import note_style


class OptionalInstallWindow(QWidget):
    """One optional plugin's window; the first in the list without one,
    which is what the help page's test builds."""

    def __init__(self, entry: Optional[OptionalPlugin] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.Window)
        self.entry = entry = entry or OPTIONAL_PLUGINS[0]
        self.setWindowTitle(f"Install {entry.name}")
        layout = QVBoxLayout(self)
        heading = QLabel(f"<b>{entry.name}</b> {entry.description}.")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        where = entry.group.replace("/", " > ")
        lines = [f"Maintained outside SMAPpy, in the package {entry.distribution}"
                 + (f"; {entry.note}" if entry.note else "") + ".",
                 f"Once installed it is in the Plugins menu, under {where}.",
                 f'<a href="{entry.homepage}">{entry.homepage}</a>']
        about = QLabel("<br>".join(lines))
        about.setWordWrap(True)
        about.setOpenExternalLinks(True)
        about.setTextInteractionFlags(Qt.TextBrowserInteraction)
        layout.addWidget(about)
        self.install_button = QPushButton("Install")
        self.install_button.setToolTip(
            f"install {entry.distribution} into the Python running SMAPpy; "
            "pip's progress shows below, and pressing again stops it")
        self.install_button.clicked.connect(self.install)
        layout.addWidget(self.install_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(note_style())
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.installer = Installer(self)
        self.installer.line.connect(self._line)
        self.installer.done.connect(self._done)
        self._last = ""
        if installed(entry):
            self._installed()

    def install(self) -> None:
        if self.installer.running:
            self.installer.stop()
            return
        self._last = ""
        self.install_button.setText("Stop installing")
        self.status.setText(f"installing {self.entry.distribution}...")
        self.installer.start(install_command(self.entry), f"installing {self.entry.name}")

    def _line(self, text: str) -> None:
        self._last = text
        self.status.setText(text)

    def _done(self, code: int) -> None:
        self.install_button.setText("Install")
        if installed(self.entry):
            self._installed()
        else:
            said = f": {self._last}" if self._last else ""
            self.status.setText(f"the install stopped (exit code {code}){said}")

    def _installed(self) -> None:
        self.install_button.setEnabled(False)
        self.status.setText(f"{self.entry.name} is installed: it is in the Plugins menu")
