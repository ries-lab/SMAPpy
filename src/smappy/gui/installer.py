"""pip in a process of its own, for a window's *Install* button.

The PSF window's *Install PyTorch* and the optional plugins' *Install*
(`gui/optional_install.py`) both run an installer this way: a `QProcess`,
so the window stays usable while pip downloads; its merged output's last
line is the progress; the activity list says what is running; a second
press stops it.  At the end the import system's caches are cleared, so
that what was installed is found without a restart -- a package that was
never imported here is then used as if it had always been there.
"""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QObject, QProcess, Signal


class Installer(QObject):
    """One install at a time; `line` carries the output's last line,
    `done` the exit code once the process ends (stopped included)."""

    line = Signal(str)
    done = Signal(int)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._process: Optional[QProcess] = None

    @property
    def running(self) -> bool:
        return self._process is not None

    def start(self, command: List[str], what: str) -> None:
        """Run ``command``, ``what`` naming it in the activity list
        ("installing PyTorch")."""
        if self._process is not None:
            raise RuntimeError("an install is already running")
        program, *arguments = command
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._output)
        process.finished.connect(self._finished)
        # a program that cannot start sends no `finished`: without this the
        # button would say *Stop installing* for ever
        process.errorOccurred.connect(self._failed)
        self._process = process
        from .activity import activity
        self._key = ("install", id(process))
        activity().begin(self._key, what)
        process.start(program, arguments)

    def _failed(self, error) -> None:
        if error == QProcess.FailedToStart and self._process is not None:
            self.line.emit(f"could not start {self._process.program()}: "
                           f"{self._process.errorString()}")
            self._finished(-1)

    def stop(self) -> None:
        """Kill the running install; `done` follows, with its exit code."""
        if self._process is not None:
            self._process.kill()

    def _output(self) -> None:
        text = bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        lines = text.strip().splitlines()
        if lines:
            self.line.emit(lines[-1][:200])

    def _finished(self, code, _status=None) -> None:
        import importlib

        from .activity import activity
        if self._process is None:        # already ended by `_failed`
            return
        importlib.invalidate_caches()
        activity().end(self._key)
        self._process.deleteLater()
        self._process = None
        self.done.emit(int(code))
