"""*limit resources*: the switch between all of the computer and a share that
leaves an acquisition room (`smappy.resources`), and the profiles behind it.
The words say what it does -- SMAPpy uses less -- and the tooltip what for.

The switch is in the control window's status bar, where it is flipped when the
microscope starts -- the moment it matters, by whoever is at the microscope --
and on Preferences > General, with the two profiles under *more*: what *shared*
means on this machine is set once, the switch every day.  Both widgets follow
one notifier, so either shows the other's flip.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QGridLayout, QLabel, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from .. import resources

LABEL = "limit resources"
TIP = ("SMAPpy uses fewer cores, a lower priority and less memory, so that an acquisition "
       "on this computer (Micro-Manager and the camera) keeps up and loses no frames while "
       "SMAPpy fits or analyses beside it. The limits are set in Preferences > General > "
       "more.\n\nOff: SMAPpy uses the whole computer, as fast as it can -- for a computer "
       "that only analyses.")


class _Notifier(QObject):
    changed = Signal()


_notifier = None


def notifier() -> _Notifier:
    global _notifier
    if _notifier is None:
        _notifier = _Notifier()
    return _notifier


def set_shared(on: bool) -> None:
    """Flip the switch for this process and the next start, and tell every widget."""
    resources.set_shared(on)
    notifier().changed.emit()


class ShareSwitch(QCheckBox):
    """The tick *limit resources*: orange while it is on, so it is not forgotten."""

    def __init__(self, parent=None):
        super().__init__(LABEL, parent)
        self.setObjectName("share_switch")
        self.toggled.connect(lambda on: on != resources.shared() and set_shared(on))
        notifier().changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        on = resources.shared()
        self.blockSignals(True)
        self.setChecked(on)
        self.blockSignals(False)
        self.setStyleSheet("QCheckBox { color: #c06000; }" if on else "")
        self.setToolTip(f"{TIP}\n\nnow: {resources.summary(resources.active())}")


class ProfilesEditor(QWidget):
    """The switch, and under *more* the two profiles side by side."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.switch = ShareSwitch()
        layout.addWidget(self.switch)
        self.more = QToolButton()
        self.more.setText("more")
        self.more.setCheckable(True)
        self.more.setToolTip("what SMAPpy may use on this computer, with and without the limit")
        self.more.setArrowType(Qt.RightArrow)
        self.more.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        layout.addWidget(self.more)
        self.grid_box = QWidget()
        grid = QGridLayout(self.grid_box)
        grid.setContentsMargins(16, 0, 0, 0)
        grid.addWidget(QLabel("unlimited"), 0, 1)
        grid.addWidget(QLabel("limited"), 0, 2)
        grid.addWidget(QLabel("cores left free"), 1, 0)
        grid.addWidget(QLabel("low priority"), 2, 0)
        grid.addWidget(QLabel("memory share"), 3, 0)
        self.fields = {}
        for col, name in enumerate(resources.PROFILES, start=1):
            p = resources.profile(name)
            free = QSpinBox()
            free.setRange(0, max(resources.cores() - 1, 0))
            free.setValue(min(int(p.free_cores), free.maximum()))
            free.setToolTip(f"cores left to everything else; this computer has {resources.cores()}")
            low = QCheckBox()
            low.setChecked(bool(p.low_priority))
            low.setToolTip("everything else gets the processor first; SMAPpy uses what is left")
            share = QDoubleSpinBox()
            share.setRange(5, 100)
            share.setDecimals(0)
            share.setSuffix(" %")
            share.setValue(round(100 * float(p.memory_share)))
            share.setToolTip("of the physical memory: the undo history, the frames a fit reads "
                             "at once and what a file may load are sized within it; 100 %: no "
                             "limit of SMAPpy's own")
            for row, widget in enumerate((free, low, share), start=1):
                grid.addWidget(widget, row, col)
            free.valueChanged.connect(lambda _=0, n=name: self._save(n))
            low.toggled.connect(lambda _=False, n=name: self._save(n))
            share.valueChanged.connect(lambda _=0, n=name: self._save(n))
            self.fields[name] = (free, low, share)
        self.grid_box.setVisible(False)
        layout.addWidget(self.grid_box)
        self.more.toggled.connect(self._fold)

    def _fold(self, open_: bool) -> None:
        self.grid_box.setVisible(open_)
        self.more.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow)

    def _save(self, name: str) -> None:
        free, low, share = self.fields[name]
        resources.set_profile(name, resources.Profile(free_cores=free.value(),
                                                      low_priority=low.isChecked(),
                                                      memory_share=share.value() / 100))
        notifier().changed.emit()
