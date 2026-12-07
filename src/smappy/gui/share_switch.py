"""*limit resources*: the switch between all of the computer and a limited
tier for SMAPpy's long work (`smappy.resources`), and the tiers behind it.
The words say what it does -- SMAPpy uses less -- and the tooltip what for.

The switch is in the control window's status bar, where it is flipped when the
microscope starts -- the moment it matters, by whoever is at the microscope --
and on Preferences > General, with *when limited*, the tier it turns on, and
the four tiers' settings under *more*: what each means on this machine is set
once, the switch every day.  Every widget follows one notifier, so each shows
the others' flips.

In the status bar it is a chip, `ShareChip` (2026-12): off, a small gauge
and nothing else -- the tick with its words took 116 px of a 380 px bar,
which cut every message short -- and on, the gauge with *limited* in
orange, so it is not forgotten.  Only while it is on does it need saying.
The needle shows the tier, lower for less, and a right click chooses it.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout,
                               QLabel, QMenu, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from .. import resources

LABEL = "limit resources"
TIP = ("SMAPpy's long work -- a Run, a fit, a batch -- uses fewer cores, a lower priority "
       "and less memory, so that other programs, an acquisition above all (Micro-Manager "
       "and the camera), keep up while SMAPpy works beside them. The window and the "
       "picture are never limited. How much is the tier chosen in Preferences > General "
       "(*when limited*).\n\nOff: SMAPpy uses the whole computer, as fast as it can -- "
       "for a computer that only analyses.")


def now() -> str:
    """The tooltip's last line: the tier and what it allows a job here."""
    return (f"now: {resources.TIER_LABELS[resources.tier()]} -- "
            f"{resources.summary(resources.active())}")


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


def set_tier(name: str) -> None:
    """Choose the tier for this process and the next start, and tell every widget."""
    resources.set_tier(name)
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
        self.setToolTip(f"{TIP}\n\n{now()}")


ON_COLOUR = "#c06000"


# where the gauge's needle points, by tier: degrees from the left end of the arc
NEEDLE = {resources.FULL: 200, resources.LITTLE: 135, resources.HALF: 90,
          resources.ACQUISITION: 35}


def gauge_icon(colour: QColor, size: int = 16, tier: str = resources.ACQUISITION) -> QIcon:
    """A gauge -- an arc and a needle, lower for a lower tier -- drawn, so no font lacks it."""
    pixmap = QPixmap(size * 2, size * 2)          # drawn at twice, for sharp screens
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(colour, 1.6)
    pen.setCapStyle(Qt.RoundCap)
    painter.setPen(pen)
    box = QRectF(2, 3, size - 4, size - 4)
    painter.drawArc(box, -30 * 16, 240 * 16)
    centre = box.center()
    import math
    # the arc runs from -30 deg (right) through 90 (top) to 210 (left); the needle
    # sweeps it from the left end, Qt's y pointing down
    angle = math.radians(210 - NEEDLE.get(tier, 35))
    painter.drawLine(centre, QPointF(centre.x() + 4.3 * math.cos(angle),
                                     centre.y() - 4.3 * math.sin(angle)))
    painter.end()
    return QIcon(pixmap)


class ShareChip(QToolButton):
    """The status bar's *limit resources*: a gauge while off, the gauge and
    *limited* in orange while on.  A click flips it, a right click chooses the tier."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("share_switch")
        self.setCheckable(True)
        self.setAutoRaise(True)
        self.setIconSize(QSize(16, 16))
        self.toggled.connect(lambda on: on != resources.shared() and set_shared(on))
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda at: self.tier_menu().exec(self.mapToGlobal(at)))
        notifier().changed.connect(self.refresh)
        self.refresh()

    def tier_menu(self) -> QMenu:
        """The tiers, the chosen one ticked; choosing one applies it."""
        menu = QMenu(self)
        chosen = resources.tier()
        for name in resources.TIERS:
            action = menu.addAction(resources.TIER_LABELS[name])
            action.setCheckable(True)
            action.setChecked(name == chosen)
            action.setToolTip(resources.summary(resources.profile(name)))
            action.triggered.connect(lambda _=False, n=name: set_tier(n))
        menu.setToolTipsVisible(True)
        return menu

    def refresh(self) -> None:
        on = resources.shared()
        self.blockSignals(True)
        self.setChecked(on)
        self.blockSignals(False)
        colour = QColor(ON_COLOUR) if on else self.palette().color(QPalette.Mid)
        self.setIcon(gauge_icon(colour, tier=resources.tier()))
        self.setText("limited" if on else "")
        self.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if on else Qt.ToolButtonIconOnly)
        self.setStyleSheet(f"QToolButton {{ color: {ON_COLOUR}; font-weight: bold; }}"
                           if on else "")
        state = "on" if on else "off"
        self.setToolTip(f"{LABEL}: {state} (click to switch, right-click to choose how "
                        f"much)\n\n{TIP}\n\n{now()}")


class ProfilesEditor(QWidget):
    """The switch, *when limited*, and under *more* the four tiers side by side."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.switch = ShareSwitch()
        row.addWidget(self.switch)
        row.addSpacing(12)
        row.addWidget(QLabel("when limited"))
        self.limited = QComboBox()
        for name in resources.LIMITED:
            self.limited.addItem(resources.TIER_LABELS[name], name)
        self.limited.setToolTip("how much the switch limits: leave a little for other "
                                "programs, half of the computer, or the most, for an "
                                "acquisition beside SMAPpy")
        self.limited.currentIndexChanged.connect(self._choose)
        row.addWidget(self.limited)
        row.addStretch(1)
        layout.addLayout(row)
        self.more = QToolButton()
        self.more.setText("more")
        self.more.setCheckable(True)
        self.more.setToolTip("what each tier lets SMAPpy's long work use on this computer")
        self.more.setArrowType(Qt.RightArrow)
        self.more.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        layout.addWidget(self.more)
        self.grid_box = QWidget()
        grid = QGridLayout(self.grid_box)
        grid.setContentsMargins(16, 0, 0, 0)
        grid.addWidget(QLabel("cores left free"), 1, 0)
        grid.addWidget(QLabel("priority"), 2, 0)
        grid.addWidget(QLabel("memory share"), 3, 0)
        self.fields = {}
        for col, name in enumerate(resources.TIERS, start=1):
            grid.addWidget(QLabel(resources.TIER_LABELS[name]), 0, col)
            p = resources.profile(name)
            free = QSpinBox()
            free.setRange(0, max(resources.cores() - 1, 0))
            free.setValue(min(int(p.free_cores), free.maximum()))
            free.setToolTip(f"cores left to everything else; this computer has {resources.cores()}")
            priority = QComboBox()
            priority.addItems(list(resources.PRIORITIES))
            priority.setCurrentText(p.priority)
            priority.setToolTip("of SMAPpy's long work: lower and lowest give every other "
                                "program the processor first and use what is left; lowest "
                                "on a Mac runs on the efficiency cores only")
            share = QDoubleSpinBox()
            share.setRange(5, 100)
            share.setDecimals(0)
            share.setSuffix(" %")
            share.setValue(round(100 * float(p.memory_share)))
            share.setToolTip("of the physical memory: the undo history, the frames a fit reads "
                             "at once and what a file may load are sized within it; 100 %: no "
                             "limit of SMAPpy's own")
            for row_, widget in enumerate((free, priority, share), start=1):
                grid.addWidget(widget, row_, col)
            free.valueChanged.connect(lambda _=0, n=name: self._save(n))
            priority.currentIndexChanged.connect(lambda _=0, n=name: self._save(n))
            share.valueChanged.connect(lambda _=0, n=name: self._save(n))
            self.fields[name] = (free, priority, share)
        self.grid_box.setVisible(False)
        layout.addWidget(self.grid_box)
        self.more.toggled.connect(self._fold)
        notifier().changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        self.limited.blockSignals(True)
        self.limited.setCurrentIndex(self.limited.findData(resources.limited_tier()))
        self.limited.blockSignals(False)

    def _choose(self, _index: int) -> None:
        """A tier chosen for *when limited*: it applies now if the switch is on."""
        name = self.limited.currentData()
        if resources.shared():
            set_tier(name)
        else:
            resources.set_limited_tier(name)
            notifier().changed.emit()

    def _fold(self, open_: bool) -> None:
        self.grid_box.setVisible(open_)
        self.more.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow)

    def _save(self, name: str) -> None:
        free, priority, share = self.fields[name]
        resources.set_profile(name, resources.Profile(free_cores=free.value(),
                                                      priority=priority.currentText(),
                                                      memory_share=share.value() / 100))
        notifier().changed.emit()
