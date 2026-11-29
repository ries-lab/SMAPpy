"""What chains measured in the ROIs, under the per-region steps.

A shipped chain with a block over the ROIs -- *NPC Analysis*: find the
pores, NPC Corners in each, the labelling efficiency -- does its per-region
work inside the chain, and its results stay on the ROIs with the steps that
made them.  This panel shows them as they are, a folded section per chain
(`ROIProject.groups`): how many ROIs it measured, each step with how its
result stands for the ROI selected in the ROI manager, a *draw* tick per step
for the ROI results window, *Measure all* to run the chain's block again
over the ROIs, and *Add to per-region steps* to make its steps the user's.

Nothing here changes the project's own steps unless asked: the results
belong to the ROIs and say how they were made, so the tab reads them from
there, whoever ran them (docs/region-runs-plan.md).  A file opened later
shows the same: its runs are saved with it.
"""
from __future__ import annotations

from typing import Dict, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QGridLayout, QHBoxLayout, QLabel,
                               QProgressDialog, QPushButton, QVBoxLayout, QWidget)

from .widgets import CollapsibleSection, note_style

HEADER = "from chains and scripts"
DRAW_TIP = ("draw this step's figures for the selected ROI in the ROI results "
            "window, a tab of its own beside the per-region steps' (draw its "
            "figures); only the tab looked at is drawn")
MEASURE_TIP = ("run this chain's per-region steps again, with its settings, in "
               "every used ROI whose result is missing or out of date -- not the "
               "chain's other steps (no segmenting, no summary)")
ADOPT_TIP = ("copy this chain's per-region steps, with their settings and names, "
             "into the per-region steps above: from then on they are yours to "
             "edit and run, and this group no longer lists them")
STATE_TEXT = {"current": "current", "stale": "out of date", "missing": "not on this ROI",
              "failed": "failed"}


def group_title(group, stale: int) -> str:
    """*From NPC Analysis · 412 ROIs · 1 stale*."""
    text = f"From {group.name} · {len(group.rois)} ROI{'s' if len(group.rois) != 1 else ''}"
    return text + (f" · {stale} stale" if stale else "")


class _Group:
    """One group's section and the widgets that show its states."""

    def __init__(self, section, ticks, states):
        self.section = section
        self.ticks: Dict[str, QCheckBox] = ticks
        self.states: Dict[str, QLabel] = states


class RunGroups(QWidget):
    """A section per chain whose results are on the ROIs."""

    drawn_changed = Signal()           # a *draw* tick: the results window's tabs
    measured = Signal()                # a group measured, or its steps adopted

    def __init__(self, session, steps=None, parent=None):
        """``steps`` is the per-region steps' panel (`RegionSteps`), which
        *Add to per-region steps* adds to."""
        super().__init__(parent)
        self.session = session
        self.steps = steps
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(2)
        self.header = QLabel(HEADER)
        self.header.setStyleSheet(note_style())
        self.header.setToolTip("what chains, batches or scripts measured in the "
                               "ROIs with their own per-region steps, a group per "
                               "chain")
        layout.addWidget(self.header)
        self.box = QVBoxLayout()
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(2)
        layout.addLayout(self.box)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(note_style())
        self.status.hide()
        layout.addWidget(self.status)
        self._groups: Dict[str, _Group] = {}
        self._shape = None              # what the sections were built for
        self.setVisible(False)

    @property
    def project(self):
        return self.session.rois

    # ---------------------------------------------------------- showing
    def show_roi(self, roi_id: Optional[str]) -> None:
        """The groups as they stand, and their steps' states for this ROI."""
        try:
            groups = self.project.groups()
        except Exception as error:      # noqa: BLE001 -- a panel, not a run
            groups = []
            self.status.setText(f"the chains' results could not be read: {error}")
            self.status.show()
        shape = [(g.name, tuple(g.labels)) for g in groups]
        if shape != self._shape:
            self._rebuild(groups)
            self._shape = shape
        self.setVisible(bool(groups))
        for group in groups:
            shown = self._groups.get(group.name)
            if shown is None:
                continue
            states = (self.project.group_states(roi_id, group)
                      if roi_id in self.project.rois else {})
            for label, widget in shown.states.items():
                state = states.get(label)
                widget.setText(STATE_TEXT.get(state, state or ""))
            shown.section.set_title(group_title(
                group, sum(1 for s in states.values() if s == "stale")))
            drawn = set(self.project.drawn(group))
            for label, tick in shown.ticks.items():
                tick.blockSignals(True)
                tick.setChecked(label in drawn)
                tick.blockSignals(False)

    def _rebuild(self, groups) -> None:
        expanded = {name: g.section.button.isChecked() for name, g in self._groups.items()}
        while self.box.count():
            item = self.box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # hidden and deleted later, never `setParent(None)`, which makes
                # it a window for a moment (`roi_tab._show_proposals`)
                widget.hide()
                widget.deleteLater()
        self._groups = {}
        for group in groups:
            body = QWidget(self)
            grid = QGridLayout(body)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(1)
            ticks, states = {}, {}
            for row, label in enumerate(group.labels):
                tick = QCheckBox(label, body)
                tick.setToolTip(DRAW_TIP)
                tick.toggled.connect(lambda _=False, name=group.name: self._ticked(name))
                state = QLabel("", body)
                state.setStyleSheet(note_style())
                grid.addWidget(tick, row, 0)
                grid.addWidget(state, row, 1)
                ticks[label], states[label] = tick, state
            grid.setColumnStretch(1, 1)
            buttons = QHBoxLayout()
            buttons.setContentsMargins(0, 2, 0, 0)
            measure = QPushButton("Measure all", body)
            measure.setToolTip(MEASURE_TIP)
            measure.clicked.connect(lambda _=False, name=group.name: self.measure_all(name))
            adopt = QPushButton("Add to per-region steps", body)
            adopt.setToolTip(ADOPT_TIP)
            adopt.clicked.connect(lambda _=False, name=group.name: self.adopt(name))
            buttons.addWidget(measure)
            buttons.addWidget(adopt)
            buttons.addStretch(1)
            grid.addLayout(buttons, len(group.labels), 0, 1, 2)
            section = CollapsibleSection(group_title(group, 0), body,
                                         expanded=expanded.get(group.name, False),
                                         parent=self)
            section.setToolTip(f"logged as {group.mark}" if group.mark else "")
            self.box.addWidget(section)
            self._groups[group.name] = _Group(section, ticks, states)

    def group(self, name: str):
        return next((g for g in self.project.groups() if g.name == name), None)

    # ------------------------------------------------------------ doing
    def _ticked(self, name: str) -> None:
        shown = self._groups.get(name)
        if shown is None:
            return
        self.project.set_drawn(name, [label for label, tick in shown.ticks.items()
                                      if tick.isChecked()])
        self.drawn_changed.emit()

    def measure_all(self, name: str) -> None:
        """The group's steps again over every used ROI, what is current kept;
        on this thread, with a progress dialog that can stop it between
        ROIs."""
        group = self.group(name)
        if group is None:
            return
        n = sum(1 for i in self.project.rois if self.project.rois[i].use)
        dialog = QProgressDialog(f"Measuring {name}...", "Stop", 0, max(n, 1), self)
        dialog.setMinimumDuration(500)
        dialog.setAutoClose(True)

        def progress(done, total):
            dialog.setValue(done)
            QApplication.processEvents()
        try:
            run = self.project.measure_group(group, progress=progress,
                                             stop=dialog.wasCanceled)
        except Exception as error:      # noqa: BLE001 -- said, not raised
            self._say(f"{name}: {error}")
            return
        finally:
            dialog.reset()
            dialog.hide()
            dialog.deleteLater()
        records = run.get("records") or {}
        failed = sum(1 for r in records.values()
                     for e in (r.get("steps") or {}).values() if "error" in e)
        self._say(f"{name}: {len(records)} ROIs measured"
                  + (f", {failed} failed" if failed else "")
                  + (", stopped" if run.get("stopped") else ""))
        self.session.changed("rois")
        self.measured.emit()

    def adopt(self, name: str) -> None:
        """*Add to per-region steps*: the group's steps into the project's
        block, and the panel above shows them."""
        group = self.group(name)
        if group is None:
            return
        if self.steps is not None:
            self.steps.store()          # the panel's edits first, then add to them
        try:
            added, skipped = self.project.adopt_group(group)
        except ValueError as error:
            self._say(str(error))
            return
        if self.steps is not None:
            self.steps.reload()
        text = (f"added {', '.join(added)} to the per-region steps" if added
                else "nothing added")
        if skipped:
            text += f"; {', '.join(skipped)} kept as the per-region steps have it"
        self._say(text)
        self.session.changed("rois")
        self.measured.emit()

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))
