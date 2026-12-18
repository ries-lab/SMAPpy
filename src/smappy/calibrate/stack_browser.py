"""The bead stacks as they were recorded, one plane at a time: the PSF calibration window's *Stacks* page.

Looking at the stacks before calibrating answers what no setting can: are
these beads, are they in focus somewhere in the stack, are there clumps, is
the chip split where it was thought to be.  So the page is there as soon as
files are added, and *Detect beads* rings what it found on it -- before an
afternoon's learning is started on the wrong beads.

One file at a time, with a slider over the files and one over the planes,
rather than a tab per file: a folder of thirty acquisitions is thirty tabs.
A file is read when it is shown (two are kept), not when it is added, so
adding a large folder costs nothing until one looks.  Only widgets: the rings
come from the methods (`psf_methods.Detected.positions`) and their colours
from the bead table's states.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QSizePolicy, QSlider, QSpinBox, QVBoxLayout,
                               QWidget)

from ..gui.layout_items import widget_at

#: a ring's colour by the bead's state; a bead not yet calibrated is "found"
COLOURS = {"found": "#00e5ff", "used": "#1f77b4", "accepted": "#1f77b4", "held out": "#2ca02c",
           "excluded": "#7f7f7f", "manual exclusion": "#7f7f7f", "candidate": "#00e5ff", "not drawn": "#bbbbbb"}
REJECTED = "#d62728"
#: a state's suffix for a choice made in the table that the next Calibrate applies: its ring dashed
MARKED = " (marked)"


def _show_plane(ax, plane, log: bool) -> None:
    """One plane on its own contrast: its 1st to 99.95th percentile, or the log above the 1st."""
    low, high = np.percentile(plane, (1, 99.95))
    if log:
        shown = np.log1p(np.maximum(plane - low, 0))
        ax.imshow(shown, cmap="gray", vmin=0, vmax=max(float(shown.max()), 1e-9))
    else:
        ax.imshow(plane, cmap="gray", vmin=low, vmax=max(high, low + 1))


def ring_style(state: str) -> tuple:
    """A ring's (colour, line style) for a bead's ``state``: `COLOURS`, red for any other (rejected, too
    dim, a double); dashed for a choice not yet applied (`MARKED`)."""
    marked = state.endswith(MARKED)
    state = state[:-len(MARKED)] if marked else state
    return COLOURS.get(state, REJECTED), "--" if marked else "-"
#: files kept read
CACHED = 2


class StackBrowser(QWidget):
    """A file slider, a plane slider and the plane, with the detected beads ringed and numbered."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.figure import Figure

        from ..gui.canvas import canvas_class
        self.acquisitions: list = []
        self._cache: dict = {}
        self.positions: list = []            # (stack, x, y, bead), stacks as detection read them
        self.sources: list = []              # detection's per-stack sources, to place its stack indices
        self.states: dict = {}
        self.selected: set = set()
        self.dz_nm = None                    # the detection's z step; None: the files' own
        self._ranges: dict = {}              # (path, stack, dz) -> (low, high): *same contrast in every plane*
        self.box_px = 15                     # a ring's diameter: the bead box
        self.movie = False                   # movies (in situ): frames read one at a time, rings on their frame
        self._sources: dict = {}             # movie mode: the open acquisitions
        self.sweeps = False                  # movie mode on z sweeps: each frame's stage z and sweep shown
        self._z: dict = {}                   # z sweeps: path -> (stage z µm, sweep) per frame, or None
        self.on_pick = None                  # called with a bead when its ring is clicked
        self.reader = None                   # a window's own reading: path -> [BeadStack], the paths taken as given
        self.label = None                    # a window's own naming of a path in the title
        self.figure = Figure(figsize=(8, 6), constrained_layout=True)
        self.canvas = canvas_class()(self.figure)
        self.canvas.mpl_connect("pick_event", self._picked)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel("add bead stacks: they are shown here")
        self.title.setStyleSheet("color: gray")
        # a long path or error wraps or is cut, never widens the window
        self.title.setWordWrap(True)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.title)
        # the region the beads are found in, drawn on the plane as the fitters' Preview takes its fit
        # region (`gui.region_editor`): its two buttons above the plane, its shapes live on it
        from ..gui.region_editor import RegionEditor
        self.region_editor = RegionEditor(self.canvas, self.draw, self)
        self.region = None                   # a `ShapeEdit` the window set (`set_region`), or None
        self.region_layout = None            # a split chip's channels: the region's copies drawn too
        layout.addWidget(self.region_editor)
        layout.addWidget(self.canvas, 1)

        def row(caption, tooltip):
            line = QHBoxLayout()
            line.addWidget(QLabel(caption))
            slider = QSlider(Qt.Horizontal)
            slider.setToolTip(tooltip)
            slider.valueChanged.connect(self.draw)
            label = QLabel("")
            label.setStyleSheet("color: gray")
            label.setMinimumWidth(170)
            line.addWidget(slider, 1)
            line.addWidget(label)
            layout.addLayout(line)
            return line, slider, label
        line, self.file_slider, self.file_label = row("file", "which of the added files")
        self.stack_box = QSpinBox(minimum=1, maximum=1)
        self.stack_box.setToolTip("an acquisition of several stacks (channels, positions): which one")
        self.stack_box.valueChanged.connect(self.draw)
        line.insertWidget(2, self.stack_box)
        line, self.plane_slider, self.plane_label = row("plane", "which plane of the stack, or frame of the movie; "
                                                                 "the mouse wheel too")
        self.plane_caption = widget_at(line, 0)
        self.log_box = QCheckBox("log contrast")
        self.log_box.setToolTip("a logarithmic scale, so that faint beads and the rings of bright ones show")
        self.log_box.toggled.connect(self.draw)
        self.global_box = QCheckBox("same contrast in every plane")
        self.global_box.setToolTip("one contrast for the whole stack, from its brightest plane, so that the "
                                   "intensity falling off away from focus shows as the planes are scrolled")
        self.global_box.toggled.connect(self.draw)
        boxes = QHBoxLayout()
        boxes.addWidget(self.log_box)
        boxes.addWidget(self.global_box)
        boxes.addStretch(1)
        layout.addLayout(boxes)

    # ----------------------------------------------------------------- data
    def set_paths(self, paths, dz_nm=None) -> None:
        """The files to browse, as the calibration will read them (`input.discover_acquisitions`), with
        the detection's z step (None: the files' own)."""
        if dz_nm != self.dz_nm:
            self.dz_nm, self._cache = dz_nm, {}
        from .input import discover_acquisitions
        try:
            if self.reader is not None:
                found = [str(p) for p in paths]
            else:
                found = [str(p) for p in discover_acquisitions(paths)] if paths else []
        except Exception as error:                        # a path gone since: said, not fatal
            found = []
            self.title.setText(f"{type(error).__name__}: {error}")
        if found != self.acquisitions:
            self.acquisitions = found
            self._cache = {k: v for k, v in self._cache.items() if k in found}
            self.file_slider.blockSignals(True)
            self.file_slider.setRange(0, max(len(found) - 1, 0))
            self.file_slider.blockSignals(False)
        self.draw()

    def set_movie(self, movie: bool, sweeps: bool = False) -> None:
        """Movies rather than bead stacks: a frame is read when it is shown, never the whole file, and a
        ring is drawn on its own frame, (stack, x, y, unit, frame) in `set_marks`.  ``sweeps``: z sweeps of
        molecules on the coverslip, each frame labelled with the stage's z and its sweep (`_frame_z`) --
        read from the metadata only, and never for in situ's movies, whose hundreds of thousands of pages
        would be walked for a z that does not change."""
        sweeps = bool(movie and sweeps)
        if movie != self.movie or sweeps != self.sweeps:
            if movie != self.movie:
                self.movie, self._cache, self._sources = movie, {}, {}
                self.plane_caption.setText("frame" if movie else "plane")
            self.sweeps = sweeps
            self.draw()

    def set_marks(self, positions, sources=(), states: Optional[dict] = None) -> None:
        """Ring the beads at ``positions`` ((stack, x, y, bead), the stack indexing ``sources``), coloured
        by ``states`` ({bead: state}); nothing to clear them."""
        self.positions, self.sources, self.states = list(positions or []), list(sources or []), dict(states or {})
        self.draw()

    def set_states(self, states: dict) -> None:
        """Colour the rings anew (`ring_style`), the beads where they are."""
        self.states = dict(states or {})
        self.draw()

    def select(self, beads) -> None:
        self.selected = set(beads)
        self.draw()

    def stacks(self, index: int) -> list:
        """The stacks of acquisition ``index``, read once and kept for a while."""
        from .input import acquisition_kind, read_bead_stacks
        path = self.acquisitions[index]
        if self.reader is not None:
            return self.reader(path)
        if path not in self._cache:
            # never read a whole movie as one stack: every page of it in memory, then a long refusal
            kind, n = acquisition_kind(path)
            if kind == "movie":
                raise ValueError(f"a movie of {n} frames, not a bead z-stack: in situ learns from movies")
            while len(self._cache) >= CACHED:
                self._cache.pop(next(iter(self._cache)))
            fourpi = _fourpi_scan(path)
            if fourpi is not None:
                self._cache[path] = [fourpi]
                return self._cache[path]
            try:
                self._cache[path] = read_bead_stacks(path, self.dz_nm)
            except ValueError as error:
                if "z spacing" not in str(error):
                    raise
                # a file that does not say its z step is still worth looking at: its planes, unnamed
                self._cache[path] = read_bead_stacks(path, 1.0)
                for st in self._cache[path]:
                    st.axes = dict(st.axes, unknown_dz=True)
        return self._cache[path]

    def _stack_index(self, acquisition: int, k: int) -> Optional[int]:
        """The detection's stack index of the ``k``-th stack of ``acquisition``: its sources come in the
        acquisitions' order, a run of entries per acquisition."""
        group, previous = -1, object()
        for g, source in enumerate(self.sources):
            path = source.get("path") if isinstance(source, dict) else None
            if path != previous:
                group, previous, first = group + 1, path, g
            if group == acquisition:
                return first + k
        return None if self.sources else (acquisition if k == 0 else None)

    # ------------------------------------------------------------- drawing
    def set_region(self, edit, layout=None) -> None:
        """Take the region drawn on the planes: ``edit`` a `ShapeEdit` whose ``shapes`` the window keeps
        and whose ``on_change`` it is told by; ``layout`` a split chip's channels, whose copies of the
        region are drawn thin.  None: no region is drawn here."""
        self.region, self.region_layout = edit, layout
        self.draw()

    def _draw_region(self) -> None:
        """The region on the plane just drawn, and the editor on its axis."""
        if self.region is None or not self.figure.axes:
            self.region_editor.attach(None, None)
            return
        from ..drawn_region import draw
        try:
            draw(self.figure.axes[0], self.region.shapes, self.region_layout)
        except Exception as error:                   # a layout that does not fit these planes
            print(f"the region could not be drawn: {error}")
        self.region_editor.attach(self.region, self.figure)

    def draw(self) -> None:
        self.figure.clear()
        self.region_editor.attach(None, None)
        if not self.acquisitions:
            self.title.setText("add bead stacks: they are shown here")
            self.canvas.draw_idle()
            return
        a = int(np.clip(self.file_slider.value(), 0, len(self.acquisitions) - 1))
        if self.movie:
            self._draw_frame(a)
            return
        try:
            stacks = self.stacks(a)
        except Exception as error:
            self.title.setText(f"could not read {self.acquisitions[a]}: {type(error).__name__}: {error}")
            self.canvas.draw_idle()
            return
        self.plane_slider.setEnabled(True)
        self.stack_box.blockSignals(True)
        self.stack_box.setMaximum(max(len(stacks), 1))
        self.stack_box.setVisible(len(stacks) > 1)
        self.stack_box.blockSignals(False)
        k = min(self.stack_box.value() - 1, len(stacks) - 1)
        st = stacks[k]
        images = st.images                  # from files a `Planes`: only the plane shown is read
        self.plane_slider.blockSignals(True)
        if self.plane_slider.maximum() != len(images) - 1:
            self.plane_slider.setRange(0, len(images) - 1)
            self.plane_slider.setValue(len(images) // 2)
        self.plane_slider.blockSignals(False)
        z = int(np.clip(self.plane_slider.value(), 0, len(images) - 1))
        plane = images[z].astype(float)
        ax = self.figure.subplots()
        self.global_box.setVisible(True)
        if self.global_box.isChecked():
            low, high = self._stack_range(self.acquisitions[a], k, images)
            if self.log_box.isChecked():
                ax.imshow(np.log1p(np.maximum(plane - low, 0)), cmap="gray", vmin=0,
                          vmax=max(float(np.log1p(high - low)), 1e-9))
            else:
                ax.imshow(plane, cmap="gray", vmin=low, vmax=max(high, low + 1))
        else:
            _show_plane(ax, plane, self.log_box.isChecked())
        stack = self._stack_index(a, k)
        here = [p for p in self.positions if p[0] == stack]
        from matplotlib.patches import Circle
        radius = self.box_px / 2
        for s, x, y, bead in here:
            colour, style = ring_style(self.states.get(bead, "found"))
            ring = Circle((x, y), radius, fill=False, edgecolor=colour, picker=True, linestyle=style,
                          linewidth=2.5 if bead in self.selected else 1.0)
            ring.pair_ids = np.array([bead])
            ax.add_patch(ring)
            ax.text(x + radius, y - radius, str(bead), color=colour, fontsize="x-small", ha="left", va="bottom")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        dz = (f", {float(st.z_nm[z] - st.z_nm[len(st.z_nm) // 2]):+.0f} nm from the middle"
              if len(st.z_nm) > 1 and not st.axes.get("unknown_dz") else "")
        self.plane_label.setText(f"plane {z + 1}/{len(images)}{dz}")
        self.file_label.setText(f"file {a + 1}/{len(self.acquisitions)}")
        found = len({p[3] for p in here})
        name = self.label(self.acquisitions[a]) if self.label is not None else self.acquisitions[a]
        self.title.setText(f"{name}" + (f" - stack {k + 1}/{len(stacks)}" if len(stacks) > 1 else "")
                           + (f" - {found} beads ringed" if self.positions else ""))
        self._draw_region()
        self.canvas.draw_idle()

    def _stack_range(self, path: str, k: int, images) -> tuple:
        """(low, high) of the whole stack for *same contrast in every plane*: the darkest plane's 1st
        percentile and the brightest plane's 99.95th, the per-plane contrast's own numbers, so the plane in
        focus looks as it does alone and the others dimmer.  Every plane is read once, then kept."""
        key = (path, k, self.dz_nm)
        if key not in self._ranges:
            per = np.array([np.percentile(np.asarray(images[i], float), (1, 99.95)) for i in range(len(images))])
            self._ranges[key] = (float(per[:, 0].min()), float(per[:, 1].max()))
        return self._ranges[key]

    def _frame_z(self, path: str, frame: int, n_frames: int) -> str:
        """", sweep 2, stage z 1.250 µm" for a frame of a z sweep (`molecule_stack.frame_z_um`, split as the
        calibration splits it, `split_sweeps`); "" for a movie, or a file whose metadata records no z or not
        one per frame (the z step typed under *more* is the calibration's, not shown here)."""
        if not self.sweeps:
            return ""
        if path not in self._z:
            from .molecule_stack import frame_z_um, split_sweeps
            z = frame_z_um(path)
            self._z[path] = (z, split_sweeps(z)) if z is not None and len(z) == n_frames else None
        if self._z[path] is None:
            return ""
        z, sweep = self._z[path]
        return f", sweep {int(sweep[frame]) + 1}, stage z {float(z[frame]):.3f} µm"

    def _draw_frame(self, a: int) -> None:
        """Movie mode: once molecules are found, only the frames they were found on, each read when shown --
        a slider over every frame of a movie of 300 000 is one nobody can aim, over frames mostly never
        read.  Before detection every frame, read as it is shown: the files are looked through before
        anything is found in them, whichever sample was chosen (it once showed the first frame alone, so a
        z sweep loaded and then called molecules could not be scrolled)."""
        from matplotlib.patches import Circle

        from ..io.tiff import open_stack
        path = self.acquisitions[a]
        found = sorted({p[4] for p in self.positions if p[0] == a and len(p) > 4})
        try:
            if path not in self._sources:
                while len(self._sources) >= CACHED:
                    self._sources.pop(next(iter(self._sources)))
                self._sources[path] = open_stack(path)
            src = self._sources[path]
            shown = found or range(int(src.n_frames))
            self.plane_slider.blockSignals(True)
            if self.plane_slider.maximum() != len(shown) - 1:
                self.plane_slider.setRange(0, len(shown) - 1)
                self.plane_slider.setValue(0)
            self.plane_slider.setEnabled(len(shown) > 1)
            self.plane_slider.blockSignals(False)
            k = int(np.clip(self.plane_slider.value(), 0, len(shown) - 1))
            f = shown[k]
            plane = np.asarray(src.frame(f), float)
        except Exception as error:
            self.title.setText(f"could not read {path}: {type(error).__name__}: {error}")
            self.canvas.draw_idle()
            return
        self.stack_box.setVisible(False)
        self.global_box.setVisible(False)          # a movie is never read whole for its range
        ax = self.figure.subplots()
        _show_plane(ax, plane, self.log_box.isChecked())
        here = [p for p in self.positions if p[0] == a and len(p) > 4 and p[4] == f]
        radius = self.box_px / 2
        for _, x, y, unit, _ in here:
            colour, style = ring_style(self.states.get(unit, "found"))
            ring = Circle((x, y), radius, fill=False, edgecolor=colour, picker=True, linestyle=style,
                          linewidth=2.5 if unit in self.selected else 1.0)
            ring.pair_ids = np.array([unit])
            ax.add_patch(ring)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        self.plane_label.setText((f"{k + 1}/{len(found)}: frame {f + 1} of {src.n_frames}" if found
                                  else f"frame {f + 1} of {src.n_frames}") + self._frame_z(path, f, src.n_frames))
        self.file_label.setText(f"file {a + 1}/{len(self.acquisitions)}")
        self.title.setText(f"{path} - {len(here)} molecules ringed on this frame; "
                           f"{len(found)} frames with molecules" if found
                           else f"{path} - every frame: Detect molecules shows the frames they are on")
        self._draw_region()
        self.canvas.draw_idle()

    def _picked(self, event) -> None:
        ids = getattr(event.artist, "pair_ids", None)
        if ids is not None and len(ids) and self.on_pick is not None:
            self.on_pick(int(ids[0]))

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        self.plane_slider.setValue(int(np.clip(self.plane_slider.value() - steps, 0, self.plane_slider.maximum())))


def _fourpi_scan(path):
    """A 4Pi scan (`io.tiff.holds_phase_images`) as the camera recorded it, every frame with all its channels and the mirror steps in turn, its planes unnamed --
    where *4Pi beads* ring the beads, on channel 0's frame pixels -- or None for any other file."""
    from ..io.tiff import holds_phase_images, open_stack
    from .input import BeadStack
    if Path(path).is_dir() or not holds_phase_images(path):
        return None
    source = open_stack(path)
    images = np.concatenate([block for _, block in source.frames(chunk=200)])
    return BeadStack(images, np.arange(len(images), dtype=float), source=str(path), axes={"unknown_dz": True})
