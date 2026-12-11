"""The ROI manager window: four quadrants over one file's localizations.

Upper left the whole file, upper right the zoom, lower right the ROI, and at
the lower left the files and the ROIs.  A click in the file picks where to
zoom, a click in the zoom drafts an ROI, and *Add* stores it.  The controls
that decide what an ROI *is* -- its geometry, the finder, the evaluation --
live in the control window's Regions tab; this window is for choosing and
judging.

**Many ROIs** -- the clusters of a whole cell made into ROIs, tens of
thousands -- cost what is on screen, not what is in the project: the list
makes a row (and checks whether its ROI is out of date) only when it is
shown, a pane draws the outlines of the ROIs in its view only, and past
`OUTLINE_LIMIT` of them a dot at each centre instead, with the selected ROI
still outlined.  Measured before: 7 s for every refresh of 20000 ROIs, the
list two thirds of it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QTableView, QVBoxLayout, QWidget)

from ..regions import Region
from ..render import FieldOfView
from ..session import Session
from .render_view import canvas_pixels, fill_canvas
from .widgets import CollapsibleSection

#: how long after the draft last changed it is measured, in ms
DRAFT_DELAY_MS = 250
DRAFT_PEN = pg.mkPen("#2f7fd0", width=2, style=Qt.DashLine)
DRAWING_PEN = pg.mkPen("#00c4ff", width=2, style=Qt.DashLine)
# a colour per line, by the place of its name in the project's line names;
# a name no longer in the list takes the last
LINE_COLOURS = ("#e05fd0", "#00b8d4", "#ff8a00", "#9ccc65", "#ffee58", "#b388ff")
LINE_PENS = [pg.mkPen(c, width=2) for c in LINE_COLOURS]
ROI_PEN = pg.mkPen("#2e9e4f", width=2)          # the selected ROI
CORNER_PIXELS = 7      # a polygon's corner marks, and how near a press takes one
# the shapes the *Polygon* button draws, chosen by a right-click on it
SHAPE_TOOLS = (("polygon", "Polygon"), ("freehand", "Freehand"), ("ellipse", "Ellipse"))
# a freehand path is thinned to the points that leave it more than this far
# from the line through the others: a drag gives a point per mouse event,
# hundreds of corners for a smooth outline that a few dozen draw as well
FREEHAND_PIXELS = 1.0
EXCLUDED_PEN = pg.mkPen("#8a8a8a", width=1)     # not used
EXCLUDED_ACTIVE_PEN = pg.mkPen("#8a8a8a", width=2)
OTHER_PEN = pg.mkPen("#ffb300", width=1)
# a segmenter's preview: proposed, not added -- grey and dashed, so it reads
# as provisional over any LUT; the ones the finder rejected only dotted
PREVIEW_PEN = pg.mkPen("#b0b0b0", width=1.5, style=Qt.DashLine)
PREVIEW_REJECTED_PEN = pg.mkPen("#8a8a8a", width=1, style=Qt.DotLine)
FRAME_PEN = pg.mkPen("#ffd54a", width=1)
TILE_PEN = pg.mkPen("#5a6a7a", width=1)         # the grid
TILE_HERE_PEN = pg.mkPen("#00c4ff", width=2)    # the tile being looked at
# what the per-region steps drew over the ROI (`Result.overlays`): a colour
# no outline or line uses, dotted, so it reads as a measurement's, not a shape
OVERLAY_COLOUR = "#ff9f1c"
OVERLAY_PEN = pg.mkPen(OVERLAY_COLOUR, width=2, style=Qt.DotLine)
# a polygon overlay is a region, not a line -- a fitted blur's band, say --
# so it is shaded: translucent enough that the picture shows through and
# that where two overlap reads darker, with a thin edge of the same colour
OVERLAY_FILL_ALPHA = 0.2
OVERLAY_EDGE_PEN = pg.mkPen(OVERLAY_COLOUR, width=1)
STALE_COLOUR = "#c07000"        # an ROI whose evaluation is out of date
DETAIL_NM = 3000.0            # the zoom's width to start with
DEFAULT_TILE_NM = 5000.0      # a tile to start from
RIM_PIXELS = 6.0              # how near the outline a click must be to select
# the rotation handle: its dot's size, its stem's length past the ROI, and
# the step Shift snaps a turn to
HANDLE_PIXELS = 12.0
HANDLE_STEM_PIXELS = 26.0
HANDLE_COLOUR = "#2e9e4f"               # the selected ROI's green
HANDLE_PEN = pg.mkPen(HANDLE_COLOUR, width=2)
SNAP_DEGREES = 15.0
# a pane with more ROIs than this in view draws a dot at each centre instead
# of its outline: past it the outlines are a tangle and cost a second a redraw
OUTLINE_LIMIT = 1000
# Track ROIs in a picture of tracks (`emphasised`): their width in the
# layer's line widths, the selected one's white rim in pixels each side, how
# grey and how dark an unused one is, and how much the other tracks dim
ROI_WIDTH = 2.0
RIM_WIDTH = 1.5
UNUSED_SATURATION = 0.15
UNUSED_TONE = 0.55
OTHERS_DIM = 0.8
# the status line counts the ROIs waiting on the evaluation only up to this
# many: counting means checking every one, the cost the list no longer pays
COUNT_LIMIT = 2000


# a line's marks, in screen pixels: the head at its end and the ring at its
# start, so that the way it goes reads at any zoom and on a short line too
ARROW_HEAD_PIXELS = 11.0
START_RING_PIXELS = 4.0
RING_POINTS = 13


def thin_path(points, tolerance: float) -> np.ndarray:
    """The points of a drawn path that matter: Ramer-Douglas-Peucker, each
    point dropped that lies within ``tolerance`` of the chord between those
    kept round it.  For a closed outline the chord runs from the first point
    to the farthest from it, then back."""
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 4:
        return p

    def simplify(seg):
        keep = np.zeros(len(seg), bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(seg) - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a, b = seg[i], seg[j]
            d = b - a
            n = float(np.hypot(*d))
            q = seg[i + 1:j] - a
            dist = (np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / n if n > 0
                    else np.hypot(q[:, 0], q[:, 1]))
            k = int(np.argmax(dist))
            if dist[k] > tolerance:
                keep[i + 1 + k] = True
                stack += [(i, i + 1 + k), (i + 1 + k, j)]
        return seg[keep]

    far = int(np.argmax(np.hypot(*(p - p[0]).T)))
    there = simplify(p[:far + 1])
    back = simplify(np.vstack([p[far:], p[:1]]))
    return np.vstack([there, back[1:-1]])


def ellipse_handles(ellipse) -> list:
    """An ellipse's four handles (`ROI.ellipse`): the ends of its first
    semi-axis, then of its second -- what a drag turns and stretches it by."""
    c = np.asarray(ellipse["center"], float)
    a, b = ellipse["axes"]
    t = np.radians(ellipse.get("tilt", 0.0))
    u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    return [(c + a * u).tolist(), (c - a * u).tolist(),
            (c + b * v).tolist(), (c - b * v).tolist()]


def arrow(line, pixel: Optional[float] = None):
    """A line marked with which way it goes: a ring at its start and a head
    at its end -- ``o--->``.  ``pixel`` is the pane's pixel size in nm, so
    the marks keep their size on the screen; None sizes them by the line, as
    a picture without a pane has to.  The head is never more than half the
    line, so a short line still shows where it starts."""
    (x0, y0), (x1, y1) = np.asarray(line, float)
    d = np.array([x1 - x0, y1 - y0])
    length = float(np.hypot(*d)) or 1.0
    unit = d / length
    side = np.array([-unit[1], unit[0]])
    head = ARROW_HEAD_PIXELS * pixel if pixel else 0.18 * length
    ring = START_RING_PIXELS * pixel if pixel else 0.05 * length
    head = min(head, 0.5 * length)
    left = np.array([x1, y1]) - head * unit + 0.5 * head * side
    right = np.array([x1, y1]) - head * unit - 0.5 * head * side
    t = np.linspace(0, 2 * np.pi, RING_POINTS)
    xs = [x0 + ring * unit[0], x1, np.nan, left[0], x1, right[0], np.nan,
          *(x0 + ring * np.cos(t))]
    ys = [y0 + ring * unit[1], y1, np.nan, left[1], y1, right[1], np.nan,
          *(y0 + ring * np.sin(t))]
    return xs, ys


# what selecting an ROI does to the main picture (`link_mode`): the 2D view
# left alone, centred on the ROI, or given the ROI as its own -- which the
# 3D view's box follows (`ROIProject.view_region`)
LINK_CHOICES = (("off", "off"), ("centred", "centre"), ("ROI, in 3D too", "roi"))


def link_mode(navigation: dict) -> str:
    """The *2D view* choice kept with the project.  Files from before it
    carry the tick *show in the 2D view*, which was the centring alone."""
    mode = navigation.get("link_2d")
    if mode in {key for _, key in LINK_CHOICES}:
        return mode
    return "centre" if navigation.get("follow_2d") else "off"


def emphasised(snapshot, fov, marks, base=None) -> np.ndarray:
    """The picture of tracks with the ROIs' tracks marked in it, not over it.

    ``base`` is the picture to mark them in, RGB on ``fov`` -- every layer
    the pane draws -- or None for ``snapshot``'s own.

    ``marks`` is ``[(rows_of, style)]``, drawn in that order: the rows
    ``rows_of(locs)`` picks drawn again `ROI_WIDTH` times as wide -- in
    their own colours when ``style`` is ``"used"``, greyish when
    ``"unused"``, and with a white rim round them as well when the style
    ends in ``" selected"``.  The
    other tracks are dimmed a little (`OTHERS_DIM`), never much: they are
    what the next track is picked from.  A line of one colour over a track,
    the way a shape's outline is drawn, hid the track's own colours, which
    a track coloured by time is looked at for."""
    from dataclasses import replace
    rgb = snapshot.image(fov)[0] if base is None else base
    rgb = np.asarray(rgb, float) * OTHERS_DIM
    keep = np.asarray(snapshot.mask, bool)
    width = snapshot.settings.line_width

    def draw(rows, line_width):
        mask = np.zeros(len(snapshot.locs), bool)
        rows = np.asarray(rows, dtype=np.int64)
        mask[rows[rows < len(mask)]] = True
        mask &= keep
        if not mask.any():
            return None, None
        settings = replace(snapshot.settings, line_width=line_width)
        over, planes = replace(snapshot, mask=mask, known_indices=None,
                               settings=settings, memo={}).image(fov)
        weight = np.asarray(planes.weight, float)[..., None]
        alpha = np.clip(weight, 0, 1)
        if planes.color is not None:
            # coloured by a column: each line's own colour at full strength,
            # whatever the contrast -- the subset's contrast, set on these
            # few lines alone, made them darker than in the picture
            colour = np.asarray(planes.color, float) / np.maximum(weight, 1e-12)
            return colour * alpha, alpha
        return np.asarray(over, float), alpha

    for rows_of, style in marks:
        rows = rows_of(snapshot.locs)
        if style.endswith("selected"):
            _, alpha = draw(rows, width * ROI_WIDTH + 2 * RIM_WIDTH)
            if alpha is not None:
                rgb = rgb * (1 - alpha) + alpha
        over, alpha = draw(rows, width * ROI_WIDTH)
        if over is None:
            continue
        if style.startswith("unused"):
            # grey at the colour's brightness: a mean would turn a pure red
            # nearly black, and an unused track must stay as easy to see
            grey = over.max(axis=-1, keepdims=True)
            over = UNUSED_TONE * (grey + UNUSED_SATURATION * (over - grey))
        # premultiplied: the coverage is in it already, laid over what the
        # coverage leaves of the rest
        rgb = rgb * (1 - alpha) + over
    return np.clip(rgb, 0, 1).astype(np.float32)


SCALE_BAR_COLOUR = (255, 255, 255)


def scale_bar_length(most: float) -> float:
    """The longest of 1, 2 and 5 times a power of ten that is at most ``most``."""
    if not np.isfinite(most) or most <= 0:
        return 0.0
    power = 10.0 ** np.floor(np.log10(most))
    return float(max(k * power for k in (1, 2, 5) if k * power <= most * (1 + 1e-9)))


def scale_bar_text(length_nm: float) -> str:
    return (f"{length_nm / 1000:g} \u00b5m" if length_nm >= 1000
            else f"{length_nm:g} nm")


class ImagePane(QWidget):
    """One rendered quadrant: an image, outlines over it, and clicks."""

    clicked = Signal(float, float)
    # the second press of a double-click, which never makes a click: the
    # first press already did
    double_clicked = Signal(float, float)
    # a corner of the shown polygon or a line's end dragged: where to, and
    # where let go -- NaN when it never moved, which is then a click as well
    # (`grab` decides whether a press takes a point)
    corner_moved = Signal(float, float)
    corner_dropped = Signal(float, float)
    right_clicked = Signal(float, float)   # a right click, where (a corner goes)
    moved = Signal(float, float)           # only while `tracking` is on
    zoomed = Signal(float)
    panned = Signal(float, float)          # how far to move the view, in nm
    # the rotation handle dragged: degrees the picture has turned with the
    # mouse since the press (anticlockwise in data coordinates), and whether
    # Shift is held; `turned` once, at the release
    turning = Signal(float, bool)
    turned = Signal(float, bool)

    def __init__(self, title: str, zoomable: bool = False, pannable: bool = False,
                 parent=None, scale_bar: bool = False):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(1)
        self.label = QLabel(title)
        self.label.setStyleSheet("color: gray; font-weight: bold")
        # a long summary (an ROI of a track) is cut, never widens the pane
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.label)
        self.graphics = pg.GraphicsLayoutWidget()
        self.view = self.graphics.addViewBox(lockAspect=True, invertY=True, enableMenu=False,
                                             enableMouse=False)
        fill_canvas(self.graphics)          # the picture reaches the pane's edges
        # Everything drawn in data coordinates is a child of one group, which
        # carries the turn of a rotated ROI (`set_turn`): the picture, the
        # outlines, the lines and their names turn as one, and a click is
        # mapped back through it (`_data_at`), so what is drawn is stored in
        # absolute nm whether or not the pane is turned
        self.content = pg.ItemGroup()
        self.view.addItem(self.content)
        self.turn: Optional[tuple] = None        # (centre, degrees), or None
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setParentItem(self.content)
        self.shapes = {name: pg.PlotDataItem(pen=pen, connect="finite")
                       for name, pen in (("preview", PREVIEW_PEN),
                                         ("preview_rejected", PREVIEW_REJECTED_PEN),
                                         ("others", OTHER_PEN), ("excluded", EXCLUDED_PEN),
                                         ("excluded_active", EXCLUDED_ACTIVE_PEN),
                                         ("roi", ROI_PEN), ("draft", DRAFT_PEN),
                                         *((f"line{i}", pen)
                                           for i, pen in enumerate(LINE_PENS)),
                                         ("drawing", DRAWING_PEN), ("frame", FRAME_PEN),
                                         ("tiles", TILE_PEN), ("tile", TILE_HERE_PEN),
                                         ("overlay", OVERLAY_PEN))}
        for name, colour in (("centres", OTHER_PEN.color()),
                             ("centres_excluded", EXCLUDED_PEN.color())):
            self.shapes[name] = pg.PlotDataItem(pen=None, symbol="o", symbolSize=3,
                                                symbolPen=None, symbolBrush=colour)
        self.shapes["overlay_points"] = pg.PlotDataItem(
            pen=None, symbol="+", symbolSize=9, symbolPen=pg.mkPen(OVERLAY_COLOUR, width=2),
            symbolBrush=None)
        # a polygon's corners, which a drag moves: squares of fixed size
        self.shapes["corners"] = pg.PlotDataItem(
            pen=None, symbol="s", symbolSize=CORNER_PIXELS, symbolPen=ROI_PEN.color(),
            symbolBrush=pg.mkBrush(0, 0, 0, 0))
        for item in self.shapes.values():
            item.setParentItem(self.content)
        # the rotation handle, in the pane's own (unturned) coordinates: a
        # stem up from the ROI and a dot to drag, as a drawing program has
        self.handle_stem = pg.PlotDataItem(pen=HANDLE_PEN)
        self.handle_dot = pg.ScatterPlotItem(size=HANDLE_PIXELS, pen=HANDLE_PEN,
                                             brush=pg.mkBrush(HANDLE_COLOUR))
        for item in (self.handle_stem, self.handle_dot):
            item.setZValue(10)
            self.view.addItem(item)
        # a scale bar in the bottom-left corner, unturned: the ROI pane
        # changes its magnification (a track is fitted into it), and without
        # one nothing said how large what it showed was
        self.scale_bar = scale_bar
        self.bar = pg.PlotDataItem(pen=pg.mkPen(SCALE_BAR_COLOUR, width=3))
        self.bar_text = pg.TextItem(color=SCALE_BAR_COLOUR, anchor=(0, 1))
        for item in (self.bar, self.bar_text):
            item.setZValue(9)
            item.setVisible(False)
            self.view.addItem(item)
        self.view.sigRangeChanged.connect(lambda *_: self._place_scale_bar())
        self.handle: Optional[tuple] = None      # (centre, reach in nm) when shown
        self._turning: Optional[float] = None    # the mouse's angle at the press
        self._turned = 0.0
        layout.addWidget(self.graphics)
        self.texts: list = []          # the lines' names, at their ends
        self.fills: list = []          # the polygon overlays, one item each
        self.title = title
        self.width_nm = DETAIL_NM
        self.zoomable = zoomable
        self.pannable = pannable
        self.fov: Optional[FieldOfView] = None
        self._press = None
        self._last = None
        self._dragged = False
        self.tracking = False
        # set by the window: called with a press's data point, True when it
        # takes a corner of the shown polygon, which the drag then moves
        self.grab = None
        self._holding = None          # where the press that took a point was
        self._held_still = True
        self.graphics.viewport().installEventFilter(self)

    def set_tracking(self, on: bool) -> None:
        """Report the mouse without a button held, for a rubber line."""
        self.tracking = bool(on)
        self.graphics.viewport().setMouseTracking(bool(on))

    def _data_at(self, position):
        """The data coordinates under a point of the widget: through the
        turn, when the pane is turned."""
        return self.content.mapFromScene(self.graphics.mapToScene(position.toPoint()))

    def _view_at(self, position):
        """The pane's own coordinates under a point of the widget, unturned."""
        return self.view.mapSceneToView(self.graphics.mapToScene(position.toPoint()))

    # -------------------------------------------------------------- turning
    def set_turn(self, centre, degrees: Optional[float]) -> None:
        """Show the data turned by ``-degrees`` about ``centre``, so that a
        structure at ``degrees`` lies along +x (`regions.SiteFrame`); None
        shows it as it is.  Only the transform changes, so the picture turns
        at once while the handle is dragged; `render` covers enough of the
        data for any angle."""
        from PySide6.QtGui import QTransform
        if degrees is None or centre is None:
            self.turn = None
            self.content.setTransform(QTransform())
            return
        cx, cy = (float(v) for v in centre)
        self.turn = (np.array([cx, cy]), float(degrees))
        t = QTransform()
        t.translate(cx, cy)
        t.rotate(-float(degrees))
        t.translate(-cx, -cy)
        self.content.setTransform(t)

    def show_handle(self, centre=None, reach: float = 0.0, turned: float = 0.0) -> None:
        """The rotation handle over ``centre``, past ``reach`` nm of it
        (straight up, or ``turned`` degrees round while it is dragged);
        no centre hides it."""
        if centre is None or self.fov is None:
            self.handle = None
            self.handle_stem.setData([], [])
            self.handle_dot.setData([], [])
            return
        centre = np.asarray(centre, float)
        self.handle = (centre, float(reach))
        p = self.fov.pixelsize
        a = np.radians(-90.0 + turned)          # up on a screen whose y points down
        unit = np.array([np.cos(a), np.sin(a)])
        start = centre + unit * reach
        end = centre + unit * (reach + HANDLE_STEM_PIXELS * p)
        self.handle_stem.setData([start[0], end[0]], [start[1], end[1]])
        self.handle_dot.setData([end[0]], [end[1]])

    def _on_handle(self, position) -> bool:
        if self.handle is None or self.fov is None:
            return False
        dot = self.handle_dot.data
        if not len(dot):
            return False
        p = self._view_at(position)
        x, y = float(dot["x"][0]), float(dot["y"][0])
        return float(np.hypot(p.x() - x, p.y() - y)) <= HANDLE_PIXELS * self.fov.pixelsize

    def _mouse_angle(self, position) -> float:
        p = self._view_at(position)
        c = self.handle[0]
        return float(np.degrees(np.arctan2(p.y() - c[1], p.x() - c[0])))

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        from PySide6.QtCore import QEvent
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton \
                and self._on_handle(event.position()):
            self._turning = self._mouse_angle(event.position())
            self._turned = 0.0
            return True
        if self._turning is not None and kind in (QEvent.MouseMove,
                                                   QEvent.MouseButtonRelease):
            delta = self._mouse_angle(event.position()) - self._turning
            delta = (delta + 180.0) % 360.0 - 180.0
            shift = bool(event.modifiers() & Qt.ShiftModifier)
            if kind == QEvent.MouseMove:
                self._turned = delta
                self.turning.emit(delta, shift)
            else:
                self._turning = None
                self.turned.emit(delta, shift)
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.RightButton \
                and self.fov is not None:
            p = self._data_at(event.position())
            self.right_clicked.emit(p.x(), p.y())
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton \
                and self.grab is not None and self.fov is not None:
            p = self._data_at(event.position())
            if self.grab(p.x(), p.y()):
                self._holding = event.position()
                self._held_still = True
                return True
        if self._holding is not None and kind in (QEvent.MouseMove,
                                                  QEvent.MouseButtonRelease):
            p = self._data_at(event.position())
            # still while it never went further than a click's wobble: a
            # freehand outline ends where it began, and is no click
            if (event.position() - self._holding).manhattanLength() > 3:
                self._held_still = False
            still = self._held_still
            if kind == QEvent.MouseMove:
                if not still:
                    self.corner_moved.emit(p.x(), p.y())
            else:
                self._holding = None
                if still:              # a click on the point, not a drag
                    self.corner_dropped.emit(float("nan"), float("nan"))
                    self.clicked.emit(p.x(), p.y())
                else:
                    self.corner_dropped.emit(p.x(), p.y())
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self._press = self._last = event.position()
            self._dragged = False
        elif kind == QEvent.MouseMove and self.tracking and self.fov is not None:
            p = self._data_at(event.position())
            self.moved.emit(p.x(), p.y())
            return False
        elif kind == QEvent.MouseMove and self._press is not None and self.pannable:
            # drag to move the view; a click that never moves still counts
            delta = event.position() - self._last
            if self._dragged or (event.position() - self._press).manhattanLength() > 3:
                self._dragged = True
                self._last = event.position()
                if self.fov is not None:
                    self.panned.emit(-delta.x() * self.fov.pixelsize,
                                     -delta.y() * self.fov.pixelsize)
                return True
        elif kind == QEvent.MouseButtonRelease and self._press is not None:
            moved = (event.position() - self._press).manhattanLength()
            dragged, self._press, self._dragged = self._dragged, None, False
            if not dragged and moved <= 3 and self.fov is not None:
                p = self._data_at(event.position())
                self.clicked.emit(p.x(), p.y())
                return True
        elif kind == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton \
                and self.fov is not None:
            p = self._data_at(event.position())
            self.double_clicked.emit(p.x(), p.y())
            return True
        elif kind == QEvent.Wheel and self.zoomable:
            steps = event.angleDelta().y() / 120.0
            self.width_nm = float(np.clip(self.width_nm * 1.2 ** -steps, 50.0, 1e7))
            self.zoomed.emit(self.width_nm)
            return True
        return super().eventFilter(obj, event)

    def render(self, view, x0: float, x1: float, y0: float, y1: float,
               emphasis=None) -> None:
        """The picture of ``x0..x1, y0..y1``; ``emphasis``, marks of track
        ROIs to draw into it (`emphasised`).

        ``view`` is ``(layers, state)``: the layers' snapshots to add up, as
        the main view does (`ROIProject.view`), and the state of the layer
        the ROIs follow, whose tracks the marks pick."""
        from ..layer_state import render_panels
        layers, state = view
        nx, ny = canvas_pixels(self.graphics)
        shown = FieldOfView.fit((x0, x1), (y0, y1), nx, ny)
        fov = shown
        if self.turn is not None:
            # a turned picture must still fill the pane at any angle: the
            # data round its centre out to the pane's corners, at the same
            # pixel size -- twice the pixels, rendered once per redraw, and
            # none while the handle turns it
            k = np.sqrt(2.0)
            cx, cy = 0.5 * (shown.x0 + shown.x1), 0.5 * (shown.y0 + shown.y1)
            hx, hy = k * 0.5 * (shown.x1 - shown.x0), k * 0.5 * (shown.y1 - shown.y0)
            half = max(hx, hy)
            fov = FieldOfView.fit((cx - half, cx + half), (cy - half, cy + half),
                                  int(np.ceil(k * max(nx, ny))),
                                  int(np.ceil(k * max(nx, ny))))
        (rgb,), _ = render_panels(layers, fov)
        if emphasis is not None:
            rgb = emphasised(state.snapshot(), fov, emphasis, base=rgb)
        self.image.setImage(np.ascontiguousarray(rgb), levels=[0, 1], autoLevels=False)
        self.image.setRect(QRectF(fov.x0, fov.y0, fov.x1 - fov.x0, fov.y1 - fov.y0))
        self.view.setRange(QRectF(shown.x0, shown.y0, shown.x1 - shown.x0,
                                  shown.y1 - shown.y0), padding=0)
        self.fov = fov
        self._place_scale_bar()

    def _place_scale_bar(self) -> None:
        """A bar of a round length, about a fifth of the pane's width."""
        on = self.scale_bar and self.fov is not None
        self.bar.setVisible(on)
        self.bar_text.setVisible(on)
        if not on:
            return
        (x0, x1), (y0, y1) = self.view.viewRange()
        width = x1 - x0
        if not np.isfinite(width) or width <= 0:
            return
        length = scale_bar_length(width / 5)
        margin = 0.05 * width
        bx, by = x0 + margin, max(y0, y1) - margin
        self.bar.setData([bx, bx + length], [by, by])
        self.bar_text.setText(scale_bar_text(length))
        self.bar_text.setPos(bx, by - 0.01 * width)

    def clipboard_image(self):
        """The pane as it is on screen, outlines and all: the outlines are
        what this window is for, and the plain picture is the render's."""
        return self.graphics.grab().toImage() if self.fov is not None else None

    def clear(self) -> None:
        self.image.clear()
        self.fov = None
        self._place_scale_bar()
        for item in self.shapes.values():
            item.setData([], [])
        self.label_lines([])
        self.show_handle()

    def label_lines(self, labels) -> None:
        """Names at the lines' ends: ``[(x, y, text, colour, bold)]``."""
        for item in self.texts:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.texts = []
        for x, y, text, colour, bold in labels:
            item = pg.TextItem(text, color=colour, anchor=(0, 1))
            if bold:
                font = item.textItem.font()
                font.setBold(True)
                item.setFont(font)
            item.setPos(x, y)
            item.setParentItem(self.content)      # turned with the line, kept upright
            self.texts.append(item)

    def fill_polygons(self, polygons=()) -> None:
        """Shaded polygons, ``[(n, 2) corners in nm, ...]``, in place of the
        last ones.  An item each, not one path: one path's fill rule would
        cut a hole where two overlap, or hide that they do.  They are
        stacked just over the picture, under every outline and line, and
        turn with it as children of `content`."""
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QPolygonF
        from PySide6.QtWidgets import QGraphicsPolygonItem
        for item in self.fills:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.fills = []
        colour = QColor(OVERLAY_COLOUR)
        colour.setAlphaF(OVERLAY_FILL_ALPHA)
        for corners in polygons:
            item = QGraphicsPolygonItem(
                QPolygonF([QPointF(float(x), float(y)) for x, y in corners]))
            item.setPen(OVERLAY_EDGE_PEN)
            item.setBrush(colour)
            item.setParentItem(self.content)
            item.stackBefore(self.shapes["preview"])    # the first outline drawn
            self.fills.append(item)

    def draw(self, name: str, xs=None, ys=None) -> None:
        item = self.shapes[name]
        if xs is None or len(xs) == 0:
            item.setData([], [])
        else:
            item.setData(np.asarray(xs, float), np.asarray(ys, float), connect="finite")

    def note(self, text: str = "") -> None:
        """A word after the pane's title: why it shows dots, say."""
        self.label.setText(f"{self.title} - {text}" if text else self.title)


class ROIList(QAbstractTableModel):
    """The ROIs as the list shows them, a row made only when it is shown.

    Whether an ROI waits on the evaluation is a signature of its data and
    the steps, about 0.15 ms an ROI: checked as a row is drawn and kept
    until the next `reset`, rather than for every ROI on every refresh.
    """

    HEADERS = ("ROI", "file", "use", "annotations")

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.ids: list = []
        self.row_of: dict = {}
        self.numbers: dict = {}
        self._steps = None
        self._waiting: dict = {}

    def reset(self, project) -> None:
        self.beginResetModel()
        self.ids = project.ordered_ids()        # as sorted (`ROIProject.sort`)
        kind = getattr(self.window, "kind", "all")
        if kind != "all":
            # shapes, or the ROIs of an id (tracks, clusters) alone
            self.ids = [i for i in self.ids if project.rois[i].spatial == (kind == "shapes")]
        self.row_of = {roi_id: i for i, roi_id in enumerate(self.ids)}
        self.numbers = project.numbers()
        self._waiting = {}
        try:
            self._steps = project.resolved()
        except Exception:
            self._steps = None
        self.endResetModel()

    def waiting(self, roi_id) -> bool:
        """Whether this ROI's numbers are older than its data or the steps:
        a list that does not say so invites reading last week's answer."""
        found = self._waiting.get(roi_id)
        if found is None:
            project = self.window.project
            roi = project.rois.get(roi_id)
            found = False
            if roi is not None and roi.use and self._steps:
                try:
                    found = bool(project.stale_steps(roi_id, self._steps))
                except Exception:
                    found = False
            self._waiting[roi_id] = found
        return found

    def rowCount(self, parent=QModelIndex()) -> int:          # noqa: N802 (Qt's)
        return 0 if parent.isValid() else len(self.ids)

    def columnCount(self, parent=QModelIndex()) -> int:       # noqa: N802 (Qt's)
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):  # noqa: N802
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.HEADERS[section]
        return None

    def flags(self, index):
        out = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        return out | Qt.ItemIsUserCheckable if index.column() == 2 else out

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.ids):
            return None
        roi_id = self.ids[index.row()]
        project = self.window.project
        roi = project.rois.get(roi_id)
        if roi is None:
            return None
        column = index.column()
        if column == 2:
            if role == Qt.CheckStateRole:
                return Qt.Checked if roi.use else Qt.Unchecked
            if role == Qt.ToolTipRole:
                return "include this ROI when the per-region steps run (space toggles it)"
            return None
        if column == 3:
            # the keywords in the order of the lists, so a column reads alike
            if role in (Qt.DisplayRole, Qt.ToolTipRole):
                order = list(project.annotation_lists)
                names = sorted(roi.annotations, key=lambda n: (
                    order.index(n) if n in order else len(order), n))
                if role == Qt.ToolTipRole:
                    return "\n".join(f"{n}: {roi.annotations[n]}" for n in names) or None
                return ", ".join(roi.annotations[n] for n in names)
            return None
        if role == Qt.DisplayRole:
            return str(self.numbers.get(roi_id, "")) if column == 0 else str(
                project.file_number(roi.file_id))
        if role == Qt.ForegroundRole:
            if not roi.use:
                return pg.mkColor("#8a8a8a")
            if self.waiting(roi_id):
                return pg.mkColor(STALE_COLOUR)
        if role == Qt.ToolTipRole and roi.use and self.waiting(roi_id):
            return ("the data or the steps' parameters have changed since "
                    "this ROI was measured")
        return None

    def setData(self, index, value, role=Qt.EditRole) -> bool:  # noqa: N802
        if role != Qt.CheckStateRole or index.column() != 2:
            return False
        self.window._set_use(self.ids[index.row()], Qt.CheckState(value) == Qt.Checked)
        return True


class ROIManagerWindow(QMainWindow):
    changed = Signal()          # ROIs added, removed or toggled
    selected = Signal(object)   # the ROI now selected, measured or not
    selection_changed = Signal()  # the rows selected in the list (`ROIProject.selected`)
    draft_measured = Signal()   # the draft's numbers came, or went with the draft

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        from .help_window import attach_help
        attach_help(self, 'Panels/ROI manager')
        self.setWindowFlag(Qt.Window, True)      # a window, not a child widget
        self.setWindowTitle("SMAPpy ROI manager")
        self.session = session
        self.active: Optional[str] = None
        self.draft: Optional[np.ndarray] = None
        self.draft_polygon: Optional[list] = None
        self.draft_ellipse: Optional[dict] = None    # `ROI.ellipse`, for a draft
        # a draft's ranges (`ROI.ranges`), none until set in *ranges*; *Add*
        # hands them to the ROI
        self.draft_ranges: dict = {}
        self.draft_lines: dict = {}              # the draft's, as `ROI.lines`
        self.draft_angle = 0.0                   # the draft's, as `ROI.angle`
        self._turn_base: Optional[float] = None  # the angle as a handle drag began
        # a drafted ROI of a track (`ROIProject.drafts_tracks`), an unnumbered
        # `ROI` to draw it by; read through `draft_track`, so that whatever
        # drops the draft drops it too
        self._draft_track = None
        self.drawing: Optional[str] = None       # "polygon" or "line"
        self._points: list = []
        self._hover: Optional[np.ndarray] = None
        self.zoom_center: Optional[np.ndarray] = None
        self._loading = False
        # the window the evaluators' figures are drawn in, kept so that
        # walking down the list redraws them in place instead of burying the
        # screen; made on first use
        self._site = None
        self._evaluating = False
        # the draft measured before *Add* (`_measure_draft`): what it was
        # measured as (`_draft_key`) and its record; dropped as soon as the
        # draft changes
        self._draft_measure: Optional[dict] = None
        # a moment after the draft last changed, so a click followed by a
        # drag or a second click measures once; the timer's signal, never
        # `QTimer.singleShot` with a callable (CLAUDE.md)
        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.setInterval(DRAFT_DELAY_MS)
        self._draft_timer.timeout.connect(self._measure_draft)
        self._reaches: dict = {}     # ROI id -> (its polygon, how far it reaches)

        self.file_pane = ImagePane("file")
        self.zoom_pane = ImagePane("zoom", zoomable=True, pannable=True)
        self.roi_pane = ImagePane("ROI", zoomable=True, scale_bar=True)

        # tiles: a grid over the whole file, walked one square at a time, so a
        # dataset can be gone through systematically instead of by eye
        file_column = QWidget()
        flayout = QVBoxLayout(file_column)
        flayout.setContentsMargins(0, 0, 0, 0)
        flayout.addWidget(self.file_pane, 1)
        self.file_bar = QWidget()
        trow = QHBoxLayout(self.file_bar)
        trow.setContentsMargins(0, 0, 0, 0)
        trow.setSpacing(3)
        self.tiles_button = QPushButton("Tiles")
        self.tiles_button.setCheckable(True)
        self.tiles_button.setToolTip("cover the file with a grid; click a tile's edge "
                                     "to look at it, the arrow keys walk through them")
        self.tiles_button.clicked.connect(self._on_tiles)
        self.tile_size = QDoubleSpinBox(minimum=100, maximum=1e7, decimals=0, suffix=" nm")
        self.tile_size.setSingleStep(1000)
        self.tile_size.setKeyboardTracking(False)
        self.tile_size.setToolTip("the side of one tile")
        self.tile_size.valueChanged.connect(self._on_tile_size)
        self.tile_label = QLabel("")
        self.tile_label.setStyleSheet("color: gray")
        self.previous_tile = QPushButton("<")
        self.previous_tile.setToolTip("the tile before this one (left arrow)")
        self.previous_tile.clicked.connect(lambda: self._step_tile(-1))
        self.next_tile = QPushButton(">")
        self.next_tile.setToolTip("the tile after this one (right arrow)")
        self.next_tile.clicked.connect(lambda: self._step_tile(1))
        for w in (self.tiles_button, self.tile_size, self.previous_tile,
                  self.next_tile, self.tile_label):
            trow.addWidget(w)
        trow.addStretch(1)
        flayout.addWidget(self.file_bar)

        lists = QWidget()
        llayout = QVBoxLayout(lists)
        llayout.setContentsMargins(2, 2, 2, 2)
        llayout.setSpacing(2)
        side = QHBoxLayout()
        side.setSpacing(6)
        file_side = QVBoxLayout()
        file_side.setSpacing(1)
        # What a click drafts and how large every ROI of a shape is: above
        # the files, which are seldom many, beside the list they shape.  It
        # was the Regions tab's, a window away from the clicks it decides
        file_side.addWidget(QLabel("<b>geometry</b>"))
        geometry = QFormLayout()
        geometry.setContentsMargins(0, 0, 0, 0)
        geometry.setVerticalSpacing(2)
        self.shape_box = QComboBox()
        self.shape_box.addItems(["circle", "square", "track"])
        self.shape_box.setToolTip("what a click drafts: a circle or square there, or "
                                  "the track drawn nearest it.  Until one is chosen, "
                                  "a track whenever the layer draws tracks")
        self.size_box = QDoubleSpinBox(minimum=1, maximum=1e6, decimals=0, suffix=" nm")
        self.size_box.setToolTip("circle diameter, or the side of a square")
        self.size_box.setKeyboardTracking(False)
        self.view_box = QDoubleSpinBox(minimum=0, maximum=1e6, decimals=0, suffix=" nm")
        self.view_box.setSpecialValueText("2 x ROI size")
        self.view_box.setToolTip("what the ROI image shows around the ROI")
        self.view_box.setKeyboardTracking(False)
        self._filling_geometry = False
        self.shape_box.currentTextChanged.connect(self._on_draft_shape)
        self.size_box.valueChanged.connect(self._on_geometry)
        self.view_box.valueChanged.connect(self._on_geometry)
        geometry.addRow("shape", self.shape_box)
        geometry.addRow("size", self.size_box)
        geometry.addRow("ROI view", self.view_box)
        file_side.addLayout(geometry)
        file_side.addSpacing(6)
        file_side.addWidget(QLabel("<b>files</b>"))
        self.files = QListWidget()
        self.files.currentRowChanged.connect(self._on_file)
        file_side.addWidget(self.files, 1)
        side.addLayout(file_side, 2)
        roi_side_list = QVBoxLayout()
        roi_side_list.setSpacing(1)
        heading = QHBoxLayout()
        heading.setSpacing(3)
        heading.addWidget(QLabel("<b>ROIs</b>"))
        # tracks beside shapes in one project: the list shows either, or both
        self.kind = "all"
        self.kind_box = QComboBox()
        for value, text in (("all", "all"), ("shapes", "shapes"), ("ids", "of an id")):
            self.kind_box.addItem(text, value)
        self.kind_box.setToolTip("which ROIs the list shows: all, those of a shape, "
                                 "or those of an id alone (a track)")
        self.kind_box.currentIndexChanged.connect(self._on_kind)
        heading.addWidget(self.kind_box)
        heading.addStretch(1)
        roi_side_list.addLayout(heading)
        self.table = QTableView()
        self.rows = ROIList(self)
        self.table.setModel(self.rows)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        # many at once, as a file browser selects: Shift-click a range,
        # Ctrl/Cmd-click one more or one less, Ctrl/Cmd+A all.  *Remove*,
        # *use* and the list's menu act on the selection; the panes show the
        # current row alone, so drawing and annotating stay on one ROI
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        # sized once, not to the contents: that would read every row
        header.setSectionResizeMode(QHeaderView.Fixed)
        header.setStretchLastSection(False)
        for column, width in enumerate((50, 35, 35, 120)):
            header.resizeSection(column, width)
        self.table.verticalHeader().setDefaultSectionSize(20)
        # A click moves the current row first and selects after, so the
        # selection says which ROI to show; a key (Shift+Down) selects first
        # and moves after, so there the current row does.  The current row's
        # move under a pressed button is left alone: a Ctrl-click that
        # unselects a row makes it current before it unselects it
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._on_select())
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._note_selection())
        self.table.selectionModel().currentRowChanged.connect(
            lambda *_: QApplication.mouseButtons() == Qt.NoButton and self._on_select())
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._list_menu)
        # a right click on the header sorts by one keyword list: the click
        # on *annotations* sorts by the first three together
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._header_menu)
        # a click on a column sorts by it, again the other way; on *ROI*, back
        # to the numbers.  The same order as Sort regions sets, and kept with it
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._sort_by_column)
        self._sorted_column = None
        # the annotations column takes what the list is given beyond the
        # numbers: with the lists below the pictures there is room for it
        header.setStretchLastSection(True)
        roi_side_list.addWidget(self.table, 1)
        side.addLayout(roi_side_list, 3)
        llayout.addLayout(side, 1)
        edits = QHBoxLayout()
        edits.setSpacing(3)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("remove the selected ROIs")
        self.remove_button.clicked.connect(self._remove)
        # the ROIs' own undo (`ROIProject.history`), not the main window's,
        # which is for tables: Ctrl+Z here never undoes a drift correction.
        # Short, so the row fits beside the 2D view's controls; the tooltip
        # names the edit ("undo: Remove ROI 3"), as Edit > Undo names the
        # table's step
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button = QPushButton("Redo")
        self.redo_button.clicked.connect(self.redo)
        # the main picture goes where the ROI is, on its file: the ROI image
        # here is small, and the 2D view is where it is worked on -- and,
        # put there as its ROI, the 3D view, whose box follows the 2D ROI
        link = QHBoxLayout()
        link.setSpacing(3)
        link.addWidget(QLabel("2D view"))
        self.link_2d = QComboBox()
        for text, key in LINK_CHOICES:
            self.link_2d.addItem(text, key)
        self.link_2d.setToolTip("what selecting an ROI does to the main picture: "
                                "off, nothing; centred, centre it on the ROI, on its "
                                "file; ROI, in 3D too, also make the ROI the 2D "
                                "view's ROI -- a line ROI along its line when it "
                                "has one -- so the 3D view shows it")
        self.link_2d.currentIndexChanged.connect(self._on_link_2d)
        # at the widths the controls need: stretched over the whole lists
        # side, a choice of three and a Remove were half a window wide
        link.addWidget(self.link_2d)
        # the 2D view's drawn region made an ROI: with the edits of the list
        self.from_region = QPushButton("Add drawn region")
        self.from_region.setToolTip("turn the rectangle, circle, line or polygon "
                                    "drawn in the 2D view into an ROI")
        self.from_region.clicked.connect(self._from_region)
        link.addSpacing(16)
        self._link_row = link             # under the zoom (below), not the lists
        edits.addWidget(self.remove_button)
        edits.addWidget(self.undo_button)
        edits.addWidget(self.redo_button)
        edits.addSpacing(12)
        edits.addWidget(self.from_region)
        edits.addStretch(1)
        roi_side_list.addLayout(edits)          # under the list they act on
        # what the user says of the selected ROI: a keyword from each list,
        # a key per ROI (`roi_annotate`), and *use*
        from .roi_annotate import AnnotationPanel
        self.annotation = AnnotationPanel(self)
        self.annotate_side = CollapsibleSection("annotate", self.annotation, expanded=True)
        # shown only while a segmenter's preview is drawn: Run adds it, a
        # new preview replaces it, and this is the way to have neither
        self.add_preview_button = QPushButton("Add previewed ROIs")
        self.add_preview_button.setToolTip("add the grey ROIs as the Preview "
                                           "proposed them, without running the "
                                           "segmenter again")
        self.add_preview_button.clicked.connect(self._add_preview)
        self.clear_preview_button = QPushButton("Discard preview")
        self.clear_preview_button.setToolTip("remove the grey ROIs a segmenter's "
                                             "Preview proposed, adding none of them")
        self.clear_preview_button.clicked.connect(self.session.clear_preview)
        previews = QHBoxLayout()
        previews.addWidget(self.add_preview_button)
        previews.addWidget(self.clear_preview_button)
        for button in (self.add_preview_button, self.clear_preview_button):
            button.setVisible(False)
        llayout.addLayout(previews)
        # the platform's keys, and Ctrl+Shift+Z everywhere, as the main window
        # has them; once each, since two shortcuts on one key fire neither
        keys = [(QKeySequence(QKeySequence.Undo), self.undo),
                (QKeySequence(QKeySequence.Redo), self.redo)]
        if QKeySequence("Ctrl+Shift+Z") not in (k for k, _ in keys):
            keys.append((QKeySequence("Ctrl+Shift+Z"), self.redo))
        for sequence, slot in keys:
            shortcut = QShortcut(sequence, self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(slot)
        toggle = QShortcut(QKeySequence(Qt.Key_Space), self)
        toggle.setContext(Qt.WindowShortcut)
        toggle.activated.connect(self._toggle)
        cancel = QShortcut(QKeySequence(Qt.Key_Escape), self)
        cancel.setContext(Qt.WindowShortcut)
        cancel.activated.connect(self._cancel_drawing)
        for key, step in ((Qt.Key_Right, 1), (Qt.Key_Left, -1)):
            walk = QShortcut(QKeySequence(key), self)
            walk.setContext(Qt.WindowShortcut)
            walk.activated.connect(lambda step=step: self._step_tile(step))
        for key, step in ((Qt.Key_Down, 1), (Qt.Key_Up, -1)):
            walk = QShortcut(QKeySequence(key), self)
            walk.setContext(Qt.WindowShortcut)
            walk.activated.connect(lambda step=step: self.step_roi(step))

        roi_side = QWidget()
        rlayout = QVBoxLayout(roi_side)
        rlayout.setContentsMargins(0, 0, 0, 0)
        # One row under the ROI image -- near *annotate*, where the mouse
        # already is -- of what to draw (the shape, then the line), how the
        # ROI is turned, and *Add*.  Each drawing button draws on a left
        # click and offers its choices and its clearing on a right click,
        # as the main view's ROI button does, so the row holds two buttons
        # where it held a box and five
        self.roi_bar = QWidget()
        tools = QHBoxLayout(self.roi_bar)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(3)
        self.polygon_button = QPushButton("Polygon")
        self.polygon_button.setCheckable(True)
        self.polygon_button.setToolTip("draw the ROI's own shape in this image; "
                                       "right-click: polygon, freehand or ellipse, "
                                       "or clear the shape.  Escape cancels")
        self.polygon_button.clicked.connect(lambda: self._start_drawing(self.shape_tool))
        self.polygon_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.polygon_button.customContextMenuRequested.connect(
            lambda pos: self._menu_at(self.shape_menu, self.polygon_button, pos))
        # the menus are made once and refilled before they open, so their
        # entries exist while the window does (its help page names them)
        from PySide6.QtWidgets import QMenu
        self.shape_menu = QMenu("Shape", self)
        self.shape_menu.aboutToShow.connect(self._fill_shape_menu)
        self.line_menu = QMenu("Line", self)
        self.line_menu.aboutToShow.connect(self._fill_line_menu)
        self._fill_shape_menu()
        # the named lines (`ROI.lines`): the button draws the chosen one
        # and is named after it; a right-click chooses, reverses or clears
        self._line_names: list = []
        self.line_button = QPushButton("Line")
        self.line_button.setCheckable(True)
        self.line_button.setToolTip("two clicks, start then end: the chosen line, its "
                                    "angle and length a column of the results (L); "
                                    "right-click: which line (Shift+L the next), "
                                    "reverse (R) or clear it")
        self.line_button.clicked.connect(lambda: self._start_drawing("line"))
        self.line_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.line_button.customContextMenuRequested.connect(
            lambda pos: self._menu_at(self.line_menu, self.line_button, pos))
        self._fill_line_menu()
        tools.addWidget(self.polygon_button)
        tools.addWidget(self.line_button)
        for key, slot in (("L", lambda: self._start_drawing("line")),
                          ("Shift+L", lambda: self.next_line(1)),
                          ("R", self._reverse_line)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(slot)
        # The ROIs turned to their angles (`ROIProject.rotate`): a setting of
        # the project, since it decides what is measured, shown here because
        # it is a way of looking.  Off, the angle and the handle are gone and
        # every ROI is shown and measured as it lies in the file
        self.rotate_box = QCheckBox("rotate")
        self.rotate_box.setToolTip("show and measure each ROI turned to its angle, so "
                                   "its structure lies along x; drag the green "
                                   "handle to turn it (Shift: 15\u00b0 steps)")
        self.rotate_box.toggled.connect(self._on_rotate)
        self.angle_box = QDoubleSpinBox(minimum=-180, maximum=180, decimals=1,
                                        suffix="\u00b0")
        self.angle_box.setWrapping(True)
        self.angle_box.setKeyboardTracking(False)
        self.angle_box.setToolTip("the ROI's angle: the direction of its structure, "
                                  "from +x towards +y ([ and ] turn it by 1\u00b0)")
        self.angle_box.valueChanged.connect(self._on_angle_box)
        self.angle_from_line = QPushButton("From line")
        self.angle_from_line.setToolTip("take the angle of the chosen line, start "
                                        "to end")
        self.angle_from_line.clicked.connect(self._angle_from_line)
        tools.addSpacing(16)                  # drawing apart from adding
        for key, step in (("[", -1.0), ("]", 1.0)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(lambda step=step: self._step_angle(step))
        # *Add*, the one button pressed over and over, ends the row and takes
        # what is left of it: a large target right under the ROI just judged
        rlayout.addWidget(self.roi_pane, 1)
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("store the drafted ROI (Enter)")
        self.add_button.setShortcut(Qt.Key_Return)
        self.add_button.setDefault(True)
        self.add_button.setStyleSheet(
            "QPushButton { background: #2e9e4f; color: white; font-weight: bold;"
            " border: 1px solid #24783c; border-radius: 3px; padding: 5px; }"
            "QPushButton:pressed { background: #24783c; }"
            "QPushButton:disabled { background: #8a8a8a; border-color: #6e6e6e; }")
        self.add_button.clicked.connect(self._add)
        self.add_button.setMinimumWidth(70)
        tools.addWidget(self.add_button, 1)
        rlayout.addWidget(self.roi_bar)
        # under the zoom, what the main view is to the ROIs: whether it
        # follows them, and its drawn region made one.  A row under each
        # picture keeps their upper and lower edges in line
        zoom_column = QWidget()
        zlayout = QVBoxLayout(zoom_column)
        zlayout.setContentsMargins(0, 0, 0, 0)
        zlayout.addWidget(self.zoom_pane, 1)
        self.zoom_bar = QWidget()
        # how the ROIs are turned, beside how the 2D view follows them: on
        # the ROI image's row, the angle field coming and going with
        # *rotate* resized *Add* under the mouse
        for widget in (self.rotate_box, self.angle_box, self.angle_from_line):
            self._link_row.addWidget(widget)
        self._link_row.addStretch(1)
        self._link_row.setContentsMargins(0, 0, 0, 0)
        self.zoom_bar.setLayout(self._link_row)
        zlayout.addWidget(self.zoom_bar)
        bar = max(self.file_bar.sizeHint().height(), self.roi_bar.sizeHint().height())
        for row in (self.file_bar, self.zoom_bar, self.roi_bar):
            row.setFixedHeight(bar)

        # The three pictures in a row, each as wide as a third of the window
        # and so about square -- ROIs are mostly square, and a grid of halves
        # made the ROI image twice as wide as tall -- and below them the
        # lists on the left and *annotate* on the right, side by side, so
        # unfolding *ranges* no longer takes its height from the list
        top = QSplitter(Qt.Horizontal)
        for column in (file_column, zoom_column, roi_side):
            column.layout().setSpacing(4)
            top.addWidget(column)
        bottom = QSplitter(Qt.Horizontal)
        # each side scrolls rather than grows
        # *annotate* at the top of its side, its parts folded or not, rather
        # than spread over the height the scroll area gives it
        annotate = QWidget()
        alayout = QVBoxLayout(annotate)
        alayout.setContentsMargins(0, 0, 0, 0)
        alayout.addWidget(self.annotate_side)
        alayout.addStretch(1)
        for widget in (lists, annotate):
            scroll = QScrollArea()
            scroll.setWidget(widget)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.NoFrame)
            scroll.setMinimumWidth(min(widget.sizeHint().width(), 420))
            bottom.addWidget(scroll)
        whole = QSplitter(Qt.Vertical)
        whole.addWidget(top)
        whole.addWidget(bottom)
        self.setCentralWidget(whole)
        self.status = self.statusBar()
        # as large as the screen comfortably takes: three pictures side by side
        screen = QApplication.primaryScreen()
        free = screen.availableGeometry() if screen is not None else None
        width = min(1400, int(free.width() * 0.9)) if free else 1200
        height = min(1000, int(free.height() * 0.9)) if free else 850
        self.resize(width, height)
        self.top_splitter, self.bottom_splitter, self.whole_splitter = top, bottom, whole
        self._sized = False                 # the splitters, once shown (`showEvent`)

        self.file_pane.clicked.connect(self._file_clicked)
        self.zoom_pane.clicked.connect(self._zoom_clicked)
        self.roi_pane.clicked.connect(self._roi_clicked)
        self.roi_pane.moved.connect(self._roi_hover)
        self.roi_pane.double_clicked.connect(self._roi_double_clicked)
        self.roi_pane.grab = self._grab_corner
        self.roi_pane.right_clicked.connect(self._delete_corner)
        self.roi_pane.corner_moved.connect(self._move_corner)
        self.roi_pane.corner_dropped.connect(self._drop_corner)
        self._corner: Optional[tuple] = None    # (index, the polygon as it was)
        self.zoom_pane.zoomed.connect(lambda _: self.redraw())
        self.zoom_pane.panned.connect(self._zoom_panned)
        self.roi_pane.zoomed.connect(self._preview_zoomed)
        self.roi_pane.turning.connect(self._on_turning)
        self.roi_pane.turned.connect(self._on_turned)
        session.on_change(self._on_session)
        self.refresh(files=True)

    # ---------------------------------------------------------------- data
    @property
    def project(self):
        return self.session.rois

    def current_file(self) -> Optional[str]:
        row = self.files.currentRow()
        ids = list(self.project.sources)
        return ids[row] if 0 <= row < len(ids) else None

    def _on_session(self, what: str) -> None:
        if what in ("locs", "rois", "layers"):
            self.refresh(files=True)
        elif what == "roi-preview":
            self._fill_table()           # the status line counts the preview
            self.redraw()
        elif what in ("layer", "regrouped"):
            self.project.sync()
            self.redraw()

    # ------------------------------------------------------------ refresh
    def refresh(self, files: bool = False) -> None:
        project = self.project
        self._loading = True
        if files:
            row = self.files.currentRow()
            self.files.clear()
            for source in project.sources.values():
                self.files.addItem(QListWidgetItem(f"{source.number + 1}. {source.name}"))
            saved = project.navigation.get("file")
            ids = list(project.sources)
            if saved in ids:
                row = ids.index(saved)
            self.files.setCurrentRow(max(0, min(row, self.files.count() - 1)))
        self._fill_table()
        self.link_2d.setCurrentIndex(max(0, self.link_2d.findData(link_mode(project.navigation))))
        self.rotate_box.setChecked(bool(project.rotate))
        self._show_turn_controls()
        self.polygon_button.setText(dict(SHAPE_TOOLS)[self.shape_tool])
        self.show_geometry()
        self.tiles_button.setChecked(bool(self.project.tile_nm))
        self.tile_size.setValue(self.project.tile_nm or DEFAULT_TILE_NM)
        self._loading = False
        self.redraw()

    def _fill_table(self, keep_selection: bool = True) -> None:
        """The list again.  A selection of several survives it while the
        selected ROI is one of them (*use* set on twenty, an annotation);
        an ROI selected elsewhere -- Up, Down, a click in the zoom --
        selects that one alone (`select` passes ``keep_selection=False``)."""
        project = self.project
        if hasattr(self, "annotation"):
            self.annotation.refresh(lists=not self.annotation.lists.hasFocus())
        was_loading, self._loading = self._loading, True
        kept = self.selected_ids() if keep_selection else []
        self.rows.reset(project)
        row = self.rows.row_of.get(self.active)
        if row is not None:
            # the current row too, not only the selection: Up and Down in the
            # table step from the current one, and it was left on the first
            self.table.setCurrentIndex(self.rows.index(row, 0))
            self.table.scrollTo(self.rows.index(row, 0))
            if self.active in kept and len(kept) > 1:
                self._select_rows(kept)
        self._loading = was_loading
        used = sum(1 for r in project.rois.values() if r.use)
        waiting = []
        if len(self.rows.ids) <= COUNT_LIMIT:
            waiting = [i for i in self.rows.ids if self.rows.waiting(i)]
        preview = project.segment_preview
        self.clear_preview_button.setVisible(preview is not None)
        self.add_preview_button.setVisible(preview is not None)
        proposed = (f"; previewing {len(preview['sites'])} (grey): Add previewed "
                    "ROIs or Run adds them" if preview is not None else "")
        self.status.showMessage(f"{len(self.rows.ids)} ROIs, {used} used"
                                + (f", {len(waiting)} to measure" if waiting else "")
                                + proposed)

    # ------------------------------------------------------------ drawing
    def redraw(self) -> None:
        project = self.project
        self._draft_moved()
        self._update_undo()
        file_id = self.current_file()
        if file_id is None:
            for pane in (self.file_pane, self.zoom_pane, self.roi_pane):
                pane.clear()
            return
        state = project.state(file_id)
        view = (project.view(file_id), state)
        x0, y0, x1, y1 = state.index.bounds
        self.file_pane.render(view, x0, x1, y0, y1, self._emphasis())
        rois = project.rois_of(file_id)
        preview = project.segment_preview
        if preview is not None and preview.get("file_id") == file_id:
            # a replacing run removes these first, so the preview hides them
            replaced = set(preview.get("replaces") or ())
            rois = [roi for roi in rois if roi.id not in replaced]
        else:
            preview = None

        # the file: every ROI, small, over the tile grid
        self._draw_outlines(self.file_pane, rois, preview)
        self._draw_tiles(file_id)

        centre = self.zoom_center
        if centre is None:
            centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            self.zoom_center = centre
        half = self.zoom_pane.width_nm / 2
        emphasis = self._emphasis()
        self.zoom_pane.render(view, centre[0] - half, centre[0] + half,
                              centre[1] - half, centre[1] + half, emphasis)
        self._draw_outlines(self.zoom_pane, rois, preview)
        if self.draft_track is not None:
            # drawn thicker in its own colours, or as a line where it can be
            self.zoom_pane.draw("draft", *([[], []] if emphasis is not None
                                           else project.outline(self.draft_track)))
        else:
            self.zoom_pane.draw("draft", *([[], []] if self.draft is None else
                                           Region.site(self.draft, project.shape,
                                                       project.size_nm, None,
                                                       self._draft_site_angle()
                                                       ).outline()))
        # the frame the zoom covers, on the file image
        self.file_pane.draw("frame",
                            [centre[0] - half, centre[0] + half, centre[0] + half,
                             centre[0] - half, centre[0] - half],
                            [centre[1] - half, centre[1] - half, centre[1] + half,
                             centre[1] + half, centre[1] - half])
        self._draw_roi_pane(view)

    # ----------------------------------------------------------------- tiles
    @property
    def tile(self) -> Optional[int]:
        """Which tile the zoom is on, or None."""
        index = self.project.navigation.get("tile")
        return int(index) if isinstance(index, (int, float)) else None

    def _draw_tiles(self, file_id) -> None:
        """The grid, and the one square being looked at, on the file image."""
        tiles = self.project.tiles(file_id)
        xs, ys = [], []
        for x0, y0, x1, y1 in tiles:
            xs.extend([x0, x1, x1, x0, x0, np.nan])
            ys.extend([y0, y0, y1, y1, y0, np.nan])
        self.file_pane.draw("tiles", xs, ys)
        here = self.tile
        if tiles and here is not None and 0 <= here < len(tiles):
            x0, y0, x1, y1 = tiles[here]
            box = ([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
            self.file_pane.draw("tile", *box)
            # and in the zoom, which is wider than the tile where the pane is:
            # the outline says where the square being walked actually ends
            self.zoom_pane.draw("tile", *box)
            self.tile_label.setText(f"tile {here + 1} / {len(tiles)}")
        else:
            self.file_pane.draw("tile")
            self.zoom_pane.draw("tile")
            self.tile_label.setText(f"{len(tiles)} tiles" if tiles else "")
        for w in (self.previous_tile, self.next_tile):
            w.setEnabled(bool(tiles))

    def _on_tiles(self, on: bool) -> None:
        """The button: lay a grid over the file, or take it away."""
        self.project.set_tiles(self.tile_size.value() if on else 0.0)
        self.project.navigation.pop("tile", None)
        if on:
            self._go_to_tile(0)
        else:
            self.redraw()

    def _on_tile_size(self) -> None:
        if self._loading or not self.tiles_button.isChecked():
            return
        self.project.set_tiles(self.tile_size.value())
        self._go_to_tile(min(self.tile or 0, max(0, len(self.project.tiles(
            self.current_file())) - 1)))

    def _step_tile(self, step: int) -> None:
        """The arrow keys: the next tile, wrapping at the end of the file."""
        tiles = self.project.tiles(self.current_file())
        if not tiles:
            return
        here = self.tile
        self._go_to_tile(0 if here is None else (here + step) % len(tiles))

    def _go_to_tile(self, index: int) -> None:
        """Put the zoom on one tile: it fills the pane, and the draft is dropped."""
        tiles = self.project.tiles(self.current_file())
        if not tiles:
            self.redraw()
            return
        index = int(np.clip(index, 0, len(tiles) - 1))
        x0, y0, x1, y1 = tiles[index]
        self.project.navigation["tile"] = index
        self.zoom_center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.zoom_pane.width_nm = max(x1 - x0, y1 - y0)
        self.draft = self.draft_polygon = None
        self.draft_lines = {}
        self.draft_ranges = {}
        self.draft_ellipse = None
        self.draft_angle = 0.0
        self.redraw()
        self.status.showMessage(f"tile {index + 1} of {len(tiles)}")

    def _draw_outlines(self, pane, rois, preview=None) -> None:
        """Every ROI on one pane: grey when it is not used, green when
        selected; and a segmenter's preview, dashed."""
        project = self.project
        for name, use in (("preview", True), ("preview_rejected", False)):
            xs, ys = [], []
            for site in (preview or {}).get("sites", ()):
                if bool(site.get("use", True)) == use:
                    ox, oy = Region.site(site["center"], project.shape, project.size_nm).outline()
                    xs.extend(list(ox) + [np.nan])
                    ys.extend(list(oy) + [np.nan])
            pane.draw(name, xs, ys)
        rois = self._in_view(pane, rois)
        if len(rois) > OUTLINE_LIMIT:
            # a dot at each centre; the selected ROI keeps its outline
            pane.note(f"{len(rois)} ROIs in view: their centres; zoom in for outlines")
            for name, use in (("centres", True), ("centres_excluded", False)):
                centres = np.array([roi.center for roi in rois if bool(roi.use) == use
                                    and roi.id != self.active], float).reshape(-1, 2)
                pane.draw(name, centres[:, 0], centres[:, 1])
            rois = [roi for roi in rois if roi.id == self.active]
        else:
            pane.note()
            pane.draw("centres")
            pane.draw("centres_excluded")
        groups = {"others": [], "excluded": [], "excluded_active": [], "roi": []}
        marked = self._emphasis() is not None
        for roi in rois:
            active = roi.id == self.active
            if marked and project.draws_track(roi):
                continue               # marked in the picture instead (`emphasised`)
            name = ("excluded_active" if active else "excluded") if not roi.use else (
                "roi" if active else "others")
            groups[name].append(roi)
        for name, chosen in groups.items():
            xs, ys = [], []
            for roi in chosen:
                ox, oy = project.outline(roi)       # a shape, or a track's line
                xs.extend(list(ox) + [np.nan])
                ys.extend(list(oy) + [np.nan])
            pane.draw(name, xs, ys)
        self._draw_lines(pane, [roi.lines for roi in rois])

    def _emphasis(self):
        """The track ROIs of the file, and the drafted track, as marks to
        draw into the picture (`emphasised`) when the layer draws tracks;
        None otherwise, and then they are lines over it like any outline."""
        project = self.project
        render = getattr(project, "render", None)
        if render is None or render.mode != "tracks":
            return None
        tracks = [r for r in project.rois_of(self.current_file()) if project.draws_track(r)]
        draft = self.draft_track
        selected = draft if draft is not None else project.rois.get(self.active)
        if selected is not None and not project.draws_track(selected):
            selected = None
        if not tracks and selected is None:
            return None

        def rows(chosen):
            def of(locs):
                found = [project.members(r, locs) for r in chosen]
                return np.concatenate(found) if found else np.zeros(0, np.int64)
            return of
        others = [r for r in tracks if selected is None or r.id != selected.id]
        marks = [(rows([r for r in others if not r.use]), "unused"),
                 (rows([r for r in others if r.use]), "used")]
        if selected is not None:
            # the selected last, so its rim is never under another track
            marks.append((rows([selected]),
                          ("used" if selected.use else "unused") + " selected"))
        return marks

    def _line_slot(self, name: str) -> int:
        """Which colour a line takes: its name's place in the project's."""
        names = self.project.line_names
        return names.index(name) % len(LINE_PENS) if name in names else len(LINE_PENS) - 1

    def _draw_lines(self, pane, lines, labels: bool = False) -> None:
        """Arrows for ``lines``, a list of `ROI.lines`; with ``labels`` the
        names at their ends, the chosen line's in bold."""
        xs = [[] for _ in LINE_PENS]
        ys = [[] for _ in LINE_PENS]
        texts = []
        for named in lines:
            for name, line in named.items():
                slot = self._line_slot(name)
                ax, ay = arrow(line, pane.fov.pixelsize if pane.fov is not None else None)
                xs[slot].extend(list(ax) + [np.nan])
                ys[slot].extend(list(ay) + [np.nan])
                if labels:
                    texts.append((line[1][0], line[1][1], name, LINE_COLOURS[slot],
                                  name == self.line_name))
        for slot in range(len(LINE_PENS)):
            pane.draw(f"line{slot}", xs[slot], ys[slot])
        if labels:
            pane.label_lines(texts)

    def _reach(self, roi) -> float:
        """How far an ROI's outline reaches from its centre: the project's
        size, or its polygon's -- kept until the polygon is replaced."""
        if not roi.spatial:
            # an ROI of an id reaches as far as its localizations do
            centre, half = self.project.extent(roi)
            return float(np.hypot(*(centre - np.asarray(roi.center, float)))
                         + half * np.sqrt(2))
        if roi.ellipse is not None:
            c = np.asarray(roi.ellipse["center"], float)
            return float(np.hypot(*(c - np.asarray(roi.center, float)))
                         + max(roi.ellipse["axes"]))
        if roi.polygon is None:
            return float(self.project.size_nm)
        cache = self._reaches
        found = cache.get(roi.id)
        if found is None or found[0] is not roi.polygon:
            v = np.asarray(roi.polygon, float)
            found = (roi.polygon, float(np.hypot(*(np.abs(v - roi.center).max(axis=0)))))
            cache[roi.id] = found
        return found[1]

    def _near(self, rois, x0: float, x1: float, y0: float, y1: float) -> list:
        """The ROIs whose outline may reach into the box."""
        if not rois:
            return []
        centres = np.array([roi.center for roi in rois], float).reshape(-1, 2)
        reach = np.array([self._reach(roi) for roi in rois])
        hit = ((centres[:, 0] + reach >= x0) & (centres[:, 0] - reach <= x1)
               & (centres[:, 1] + reach >= y0) & (centres[:, 1] - reach <= y1))
        return [roi for roi, h in zip(rois, hit) if h]

    def _in_view(self, pane, rois) -> list:
        fov = pane.fov
        if fov is None:
            return list(rois)
        return self._near(list(rois), fov.x0, fov.x1, fov.y0, fov.y1)

    def _draw_roi_pane(self, view) -> None:
        project = self.project
        roi = project.rois.get(self.active) if self.active else None
        centre = self.draft if self.draft is not None else (
            np.asarray(roi.center, float) if roi is not None else None)
        if centre is None:
            self.roi_pane.clear()
            return
        drafted = self.draft is not None
        width = project.preview_width
        of_id = self.draft_track if drafted else (None if roi.spatial else roi)
        if of_id is not None:
            # an ROI of an id is where its localizations are, as large as
            # they reach, and never smaller than a shape's preview
            centre, half = project.extent(of_id)
            width = project.preview_nm or max(2.4 * half, project.size_nm)
        half = width / 2
        self.roi_pane.width_nm = width
        emphasis = self._emphasis()
        angle = self._shown_angle() if project.rotate else None
        self.roi_pane.set_turn(centre, angle)
        self._follow_ranges()
        self.roi_pane.render(self._cut_to_ranges(view), centre[0] - half,
                             centre[0] + half, centre[1] - half, centre[1] + half,
                             emphasis)
        polygon = self.draft_polygon if drafted else (roi.polygon if roi is not None else None)
        ellipse = self.draft_ellipse if drafted else (roi.ellipse if roi is not None else None)
        lines = self.draft_lines if drafted else (roi.lines if roi is not None else {})
        if of_id is None:
            xs, ys = Region.site(centre, project.shape, project.size_nm, polygon,
                                 angle or 0.0, ellipse).outline()
        else:
            xs, ys = project.outline(of_id)
        self._place_handle(centre, half, xs, ys)
        used = drafted or roi is None or roi.use
        for name in ("draft", "roi", "excluded_active"):
            self.roi_pane.draw(name)
        if emphasis is not None and of_id is not None:
            xs = ys = []               # a track, marked in the picture instead
        self.roi_pane.draw("draft" if drafted else ("roi" if used else "excluded_active"), xs, ys)
        corners = np.empty((0, 2))
        if of_id is None and polygon is not None:
            corners = np.asarray(polygon, float)
        elif of_id is None and ellipse is not None:
            corners = np.asarray(ellipse_handles(ellipse), float)
        self.roi_pane.draw("corners", corners[:, 0], corners[:, 1])
        self._draw_lines(self.roi_pane, [lines], labels=True)
        self._draw_overlays(None if drafted else roi)
        self._fill_line_box(lines)
        text = "ROI (draft)"
        if self.draft_track is not None:
            text = f"ROI (draft): {project.describe(self.draft_track)}"
        if not drafted:
            try:
                text = f"ROI {roi.number}: {project.summary(roi)}"
            except Exception:        # a summary is a courtesy, never a failure
                text = f"ROI {roi.number}"
        self.roi_pane.label.setText(text)
        self.roi_pane.label.setToolTip(text)
        self.add_button.setEnabled(drafted)

    # --------------------------------------------------------- interaction
    def _on_file(self, row: int) -> None:
        if self._loading:
            return
        self.project.navigation["file"] = self.current_file()
        self.zoom_center = None
        self.draft = None
        self.project.navigation.pop("tile", None)
        if self.project.tile_nm:     # a new file: start its walk at the first tile
            self._go_to_tile(0)
        else:
            self.redraw()
        self.changed.emit()          # the tab names the file the finder acts on

    def _zoom_panned(self, dx: float, dy: float) -> None:
        if self.zoom_center is not None:
            self.zoom_center = self.zoom_center + np.array([dx, dy])
            self.redraw()

    def _preview_zoomed(self, width: float) -> None:
        """The wheel over the ROI image sets the overview width everywhere."""
        self.project.preview_nm = float(width)
        self.changed.emit()
        self.redraw()

    def _file_clicked(self, x: float, y: float) -> None:
        """Centre the zoom here -- or, on a tile's edge, go to that tile.

        Only the edge counts, so a click inside a tile still centres freely,
        the way it does without a grid.
        """
        if np.isnan(x):
            self.redraw()
            return
        index = self._tile_edge_at(x, y)
        if index is not None:
            self._go_to_tile(index)
            return
        self.zoom_center = np.array([x, y])
        self.redraw()

    def _tile_edge_at(self, x: float, y: float) -> Optional[int]:
        """The tile whose outline the click landed on, within a few pixels."""
        file_id = self.current_file()
        index = self.project.tile_at(file_id, x, y)
        if index is None:
            return None
        x0, y0, x1, y1 = self.project.tiles(file_id)[index]
        fov = self.file_pane.fov
        tolerance = RIM_PIXELS * (fov.pixelsize if fov is not None else 1.0)
        near = (min(abs(x - x0), abs(x - x1)) <= tolerance
                or min(abs(y - y0), abs(y - y1)) <= tolerance)
        return index if near else None

    def _zoom_clicked(self, x: float, y: float) -> None:
        """A click drafts an ROI there, unless it lands on a stored one."""
        if np.isnan(x):
            self.redraw()
            return
        hit = self._roi_at(x, y)
        if hit is not None:
            self.draft = None
            self.select(hit.id)
            return
        if self.project.drafts_tracks:
            self._draft_track_at(x, y, self.zoom_pane)
            return
        self.draft = np.array([x, y])
        self._draft_track = None
        self.draft_polygon = None
        self.draft_lines = {}
        self.draft_ranges = {}
        self.draft_ellipse = None
        self.draft_angle = 0.0
        self.redraw()

    @property
    def draft_track(self):
        """The drafted ROI of a track, or None (a shape, or no draft)."""
        return self._draft_track if self.draft is not None else None

    def _draft_track_at(self, x: float, y: float, pane) -> None:
        """Draft an ROI of the track drawn nearest the click."""
        from ..roi_manager.core import ROI
        project, file_id = self.project, self.current_file()
        reach = 3 * RIM_PIXELS * (pane.fov.pixelsize if pane.fov is not None else 1.0)
        try:
            ids = project.track_at(file_id, x, y, reach)
        except ValueError as error:             # no track column
            self.status.showMessage(str(error))
            return
        if ids is None:
            self.status.showMessage("no track here: click on one, or choose a shape "
                                    "under geometry in the Regions tab")
            return
        track = ROI(file_id, [float(x), float(y)], ids=ids, spatial=False,
                    origin={"method": "manual", "draw": "track"})
        xy = project.trace(track)
        if len(xy):
            track.center = [float(v) for v in xy.mean(axis=0)]
        self.draft = np.asarray(track.center, float)
        self._draft_track = track
        self.draft_polygon = None
        self.draft_lines = {}
        self.draft_ranges = {}
        self.draft_ellipse = None
        self.draft_angle = 0.0
        self.redraw()

    def _roi_clicked(self, x: float, y: float) -> None:
        """A click in the ROI image: place a vertex, choose a line, select
        another ROI by its outline, or centre the draft or the selected ROI
        there."""
        if np.isnan(x):
            self.redraw()
            return
        if self.drawing:
            self._place(x, y)
            return
        line = self._line_at(x, y)
        if line is not None:
            self.set_line_name(line)
            return
        hit = self._roi_at(x, y, self.roi_pane)
        roi = self._selected()
        if hit is not None and self.draft is None and (roi is None or hit.id != roi.id):
            self.select(hit.id)
        elif self.draft_track is not None:
            self._draft_track_at(x, y, self.roi_pane)
        elif self.draft is not None:
            self.draft = np.array([x, y])
            self.redraw()
        elif roi is not None and roi.spatial:
            # the stored ROI centred on the click as a draft is: its centre
            # alone, so what is drawn -- a polygon, the lines -- stays on the
            # structure it was drawn on and moves with the localizations in
            # the picture.  An ROI of an id alone has no place to move
            with self._edit("Centre"):
                # not noted as set by hand: a click is a rough placement,
                # which a measured centre always improves on
                roi.center = [float(x), float(y)]
            self.changed.emit()
            self.redraw()

    # ------------------------- a polygon's corners, an ellipse's, a line's ends
    def _shown_polygon(self) -> Optional[list]:
        """The polygon the ROI pane shows with its corners: the draft's, or
        the selected ROI's."""
        if self.draft is not None:
            return self.draft_polygon if self.draft_track is None else None
        roi = self._selected()
        return roi.polygon if roi is not None and roi.spatial else None

    def _shown_ellipse(self) -> Optional[dict]:
        if self.draft is not None:
            return self.draft_ellipse if self.draft_track is None else None
        roi = self._selected()
        return roi.ellipse if roi is not None and roi.spatial else None

    def _grab_corner(self, x: float, y: float) -> bool:
        """Whether a press at ``(x, y)`` starts a drag: the start of a
        freehand outline or an ellipse being drawn, an end of one of the
        shown lines, a handle of the shown ellipse or a corner of the shown
        polygon -- within the corner mark's reach -- or, anywhere else inside
        the shown polygon or ellipse, the whole shape.  A line's end first: one
        drawn across an outline often starts on it.  Never while a polygon
        or a line is drawn, whose clicks place points."""
        fov = self.roi_pane.fov
        if fov is None:
            return False
        if self.drawing in ("freehand", "ellipse"):
            self._points = [np.array([x, y], float)]
            self._corner = ("draw", self.drawing, 0, None)
            return True
        if self.drawing:
            return False
        reach = CORNER_PIXELS * fov.pixelsize
        candidates = [("line", name, [list(p) for p in line])
                      for name, line in self._shown_lines().items()]
        ellipse = self._shown_ellipse()
        if ellipse is not None:
            candidates.append(("ellipse", ellipse, ellipse_handles(ellipse)))
        polygon = self._shown_polygon()
        if polygon is not None:
            candidates.append(("polygon", None, [list(p) for p in polygon]))
        for kind, name, points in candidates:
            v = np.asarray(points, float)
            distance = np.hypot(v[:, 0] - x, v[:, 1] - y)
            i = int(np.argmin(distance))
            if distance[i] <= reach:
                self._corner = (kind, name, i, points)
                return True
        # inside the shape, off its corners: the whole shape, should the
        # press move (one that does not is a click, and centres as ever)
        shape = None
        if polygon is not None:
            shape = Region.polygon(polygon)
        elif ellipse is not None:
            shape = Region.site(ellipse["center"], "circle", 1.0, ellipse=ellipse)
        if shape is not None and bool(shape.mask([x], [y])[0]):
            self._corner = ("shape", None, 0, {"start": [float(x), float(y)],
                                               "polygon": polygon, "ellipse": ellipse})
            return True
        return False

    def _moved_shape(self, x: float, y: float) -> tuple:
        """``(polygon, ellipse)`` moved by the drag so far, one of them None."""
        held = self._corner[3]
        d = np.array([x, y], float) - np.asarray(held["start"], float)
        if held["polygon"] is not None:
            return (np.asarray(held["polygon"], float) + d).tolist(), None
        e = held["ellipse"]
        return None, {**e, "center": (np.asarray(e["center"], float) + d).tolist()}

    def _moved_points(self, x: float, y: float) -> list:
        _, _, i, points = self._corner
        moved = [list(p) for p in points]
        moved[i] = [float(x), float(y)]
        return moved

    def _screen_tilt(self) -> float:
        """The tilt of the screen's x in data coordinates: 0, or the turn
        of a rotated pane, so a box dragged on the screen is upright on it."""
        return float(self.roi_pane.turn[1]) if self.roi_pane.turn is not None else 0.0

    def _dragged_ellipse(self, x: float, y: float) -> Optional[dict]:
        """The ellipse in the box dragged from the press to ``(x, y)``,
        upright on the screen; None while it has no width or height."""
        start = self._points[0]
        tilt = self._screen_tilt()
        t = np.radians(tilt)
        d = np.array([x, y], float) - start
        u = d[0] * np.cos(t) + d[1] * np.sin(t)          # along the screen's x
        v = -d[0] * np.sin(t) + d[1] * np.cos(t)
        if min(abs(u), abs(v)) < self.roi_pane.fov.pixelsize:
            return None
        centre = start + d / 2
        return {"center": [float(centre[0]), float(centre[1])],
                "axes": [abs(u) / 2, abs(v) / 2], "tilt": tilt}

    def _moved_ellipse(self, x: float, y: float) -> dict:
        """The shown ellipse with handle ``i`` at ``(x, y)``: that semi-axis
        as long as the handle is far from the centre, and the ellipse turned
        to point it there; the centre and the other semi-axis stay."""
        _, ellipse, i, _ = self._corner
        c = np.asarray(ellipse["center"], float)
        d = np.array([x, y], float) - c
        length = max(float(np.hypot(*d)), self.roi_pane.fov.pixelsize)
        tilt = float(np.degrees(np.arctan2(d[1], d[0]))) - (0, 180, 90, -90)[i]
        tilt = (tilt + 180.0) % 360.0 - 180.0
        axes = list(ellipse["axes"])
        axes[0 if i < 2 else 1] = length
        return {"center": list(ellipse["center"]), "axes": axes, "tilt": tilt}

    def _move_corner(self, x: float, y: float) -> None:
        """The shape as the drag would leave it; the ROI changes only at the
        release, so a drag is one undo step and the pane stays put."""
        if self._corner is None:
            return
        kind, what = self._corner[:2]
        if kind == "shape":
            polygon, ellipse = self._moved_shape(x, y)
            if polygon is not None:
                v = np.asarray(polygon, float)
                self.roi_pane.draw("corners", v[:, 0], v[:, 1])
                v = np.vstack([v, v[0]])
                self.roi_pane.draw("drawing", v[:, 0], v[:, 1])
            else:
                xs, ys = Region.site(ellipse["center"], "circle", 1.0,
                                     ellipse=ellipse).outline()
                h = np.asarray(ellipse_handles(ellipse), float)
                self.roi_pane.draw("drawing", xs, ys)
                self.roi_pane.draw("corners", h[:, 0], h[:, 1])
            return
        if kind == "draw" and what == "freehand":
            last = self._points[-1]
            if np.hypot(x - last[0], y - last[1]) >= self.roi_pane.fov.pixelsize:
                self._points.append(np.array([x, y], float))
            v = np.asarray(self._points, float)
            self.roi_pane.draw("drawing", v[:, 0], v[:, 1])
            return
        if kind == "draw" or kind == "ellipse":
            ellipse = (self._dragged_ellipse(x, y) if kind == "draw"
                       else self._moved_ellipse(x, y))
            if ellipse is None:
                self.roi_pane.draw("drawing")
                return
            xs, ys = Region.site(ellipse["center"], "circle", 1.0,
                                 ellipse=ellipse).outline()
            self.roi_pane.draw("drawing", xs, ys)
            if kind == "ellipse":
                h = np.asarray(ellipse_handles(ellipse), float)
                self.roi_pane.draw("corners", h[:, 0], h[:, 1])
            return
        v = np.asarray(self._moved_points(x, y), float)
        if kind == "polygon":
            self.roi_pane.draw("corners", v[:, 0], v[:, 1])
            v = np.vstack([v, v[0]])
        self.roi_pane.draw("drawing", v[:, 0], v[:, 1])

    def _drop_corner(self, x: float, y: float) -> None:
        """The drag let go: the outline or ellipse drawn, or the point where
        it was let go -- the polygon and its centre as drawing it there would
        have made them, the ellipse, or the line."""
        if self._corner is None:
            return
        kind, name = self._corner[:2]
        if np.isnan(x):                  # never moved: a click, nothing to keep
            self._corner = None
            if kind == "draw":
                self._points = []
            return
        if kind == "draw":
            self._corner = None
            if name == "freehand":
                self._points.append(np.array([x, y], float))
                path = thin_path(self._points, FREEHAND_PIXELS * self.roi_pane.fov.pixelsize)
                self._cancel_drawing()
                if len(path) >= 3:
                    self._set_shape(polygon=path.tolist(), what="Outline")
            else:
                ellipse = self._dragged_ellipse(x, y)
                self._cancel_drawing()
                if ellipse is not None:
                    self._set_shape(ellipse=ellipse, what="Ellipse")
            return
        if kind == "ellipse":
            ellipse = self._moved_ellipse(x, y)
            self._corner = None
            self.roi_pane.draw("drawing")
            self._set_shape(ellipse=ellipse, what="Ellipse")
            return
        if kind == "shape":
            # the outline moved onto the structure; the lines stay on theirs
            polygon, ellipse = self._moved_shape(x, y)
            self._corner = None
            self.roi_pane.draw("drawing")
            self._set_shape(polygon=polygon, ellipse=ellipse, what="Move shape of")
            return
        points = self._moved_points(x, y)
        self._corner = None
        self.roi_pane.draw("drawing")
        if kind == "line":
            roi = self._selected()
            if self.draft is not None or roi is None:
                self.draft_lines = {**self.draft_lines, name: points}
            else:
                self.project.set_line(roi.id, name, points)
                self.annotated()
            self.redraw()
            return
        self._set_shape(polygon=points, what="Move corner")

    def _delete_corner(self, x: float, y: float) -> None:
        """A right click on a corner of the shown polygon removes it -- not
        below three, where it would no longer be an outline -- one undo
        step, as a drag is."""
        polygon, fov = self._shown_polygon(), self.roi_pane.fov
        if self.drawing or polygon is None or fov is None or len(polygon) <= 3:
            return
        v = np.asarray(polygon, float)
        distance = np.hypot(v[:, 0] - x, v[:, 1] - y)
        i = int(np.argmin(distance))
        if distance[i] <= CORNER_PIXELS * fov.pixelsize:
            self._set_shape(polygon=[list(p) for k, p in enumerate(polygon) if k != i],
                            what="Delete corner")

    def _set_shape(self, polygon=None, ellipse=None, what: str = "Outline") -> None:
        """The draft's or the selected ROI's own shape, a polygon or an
        ellipse (the other goes), its centre moved to the shape's: one undo
        step for a stored ROI; an ROI of an id drawn round keeps its id
        inside the shape.  No ROI at all and the shape makes a draft."""
        if polygon is not None:
            polygon = [[float(p[0]), float(p[1])] for p in polygon]
            centre = np.asarray(polygon, float).mean(axis=0)
        else:
            centre = np.asarray(ellipse["center"], float)
        roi = self._selected()
        if self.draft is not None or roi is None:
            if self.draft is None or self.draft_track is not None:
                self._draft_track = None
            self.draft = centre
            self.draft_polygon, self.draft_ellipse = polygon, ellipse
        else:
            with self._edit(what):
                roi.polygon, roi.ellipse = polygon, ellipse
                roi.center = [float(centre[0]), float(centre[1])]
                roi.spatial = True
            self.changed.emit()
        self.redraw()

    # ------------------------------------------------------- the shape tool
    @property
    def shape_tool(self) -> str:
        """What *Polygon* draws: a polygon, freehand or an ellipse, chosen by
        a right-click on it and kept with the project's navigation."""
        chosen = self.project.navigation.get("shape_tool", "polygon")
        return chosen if chosen in dict(SHAPE_TOOLS) else "polygon"

    def set_shape_tool(self, kind: str) -> None:
        if kind not in dict(SHAPE_TOOLS):
            raise ValueError(f"the shape tool is one of {[k for k, _ in SHAPE_TOOLS]}")
        if self.drawing in dict(SHAPE_TOOLS):
            self._cancel_drawing()
        self.project.navigation["shape_tool"] = kind
        self.polygon_button.setText(dict(SHAPE_TOOLS)[kind])

    def _roi_double_clicked(self, x: float, y: float) -> None:
        """A double-click closes a polygon, as in the main view: its first
        click has placed the last vertex already."""
        if self.drawing == "polygon" and len(self._points) >= 3:
            self._finish_polygon()

    def _roi_hover(self, x: float, y: float) -> None:
        if self.drawing in ("polygon", "line") and self._points:
            self._hover = np.array([x, y])
            self._draw_in_progress()

    # ------------------------------------------------- polygon and lines
    @property
    def line_name(self) -> str:
        """The line the *Line* button draws, reverses and clears."""
        names = self.project.line_names
        name = self.project.navigation.get("line")
        return name if name else (names[0] if names else "")

    def set_line_name(self, name: str) -> None:
        self.project.navigation["line"] = str(name)
        self.redraw()

    def next_line(self, step: int) -> None:
        """The next line name (Shift+L), round the list."""
        names = self._line_names
        if names:
            here = names.index(self.line_name) if self.line_name in names else -1
            self.set_line_name(names[(here + step) % len(names)])

    def _fill_line_box(self, lines) -> None:
        """The names the line button offers -- the project's, and those the
        shown ROI has besides -- and the button named after the chosen one."""
        names = list(self.project.line_names)
        names += [n for n in lines if n not in names]
        if self.line_name not in names:
            names.append(self.line_name)
        self._line_names = [n for n in names if n]
        self.line_button.setText(f"Line: {self.line_name}" if self.line_name else "Line")

    @staticmethod
    def _menu_at(menu, button, pos) -> None:
        menu.exec(button.mapToGlobal(pos))

    def _fill_shape_menu(self) -> None:
        """What to draw, then the shape cleared: refilled as it opens, so
        the tick follows the choice."""
        menu = self.shape_menu
        menu.clear()
        for kind, label in SHAPE_TOOLS:
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(kind == self.shape_tool)
            action.triggered.connect(lambda _=False, k=kind: self.set_shape_tool(k))
        menu.addSeparator()
        menu.addAction("Clear shape", self._clear_shape)

    def _fill_line_menu(self) -> None:
        """Which line, then the chosen one reversed or cleared."""
        menu = self.line_menu
        menu.clear()
        for name in self._line_names or [self.line_name]:
            if not name:
                continue
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name == self.line_name)
            action.triggered.connect(lambda _=False, n=name: self.set_line_name(n))
        menu.addSeparator()
        menu.addAction("Reverse", self._reverse_line)
        menu.addAction("Clear line", self._clear_line)

    def _shown_lines(self) -> dict:
        roi = self._selected()
        if self.draft is not None:
            return self.draft_lines
        return roi.lines if roi is not None else {}

    def _line_at(self, x: float, y: float) -> Optional[str]:
        """The name of the shown line a click landed on, if any."""
        fov = self.roi_pane.fov
        if fov is None:
            return None
        near = fov.pixelsize * RIM_PIXELS
        p = np.array([x, y], float)
        best, found = near, None
        for name, line in self._shown_lines().items():
            a, b = np.asarray(line, float)
            d = b - a
            t = float(np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0, 1))
            distance = float(np.hypot(*(a + t * d - p)))
            if distance <= best:
                best, found = distance, name
        return found

    def _start_drawing(self, kind: str) -> None:
        """Draw an outline or the chosen line in the ROI image."""
        if self.drawing == kind:
            self._cancel_drawing()
            return
        if self.roi_pane.fov is None:
            self._cancel_drawing()
            self.status.showMessage("select or draft an ROI first")
            return
        self.drawing = kind
        self._points = []
        self._hover = None
        self.roi_pane.set_tracking(True)
        self.polygon_button.setChecked(kind in dict(SHAPE_TOOLS))
        self.line_button.setChecked(kind == "line")
        self.status.showMessage({
            "polygon": "a click per vertex; a double-click or a click on the first "
                       "vertex closes it, Escape cancels",
            "freehand": "drag round the structure; let go to close it, Escape cancels",
            "ellipse": "drag the box the ellipse fills; Escape cancels",
        }.get(kind, f"{self.line_name}: click the start, then the end"))

    def _cancel_drawing(self) -> None:
        self.drawing = None
        self._points = []
        self._hover = None
        self.roi_pane.set_tracking(False)
        self.polygon_button.setChecked(False)
        self.line_button.setChecked(False)
        self.roi_pane.draw("drawing")
        self.redraw()

    def _place(self, x: float, y: float) -> None:
        if self.drawing not in ("polygon", "line"):
            return                 # freehand and ellipse are drags (`_grab_corner`)
        point = np.array([x, y], float)
        if self.drawing == "line":
            self._points.append(point)
            if len(self._points) == 2:
                self._finish_line()
            else:
                self._draw_in_progress()
            return
        near = self.roi_pane.fov.pixelsize * 8 if self.roi_pane.fov else 1.0
        if len(self._points) >= 3 and np.hypot(*(point - self._points[0])) <= near:
            self._finish_polygon()                 # clicked the first vertex
            return
        self._points.append(point)
        self._draw_in_progress()

    def _draw_in_progress(self) -> None:
        points = list(self._points)
        if self._hover is not None:
            points = points + [self._hover]
        if not points:
            self.roi_pane.draw("drawing")
            return
        v = np.array(points, float)
        if self.drawing == "polygon" and len(v) > 2:
            v = np.vstack([v, v[0]])               # show how it would close
        self.roi_pane.draw("drawing", v[:, 0], v[:, 1])

    # ---------------------------------------------------------------- copy
    def clipboard_image(self):
        """What Edit > Copy takes from here: the pane under the mouse, else
        the ROI's own -- from the menu, the mouse is in another window."""
        from PySide6.QtGui import QCursor
        panes = (self.roi_pane, self.zoom_pane, self.file_pane)
        under = QApplication.widgetAt(QCursor.pos())
        pane = next((p for p in panes if under is not None
                     and (under is p or p.isAncestorOf(under))), self.roi_pane)
        return pane.clipboard_image()

    # ---------------------------------------------------------------- undo
    def _update_undo(self) -> None:
        history = self.project.history
        for button, can, label, what in (
                (self.undo_button, history.can_undo, history.undo_label, "undo"),
                (self.redo_button, history.can_redo, history.redo_label, "redo")):
            button.setEnabled(can)
            button.setToolTip(f"{what}: {label}" if can else f"nothing to {what}")

    def _edit(self, what: str):
        """An undoable edit, named after the selected ROI's number."""
        roi = self._selected()
        number = self.project.numbers().get(roi.id) if roi is not None else None
        return self.project.edit(f"{what} ROI {number}" if number else what)

    def _add_preview(self) -> None:
        """The previewed ROIs, added as they were proposed."""
        try:
            made = self.session.add_preview()
        except ValueError as error:
            self.status.showMessage(str(error))
            return
        self.status.showMessage(f"added {len(made)} previewed ROIs")

    def undo(self) -> None:
        self._travel(self.project.undo, "undid")

    def redo(self) -> None:
        self._travel(self.project.redo, "redid")

    def _travel(self, step, verb: str) -> None:
        label = step()
        if label is None:
            return
        if self.active not in self.project.rois:
            self.active = None
        # the Regions tab counts them too, and its listener is the session's
        self.session.changed("rois")
        self.status.showMessage(f"{verb} {label}")

    def _finish_polygon(self) -> None:
        polygon = [[float(p[0]), float(p[1])] for p in self._points]
        self._cancel_drawing()
        if len(polygon) >= 3:
            self._set_shape(polygon=polygon, what="Outline")

    def _finish_line(self) -> None:
        line = [[float(p[0]), float(p[1])] for p in self._points]
        self._cancel_drawing()
        name = self.line_name
        if not name:
            self.status.showMessage("no line names: write some under *line names*")
            return
        roi = self._selected()
        if self.draft is not None or roi is None:
            if self.draft is None:
                self._draft_track = None
                self.draft = np.asarray(line, float).mean(axis=0)
            self.draft_lines = {**self.draft_lines, name: line}
        else:
            self.project.set_line(roi.id, name, line)
            self.annotated()
        self.redraw()

    def _reverse_line(self) -> None:
        """Swap the chosen line's start and end (R)."""
        name = self.line_name
        if self.draft is not None:
            line = self.draft_lines.get(name)
            if line is not None:
                self.draft_lines = {**self.draft_lines, name: [line[1], line[0]]}
        else:
            roi = self._selected()
            if roi is None or not self.project.reverse_line(roi.id, name):
                self.status.showMessage(f"this ROI has no line {name!r} to reverse")
                return
            self.annotated()
        self.redraw()

    def _clear_shape(self) -> None:
        """Back to the global circle or square."""
        self._cancel_drawing()
        if self.draft is not None:
            self.draft_polygon = self.draft_ellipse = None
        roi = self._selected()
        if roi is not None and self.draft is None:
            with self._edit("Clear shape of"):
                roi.polygon = roi.ellipse = None
                if roi.ids:              # an ROI of an id: back to the id alone
                    roi.spatial = False
            self.changed.emit()
        self.redraw()

    def _clear_line(self) -> None:
        """Remove the chosen line."""
        self._cancel_drawing()
        name = self.line_name
        if self.draft is not None:
            self.draft_lines = {k: v for k, v in self.draft_lines.items() if k != name}
        roi = self._selected()
        if roi is not None and self.draft is None and name in roi.lines:
            self.project.set_line(roi.id, name, None)
            self.annotated()
        self.redraw()

    def _roi_at(self, x: float, y: float, pane=None):
        """The ROI whose outline the click landed on, if any.

        Only the rim counts: clicking inside an ROI starts a new one, which is
        what makes overlapping ROIs drawable.
        """
        project = self.project
        pane = pane or self.zoom_pane
        tolerance = RIM_PIXELS * (pane.fov.pixelsize if pane.fov is not None else 1.0)
        best, best_d = None, np.inf
        near = self._near(project.rois_of(self.current_file()), x - tolerance,
                          x + tolerance, y - tolerance, y + tolerance)
        for roi in near:
            d = project.rim_distance(roi, x, y)
            if d <= tolerance and d < best_d:
                best, best_d = roi, d
        return best

    def _set_use(self, roi_id, use: bool) -> None:
        """The use box in the table."""
        if not self._loading:
            self.set_use([roi_id], use)

    def _on_link_2d(self) -> None:
        if self._loading:
            return
        mode = self.link_2d.currentData() or "off"
        self.project.navigation["link_2d"] = mode
        self.project.navigation.pop("follow_2d", None)
        roi = self._selected()
        if mode != "off" and roi is not None:
            self.selected.emit(roi)          # the 2D view goes there now

    def _on_select(self) -> None:
        """The current row is the ROI the panes show, once it is selected:
        a Ctrl-click that takes a row out of the selection moves the current
        row there and leaves the panes where they were."""
        if self._loading:
            return
        current = self.table.currentIndex()
        if not current.isValid() or current.row() >= len(self.rows.ids):
            return
        if not self.table.selectionModel().isRowSelected(current.row(), QModelIndex()):
            return
        roi_id = self.rows.ids[current.row()]
        if roi_id != self.active:
            self.select(roi_id, from_table=True)

    def _note_selection(self) -> None:
        """Tell the project which ROIs are selected in the list
        (`ROIProject.selected`): what applying measured properties acts
        on, all of them when none is.  Exactly the selected rows, not the
        ROI shown when none is."""
        model = self.table.selectionModel()
        ids = [self.rows.ids[i.row()] for i in model.selectedRows()
               if i.row() < len(self.rows.ids)]
        self.project.selected = [i for i in ids if i in self.project.rois]
        self.selection_changed.emit()

    def selected_ids(self) -> list:
        """The ROIs selected in the list, in its order; the selected ROI
        alone when the list has none selected (a click in the zoom)."""
        model = self.table.selectionModel()
        ids = [self.rows.ids[i.row()] for i in sorted(model.selectedRows(), key=QModelIndex.row)
               if i.row() < len(self.rows.ids)]
        ids = [i for i in ids if i in self.project.rois]
        if not ids and self.active in self.project.rois:
            ids = [self.active]
        return ids

    def _select_rows(self, ids) -> None:
        """Select these ROIs' rows, a range at a time, the current row kept."""
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        rows = sorted(self.rows.row_of[i] for i in ids if i in self.rows.row_of)
        selection = QItemSelection()
        last = self.rows.columnCount() - 1
        start = previous = None
        for row in rows + [None]:
            if start is not None and (row is None or row != previous + 1):
                selection.select(self.rows.index(start, 0), self.rows.index(previous, last))
                start = None
            if row is not None and start is None:
                start = row
            previous = row
        self.table.selectionModel().select(selection, QItemSelectionModel.ClearAndSelect)

    def _list_menu(self, position) -> None:
        """The list's right-click menu: what *use* and *Remove* do, on every
        selected ROI.  A right click on a selected row keeps the selection
        (Qt's), one on another row selects that row alone."""
        ids = self.selected_ids()
        if not ids:
            return
        index = self.table.indexAt(position)
        clicked = (self.rows.ids[index.row()]
                   if index.isValid() and index.row() < len(self.rows.ids) else ids[0])
        self.list_menu(ids, clicked).exec(self.table.viewport().mapToGlobal(position))

    def list_menu(self, ids, clicked):
        """The list's menu for these selected ROIs, the clicked one's
        keywords beneath (`_list_menu`), built but not shown."""
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        n = f" {len(ids)} ROIs" if len(ids) > 1 else ""
        menu.addAction(f"Use{n}", lambda: self.set_use(ids, True))
        menu.addAction(f"Don't use{n}", lambda: self.set_use(ids, False))
        menu.addSeparator()
        menu.addAction(f"Remove{n}", self._remove)
        menu.addAction(f"Save{n or ' ROI'} to a file...", lambda: self.save_rois(ids))
        # the keywords of the ROI clicked: a quick filter and sort on each,
        # without typing a condition into Filter ROIs or Sort ROIs
        keywords = self._keywords_of(clicked)
        if keywords:
            menu.addSeparator()
        for name, keyword in keywords:
            self.keyword_menu(name, keyword, menu.addMenu(f"{name}: {keyword}"))
        return menu

    def keyword_menu(self, name: str, keyword: str, menu=None):
        """What can be done with the ROIs of one keyword: sort them first,
        use or select them.  The list's row menu, the header's and the
        keyword buttons' right click (`roi_annotate`) all show this."""
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self) if menu is None else menu
        menu.addAction(f"Sort {keyword} first",
                       lambda: self.sort_keyword_first(name, keyword))
        menu.addSeparator()
        menu.addAction("Use only these", lambda: self.use_keyword(name, keyword, "only"))
        menu.addAction("Use these too", lambda: self.use_keyword(name, keyword, "also"))
        menu.addAction("Don't use these", lambda: self.use_keyword(name, keyword, "not"))
        menu.addAction("Select these", lambda: self.select_keyword(name, keyword))
        return menu

    def _header_menu(self, position) -> None:
        header = self.table.horizontalHeader()
        self.header_menu().exec(header.mapToGlobal(position))

    def header_menu(self):
        """The header's right-click menu: sort by one keyword list, either
        way, or back to the numbers; built but not shown."""
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        # ROIs to a file and back, for another data set (`roi_manager.rois_file`): here and in the
        # rows' menu rather than buttons of their own, the file's ROIs being saved with it anyway
        menu.addAction("Save ROIs to a file...", lambda: self.save_rois(self.project.chosen()))
        menu.addAction("Load ROIs from a file...", self.load_rois)
        menu.addSeparator()
        for name, words in self.project.annotation_lists.items():
            sub = menu.addMenu(f"Sort by {name}")
            for word in words:
                sub.addAction(f"{word} first",
                              lambda n=name, w=word: self.sort_keyword_first(n, w))
            sub.addSeparator()
            sub.addAction("in the list's order", lambda n=name: self.sort_by_list(n, False))
            sub.addAction("reversed", lambda n=name: self.sort_by_list(n, True))
        if self.project.annotation_lists:
            menu.addSeparator()
        menu.addAction("Order by number", self.unsort)
        opener = getattr(self, "open_results", None)     # set by the Regions tab
        if opener is not None:
            menu.addSeparator()
            menu.addAction("Results table...", opener)
        return menu

    def _keywords_of(self, roi_id) -> list:
        """``[(list, keyword)]`` of an ROI, in the order of the lists."""
        roi = self.project.rois.get(roi_id)
        if roi is None:
            return []
        order = list(self.project.annotation_lists)
        names = sorted((n for n, k in roi.annotations.items() if k), key=lambda n: (
            order.index(n) if n in order else len(order), n))
        return [(n, roi.annotations[n]) for n in names]

    def with_keyword(self, name: str, keyword: str) -> list:
        """Every ROI of the project, all files, with this keyword, in the
        list's order."""
        return [i for i in self.project.ordered_ids()
                if self.project.rois[i].annotations.get(name) == keyword]

    def use_keyword(self, name: str, keyword: str, how: str) -> None:
        """*use* by a keyword, in one undo step: ``"only"`` the ROIs with
        it and no other, ``"also"`` them besides those already used,
        ``"not"`` all but them as they were.  Over every ROI of the project,
        as Filter ROIs with no selection, but never logged: a quick look,
        where Filter ROIs is the step to record."""
        having = set(self.with_keyword(name, keyword))
        if how == "only":
            wanted = {i: i in having for i in self.project.rois}
        else:
            wanted = {i: how == "also" for i in having}
        changed = [i for i, use in wanted.items() if self.project.rois[i].use != use]
        if not changed:
            return
        what = {"only": "Use only", "also": "Use", "not": "Exclude"}[how]
        with self.project.edit(f"{what} {name} = {keyword}"):
            for roi_id in changed:
                self.project.rois[roi_id].use = wanted[roi_id]
        self._fill_table()
        self.redraw()
        self.changed.emit()

    def select_keyword(self, name: str, keyword: str) -> None:
        """Select the ROIs with this keyword that the list shows, so its
        other actions -- *Remove*, the space bar, Write results -- take them."""
        ids = [i for i in self.with_keyword(name, keyword) if i in self.rows.row_of]
        if ids:
            self._select_rows(ids)

    def unsort(self) -> None:
        """Back to the order of the ROI numbers."""
        self.project.unsort()
        self._sorted_column = None
        self._fill_table()
        self.changed.emit()

    def sort_by_list(self, name: str, descending: bool) -> None:
        """Order the list by one keyword list (`ROIProject.sort`): its
        keywords in the list's order, ROIs without one last."""
        self.project.sort([(name, descending)])
        self._sorted_column = None
        self._fill_table()
        self.changed.emit()

    def sort_keyword_first(self, name: str, keyword: str) -> None:
        """Order the list with this keyword's ROIs first
        (`ROIProject.sort_first`), and select the first of them, so Down
        steps through them."""
        order = self.project.sort_first(name, keyword)
        self._sorted_column = None
        self._fill_table()
        self.changed.emit()
        first = next((i for i in order if i in self.rows.row_of
                      and self.project.rois[i].annotations.get(name) == keyword), None)
        if first is not None:
            self.select(first)

    def _label(self, what: str, ids) -> str:
        """An undo step's name: *Exclude ROI 4*, or *Exclude 12 ROIs*."""
        if len(ids) == 1:
            number = self.project.numbers().get(ids[0])
            return f"{what} ROI {number}" if number else what
        return f"{what} {len(ids)} ROIs"

    def set_use(self, ids, use: bool) -> None:
        """Include or exclude these ROIs, in one undo step."""
        rois = [self.project.rois[i] for i in ids if i in self.project.rois]
        rois = [r for r in rois if r.use != use]
        if not rois:
            return
        with self.project.edit(self._label("Include" if use else "Exclude",
                                           [r.id for r in rois])):
            for roi in rois:
                roi.use = use
        self._fill_table()
        self.redraw()
        self.changed.emit()

    def remove_rois(self, ids) -> None:
        """Remove these ROIs, in one undo step."""
        ids = [i for i in ids if i in self.project.rois]
        if not ids:
            return
        with self.project.edit(self._label("Remove", ids)):
            for roi_id in ids:
                self.project.rois.pop(roi_id, None)
        if self.active in ids:
            self.active = None
        self._fill_table()
        self.redraw()
        self.changed.emit()

    def select(self, roi_id: str, from_table: bool = False) -> None:
        """Show an ROI: its file, the zoom around it, and the ROI image."""
        project = self.project
        roi = project.rois.get(roi_id)
        if roi is None:
            return
        self.active = roi_id
        self.draft = self.draft_polygon = None
        self.draft_lines = {}
        self.draft_ranges = {}
        self.draft_ellipse = None
        self.draft_angle = 0.0
        project.navigation["roi"] = roi_id
        if roi.file_id != self.current_file():
            ids = list(project.sources)
            if roi.file_id in ids:
                self._loading = True
                self.files.setCurrentRow(ids.index(roi.file_id))
                project.navigation["file"] = roi.file_id
                self._loading = False
        self.zoom_center = np.asarray(roi.center, float)
        if not from_table:
            self._fill_table(keep_selection=False)
        else:
            self.annotation.refresh()
        self.redraw()
        self.evaluate_active()
        self.selected.emit(roi)

    def _on_kind(self) -> None:
        self.kind = self.kind_box.currentData() or "all"
        self._fill_table()

    def _sort_by_column(self, column: int) -> None:
        """Order the list by one of its columns (`ROIList.HEADERS`)."""
        project = self.project
        descending = self._sorted_column == column
        self._sorted_column = None if descending else column
        if column == 0:
            project.unsort()
        elif column == 3:
            names = list(project.annotation_lists)
            project.sort([(n, descending) for n in names[:3]])
        else:
            def key(roi_id):
                roi = project.rois[roi_id]
                return (project.file_number(roi.file_id) if column == 1
                        else not roi.use, roi.number)
            project.order = sorted(project.rois, key=key, reverse=descending)
        self._fill_table()
        self.changed.emit()

    def step_roi(self, by: int) -> None:
        """The next (``by`` 1) or previous ROI in the list: Down and Up."""
        if not self.rows.ids:
            return
        row = self.rows.row_of.get(self.active)
        row = 0 if row is None else min(max(row + by, 0), len(self.rows.ids) - 1)
        if self.rows.ids[row] != self.active:
            self.select(self.rows.ids[row])

    def ranges_changed(self) -> None:
        """An ROI's frame or z range changed: what it holds did, so its
        outline (a track's line), the list's out-of-date marks and the
        plots follow."""
        self._fill_table()
        self._update_undo()
        self.redraw()
        self.changed.emit()

    def annotated(self) -> None:
        """An ROI's keywords or the lists changed: the list and the Regions
        tab show them."""
        self._fill_table()
        self._update_undo()
        self.changed.emit()

    # ---------------------------------------------------- the evaluation
    # Whether the selected ROI is measured and whether its figures are drawn
    # are the Regions tab's ticks, beside the steps they run (`roi_tab`); they
    # are kept in the project, so they come back with it, and read here.
    def measuring(self) -> bool:
        """Measure an ROI when it is selected or added: its steps that are out
        of date run, and what they measure is kept with it."""
        return bool(self.project.navigation.get("re_evaluate", True))

    def plotting(self) -> bool:
        """Draw the selected ROI's figures in the ROI results window."""
        return bool(self.project.navigation.get("plot_evaluation", False))

    def set_measuring(self, on: bool) -> None:
        self.project.navigation["re_evaluate"] = bool(on)
        if on:
            self.evaluate_active()
        self.changed.emit()

    def set_plotting(self, on: bool, bring_forward: bool = True) -> None:
        """Draw the selected ROI's figures, or stop.  Asked for -- the Regions
        tab's *draw its figures* -- the figures come to the front and take the
        keyboard, so the arrows step the ROIs from there; never again while
        stepping (`SiteWindow` shows without activating)."""
        self.project.navigation["plot_evaluation"] = bool(on)
        if on:
            site = self.site_window()
            site.show()
            if bring_forward:
                site.raise_()
                site.activateWindow()
            self.evaluate_active()
        elif self._site is not None:
            self._site.hide()
        self.changed.emit()

    def site_window(self):
        """The window the selected ROI's figures are drawn in, made once."""
        from .roi_site import SiteWindow
        if self._site is None:
            self._site = SiteWindow(self)
            # switching evaluator asks for that one: until it is looked at,
            # it has not been run and there is nothing to draw
            self._site.shown.connect(self._site_tab_shown)
            # closed by hand: measuring for a window nobody is looking at is
            # the cost this whole arrangement exists to avoid
            self._site.closed.connect(lambda: self.set_plotting(False))
            # Up and Down step through the ROIs from the figures too: the
            # manager's own keys are its window's, and the figures, a window
            # of their own, are what one looks at while stepping
            for key, step in ((Qt.Key_Down, 1), (Qt.Key_Up, -1)):
                walk = QShortcut(QKeySequence(key), self._site)
                walk.setContext(Qt.WindowShortcut)
                walk.activated.connect(lambda step=step: self.step_roi(step))
            # and Left and Right through the tiles, as in the manager
            for key, step in ((Qt.Key_Right, 1), (Qt.Key_Left, -1)):
                walk = QShortcut(QKeySequence(key), self._site)
                walk.setContext(Qt.WindowShortcut)
                walk.activated.connect(lambda step=step: self._step_tile(step))
        return self._site

    def _site_tab_shown(self, label: str) -> None:
        """A tab of the ROI results window looked at: the draft's figures
        while there is a measured draft, else the selected ROI's."""
        if self.draft_result() is not None:
            self._draw_draft()
        else:
            self.evaluate_active(label)

    def evaluate_active(self, label: Optional[str] = None, now: bool = False) -> None:
        """Measure the ROI being looked at, and draw what its evaluator draws.

        On this thread and on one step of one site: an evaluator sees a few
        hundred localizations, and a figure that arrives after the next ROI
        has been selected would be worse than a moment's wait.

        What runs is decided here and nowhere else.  With *measure* on, every
        step whose stored result is out of date runs, and what runs is kept,
        so the same work is not done again on the next visit; the numbers go
        to the Regions tab.  With *draw* on, the evaluator whose tab is open
        in the ROI results window is drawn as well: from what its row kept
        (`Plugin.keep` / `restore`) where the plugin keeps it, otherwise by
        running it again, current or not, since a plot is a closure over the
        data it drew.

        ``now``: measured whatever *measure* says -- the Regions tab's
        *Measure this ROI*, after a step's settings were changed.

        A chain's results on the ROI are drawn too, a tab per step ticked in
        its group (*draw*), with the steps of the run that made them, each
        run in its own scratch table (`ROIProject.browse_steps`).  Selecting
        an ROI never measures a group: it is drawn when its tab is looked
        at, and measured -- its out-of-date results, with the chain's
        settings -- by *Measure this ROI* (``now``).
        """
        from ..roi_manager import pipeline as pipeline_module
        project = self.project
        roi = self._selected()
        measure, plot = self.measuring() or now, self.plotting()
        if roi is None or self._evaluating or not (measure or plot):
            return
        browse = [b for b in project.browse_steps(roi.id) if b.steps]
        if not browse:
            self.status.showMessage("no per-region step is enabled")
            return
        from .merging import _MERGERS
        merger = _MERGERS.get(self.session) if hasattr(self, "session") else None
        if merger is not None and merger.pending():
            # not on localizations standing in for blinks still being merged
            self.status.showMessage("merging blinks... the ROI is measured when "
                                    "it is done")
            if not getattr(self, "_merge_wait", None):
                def again():
                    self._merge_wait = None
                    self.evaluate_active(label)
                self._merge_wait = merger.after(again)
            return
        number = project.numbers().get(roi.id, "")
        window = None
        # each set's tabs: every step of the project's own, a group's ticked
        tabs = [(b, [s.label for s in b.steps] if not b.name else b.labels)
                for b in browse]
        if plot:
            window = self.site_window()
            window.set_steps([b.key(l) for b, labels in tabs for l in labels])
            label = label or window.current
            window.title_for(f"ROI {number}")
        updated, drew = [], []
        self._evaluating = True
        try:
            for b, labels in tabs:
                looked = [l for l in labels if plot and label and b.key(l) == label]
                if b.name and not (now or looked):
                    continue            # a group: drawn when looked at, measured when asked
                record, results, made = project.evaluate_one(
                    roi.id, steps=b.steps, reuse=True, force=looked,
                    store=not b.name or now,
                    run="stale" if (now if b.name else measure) else "forced",
                    labels=b.owned if b.name else None, mark=b.mark)
                updated += [b.key(l) for l in made]
                drew += [b.key(l) for l in labels if results.get(l) is not None]
                failed = pipeline_module.errors(record)
                for step_label in labels if window is not None else ():
                    key, result = b.key(step_label), results.get(step_label)
                    if step_label in failed:
                        window.show_message(key, failed[step_label], failed=True)
                    elif result is not None and result.figures():
                        window.show_plots(key, result.figures(), f"ROI {number}")
                    elif result is not None:
                        window.show_message(key, "this step draws nothing; its "
                                                 "numbers are in the Regions tab")
        except Exception as error:
            self.status.showMessage(f"the measurement failed: {error}")
            return
        finally:
            self._evaluating = False
        # the table first: it writes the ROI counts into the status bar, and
        # what just happened to this site is the more useful of the two
        if updated:
            # the Regions tab shows the numbers, and a form that offers the
            # measured columns (Sort regions, Filter ROIs) offers the new ones;
            # this window refreshes its table from it too
            self.session.changed("rois")
        else:
            self._fill_table()
        if updated:
            self.status.showMessage(f"ROI {number}: {', '.join(updated)} measured")
        elif drew and plot:
            self.status.showMessage(f"ROI {number}: {', '.join(drew)} drawn from "
                                    "the result already stored")
        elif plot:
            self.status.showMessage(f"ROI {number}: nothing to draw")
        else:
            self.status.showMessage(f"ROI {number}: up to date")

    # --------------------------------------------------------------- edits
    def _add(self) -> None:
        file_id = self.current_file()
        if file_id is None or self.draft is None:
            return
        measured = self.draft_result()
        track = self.draft_track
        with self.project.edit("Add ROI") as step:
            if track is not None:
                roi = self.project.add_roi(file_id, track.center, ids=track.ids,
                                           spatial=False, origin=track.origin)
            else:
                roi = self.project.add_roi(file_id, [float(self.draft[0]),
                                                     float(self.draft[1])],
                                           polygon=self.draft_polygon,
                                           ellipse=self.draft_ellipse)
            roi.lines = dict(self.draft_lines)
            roi.angle = float(self.draft_angle)
            roi.set_source("angle", "hand" if roi.angle else "")  # turned before it was added
            roi.ranges = dict(self.draft_ranges)
            step.label = f"Add ROI {self.project.numbers().get(roi.id)}"
        self.draft = self.draft_polygon = None
        self.draft_lines = {}
        self.draft_ranges = {}
        self.draft_ellipse = None
        self.draft_angle = 0.0
        self.active = roi.id
        self.project.navigation["roi"] = roi.id
        if measured is not None:
            # what the draft measured is the new ROI's: not measured twice
            try:
                self.project.adopt_draft(roi.id, measured["record"])
            except Exception as error:   # noqa: BLE001 -- measured again below
                self.status.showMessage(f"the draft's numbers were not kept: {error}")
        self._fill_table()
        self.redraw()
        self.changed.emit()
        self.evaluate_active()           # a new ROI is measured as a selected one is
        self.selected.emit(roi)

    def _selected(self):
        return self.project.rois.get(self.active) if self.active else None

    # ------------------------------------------------- the draft, measured
    # With *measure the selected ROI* on, a draft is measured as a selected
    # ROI is, before *Add*: its numbers decide whether it is worth adding
    # (Jonas, 2026-11-30).  Nothing is stored or logged until it is added
    # (`ROIProject.measure_draft`); then the record goes to the ROI
    # (`adopt_draft`) rather than being measured again.  With *draw its
    # figures* on, the draft's figures are drawn in the ROI results window
    # in place of the selected ROI's: clicking track after track showed the
    # new numbers beside the old figures (Jonas, 2026-12-11).
    def _draft_key(self) -> Optional[str]:
        """The draft as it stands -- file, place, shape, lines, angle,
        ranges, track -- to tell whether its numbers are still its own."""
        if self.draft is None:
            return None
        track = self.draft_track
        from ..roi_manager.core import json_text
        return json_text({"file": self.current_file(),
                          "at": [float(v) for v in self.draft],
                          "polygon": self.draft_polygon, "ellipse": self.draft_ellipse,
                          "lines": self.draft_lines, "angle": float(self.draft_angle),
                          "ranges": self.draft_ranges,
                          "ids": None if track is None else track.ids})

    def _draft_roi(self):
        """The draft as an ROI not added (`ROIProject.draft_roi`), as *Add*
        would make it; None without a draft."""
        file_id = self.current_file()
        if file_id is None or self.draft is None:
            return None
        track = self.draft_track
        try:
            if track is not None:
                roi = self.project.draft_roi(file_id, track.center, ids=track.ids,
                                             spatial=False, origin=track.origin)
            else:
                roi = self.project.draft_roi(file_id, [float(self.draft[0]),
                                                       float(self.draft[1])],
                                             polygon=self.draft_polygon,
                                             ellipse=self.draft_ellipse)
        except (KeyError, ValueError):
            return None
        roi.lines = dict(self.draft_lines)
        roi.angle = float(self.draft_angle)
        roi.ranges = dict(self.draft_ranges)
        return roi

    def draft_result(self) -> Optional[dict]:
        """The draft's measurement while it is still the draft's: ``record``
        (`measure_draft`'s) and ``key``; None otherwise."""
        m = self._draft_measure
        return m if m is not None and m["key"] == self._draft_key() else None

    def _draft_moved(self) -> None:
        """On every redraw: the numbers of a draft since moved or dropped go,
        and a changed draft is measured a moment later."""
        key = self._draft_key()
        if self._draft_measure is not None and self._draft_measure["key"] != key:
            self._draft_measure = None
            self.draft_measured.emit()
        if key is not None and self._draft_measure is None and self._drafts_measured():
            self._draft_timer.start()

    def _measure_draft(self) -> None:
        """The project's per-region steps on the draft, nothing stored.
        Called by a timer: it never raises."""
        try:
            key = self._draft_key()
            if key is None or not self._drafts_measured() or self._evaluating \
                    or self.draft_result() is not None:
                return
            from .merging import _MERGERS
            merger = _MERGERS.get(self.session)
            if merger is not None and merger.pending():
                self.status.showMessage("merging blinks... the draft is measured once "
                                        "it is done and the draft moves, or when added")
                return
            roi = self._draft_roi()
            if roi is None or not self.project.resolved():
                return
            self._evaluating = True
            try:
                record, results = self.project.measure_draft(roi)
            finally:
                self._evaluating = False
            self._draft_measure = {"key": key, "record": record, "results": results}
            failed = [label for label, entry in (record.get("steps") or {}).items()
                      if "error" in entry]
            self.status.showMessage(
                "draft measured: its numbers are in the Regions tab; Add (Enter) keeps them"
                + (f" -- {', '.join(failed)} failed" if failed else ""))
            self.draft_measured.emit()
            self._draw_draft()
        except Exception as error:      # noqa: BLE001 -- a timer's callable
            self._evaluating = False
            self.status.showMessage(f"the draft was not measured: {error}")

    def _drafts_measured(self) -> bool:
        """Is a draft measured?  When the selected ROI would be: measured,
        or its figures drawn."""
        return self.measuring() or self.plotting()

    def _draw_draft(self) -> None:
        """The measured draft's figures in the ROI results window, a tab per
        step of the project's own -- the steps a draft is measured with; a
        group's results belong to an ROI its chain ran on, which a draft is
        not."""
        measured = self.draft_result()
        if measured is None or not self.plotting():
            return
        from ..roi_manager import pipeline as pipeline_module
        labels = [step.label for step in self.project.resolved()]
        window = self.site_window()
        window.set_steps(labels)
        window.title_for("draft, not added")
        failed = pipeline_module.errors(measured["record"])
        results = measured.get("results") or {}
        for label in labels:
            result = results.get(label)
            if label in failed:
                window.show_message(label, failed[label], failed=True)
            elif result is not None and result.figures():
                window.show_plots(label, result.figures(), "draft, not added")
            elif result is not None:
                window.show_message(label, "this step draws nothing; its "
                                           "numbers are in the Regions tab")

    def _draw_overlays(self, roi) -> None:
        """What the per-region steps drew over this ROI (`Result.overlays`),
        as stored with its results -- current or not, as the numbers in the
        Regions tab are shown -- in a colour of their own; none for a draft,
        which nothing has measured."""
        from ..regions import Region
        xs, ys, px, py, polygons = [], [], [], [], []
        if roi is not None:
            for table in self.project.tables.values():
                entry = table.entry(roi.id) if roi.id in table else None
                for shape in (entry or {}).get("overlays") or ():
                    p = np.asarray(shape["points"], float).reshape(-1, 2)
                    if shape["kind"] == "points":
                        px += list(p[:, 0])
                        py += list(p[:, 1])
                        continue
                    if shape["kind"] == "polygon":
                        polygons.append(p)
                        continue
                    if shape["kind"] == "circle":
                        ox, oy = Region.circle(p[0], shape["radius"]).outline()
                    else:
                        ox, oy = p[:, 0], p[:, 1]
                    xs += list(ox) + [np.nan]
                    ys += list(oy) + [np.nan]
        self.roi_pane.draw("overlay", xs, ys)
        self.roi_pane.draw("overlay_points", px, py)
        self.roi_pane.fill_polygons(polygons)

    # ------------------------------------------------------------ geometry
    def show_geometry(self) -> None:
        """The project's shape, size and ROI view in the fields; the shape
        *track* while a click drafts tracks (`ROIProject.drafts_tracks`)."""
        project = self.project
        was, self._filling_geometry = self._filling_geometry, True
        try:
            self.shape_box.setCurrentText("track" if project.drafts_tracks
                                          else project.shape)
            self.size_box.setEnabled(not project.drafts_tracks)
            if not self.size_box.hasFocus():
                self.size_box.setValue(project.size_nm)
            if not self.view_box.hasFocus():
                self.view_box.setValue(project.preview_nm)
        finally:
            self._filling_geometry = was

    def _on_draft_shape(self, text: str) -> None:
        """A shape chosen: what a click drafts from now on, whatever the
        layer draws.  *track* leaves the shape of the ROIs that have one."""
        if self._filling_geometry:
            return
        self.project.navigation["draft"] = "track" if text == "track" else "shape"
        self.size_box.setEnabled(text != "track")
        if text != "track":
            self._on_geometry()

    def _on_geometry(self) -> None:
        if self._filling_geometry:
            return
        shape = self.shape_box.currentText()
        try:
            self.project.set_geometry(self.size_box.value(),
                                      None if shape == "track" else shape)
        except ValueError as error:
            self.status.showMessage(str(error))
            return
        self.project.preview_nm = self.view_box.value()
        self._fill_table()               # the out-of-date marks follow the size
        self.redraw()
        self.changed.emit()

    def _from_region(self) -> None:
        """The region drawn in the 2D view becomes an ROI of the file shown,
        its outline kept as it is."""
        region = self.session.roi
        file_id = self.current_file()
        if region is None:
            self.status.showMessage("draw a region in the 2D view first")
            return
        if file_id is None:
            return
        if not self.session.axes().is_default:
            # an ROI is a place in nanometres; this region is in the picture's units
            self.status.showMessage("the 2D view shows custom axes; switch them off "
                                    "to draw a region that can become an ROI")
            return
        try:
            roi = self.project.add_drawn(region, file_id)
        except ValueError as error:      # a line of zero width, a degenerate outline
            self.status.showMessage(str(error))
            return
        self.draft = None
        self.select(roi.id)
        self.changed.emit()
        self.status.showMessage(f"added the drawn {region.kind} as ROI {roi.number}")

    def save_rois(self, ids, path: str = "") -> None:
        """These ROIs to a .json file (`rois_file.write_rois`), asked for when ``path`` is empty."""
        from PySide6.QtWidgets import QFileDialog
        from . import folders
        from ..roi_manager.rois_file import write_rois
        if not path:
            source = self.project.sources.get(self.current_file() or "")
            start = str(Path(folders.data_start()) / f"{getattr(source, 'name', 'rois')}_rois.json")
            path, _ = QFileDialog.getSaveFileName(self, "Save ROIs", start, "ROIs (*.json)")
            if not path:
                return
        try:
            written = write_rois(path, self.project, ids)
        except (OSError, ValueError) as error:
            self.status.showMessage(str(error))
            return
        self.status.showMessage(f"saved {len(ids)} ROIs to {written.name}")

    def load_rois(self, path: str = "", replace: bool = False) -> None:
        """ROIs from a file `save_rois` wrote, added to the file shown, in one undo step."""
        from PySide6.QtWidgets import QFileDialog
        from . import folders
        from ..roi_manager.rois_file import add_rois, read_rois
        file_id = self.current_file()
        if file_id is None:
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Load ROIs", str(folders.data_start()),
                                                  "ROIs (*.json)")
            if not path:
                return
        try:
            added = add_rois(self.project, file_id, read_rois(path), replace=replace,
                             label=f"Load ROIs from {Path(path).name}")
        except (OSError, ValueError, KeyError) as error:
            self.status.showMessage(str(error))
            return
        self.session.changed("rois")
        self.changed.emit()
        self.status.showMessage(f"added {len(added)} ROIs from {Path(path).name}")

    def showEvent(self, event) -> None:
        """The splitters sized once the window has its size: set before, Qt
        shares the room out again by what each side asks for, and the zoom,
        which asks least, came out half as wide as the others."""
        super().showEvent(event)
        if self._sized:
            return
        self._sized = True
        self.size_panes()

    def size_panes(self) -> None:
        """Three pictures of a third of the width each, as tall as they are
        wide (with the row of buttons over each), the lists and *annotate*
        sharing the rest; never less than a third of the height below."""
        width = self.whole_splitter.width() or self.width()
        height = self.whole_splitter.height() or self.height()
        third = width // 3
        self.top_splitter.setSizes([third, third, width - 2 * third])
        self.bottom_splitter.setSizes([width // 2, width - width // 2])
        above = self.roi_pane.height() - self.roi_pane.graphics.height()
        rows = self.roi_bar.height() + max(above, 0) + 12
        pictures = min(third + rows, int(height * 0.67))
        self.whole_splitter.setSizes([pictures, height - pictures])

    def shown_roi(self):
        """The ROI the ROI image shows: the draft, as the ROI *Add* would
        make of it (not stored), or the selected one; None when neither."""
        from dataclasses import replace
        from ..roi_manager.core import ROI
        if self.draft is None:
            return self._selected()
        if self.draft_track is not None:
            return replace(self.draft_track, ranges=dict(self.draft_ranges),
                           angle=float(self.draft_angle))
        file_id = self.current_file()
        if file_id is None:
            return None
        return ROI(file_id, [float(self.draft[0]), float(self.draft[1])],
                   polygon=self.draft_polygon, ellipse=self.draft_ellipse,
                   lines=dict(self.draft_lines),
                   angle=float(self.draft_angle), ranges=dict(self.draft_ranges))

    def _follow_ranges(self) -> None:
        """*ranges* shows what the ROI image does -- the draft while
        there is one -- so it is refreshed when that changes, not on every
        redraw (its plots measure the ROI)."""
        roi = self.shown_roi()
        key = None if roi is None else (
            self.draft is not None, roi.id if self.draft is None else None,
            tuple(roi.center), id(roi.polygon), id(roi.ellipse),
            tuple(sorted((c, tuple(b)) for c, b in roi.ranges.items())))
        if key != getattr(self, "_ranges_key", None) and hasattr(self, "annotation"):
            self._ranges_key = key
            self.annotation.ranges.refresh()

    def set_draft_ranges(self, ranges: dict) -> None:
        """The draft's ranges, ``{attribute: [low, high] or None}``, set in
        *ranges*: not an edit of the project, so no undo step."""
        from ..roi_manager.core import value_range
        out = dict(self.draft_ranges)
        for column, bounds in ranges.items():
            bounds = value_range(bounds, f"{column} range")
            out.pop(column, None)
            if bounds is not None:
                out[column] = bounds
        self.draft_ranges = out
        self.redraw()

    def _cut_to_ranges(self, view):
        """The ROI image's layers without the localizations inside the shown
        ROI that its frame or z range leaves out -- what it measures, where
        it is, and everything round it as it is.  The ROI image only: the
        overview and the zoom show the file whatever an ROI's range."""
        from dataclasses import replace
        from ..roi_manager.core import narrow
        roi = self.shown_roi()
        if roi is None or not roi.ranges:
            return view
        layers, state = view
        whole = replace(roi, ranges={})
        only_ranges = replace(roi, ids={})
        out = []
        for snap in layers:
            if snap.locs is None or snap.index is None or snap.mask is None \
                    or not snap.visible:
                out.append(snap)
                continue
            try:
                rows = self.project.members(whole, snap.locs, snap.index)
            except Exception:          # a picture is a courtesy, never a failure
                out.append(snap)
                continue
            cut = np.setdiff1d(rows, narrow(only_ranges, snap.locs, rows),
                               assume_unique=True)
            cut = cut[cut < len(snap.mask)]
            if not len(cut):
                out.append(snap)
                continue
            mask = np.array(snap.mask, dtype=bool, copy=True)
            mask[cut] = False
            out.append(replace(snap, mask=mask, known_indices=None, memo={}))
        return tuple(out), state

    # ------------------------------------------------------------- turning
    def _shown_angle(self) -> float:
        """The angle of what the ROI pane shows: the draft's or the ROI's."""
        if self.draft is not None:
            return float(self.draft_angle)
        roi = self._selected()
        return float(roi.angle) if roi is not None else 0.0

    def _draft_site_angle(self) -> float:
        return float(self.draft_angle) if self.project.rotate else 0.0

    def _show_turn_controls(self) -> None:
        """The angle and its button only while the ROIs are rotated."""
        on = bool(self.project.rotate)
        for w in (self.angle_box, self.angle_from_line):
            w.setVisible(on)

    def _place_handle(self, centre, half: float, xs, ys) -> None:
        """The handle above what the ROI pane shows, while the ROIs rotate."""
        if not self.project.rotate or (self.draft is None and self._selected() is None):
            self.roi_pane.show_handle()
            return
        from ..regions import SiteFrame
        _, v = SiteFrame(centre, self._shown_angle()).columns(xs, ys)
        top = -float(np.nanmin(v)) if len(v) and np.isfinite(v).any() else 0.0
        stem = HANDLE_STEM_PIXELS * (self.roi_pane.fov.pixelsize
                                     if self.roi_pane.fov is not None else 0.0)
        reach = float(np.clip(top, 0.0, max(0.9 * half - stem, 0.0)))
        self.roi_pane.show_handle(centre, reach)
        was, self._loading = self._loading, True
        self.angle_box.setValue(self._shown_angle())
        self._loading = was

    def _on_rotate(self, on: bool) -> None:
        if self._loading:
            return
        self.project.set_rotate(on)
        self._show_turn_controls()
        # what each ROI holds has changed: the list marks the out-of-date
        self.annotated()
        self.redraw()

    def _snapped(self, angle: float, snap: bool) -> float:
        from ..roi_manager.core import normal_angle
        if snap:
            angle = SNAP_DEGREES * round(angle / SNAP_DEGREES)
        return normal_angle(angle)

    def _on_turning(self, delta: float, snap: bool) -> None:
        """The handle being dragged: the picture turns with it, nothing is
        rendered or stored until it is let go."""
        if self._turn_base is None:
            self._turn_base = self._shown_angle()
        angle = self._snapped(self._turn_base - delta, snap)
        turn = self.roi_pane.turn
        if turn is not None:
            self.roi_pane.set_turn(turn[0], angle)
            handle = self.roi_pane.handle
            if handle is not None:
                self.roi_pane.show_handle(handle[0], handle[1], self._turn_base - angle)
        was, self._loading = self._loading, True
        self.angle_box.setValue(angle)
        self._loading = was

    def _on_turned(self, delta: float, snap: bool) -> None:
        base = self._turn_base if self._turn_base is not None else self._shown_angle()
        self._turn_base = None
        self.set_angle(self._snapped(base - delta, snap))

    def _on_angle_box(self, value: float) -> None:
        if not self._loading:
            self.set_angle(value)

    def _step_angle(self, step: float) -> None:
        """[ and ]: turn by a degree."""
        if self.project.rotate and (self.draft is not None or self._selected() is not None):
            self.set_angle(self._shown_angle() + step)

    def _angle_from_line(self) -> None:
        """The angle of the chosen line: drawn along the structure, as SMAP's
        rotation line was."""
        from ..roi_manager.core import line_angle_length
        line = self._shown_lines().get(self.line_name)
        if line is None:
            self.status.showMessage(f"this ROI has no line {self.line_name!r}: "
                                    "draw it along the structure first")
            return
        self.set_angle(line_angle_length(line)[0])

    def set_angle(self, angle: float) -> None:
        """Turn the draft or the selected ROI to ``angle`` degrees: one ROI
        undo step, and a picture rendered for it."""
        from ..roi_manager.core import normal_angle
        angle = normal_angle(angle)
        roi = self._selected()
        if self.draft is not None:
            self.draft_angle = angle
        elif roi is not None:
            self.project.set_angle(roi.id, angle)
            self.annotated()
        else:
            return
        self.redraw()

    def _toggle(self) -> None:
        """Space: include or exclude the selected ROIs -- all excluded when
        all are included, else all included, as a box that is partly ticked
        ticks."""
        ids = self.selected_ids()
        if ids:
            self.set_use(ids, not all(self.project.rois[i].use for i in ids))

    def _remove(self) -> None:
        """*Remove*: the selected ROIs.  Never asked: *Undo* brings them all
        back in one step, which a question would only delay."""
        self.remove_rois(self.selected_ids())
