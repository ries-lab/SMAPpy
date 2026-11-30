"""Drawing a region on a figure's panel: two buttons, and shapes that stay editable.

A region is a few shapes to *fit in* and to *leave out* (`drawn_region`).  The fitters' Preview
frame takes one (`ShapeEdit`) and so does the PSF calibration's Stacks page; both get this editor,
so a region is drawn the same way wherever it is drawn.

**Two buttons, one shape each.**  *fit in: rectangle* and *leave out: rectangle* above the figure:
a press arms one, the next drag draws that shape, and the button lets go.  A drag with no button
armed draws nothing -- it moves or resizes what it grabs -- so adjusting a shape never draws a new
one by mistake, and nobody has to find a key to know how to start.  A right-click on a button
chooses its shape (rectangle, ellipse along x and y, polygon) and its label says which.  A polygon
is drawn by clicking its corners; a click on the first one, or a double-click, closes it.

**Every shape is editable, always.**  A click selects a shape and shows its handles: drag one to
resize (a polygon's corners one by one), drag inside to move.  A right-click on a shape changes its
shape or kind or deletes it; on empty space it offers *clear all*, never clearing at once, so a
right-click aimed badly costs nothing.  Delete removes the selected shape, Escape lets go, Ctrl+Z
undoes.  While matplotlib's zoom or pan is on, the mouse is theirs.

Each change is written into the shapes in place and handed to the edit's ``on_change`` (which the
plugin panel set to write the form), then the figure is drawn again (``redraw``) from that same
list, so what the panel shows is what the settings hold.  Before (2026-11) four tool buttons, an
*edit* mode, *undo* and *clear* sat above the figure (`shape_tools`), and a shape was edited
through matplotlib's selectors, one at a time; with every shape live, hit-testing across them is
the editor's own, which the selectors could not do.
"""
from __future__ import annotations

import copy

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QCursor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QWidget

from ..drawn_region import SHAPES, bounds, box_corners, make, outline, shape_of

COLOURS = {"include": "#2ca02c", "exclude": "#d62728"}
WORDS = {"include": "fit in", "exclude": "leave out"}
#: how near, in screen pixels, a click must be to a handle or an outline to take it
GRAB_PX = 7
#: corners a rectangle or ellipse becomes when turned into a polygon
POLYGON_FROM_ELLIPSE = 16


def box_handles(points) -> list:
    """A rectangle's or ellipse's eight handles: (x, y, which box edges it moves -- left, right,
    bottom, top in data values: x0, x1, y0, y1)."""
    x0, y0, x1, y1 = bounds(points)
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    return [(x0, y0, (1, 0, 1, 0)), (x1, y0, (0, 1, 1, 0)), (x1, y1, (0, 1, 0, 1)),
            (x0, y1, (1, 0, 0, 1)), (xm, y0, (0, 0, 1, 0)), (x1, ym, (0, 1, 0, 0)),
            (xm, y1, (0, 0, 0, 1)), (x0, ym, (1, 0, 0, 0))]


class RegionEditor(QWidget):
    """The two buttons for a `ShapeEdit`, and the drawing and editing on its panel."""

    def __init__(self, canvas, redraw, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        self.redraw = redraw                  # draws the figure again, then `attach`
        self.edit = None
        self.ax = None
        self.shape_for = {"include": "rectangle", "exclude": "rectangle"}
        self.selected = None                  # the index of the shape with handles
        self.history = []                     # the shapes before each change, for Ctrl+Z
        self._drag = None                     # what the mouse holds: ("new"|"move"|"box"|"vertex", ...)
        self._polygon = []                    # corners of a polygon being drawn
        self._overlay = []                    # artists of the selection and the shape being drawn
        self._known = None                    # the last region attached, whose history this is
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 2, 4, 2)
        self.buttons = {}
        for kind in ("include", "exclude"):
            button = QPushButton(checkable=True)
            button.setContextMenuPolicy(Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(lambda _pos, k=kind: self._button_menu(k).popup(QCursor.pos()))
            button.toggled.connect(lambda on, k=kind: self._armed(k, on))
            row.addWidget(button)
            self.buttons[kind] = button
            self._label(kind)
        self.hint = QLabel("")
        self.hint.setStyleSheet("color: gray")
        row.addWidget(self.hint)
        row.addStretch(1)
        for name in ("button_press_event", "motion_notify_event", "button_release_event", "key_press_event"):
            canvas.mpl_connect(name, getattr(self, "_" + name.split("_")[0] + "_" + name.split("_")[1]))
        self.hide()

    # ------------------------------------------------------------ the buttons
    def _label(self, kind: str) -> None:
        button = self.buttons[kind]
        button.setText(f"{WORDS[kind]}: {self.shape_for[kind]}")
        how = ("click its corners, then the first one again" if self.shape_for[kind] == "polygon"
               else f"drag the {self.shape_for[kind]}")
        button.setToolTip(f"press, then {how}: a part of the frame to {WORDS[kind]}.  Right-click: the shape.  "
                          f"Drawn shapes are moved and resized by dragging; right-click one to change "
                          f"or delete it")

    def _button_menu(self, kind: str) -> QMenu:
        """A button's right-click: which shape it draws."""
        menu = QMenu(self)
        group = QActionGroup(menu)
        for shape in SHAPES:
            action = QAction(shape, menu, checkable=True, checked=shape == self.shape_for[kind])
            action.triggered.connect(lambda _=False, s=shape: self.set_button_shape(kind, s))
            group.addAction(action)
            menu.addAction(action)
        return menu

    def set_button_shape(self, kind: str, shape: str) -> None:
        self.shape_for[kind] = shape
        self._label(kind)
        if self.buttons[kind].isChecked():
            self._polygon = []
            self._show_hint()

    def armed(self):
        """The kind the next drag draws, or None."""
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)

    def arm(self, kind) -> None:
        """Press a button (None: let go of any)."""
        for k, b in self.buttons.items():
            b.setChecked(k == kind)

    def _armed(self, kind: str, on: bool) -> None:
        if on:
            other = self.buttons["exclude" if kind == "include" else "include"]
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self._polygon = []
        self._drag = None
        self._show_hint()
        self._draw_overlay()

    def _show_hint(self) -> None:
        kind = self.armed()
        if kind is None:
            self.hint.setText("")
        elif self.shape_for[kind] == "polygon":
            self.hint.setText("click the corners; the first again to close, Escape to stop")
        else:
            self.hint.setText(f"drag a {self.shape_for[kind]}")

    # ------------------------------------------------------------ the edit
    def attach(self, edit, figure) -> None:
        """Draw on ``edit``'s panel of ``figure`` (just drawn), or show nothing when there is no
        edit.  The armed button, the selection and the history stay over a figure drawn again."""
        if edit is not None and edit is not self._known:     # another region: its own history
            self.history = []
            self.selected = None
            self._known = edit
        self.edit = edit
        axes = list(figure.axes) if figure is not None else []
        self.ax = axes[edit.panel] if edit is not None and edit.panel < len(axes) else None
        self.setVisible(self.ax is not None)
        self._overlay = []
        if self.edit is not None and self.selected is not None and self.selected >= len(self.edit.shapes):
            self.selected = None
        self._draw_overlay()

    @property
    def shapes(self) -> list:
        return self.edit.shapes if self.edit is not None else []

    # ------------------------------------------------------------ hit testing
    def _screen(self, xy) -> np.ndarray:
        return self.ax.transData.transform(np.asarray(xy, float).reshape(-1, 2))

    def _handles(self, index: int) -> list:
        shape = self.shapes[index]
        if shape_of(shape) == "polygon":
            return [(x, y, ("vertex", i)) for i, (x, y) in enumerate(shape["points"])]
        return [(x, y, ("box", moves)) for x, y, moves in box_handles(shape["points"])]

    def handle_at(self, event):
        """The selected shape's handle under the mouse: (index, what), or None."""
        if self.selected is None:
            return None
        handles = self._handles(self.selected)
        if not handles:
            return None
        where = self._screen([(x, y) for x, y, _ in handles])
        d = np.hypot(where[:, 0] - event.x, where[:, 1] - event.y)
        i = int(np.argmin(d))
        return (self.selected, handles[i][2]) if d[i] <= GRAB_PX else None

    def shape_at(self, x: float, y: float):
        """The index of the shape under (x, y) -- the selected one first, then the one drawn
        last -- within `GRAB_PX` of its outline or inside it; None when none."""
        from matplotlib.path import Path
        if self.edit is None or self.ax is None:
            return None
        order = list(range(len(self.shapes) - 1, -1, -1))
        if self.selected is not None and self.selected in order:
            order.remove(self.selected)
            order.insert(0, self.selected)
        here = self._screen([(x, y)])[0]
        for index in order:
            points = outline(self.shapes[index])
            if len(points) < 3:
                continue
            path = Path(self._screen(np.vstack([points, points[:1]])), closed=True)
            if path.contains_point(here, radius=GRAB_PX) or path.contains_point(here, radius=-GRAB_PX):
                return index
        return None

    def _ours(self, event) -> bool:
        if self.ax is None or self.edit is None or event.inaxes is not self.ax or event.xdata is None:
            return False
        toolbar = getattr(self.canvas, "toolbar", None)
        return not (toolbar is not None and getattr(toolbar, "mode", ""))     # zooming or panning

    # ------------------------------------------------------------ the mouse
    def _button_press(self, event) -> None:
        try:
            if not self._ours(event):
                return
            if event.button == 3:
                index = self.shape_at(event.xdata, event.ydata)
                if index is not None:
                    self.selected = index
                    self._draw_overlay()
                self.menu_for(index).popup(QCursor.pos())
                return
            if event.button != 1:
                return
            kind = self.armed()
            if kind is not None:
                self._press_drawing(kind, event)
                return
            grabbed = self.handle_at(event)
            if grabbed is not None:
                self._drag = (grabbed[1][0], grabbed[0], grabbed[1][1], copy.deepcopy(self.shapes[grabbed[0]]))
                return
            index = self.shape_at(event.xdata, event.ydata)
            self.selected = index
            if index is not None:
                self._drag = ("move", index, (event.xdata, event.ydata), copy.deepcopy(self.shapes[index]))
            self._draw_overlay()
        except Exception as error:                       # never out of a Qt slot
            print(f"the region could not be edited: {error}")

    def _press_drawing(self, kind: str, event) -> None:
        shape = self.shape_for[kind]
        if shape != "polygon":
            self._drag = ("new", kind, (event.xdata, event.ydata), (event.xdata, event.ydata))
            return
        if self._polygon:
            first = self._screen([self._polygon[0]])[0]
            closing = len(self._polygon) >= 3 and (
                np.hypot(first[0] - event.x, first[1] - event.y) <= GRAB_PX or getattr(event, "dblclick", False))
            if closing:
                self._add(make(kind, "polygon", self._polygon))
                self._polygon = []
                self.arm(None)
                return
        self._polygon.append((float(event.xdata), float(event.ydata)))
        self._draw_overlay()

    def _motion_notify(self, event) -> None:
        try:
            if self._drag is None and not self._polygon:
                return
            if not self._ours(event):
                return
            x, y = float(event.xdata), float(event.ydata)
            if self._drag is not None:
                what = self._drag[0]
                if what == "new":
                    self._drag = self._drag[:3] + ((x, y),)
                else:
                    self.shapes[self._drag[1]] = self._moved(x, y)
            self._draw_overlay(cursor=(x, y))
        except Exception as error:
            print(f"the region could not be edited: {error}")

    def _moved(self, x: float, y: float) -> dict:
        """The held shape as the mouse now puts it."""
        what, index, how, before = self._drag
        shape = copy.deepcopy(before)
        points = np.asarray(before["points"], float)
        if what == "move":
            shape["points"] = (points + (x - how[0], y - how[1])).tolist()
        elif what == "vertex":
            points[how] = (x, y)
            shape["points"] = points.tolist()
        elif what == "box":
            x0, y0, x1, y1 = bounds(points)
            mx0, mx1, my0, my1 = how
            x0, x1 = (x if mx0 else x0), (x if mx1 else x1)
            y0, y1 = (y if my0 else y0), (y if my1 else y1)
            shape["points"] = box_corners(x0, y0, x1, y1)
        return shape

    def _button_release(self, event) -> None:
        try:
            if self._drag is None:
                return
            drag, self._drag = self._drag, None
            if drag[0] == "new":
                _, kind, (x0, y0), (x1, y1) = drag
                if event.xdata is not None and event.inaxes is self.ax:
                    x1, y1 = event.xdata, event.ydata
                if abs(x1 - x0) < 1e-9 or abs(y1 - y0) < 1e-9:
                    return                                   # a click, not a drag
                self._add(make(kind, self.shape_for[kind], box_corners(x0, y0, x1, y1)))
                self.arm(None)
                return
            index, before = drag[1], drag[3]
            if self.shapes[index] == before:
                self._draw_overlay()
                return
            moved = self.shapes[index]
            self.shapes[index] = before
            self._change(lambda shapes: shapes.__setitem__(index, moved))
        except Exception as error:
            print(f"the region could not be edited: {error}")

    def _key_press(self, event) -> None:
        try:
            if self.edit is None or self.ax is None:
                return
            if event.key in ("delete", "backspace") and self.selected is not None:
                self.delete(self.selected)
            elif event.key == "escape":
                self._polygon, self._drag = [], None
                self.arm(None)
                self.selected = None
                self._draw_overlay()
            elif event.key in ("ctrl+z", "cmd+z"):
                self.undo()
        except Exception as error:
            print(f"the region could not be edited: {error}")

    # ------------------------------------------------------------ the right-click
    def menu_for(self, index) -> QMenu:
        """The right-click menu: a shape's (its shape, its kind, delete), or on empty space's
        (*clear all*, *undo*).  Built apart from showing it, so a test can trigger its actions."""
        menu = QMenu(self)
        if index is None:
            clear = menu.addAction("clear all regions", self.clear)
            clear.setEnabled(bool(self.shapes))
            undo = menu.addAction("undo", self.undo)
            undo.setEnabled(bool(self.history))
            return menu
        shape = self.shapes[index]
        group = QActionGroup(menu)
        for form in SHAPES:
            action = QAction(form, menu, checkable=True, checked=shape_of(shape) == form)
            action.triggered.connect(lambda _=False, f=form: self.set_shape(index, f))
            group.addAction(action)
            menu.addAction(action)
        menu.addSeparator()
        kinds = QActionGroup(menu)
        for kind in ("include", "exclude"):
            action = QAction(WORDS[kind], menu, checkable=True, checked=shape.get("kind") == kind)
            action.triggered.connect(lambda _=False, k=kind: self.set_kind(index, k))
            kinds.addAction(action)
            menu.addAction(action)
        menu.addSeparator()
        menu.addAction("delete", lambda: self.delete(index))
        return menu

    # ------------------------------------------------------------ changes
    def _add(self, shape: dict) -> None:
        self._change(lambda shapes: shapes.append(shape))
        self.selected = len(self.shapes) - 1
        self._draw_overlay()

    def set_shape(self, index: int, form: str) -> None:
        """Shape ``index`` drawn as ``form``: a rectangle and an ellipse share their box; a polygon
        becomes the box (or the ellipse's corners) the other way."""
        shape = self.shapes[index]
        if shape_of(shape) == form:
            return
        if form == "polygon":
            points = outline(shape)
            if shape_of(shape) == "ellipse":
                points = points[::max(len(points) // POLYGON_FROM_ELLIPSE, 1)]
        else:
            points = box_corners(*bounds(shape["points"]))
        new = make(shape.get("kind"), form, points)
        self._change(lambda shapes: shapes.__setitem__(index, new))

    def set_kind(self, index: int, kind: str) -> None:
        if self.shapes[index].get("kind") == kind:
            return
        new = dict(self.shapes[index], kind=kind)
        self._change(lambda shapes: shapes.__setitem__(index, new))

    def delete(self, index: int) -> None:
        self.selected = None
        self._change(lambda shapes: shapes.pop(index))

    def clear(self) -> None:
        if self.shapes:
            self.selected = None
            self._change(lambda shapes: shapes.clear())

    def undo(self) -> None:
        if not self.history or self.edit is None:
            return
        self.edit.shapes[:] = self.history.pop()
        self.selected = None
        self._changed()

    def _change(self, how) -> None:
        """One step: the shapes before it kept for *undo*, then changed in place."""
        self.history.append(copy.deepcopy(self.edit.shapes))
        del self.history[:-50]
        how(self.edit.shapes)
        self._changed()

    def _changed(self) -> None:
        """Into the settings, then onto the panel."""
        if self.edit is not None and self.edit.on_change is not None:
            try:
                self.edit.on_change(list(self.edit.shapes))
            except Exception as error:               # never out of a Qt slot
                print(f"the drawn shapes could not be kept: {error}")
        self.redraw()

    # ------------------------------------------------------------ what is drawn over the figure
    def _draw_overlay(self, cursor=None) -> None:
        """The selected shape's handles, a shape being dragged, a polygon being drawn: drawn over
        the figure without drawing it again."""
        for artist in self._overlay:
            try:
                artist.remove()
            except Exception:
                pass
        self._overlay = []
        if self.ax is None:
            return
        limits = self.ax.get_xlim(), self.ax.get_ylim()
        if self._drag is not None and self._drag[0] == "new":
            _, kind, start, end = self._drag
            preview = make(kind, self.shape_for[kind], box_corners(*start, *end))
            self._outline(preview, lw=1.5)
        elif self._drag is not None:
            self._outline(self.shapes[self._drag[1]], lw=2)
        if self._polygon:
            kind = self.armed() or "include"
            xy = np.asarray(self._polygon + ([cursor] if cursor else []), float)
            self._overlay += self.ax.plot(xy[:, 0], xy[:, 1], "-o", color=COLOURS[kind], lw=1.5, ms=4)
        if self.selected is not None and self.selected < len(self.shapes):
            colour = COLOURS.get(self.shapes[self.selected].get("kind"), COLOURS["include"])
            handles = np.asarray([(x, y) for x, y, _ in self._handles(self.selected)], float)
            self._overlay += self.ax.plot(handles[:, 0], handles[:, 1], "s", ms=6, mfc="white",
                                          mec=colour, mew=1.5, zorder=10)
        self.ax.set_xlim(limits[0])
        self.ax.set_ylim(limits[1])
        self.canvas.draw_idle()

    def _outline(self, shape: dict, lw: float) -> None:
        points = outline(shape)
        if len(points) < 3:
            return
        closed = np.vstack([points, points[:1]])
        colour = COLOURS.get(shape.get("kind"), COLOURS["include"])
        self._overlay += self.ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=lw,
                                      ls="-" if shape.get("kind") == "include" else "--", zorder=9)
