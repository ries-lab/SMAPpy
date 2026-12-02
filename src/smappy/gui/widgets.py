"""Small widgets the panels are built from."""
from __future__ import annotations

import math
from typing import List, Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QIcon, QPixmap
from PySide6.QtWidgets import (QDoubleSpinBox, QFrame, QHBoxLayout, QLayout,
                               QPushButton, QScrollArea, QToolButton, QVBoxLayout,
                               QWidget)

# The control window's width.  A tab whose content would ask for more (a long
# file name in a wrapping label) caps its own hint at this, so one tab never
# widens the window for the other three.
CONTROL_WIDTH = 380

# a plugin's title against its parts' (`CollapsibleSection`'s ``major``)
MAJOR_SCALE = 1.3


def section_title_style(button, major: bool = False) -> str:
    """The style of a section's title: bold, a major one larger
    (`MAJOR_SCALE`).  On macOS a minor one also takes the size of the text
    around it: there a tool button gets a smaller font than a label (11
    against 13 pt), so the parts and "more" folds of a form were titled
    smaller than the fields they hold.  Elsewhere the two are the same."""
    import sys
    from PySide6.QtWidgets import QApplication
    style = "border: none; font-weight: bold;"
    size = (button.font().pointSizeF() * MAJOR_SCALE if major
            else QApplication.font("QLabel").pointSizeF() if sys.platform == "darwin"
            else 0.0)
    if size > 0:
        style += f" font-size: {size:.1f}pt;"
    return style


# ------------------------------------------------------ numbers as shown
# A value the program fills in -- a colour range from quantiles, a bound
# dragged on a histogram, the maximum the view has now -- comes with every
# digit a float carries, and 23.4817 nm reads as more than it means.  So it is
# rounded where it is made: to 0.1 % of the range it lives in, which is finer
# than a drag or a quantile can place it, or to a whole number where that
# step is 1 or more.

def round_in_span(value: float, span: float, resolution: float = 1e-3) -> float:
    """``value`` to a round step of about ``resolution`` x ``span``: 0.1 % of
    a 0..100 range is 0.1, of a 0..5000 range a whole number."""
    if not (math.isfinite(value) and math.isfinite(span)) or span <= 0:
        return value
    step = 10.0 ** math.floor(math.log10(span * resolution))
    if step >= 1:
        return float(round(value / step) * step)
    digits = -math.floor(math.log10(step))
    return round(value, digits)


def round_significant(value: float, digits: int = 3) -> float:
    """``value`` to ``digits`` significant digits: 0.1 % for 3."""
    if not math.isfinite(value) or value == 0:
        return value
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


class CompactSpinBox(QDoubleSpinBox):
    """A spin box that leaves out the zeros after the point: 2, not 2.00.

    The decimals are still how finely it can be set; they are only not
    written where they are zero.
    """

    def textFromValue(self, value: float) -> str:
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        if self.decimals() > 0 and point in text:
            text = text.rstrip("0").rstrip(point)
        return text


class FlowLayout(QLayout):
    """Widgets side by side in the order added, wrapping to a new row only
    when the row is full -- the filter's quick buttons, whose number and
    widths vary with the table.

    Give it a widget of its own (``FlowLayout(holder)``), never
    ``addLayout`` it: it keeps its items' Python wrappers, and PySide's glue
    in a walk of an outer layout (``itemAt``, `layout_items.forget_items`)
    makes the outer layout a second owner of each, which keeps a wrapper
    alive in shiboken's map after Qt has deleted its item -- the crash
    `layout_items` is about."""

    def __init__(self, parent=None, spacing: int = 2):
        super().__init__(parent)
        self._items = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(),
                            margins.top() + margins.bottom())

    def _arrange(self, rect: QRect, move: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(),
                             -margins.right(), -margins.bottom())
        x, y, row = area.x(), area.y(), 0
        gap = self.spacing()
        for item in self._items:
            if item.widget() is not None and item.widget().isHidden():
                continue
            hint = item.sizeHint()
            if x > area.x() and x + hint.width() > area.right() + 1:
                x, y, row = area.x(), y + row + gap, 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + gap
            row = max(row, hint.height())
        return y + row - rect.y() + margins.bottom()


class ColumnScroll(QScrollArea):
    """A column of sections that scrolls up and down, never sideways.

    A plain scroll area grows its content to the content's minimum width, so
    one control wider than the column -- a combo box with a long choice, a
    long label on a larger font -- widened every section in the tab, and the
    title bars' ? and detach arrow went out of view on the right.  Here the
    content is held to the viewport's width whatever it asks for: a control
    that is too wide is clipped inside its own section, and the title bars,
    which ask for little, always fit.  `tests/test_control_width.py` keeps
    the shipped plugins from needing the clipping at all.
    """

    def __init__(self, widget: Optional[QWidget] = None, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        if widget is not None:
            self.setWidget(widget)

    def setWidget(self, widget: QWidget) -> None:
        # the layout would otherwise set the widget's minimum to what it
        # asks for, and the scroll area never sizes a widget below that;
        # an explicit minimum width of 1 is what makes it take the viewport's
        if widget.layout() is not None:
            widget.layout().setSizeConstraint(QLayout.SetNoConstraint)
        widget.setMinimumWidth(1)
        super().setWidget(widget)


class CollapsibleSection(QWidget):
    """A title bar with an arrow; click it to show or hide the content.

    With ``detachable`` a small button on the right asks for the content to
    be moved to its own window (`detach_requested`); `detach` / `reattach`
    do the moving, so several sections can be open at once.  With
    ``helpable`` a **?** beside it asks for the page documenting what is in
    the section (`help_requested`); it stays when the content is detached,
    since that is when the section's title bar is all there is to click.

    ``major`` is a plugin's own section, titled larger than the parts and
    "more" folds inside it: at one size, a fitter's *source*, *camera* and
    *fit* read as plugins of their own, and its Run button below them as
    belonging to none.
    """

    toggled = Signal(bool)
    detach_requested = Signal()
    help_requested = Signal()

    def __init__(self, title: str, content: QWidget, expanded: bool = False,
                 detachable: bool = False,
                 helpable: bool = False, help_tip: Optional[str] = None,
                 major: bool = False, parent=None):
        super().__init__(parent)
        self.content = content
        # the widgets `put_in_title` moved into the title bar; and whether
        # that left the section nothing to unfold (all but ``unfold=True``)
        self.title_widgets: List[QWidget] = []
        self.title_fixed = False
        self.button = QToolButton(text=title, checkable=True, checked=expanded)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        # kept, for a title that adds a colour to it (`microscope_form`)
        self.title_style = section_title_style(self.button, major)
        self.button.setStyleSheet(f"QToolButton {{ {self.title_style} }}")
        header = self._header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.button)
        header.addStretch(1)
        self.help_button = None
        if helpable:
            self.help_button = QToolButton(text="?", autoRaise=True)
            self.help_button.setToolTip(help_tip or "what this plugin does, how "
                                        "it works, and every setting (F1)")
            self.help_button.clicked.connect(self.help_requested)
            header.addWidget(self.help_button)
        self.detach_button = None
        if detachable:
            self.detach_button = QToolButton(text="↗", autoRaise=True)
            self.detach_button.setToolTip("open in its own window")
            self.detach_button.clicked.connect(self.detach_requested)
            header.addWidget(self.detach_button)
        self.frame = QFrame()
        self.frame.setFrameShape(QFrame.StyledPanel)
        self._inner = QVBoxLayout(self.frame)
        self._inner.setContentsMargins(6, 4, 6, 4)
        self._inner.addWidget(content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.frame)
        self.button.toggled.connect(self.set_expanded)
        self.button.clicked.connect(self._opened_by_hand)
        self.set_expanded(expanded)

    def _opened_by_hand(self, on: bool) -> None:
        # Opened near the bottom of a tab, a section unfolded out of sight and
        # looked as if the click had done nothing.  Only a click scrolls: a
        # section opened by the program (a restored layout) must not move the
        # tab.  Once the layout has taken the new height, hence the timer.
        if on:
            QTimer.singleShot(0, self._scroll_into_view)

    def _scroll_into_view(self) -> None:
        """Scroll the nearest scroll area so all of the section shows, its
        title bar first when it is taller than the view."""
        try:                    # a singleShot callable must never raise
            area = self.parentWidget()
            while area is not None and not isinstance(area, QScrollArea):
                area = area.parentWidget()
            if area is None or area.widget() is None:
                return
            top = self.mapTo(area.widget(), QPoint(0, 0)).y()
            bottom = top + self.height()
            bar = area.verticalScrollBar()
            seen = area.viewport().height()
            if bottom > bar.value() + seen:
                bar.setValue(min(bottom - seen, top))
            elif top < bar.value():
                bar.setValue(top)
        except Exception as error:          # noqa: BLE001
            print(f"scrolling a section into view: {error}")

    @property
    def title(self) -> str:
        return self.button.text().replace(" (window)", "")

    def set_title(self, title: str) -> None:
        detached = self.button.text().endswith(" (window)")
        self.button.setText(title + (" (window)" if detached else ""))

    def put_in_title(self, widgets: List[QWidget], tip: str = "",
                     unfold: bool = False) -> None:
        """Put ``widgets`` beside the title, and stop the section unfolding.

        For a launcher with nothing to set (*PSF calibration*): its
        section held one row of buttons and nothing else, so opening it was a
        click that only showed where the next click went.  The buttons are
        made as tall as the title, so the row is no taller than its
        neighbours, and the title keeps the arrow's room, so it stays in line
        with theirs.  No detach arrow: a window for one row of buttons is
        nothing a person wants.

        ``unfold`` keeps the section unfolding, to settings seldom changed
        (*Load*'s *columns*, `Plugin.buttons_in_title`): the buttons are in
        the title either way.
        """
        if unfold:
            height = self.button.sizeHint().height()
            self._title_widgets_at(widgets, height)
            return
        self.set_expanded(False)
        self.title_fixed = True
        self.button.setCheckable(False)
        self.button.setToolTip(tip)
        # a blank icon the arrow's size, not a computed indent: the text then
        # starts where the arrows' does, in any style (a spacing of the size
        # hints' difference put it 5 px to the right in Fusion)
        blank = QPixmap(self.button.iconSize())
        blank.fill(Qt.transparent)
        self.button.setArrowType(Qt.NoArrow)
        self.button.setIcon(QIcon(blank))
        height = self.button.sizeHint().height()
        self._title_widgets_at(widgets, height)
        if self.detach_button:
            self.detach_button.hide()

    def _title_widgets_at(self, widgets: List[QWidget], height: int) -> None:
        at = self._header.indexOf(self.button) + 1
        self._header.insertSpacing(at, 6)
        for k, widget in enumerate(widgets):
            if isinstance(widget, QPushButton):
                widget.setFixedHeight(height)
                widget.setStyleSheet("QPushButton { padding: 0 8px; }")
                widget.setMinimumWidth(
                    widget.fontMetrics().horizontalAdvance(widget.text()) + 18)
            self._header.insertWidget(at + 1 + k, widget)
            widget.show()
        self.title_widgets = list(widgets)

    def add_to_title(self, widgets: List[QWidget]) -> None:
        """Put ``widgets`` in the title bar, before **?** and the detach
        arrow, and leave the section unfolding as before.  They become the
        section's and go with it: made for it, never another panel's own
        moved in and out (`chain_panel.ChainPanel.title_widgets` makes
        a chain's), which across rebuilds crashed a test worker now and then."""
        at = self._header.count()
        for button in (self.help_button, self.detach_button):
            if button is not None:
                at = min(at, self._header.indexOf(button))
        for k, widget in enumerate(widgets):
            self._header.insertWidget(at + k, widget)
            widget.show()
        self.owned_title = getattr(self, "owned_title", []) + list(widgets)

    def add_before_title(self, widget: QWidget) -> None:
        """A widget left of the arrow -- a step's tick in a chain -- which
        stays with the section."""
        self._header.insertWidget(0, widget)

    def release_title(self) -> None:
        """Hand the title's widgets back, unparented, before the section is
        deleted: they belong to the panel, which outlives its sections."""
        for widget in self.title_widgets:
            self._header.removeWidget(widget)
            widget.setParent(None)
        self.title_widgets = []
        self.title_fixed = False

    def set_expanded(self, on: bool) -> None:
        if self.title_fixed:                 # nothing to unfold, and no arrow
            self.frame.hide()
            return
        self.button.setChecked(on)
        self.button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.frame.setVisible(on and self.content.parent() is self.frame)
        self.toggled.emit(on)

    def detach(self) -> QWidget:
        """Hand the content out; the section shows only its title meanwhile."""
        self._inner.removeWidget(self.content)
        self.content.setParent(None)
        self.frame.hide()
        self.button.setText(self.title + " (window)")
        self.button.setEnabled(False)
        if self.detach_button:
            self.detach_button.hide()
        return self.content

    def reattach(self) -> None:
        self._inner.addWidget(self.content)
        self.content.show()
        self.button.setText(self.title)
        self.button.setEnabled(True)
        if self.detach_button:
            self.detach_button.show()
        self.set_expanded(self.button.isChecked())


class Popup(QFrame):
    """A panel that drops from a title-bar button and closes on a click
    elsewhere, as a menu does, but holding fields."""

    def __init__(self, content: QWidget, parent=None):
        super().__init__(parent, Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        # the click that closes it must not land on the image, or on the
        # button that opened it, which would open it again at once
        self.setAttribute(Qt.WA_NoMouseReplay)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(content)
        self.content = content

    def show_below(self, button: QWidget) -> None:
        """Under ``button``: from its left edge, or from its right edge
        leftwards when it is in the right half of its window, so that a panel
        from a button at a title bar's right edge stays over the window."""
        self.adjustSize()
        window = button.window()
        right = button.mapTo(window, QPoint(button.width(), 0)).x() > window.width() / 2
        at = button.mapToGlobal(QPoint(button.width() - self.width() if right else 0,
                                       button.height()))
        self.move(self._on_screen(at, button.screen()))
        self.show()

    def _on_screen(self, at: QPoint, screen) -> QPoint:
        screen = screen.availableGeometry()
        return QPoint(max(screen.left(), min(at.x(), screen.right() - self.width())),
                      max(screen.top(), min(at.y(), screen.bottom() - self.height())))

    def resizeEvent(self, event) -> None:
        # A section unfolded inside it grows it rightwards and down from where
        # it stands, past the screen's edge when it opened near one (the 3D
        # window's options, its slab unfolded).
        super().resizeEvent(event)
        if self.isVisible():
            at = self._on_screen(self.pos(), self.screen())
            if at != self.pos():
                self.move(at)


def detach_to_window(section: CollapsibleSection, parent=None) -> "FloatingWindow":
    """Move a section's content to its own window; closing it puts it back.

    Sized to what it holds, no larger than the screen, and put beside the
    window it came from (`place_beside`).
    """
    window = FloatingWindow(section.title, section.detach(), parent=parent)
    window.closed.connect(section.reattach)
    window.fit_content()
    if parent is not None:
        place_beside(window, parent)
    window.show()
    section._window = window            # keep it alive
    return window


class FloatingWindow(QWidget):
    """A section's content in its own window; closing puts it back.

    A standard window, not a `Qt.Tool` one: on macOS a tool window is a
    utility panel with a small title bar that floats over everything, and
    the panels in it looked like a part of something else.  The content is
    in a scroll area, so a panel longer than the screen -- a fitter's, say --
    scrolls rather than pushing the window's bottom edge off the screen.
    """

    closed = Signal()
    MARGIN = 6                          # px around the content

    def __init__(self, title: str, content: QWidget, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        holder = QWidget()
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN)
        # a content that grows with the window (the overview) takes the
        # room; any other keeps its size at the top
        if getattr(content, "fills_window", False):
            inner.addWidget(content, 1)
        else:
            inner.addWidget(content)
            inner.addStretch(1)
        self.scroll.setWidget(holder)
        layout.addWidget(self.scroll)
        self.content = content
        self._inner = inner
        content.show()
        from .app import window_shortcuts
        window_shortcuts(self)

    def fit_content(self) -> None:
        """As large as the content wants, within the screen's free area."""
        from PySide6.QtWidgets import QApplication
        hint = self.content.sizeHint()
        bar = self.scroll.verticalScrollBar().sizeHint().width()
        width = max(hint.width() + 2 * self.MARGIN + bar, 320)
        height = max(hint.height() + 2 * self.MARGIN, 200)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            room = screen.availableGeometry()
            width = min(width, room.width() - 40)
            height = min(height, room.height() - 60)       # the title bar
        self.resize(width, height)

    def closeEvent(self, event) -> None:
        self._inner.removeWidget(self.content)
        self.content.setParent(None)
        self.closed.emit()
        super().closeEvent(event)


def place_beside(window: QWidget, other: QWidget, gap: int = 0) -> None:
    """Put ``window`` against ``other``'s right edge, on the same screen.

    Touching rather than overlapping: a second window dropped on top of the
    one it belongs to hides what it was opened to compare against.  Right
    first, then left, and if neither side has room the window is pushed back
    onto the screen rather than off it -- a window with its title bar past
    the edge cannot be moved back by hand on some desktops.
    """
    from PySide6.QtWidgets import QApplication

    anchor = other.frameGeometry()
    width = window.frameGeometry().width() or window.width()
    x, y = anchor.right() + 1 + gap, anchor.top()
    screen = other.screen() or window.screen() or QApplication.primaryScreen()
    if screen is not None:
        room = screen.availableGeometry()
        if x + width > room.right():
            left = anchor.left() - gap - width          # the other side
            x = left if left >= room.left() else max(room.left(), room.right() - width)
        y = min(max(y, room.top()), max(room.top(), room.bottom() - window.height()))
    window.move(x, y)


# What a field that can be typed into looks like.  Qt's native styles draw a
# line edit almost flush with the window on several platforms -- on macOS in
# particular a spin box and a label are hard to tell apart at a glance -- and
# the panels here are dense enough that "which of these can I change?" was a
# real question.  So every editable widget gets the base colour and a border,
# and a read-only one deliberately does not: the difference is the point.
#
# The colours are palette roles rather than literals, so this is a white field
# on a light desktop and a dark one on a dark desktop, and it follows a theme
# change without being told.
EDITABLE_STYLE = """
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox,
QComboBox:editable, QAbstractSpinBox {
    background-color: palette(base);
    border: 1px solid palette(mid);
    border-radius: 3px;
    selection-background-color: palette(highlight);
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QAbstractSpinBox:focus {
    border: 1px solid palette(highlight);
}
QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled,
QAbstractSpinBox:disabled {
    background-color: palette(window);
    color: palette(mid);
    border: 1px solid palette(window);
}
QLineEdit[readOnly="true"], QPlainTextEdit[readOnly="true"],
QTextEdit[readOnly="true"] {
    background-color: palette(window);
    border: 1px solid palette(window);
}
"""


# The grey of the explanations under a plugin's title, its hints and notes.
# Qt's "gray" is #808080 whatever the theme: on a light window that is a
# contrast of about 3 to 1, hard to read in the size these lines are set in,
# and on a dark one it is darker still.  So it is the window's own text colour
# brought 35 % of the way towards the background -- clearly secondary, about
# 6 to 1 on a light window, and right on a dark one too.
NOTE_FRACTION = 0.35


def note_colour() -> str:
    """The secondary text colour, from the application's palette."""
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        return "#555555"
    palette = app.palette()
    text = palette.color(QPalette.WindowText)
    back = palette.color(QPalette.Window)
    mix = [round(t + NOTE_FRACTION * (b - t)) for t, b in
           ((text.red(), back.red()), (text.green(), back.green()),
            (text.blue(), back.blue()))]
    return "#{:02x}{:02x}{:02x}".format(*mix)


def note_style(extra: str = "") -> str:
    """A style sheet for a secondary line of text: ``note_style("font-style:
    italic")``."""
    return f"color: {note_colour()};" + (f" {extra}" if extra else "")


def apply_style(app) -> None:
    """Mark the editable fields, keeping whatever style is already set."""
    existing = app.styleSheet() or ""
    if EDITABLE_STYLE not in existing:
        app.setStyleSheet(existing + EDITABLE_STYLE)


#: monospaced families, tried in order where the platform's fixed font is not
_MONOSPACED = ("Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New")


def fixed_font() -> QFont:
    """The platform's fixed-width font, for text laid out in columns -- or,
    where the platform has none (Qt's offscreen platform, which draws the
    tutorials, answers with a proportional one), the first monospaced family
    installed."""
    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    if QFontInfo(font).fixedPitch():
        return font
    installed = set(QFontDatabase.families())
    for family in _MONOSPACED:
        if family in installed:
            mono = QFont(family)
            if font.pointSizeF() > 0:
                mono.setPointSizeF(font.pointSizeF())
            return mono
    return font
