"""Panels of images arranged to be as large as the figure allows: a row, a column or a grid.

A preview shows the same frame several times -- found, filtered, fitted -- and every panel is an
image of one aspect.  Side by side they suit a wide window and leave a tall one mostly empty;
below each other the other way round.  So the arrangement is chosen from the figure's size when it
is drawn (`best_grid`), and the window draws it again when a resize changes the choice
(`Plot.relayout`, which a figure pane reads).  The panels keep their order, reading left to right
and then down, and share their axes, so only the outer ones carry tick labels (`arrange`): the room
that frees goes to the images.
"""
from __future__ import annotations

import math
from typing import Tuple

#: room a panel needs beside its image, inches: its title above, its tick labels below and left
TITLE_IN, TICKS_IN = 0.3, 0.35
#: a choice must be this much larger to win over one row (which the windows open as)
PREFER_ROW = 1.03


def figure_inches(figure) -> Tuple[float, float]:
    """(width, height) a figure or a subfigure has to draw in, inches."""
    bbox = figure.bbox
    dpi = figure.dpi or 100.0
    return float(bbox.width) / dpi, float(bbox.height) / dpi


def grids(n: int) -> list:
    """The arrangements worth trying for ``n`` panels: one row, one column, and the grids with
    at most one row's worth of empty places -- (rows, columns)."""
    out = [(1, n)]
    for rows in range(2, n + 1):
        cols = math.ceil(n / rows)
        if rows * cols - n < cols and (rows, cols) not in out:
            out.append((rows, cols))
    return out


def best_grid(n: int, figure, image_shape, extra_width_in: float = 0.0) -> Tuple[int, int]:
    """(rows, columns) that makes each of ``n`` panels of an image of ``image_shape`` (height,
    width) largest in ``figure``: each arrangement's cell less the room its title and ticks
    need, the image scaled into it.  Ties go to one row.  ``extra_width_in``: what one panel
    needs beside its image (a colour bar), shared over the row."""
    if n <= 1:
        return 1, 1
    width, height = figure_inches(figure)
    if width <= 0 or height <= 0:
        return 1, n
    h_px, w_px = (max(float(v), 1.0) for v in tuple(image_shape)[-2:])

    def scale(rows, cols):
        cell_w = (width - extra_width_in) / cols - TICKS_IN
        cell_h = height / rows - TITLE_IN - TICKS_IN
        return min(cell_w / w_px, cell_h / h_px) if cell_w > 0 and cell_h > 0 else 0.0
    row = scale(1, n)
    best, size = (1, n), row * PREFER_ROW
    for rows, cols in grids(n)[1:]:
        s = scale(rows, cols)
        if s > size:
            best, size = (rows, cols), s
    return best


def arrange(figure, n: int, image_shape, extra_width_in: float = 0.0, share: bool = True,
            **kwargs) -> list:
    """``n`` axes in the best arrangement (`best_grid`), in reading order; an empty place of a
    grid left empty; little space between them.  ``share``: the panels show the same pixels,
    their x and y shared and the tick labels only on the outer ones.  Panels of different images
    (a whole frame beside its channels) are arranged by ``image_shape``, the first panel's, where a
    region is drawn."""
    rows, cols = best_grid(n, figure, image_shape, extra_width_in)
    axes = figure.subplots(rows, cols, sharex=share, sharey=share, squeeze=False, **kwargs).ravel()
    for ax in axes[n:]:
        ax.remove()                    # an empty place of a grid: no axis, so figure.axes are the panels
    for k, ax in enumerate(axes[:n] if share else ()):
        row, col = divmod(k, cols)
        ax.tick_params(labelbottom=(row + 1) * cols + col >= n,      # nothing below it
                       labelleft=col == 0)
    # the pads of a window's own figure only: on a page of several (a subfigure) they are the page's
    engine = figure.get_layout_engine() if getattr(figure, "figure", figure) is figure else None
    if engine is not None and hasattr(engine, "set"):
        try:
            engine.set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)
        except Exception:
            pass
    return list(axes[:n])
