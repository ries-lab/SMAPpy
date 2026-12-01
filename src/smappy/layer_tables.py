"""The layers a plugin measures: each visible one, all of them together, or one.

A plugin that measures is usually asked to compare: a line drawn over two
channels, the precision of one dye against the other's, the blinking of a
filtered population against the rest.  Several plugins had grown the same
walk over the visible layers, each a little differently -- one named a
layer twice, one skipped a thin layer, one fell back to the selection, one
did not -- and most other plugins read the context's own layer, which in
the GUI is always layer 1, without saying so.  This is the one walk
(`Context.layers`), so a plugin says *which* it measures and gets it the
same way as the next.

What it decides:

* **Visible localization layers only**, always -- also one asked for by its
  number: an image layer is not a table, and a hidden layer is the user
  saying "not this one".  What the view does not show, no plugin measures.
* **As each layer shows it** -- its filter, the drawn ROI, the slab -- and
  grouped or not as the plugin asks (`Context.table`), so a plugin that needs
  the single localizations gets them on a layer that merges blinks.
* **Without a session**, or with no visible localization layer, the context's
  own selection: a script's `Context(locs=...)` gets an answer, not a refusal.
* **A thin layer** (``min_n``) is left out and said, not measured into noise;
  a refusal only when nothing is left.  In a region an empty layer is an
  answer -- nothing here -- so a per-region run passes no minimum.
* **Names are unique** -- the numbers are keyed by them -- and **colours**
  are each layer's own, read off its LUT (`layer_colour`).
* **Values per layer** in a region table: the first layer measured keeps the
  plain name, the others get ``_L2``, ``_L3`` by their place among those
  measured (`LayerTable.suffix`) -- what Line Profile, Histogram, Circle fit,
  Cluster shape and Spatial statistics already wrote, kept so results saved
  before read the same.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:                       # pragma: no cover
    from .locs import Localizations
    from .plugins import Context, Selection

EACH, TOGETHER = "each", "together"

# When a layer's own colour cannot be read off its LUT -- a ramp that ends
# white, like `hot` -- a curve still has to be told from the next one.
FALLBACK_COLOURS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b",
                    "#e377c2", "#7f7f7f", "#bcbd22")


def layer_colour(display, index: int = 0, taken: Sequence[str] = ()) -> str:
    """A line colour for a layer, from the LUT it is drawn with.

    Three quarters of the way up the ramp rather than at the top: `hot` ends
    white and so does `gray`, and a white curve on a white figure is no curve.
    A colour too pale, too dark or too grey to read falls back to the palette,
    and so does one another layer already has -- telling two curves apart
    matters more than matching the picture, and two layers on one LUT (which
    is what copying a layer gives) would otherwise come out the same.
    """
    from . import lut as luts

    try:
        table = luts.get(getattr(display, "lut", luts.INTENSITY_LUT),
                         getattr(display, "invert", False))
        rgb = np.asarray(table[int(0.75 * (len(table) - 1))], float)
    except Exception:
        rgb = None
    if rgb is not None:
        level = float(rgb.max() + rgb.min()) / 2
        chroma = float(rgb.max() - rgb.min())
        colour = "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in rgb)
        if 0.12 < level < 0.88 and chroma > 0.15 and colour not in taken:
            return colour
    free = [c for c in FALLBACK_COLOURS if c not in taken]
    return free[index % len(free)] if free else FALLBACK_COLOURS[
        index % len(FALLBACK_COLOURS)]


@dataclass
class LayerTable:
    """One thing to measure: a layer as it shows it, or the selection."""
    index: Optional[int]                # the layer's place (0: layer 1); None: the selection
    name: str
    colour: str
    table: "Localizations"
    selection: "Selection"
    place: int = 0                      # among those measured: 0 for the first

    @property
    def locs(self) -> "Localizations":
        """The rows it shows."""
        return self.selection.apply(self.table)

    @property
    def filtered(self) -> bool:
        """Whether its filter, the ROI or the slab leave anything out."""
        return len(self.selection) != len(self.table)

    @property
    def suffix(self) -> str:
        """What its values' names end in, in a region table: nothing for the
        first measured, ``_L2``, ``_L3`` for the others."""
        return "" if self.place == 0 else f"_L{self.place + 1}"

    def __len__(self) -> int:
        return len(self.selection)


def layer_tables(ctx: "Context", which: Union[str, int] = EACH, min_n: int = 0,
                 purpose: str = "") -> List[LayerTable]:
    """What a plugin measures (`Context.layers`): ``which`` is ``"each"`` (every
    visible localization layer), ``"together"`` (their selections joined: one
    answer from all of them) or a layer's place (0 for layer 1).

    ``min_n`` leaves out, with a warning, a layer showing fewer rows;
    ``purpose`` names what they are too few for.  A `ValueError` when
    nothing is left, saying which layers there were.
    """
    from .plugins import Selection
    session = ctx.session
    layers = list(getattr(session, "layers", None) or [])
    if isinstance(which, (int, np.integer)) and not isinstance(which, bool):
        index = int(which)
        if session is None:
            return [_own(ctx)]
        if not 0 <= index < len(layers) or layers[index].is_image:
            known = ", ".join(f"{i + 1} ({l.name})" for i, l in enumerate(layers)
                              if not l.is_image)
            raise ValueError(f"there is no localization layer {index + 1}; there "
                             f"are {known or 'none'}")
        if not layers[index].visible:
            raise ValueError(f"layer {index + 1} ({layers[index].name}) is hidden: "
                             "show it to measure it")
        candidates = [index]
    elif which in (EACH, TOGETHER):
        candidates = [i for i, layer in enumerate(layers)
                      if not layer.is_image and layer.visible]
    else:
        raise ValueError(f"which layers: 'each', 'together' or a layer's place, "
                         f"not {which!r}")
    if session is None or not candidates:
        found = [_own(ctx)]
        _require(found, min_n, ctx, purpose)
        return found

    found: List[LayerTable] = []
    for i in candidates:
        try:
            table, selection = ctx.table(i)
        except ValueError:
            # a region pins the layers it was run with; one shown since is not there
            continue
        found.append(LayerTable(index=i, name=layers[i].name or f"layer {i + 1}",
                                colour="", table=table, selection=selection))
    if which == TOGETHER and found:
        first = found[0]
        if any(f.table is not first.table for f in found[1:]):
            raise ValueError("the visible layers show different tables (one merges "
                             "blinks, another not): set merge blinks alike to "
                             "measure them together")
        mask = np.zeros(len(first.table), bool)
        for f in found:
            mask |= np.asarray(f.selection.mask, bool)
        names = " + ".join(f.name for f in found)
        found = [LayerTable(index=None, name=names if len(found) > 1 else first.name,
                            colour=first.colour, table=first.table,
                            selection=Selection(mask, layer=first.index or 0,
                                                roi=first.selection.roi, name=names))]
    if min_n:
        kept = []
        for f in found:
            if len(f) < min_n:
                ctx.warn(f"{f.name}: {len(f)} localizations, too few for "
                         f"{purpose or 'this'} (at least {min_n}); left out")
            else:
                kept.append(f)
        if not kept:
            raise ValueError(f"no visible layer has the {min_n} localizations "
                             f"{purpose or 'this'} needs: "
                             + ", ".join(f"{f.name} {len(f)}" for f in found))
        found = kept
    _name_and_colour(found, layers)
    return found


def _own(ctx: "Context") -> LayerTable:
    """The context's own selection, when there are no layers to walk."""
    return LayerTable(index=None, name=ctx.selection.name or "selection",
                      colour=FALLBACK_COLOURS[0], table=ctx.locs, selection=ctx.selection)


def _require(found: List[LayerTable], min_n: int, ctx: "Context", purpose: str) -> None:
    if min_n and found:
        found[0].selection.require(min_n, ctx.warn, purpose or "this")


def _name_and_colour(found: List[LayerTable], layers) -> None:
    """Unique names, each layer's colour, and each one's place."""
    seen: dict = {}
    taken: List[str] = []
    for place, f in enumerate(found):
        seen[f.name] = seen.get(f.name, 0) + 1
        if seen[f.name] > 1:
            f.name = f"{f.name} ({seen[f.name]})"
        if f.index is not None:
            f.colour = layer_colour(layers[f.index].get_display(), place, taken)
        elif not f.colour:
            f.colour = FALLBACK_COLOURS[place % len(FALLBACK_COLOURS)]
        taken.append(f.colour)
        f.place = place
