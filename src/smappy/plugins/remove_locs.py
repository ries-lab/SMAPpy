"""Drop -- or merely hide -- the localizations inside or outside the ROI.

SMAP's ``Process/Modify/RemoveLocs``: draw a region, and either throw away
what is in it (a fluorescent dirt particle, a cell that is out of focus) or
throw away everything else (one cell out of a field of twenty).

Two departures from SMAP.

**What counts as "inside".**  SMAP asks which files to act on and has a third
mode, "keep visible inside ROI", that quietly means *the layer's filter as
well*.  Here that is one setting, `region`: the drawn ROI alone, or the whole
selection -- the layer's filter, the ROI and the slab together, which is what
is on screen.  "Keep only what I can see" is then `region = selection` with
`which = outside`, and restricting to one file is what the layer's file
selector already does.

**Hiding rather than removing.**  SMAP's "set property: active" writes a flag
instead of deleting rows.  The same is here as `action = "hide"`, and the flag
is an ordinary column, so the filter, the renderer and every other plugin
treat it like any other number: hidden localizations are the ones with
``use = 0``, the run opens the filter at ``use >= 0.5``, and moving that
slider back shows them again.  The column is saved with the file, so the
decision survives a reload -- which the deletion, being undoable only within
the session, does not.

Hiding is also the safer half of the pair: a removal lasts only as long as the
undo history behind it, and is one save away from being permanent, so a run
that would leave nothing behind is refused rather than performed.

**Binding-event edges** are a region of another kind, in time: the first
and last frame of each DNA-PAINT binding event, where the imager bound or
left during the exposure (Steen et al. 2024, Picasso's
``select_binding_event_cores``; the work is `group.event_cores`).  The plan
had it as a tick of *merge blinks*; it is here instead because what it
makes is a table of localizations -- the cores -- not of merged blinks, its
linking (a tenth of a pixel, no dark frame) is its own and not the layer's
merge, and *remove* and *hide* are the two things one wants of it: a new
table, or a flag to filter on.  Hidden edges are flagged with the rule
*any* for merging, not *all*: every merged blink has edges, and *all*
would hide every one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..locs import KEPT_BOUNDS, Localizations
from ..mathparse import remember
from ..regions import Region
from ..render import positions
from . import Cite, layer_param, Context, FormState, Plugin, Result, param, register
from .mark_region import ImageMaskSettings

# What the flag means, and the bound a run opens the filter at.  0 and 1
# rather than True/False: the table is numeric throughout, and a range filter
# is what the GUI already knows how to show.
HIDDEN, VISIBLE = 0.0, 1.0
FILTER_BOUND: Tuple[Optional[float], Optional[float]] = (0.5, None)


# ----------------------------------------------------------------- the work

def region_mask(locs: Localizations, region: Region, axes=None) -> np.ndarray:
    """Which localizations lie inside ``region``.

    ``axes`` is the picture the region was drawn on (`render.RenderAxes`): an
    ROI is in that picture's coordinates, so on a view of photons against
    frame it means photons and frames -- as `Session._clip` reads it.  None,
    or the ordinary picture, is the table's positions.
    """
    if axes is not None and not getattr(axes, "is_default", True):
        x, y = axes.coordinates(locs)
    else:
        x, y = positions(locs)
    return np.asarray(region.mask(x, y), dtype=bool)


def current_roi(ctx: Context) -> Optional[Region]:
    """The region drawn in the render window, if there is one.

    From the session rather than from ``ctx.selection.roi``, which carries the
    slab instead when one is selecting: what a person means by "the ROI" is
    the shape they drew.
    """
    roi = getattr(ctx.session, "roi", None)
    if isinstance(roi, Region):
        return roi
    found = getattr(ctx.selection, "roi", None)
    return found if isinstance(found, Region) else None


def drop(locs: Localizations, keep: np.ndarray) -> Localizations:
    """The table with only ``keep``.

    A new table rather than columns edited in place: `Session.set_locs` puts
    the one it replaced on the undo stack, and that is the whole of the undo.
    """
    return locs[np.asarray(keep, dtype=bool)]


def hide(locs: Localizations, keep: np.ndarray, field: str = "use",
         grouped: str = "all") -> Localizations:
    """The table with ``field`` cleared where ``keep`` is false.

    Combined with whatever the column already said, never overwriting it: two
    runs that each hide a dirt particle hide both, which is what someone
    clicking around a field of view means.  The rows are untouched, so this is
    reversible by the filter alone.
    """
    keep = np.asarray(keep, dtype=bool)
    if field in locs:
        keep = keep & (np.asarray(locs[field]) > 0.5)
    columns = dict(locs.columns)
    columns[field] = np.where(keep, VISIBLE, HIDDEN).astype(np.float32)
    out = Localizations(columns, dict(locs.metadata))
    # Once the localizations are linked, a blink is visible only if all of its
    # localizations are: hiding a region and then grouping should not bring
    # half of it back as blinks that straddle the edge.  ``grouped`` is
    # "any" for binding-event edges, which every blink has.
    remember(out, field, "", grouped=grouped)
    # and the bound that hides them travels with the table, so a reopened file
    # hides them again: a filter belongs to the session, the flag to the file,
    # and the docstring's "survives a reload" was true of the flag only
    kept = dict(out.metadata.get(KEPT_BOUNDS) or {})
    kept[field] = list(FILTER_BOUND)
    out.metadata[KEPT_BOUNDS] = kept
    return out


def check_field(field: str, locs: Optional[Localizations] = None) -> str:
    """The flag's name, refused now rather than half-written later.

    A column the table already has is taken only if it is a flag -- an
    earlier run's, or one with a combining rule and no expression -- since
    hiding writes 0 and 1 over it: named ``photons``, it would have replaced
    the photons.
    """
    name = (field or "").strip()
    if not name.isidentifier():
        raise ValueError(f"{name!r} is not usable as an attribute name: a word of "
                         "letters, digits and underscores, not starting with "
                         "a digit")
    if name in ("group_id", "n_in_group"):
        raise ValueError(f"{name!r} is written by merge blinks itself and "
                         "would be overwritten again")
    if locs is not None and name in locs:
        from ..mathparse import recipes
        flag = any(r["field"] == name and not r.get("expression")
                   for r in recipes(locs))
        if not flag:
            raise ValueError(f"{name!r} is an attribute of the table; hiding would "
                             "write 0 and 1 over it.  Choose another flag name")
    return name


def included_rois_mask(ctx: Context) -> Tuple[np.ndarray, str]:
    """Which localizations lie in any included ROI of the ROI manager (*use*
    ticked), each ROI in its own file -- SMAP's RemoveLocsOutsideSites, which
    "can dramatically reduce file size" -- and how to name them.  Membership
    is the ROIs' shapes alone, as for a measurement in them: the layer's
    filter does not decide it."""
    project = ctx.rois
    used = [] if project is None else [i for i, r in project.rois.items() if r.use]
    if not used:
        raise ValueError("no included ROIs: make some in the ROI manager, or "
                         "tick their use")
    if ctx.session is None or len(ctx.session.locs) != len(ctx.locs):
        raise ValueError("the ROIs are over the session's table, which this "
                         "table is not")
    return project.rows_of(used), f"the {len(used)} included ROIs"


def edges_mask(locs: Localizations, settings: "EdgeSettings") -> Tuple[np.ndarray, str]:
    """Which localizations are binding-event edges -- in the first or last
    frame of their event, or in an event of fewer than *min localizations*
    (`group.event_cores`) -- and how to name them.  Linked per file and
    channel, as merging blinks is."""
    from ..group import CORE_RADIUS_PIX, event_cores
    from ..locs import table_pixel_sizes
    if "frame" not in locs:
        raise ValueError("binding events need a 'frame' attribute")
    radius = settings.within_nm
    if radius is None:
        try:
            radius = CORE_RADIUS_PIX * float(np.mean(table_pixel_sizes(locs)))
        except ValueError:
            raise ValueError("the table does not record its pixel size, so a "
                             "tenth of a pixel is not known: set within") from None
    x, y = positions(locs)
    present = [np.asarray(locs[n]) for n in ("filenumber", "channel") if n in locs]
    blocks = np.stack(present, axis=1) if present else None
    core, event = event_cores(x, y, locs["frame"], radius, settings.dark_frames,
                              settings.min_locs, blocks)
    n_events = len(np.unique(event))
    return ~core, (f"the first and last frames of {n_events} binding events "
                   f"(linked within {radius:.3g} nm)")


# --------------------------------------------------------------- the plugin

@dataclass
class EdgeSettings:
    within_nm: Optional[float] = param(None, label="within", unit="nm", min=0.0,
                                       help="how far a localization may be from "
                                            "the event's position in the frame "
                                            "before; auto: a tenth of a pixel")
    dark_frames: int = param(0, label="dark frames", unit="frames", min=0,
                             help="frames an event may miss and continue")
    min_locs: int = param(3, label="min localizations", min=1,
                          help="an event with fewer is all edges")


@dataclass
class RemoveSettings:
    use_layer: str = layer_param("together")
    which: str = param("inside", label="remove",
                       choices=(("inside", "the localizations inside"),
                                ("outside", "the localizations outside")),
                       help="which side of the region goes")
    region: str = param("roi", label="region",
                        choices=(("roi", "the drawn ROI"),
                                 ("selection", "the selection (filter, ROI, slab)"),
                                 ("rois", "all included ROIs"),
                                 ("image", "an image above a threshold"),
                                 ("edges", "binding-event edges")),
                        help="the drawn ROI on its own, everything that decides "
                             "what is on screen, the ROI manager's used ROIs, an "
                             "image layer as a mask, or the first and last frame "
                             "of each binding event")
    action: str = param("remove", label="action",
                        choices=(("remove", "remove them from the table"),
                                 ("hide", "keep them, flagged and filtered out")),
                        help="hiding writes an attribute and sets the filter on "
                             "it, so the decision is reversible and is saved "
                             "with the file")
    field: str = param("use", label="flag", advanced=True,
                       help="the attribute hiding writes: 1 visible, 0 hidden")
    edges: EdgeSettings = param(default_factory=EdgeSettings, label="binding events",
                                help="how localizations are linked into events")
    image: ImageMaskSettings = param(default_factory=ImageMaskSettings, label="image mask",
                                     help="the image and its threshold")


@register("Analysis/Process/Remove Localizations")
class RemoveLocalizations(Plugin):
    """Remove, or hide, the localizations inside or outside the ROI."""

    Settings = RemoveSettings
    changes_locs = True
    cites = (Cite("10.1038/s41592-024-02374-8", "the cores of binding events",
                  when={"region": "edges"}),
             Cite("10.1038/nprot.2017.024", "the selection of the cores (Picasso)",
                  when={"region": "edges"}),
             Cite("10.1109/TSMC.1979.4310076", "the image's threshold",
                  when={"region": "image", "image.threshold": "otsu"}))
    # it removes or flags localizations, not blinks
    grouping = "ungrouped"
    version = "2"
    # 2: from all visible layers together, or the one *layer* names, where it read layer 1

    def describe(self, ctx, settings: RemoveSettings) -> FormState:
        state = FormState(active={"field": settings.action == "hide",
                                  "image.level": settings.image.threshold == "typed"},
                          shown={"edges": settings.region == "edges",
                                 "image": settings.region == "image"})
        session = None if ctx is None else ctx.session
        if session is not None:
            from ..images import shown_images
            state.choices["image.image"] = [(im.name, im.name) for im in shown_images(session)]
        return state

    def _keep(self, ctx: Context, settings: RemoveSettings) -> Tuple[np.ndarray, str]:
        """Which localizations survive, and how to say what was done."""
        locs = ctx.locs
        if not len(locs):
            raise ValueError("no localizations to remove")
        if settings.region == "selection":
            inside = np.asarray(ctx.selection.mask, dtype=bool)
            where = str(ctx.selection)
        elif settings.region == "rois":
            inside, where = included_rois_mask(ctx)
        elif settings.region == "edges":
            inside, where = edges_mask(locs, settings.edges)
        elif settings.region == "image":
            from .mark_region import image_region
            inside, where = image_region(ctx, settings.image, locs)
        else:
            roi = current_roi(ctx)
            if roi is None:
                raise ValueError("no ROI: draw one in the render window, or "
                                 "set the region to the selection")
            axes = ctx.session.axes() if ctx.session is not None else None
            inside = region_mask(locs, roi, axes)
            where = f"the {roi}"
        keep = ~inside if settings.which == "inside" else inside
        going = int((~keep).sum())
        if going == 0:
            raise ValueError(f"nothing is {settings.which} {where}")
        if going == len(locs):
            raise ValueError(f"every localization is {settings.which} {where}: "
                             "that would leave an empty table")
        return keep, where

    def preview(self, ctx: Context, settings: RemoveSettings) -> Result:
        """How many would go, before any of them does."""
        keep, where = self._keep(ctx, settings)
        going = int((~keep).sum())
        verb = "hide" if settings.action == "hide" else "remove"
        return Result(settings=settings,
                      text=f"would {verb} {going} of {len(ctx.locs)} "
                           f"localizations {settings.which} {where}")

    def run(self, ctx: Context, settings: RemoveSettings) -> Result:
        keep, where = self._keep(ctx, settings)
        going = int((~keep).sum())
        if settings.action == "hide":
            field = check_field(settings.field, ctx.locs)
            locs = hide(ctx.locs, keep, field,
                        grouped="any" if settings.region == "edges" else "all")
            hidden = int((np.asarray(locs[field]) < 0.5).sum())
            text = (f"hid {going} of {len(ctx.locs)} localizations "
                    f"{settings.which} {where}; {hidden} hidden in all, "
                    f"filtered out by {field} >= {FILTER_BOUND[0]}")
            # the bound belongs to the new table, so the session sets it once
            # that table is in place; see `Session.apply`
            bounds = {field: FILTER_BOUND}
        else:
            locs = drop(ctx.locs, keep)
            text = (f"removed {going} of {len(ctx.locs)} localizations "
                    f"{settings.which} {where}; {len(locs)} left")
            bounds = {}
        return Result(locs=locs, text=text, bounds=bounds, settings=settings)
