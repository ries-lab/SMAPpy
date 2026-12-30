"""Mark the localizations inside a region: an attribute, 1 inside and 0 outside.

What the attribute is for is decided later, by whoever uses it: a filter on it (the localizations
on the mitochondria only), a split of a measurement (clusters inside against outside), or a number
per region -- *Region statistics* with the attribute ticked gives its mean per cluster, which is
the fraction of the cluster inside.  A usage log of 2026-11 wanted exactly that (clusters on the
mitochondria of a widefield picture) and got it from a script of a hundred lines.

The region is the drawn ROI, the ROI manager's included ROIs, or an image above a threshold
(`smappy.masks`: a widefield picture, a processed image -- any image layer).  Remove
Localizations reads the same regions (`remove_locs`); this one removes and hides nothing.

The attribute is plain data with a merge rule, *mean*: a blink merged from localizations on both
sides of an edge carries the share of them inside.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..locs import Localizations
from ..mathparse import remember
from ..render import positions
from . import Cite, Context, FormState, Plugin, Result, param, register

INSIDE, OUTSIDE = 1.0, 0.0


@dataclass
class ImageMaskSettings:
    image: str = param("", label="image",
                       help="which image; auto: the one the first image layer shows")
    threshold: str = param("otsu", label="threshold",
                           choices=(("otsu", "Otsu's, from the image"), ("typed", "typed")),
                           help="the level that divides the image into inside and outside")
    level: float = param(0.0, label="level",
                         help="a pixel at or above it is inside, in the image's own values")


@dataclass
class MarkSettings:
    region: str = param("roi", label="region",
                        choices=(("roi", "the drawn ROI"), ("rois", "all included ROIs"),
                                 ("image", "an image above a threshold")),
                        help="what counts as inside")
    image: ImageMaskSettings = param(default_factory=ImageMaskSettings, label="image mask",
                                     help="the image and its threshold")
    attribute: str = param("in_mask", label="attribute",
                           help="the attribute written: 1 inside, 0 outside")


def image_region(ctx: Context, part: ImageMaskSettings, locs: Localizations
                 ) -> Tuple[np.ndarray, str]:
    """Which of ``locs`` lie where the image is at or above its threshold, and how to say so."""
    from ..images import find_image
    from ..masks import image_mask
    image = find_image(ctx.session, part.image) if ctx.session is not None else None
    if image is None:
        raise ValueError("no image: open one (File > Open) and show it in an image layer")
    x, y = positions(locs)
    level = float(part.level) if part.threshold == "typed" else None
    inside, used = image_mask(x, y, image, level)
    how = "Otsu's threshold" if level is None else "threshold"
    return inside, f"{image.name or 'the image'} at or above {used:.4g} ({how})"


def region_inside(ctx: Context, region: str, image: ImageMaskSettings
                  ) -> Tuple[np.ndarray, str]:
    """``(inside, where)`` for the region kinds both plugins read."""
    from .remove_locs import current_roi, included_rois_mask, region_mask
    locs = ctx.locs
    if region == "rois":
        return included_rois_mask(ctx)
    if region == "image":
        return image_region(ctx, image, locs)
    roi = current_roi(ctx)
    if roi is None:
        raise ValueError("no ROI: draw one in the render window, or choose another region")
    axes = ctx.session.axes() if ctx.session is not None else None
    return region_mask(locs, roi, axes), f"the {roi}"


def mark(locs: Localizations, inside: np.ndarray, name: str) -> Localizations:
    """The table with ``name`` 1 where ``inside``, 0 elsewhere, merged by its mean."""
    columns = dict(locs.columns)
    columns[name] = np.where(np.asarray(inside, bool), INSIDE, OUTSIDE).astype(np.float32)
    out = Localizations(columns, dict(locs.metadata))
    remember(out, name, "", grouped="mean")
    return out


@register("Analysis/Process/Mark region")
class MarkRegion(Plugin):
    """Write an attribute, 1 inside a region and 0 outside: the drawn ROI, the ROI manager's
    ROIs, or an image above a threshold (a widefield picture as a mask)."""

    name = "Mark region"
    Settings = MarkSettings
    changes_locs = True
    cites = (Cite("10.1109/TSMC.1979.4310076", "the image's threshold",
                  when={"region": "image", "image.threshold": "otsu"}),)
    grouping = "ungrouped"
    version = "1"

    def describe(self, ctx, settings: MarkSettings) -> FormState:
        state = FormState(shown={"image": settings.region == "image"},
                          active={"image.level": settings.image.threshold == "typed"})
        session = None if ctx is None else ctx.session
        if session is not None:
            from ..images import shown_images
            state.choices["image.image"] = [(im.name, im.name) for im in shown_images(session)]
        return state

    def _inside(self, ctx: Context, settings: MarkSettings) -> Tuple[np.ndarray, str]:
        if not len(ctx.locs):
            raise ValueError("no localizations to mark")
        return region_inside(ctx, settings.region, settings.image)

    def preview(self, ctx: Context, settings: MarkSettings) -> Result:
        inside, where = self._inside(ctx, settings)
        return Result(settings=settings,
                      text=f"would mark {int(inside.sum())} of {len(ctx.locs)} localizations "
                           f"inside {where} as {settings.attribute} = 1")

    def run(self, ctx: Context, settings: MarkSettings) -> Result:
        from .remove_locs import check_field
        name = check_field(settings.attribute, ctx.locs)
        inside, where = self._inside(ctx, settings)
        n = int(inside.sum())
        text = (f"{name}: {n} of {len(ctx.locs)} localizations inside {where} "
                f"({100 * n / max(len(ctx.locs), 1):.1f} %)")
        if n == 0 or n == len(ctx.locs):
            ctx.warn(f"{'none' if n == 0 else 'every one'} of the localizations is inside "
                     f"{where}: check the region")
        return Result(locs=mark(ctx.locs, inside, name), text=text,
                      data={"inside": n, "total": len(ctx.locs)}, settings=settings)
