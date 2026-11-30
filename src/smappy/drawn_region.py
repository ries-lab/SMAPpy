"""A region drawn on a frame -- shapes to fit in and to leave out -- and the one test that asks it.

The fitters' *fit region* and the PSF calibration's region are the same thing: a few shapes drawn
on a camera frame, in its pixels, that say where spots may be found.  Peak finding goes on over the
whole frame -- the filter and a dynamic cutoff see everything, as without a region -- and the
candidates are then kept where the region says (`keep`): inside a *fit in* shape if there is any,
and inside no *leave out* shape.  Every finder that honours a region, the fitters' and every PSF
calibration method's, asks this module, so the shapes mean the same everywhere.

A shape is a dict, ``{"kind": "include" | "exclude", "shape": "rectangle" | "ellipse" | "polygon",
"points": [[x, y], ...]}``.  A rectangle and an ellipse keep their four bounding corners in
``points`` (the ellipse is the one inscribed in that box, along x and y), so a reader that knows
only polygons -- an older smappy -- sees the box.  A shape saved before ``shape`` existed is a
rectangle when it is four corners along the axes, else a polygon (`shape_of`).  Everything that
needs a polygon -- the test, the copies onto a split chip's other channel, the outline drawn --
takes `outline`, the ellipse as `ELLIPSE_POINTS` corners: 0.2 % of its area off, far below a pixel
at any size a region is drawn.

Candidates are whole pixels in every finder (`detect.Candidates`' int32 x, y; the calibrations'
maxima), so a fitter turns the region into a pixel mask once (`mask`, `channel_masks`) and looks
each candidate up, instead of testing every candidate against every polygon.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .params import param

#: the shapes a region is drawn with
SHAPES = ("rectangle", "ellipse", "polygon")
#: the kinds: what is fitted in, what is left out
KINDS = ("include", "exclude")
#: an ellipse's outline: corners of the polygon it is tested and drawn as
ELLIPSE_POINTS = 64


@dataclass
class RegionSettings:
    """Where in the frame to look: shapes drawn on a frame (the fitters' Preview, the PSF
    calibration's Stacks page)."""
    shapes: list = param(default_factory=list, label="drawn", kind="shapes",
                         help="drawn on the frame: spots outside the fit-in shapes, or inside "
                              "a leave-out shape, are not used")
    use: bool = param(True, label="use the region",
                      help="off uses the whole frame and keeps the shapes")

    def __post_init__(self):
        self.shapes = normalise(self.shapes)

    def active(self) -> bool:
        return bool(self.use and self.shapes)

    def summary(self) -> str:
        """What the folded part's title says."""
        return "region: " + describe(self.shapes) + ("" if self.use or not self.shapes else " (off)")


def describe(shapes) -> str:
    """"2 to fit in, 1 left out", or "the whole frame"."""
    shapes = normalise(shapes)
    if not shapes:
        return "the whole frame"
    inside = sum(1 for s in shapes if s.get("kind") == "include")
    outside = len(shapes) - inside
    return ", ".join(([f"{inside} to fit in"] if inside else [])
                     + ([f"{outside} left out"] if outside else []))


def is_rectangle(points) -> bool:
    """Whether a shape's points are an upright rectangle: four corners, edges along the axes."""
    points = np.asarray(points, float)
    if points.shape != (4, 2):
        return False
    edges = np.roll(points, -1, axis=0) - points
    return bool(np.all(np.isclose(edges[:, 0], 0) | np.isclose(edges[:, 1], 0)))


def shape_of(shape: dict) -> str:
    """A shape's form: as it says, else -- saved before it said -- a rectangle when its points are
    one, a polygon otherwise."""
    said = shape.get("shape")
    if said in SHAPES:
        return said
    return "rectangle" if is_rectangle(shape.get("points") or []) else "polygon"


def box_corners(x0, y0, x1, y1) -> list:
    """The four corners of a box, as a rectangle's and an ellipse's ``points``."""
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def bounds(points) -> tuple:
    """(x0, y0, x1, y1) of a shape's points."""
    p = np.asarray(points, float).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def make(kind: str, shape: str, points) -> dict:
    """A shape dict, a rectangle or ellipse kept as its box's corners."""
    if shape in ("rectangle", "ellipse"):
        points = box_corners(*bounds(points))
    return {"kind": kind if kind in KINDS else "include", "shape": shape,
            "points": [[float(x), float(y)] for x, y in np.asarray(points, float).reshape(-1, 2)]}


def from_box(region) -> list:
    """A region given the old way, ``(x, y, width, height)`` in pixels (the PSF calibration's
    *region* before shapes, a script's), as one rectangle to fit in.  Pixel ``x`` to
    ``x + width - 1`` were inside; the rectangle runs between their centres."""
    x, y, w, h = (float(v) for v in region)
    return [make("include", "rectangle", box_corners(x, y, x + w - 1, y + h - 1))]


def normalise(value) -> list:
    """Any way a region has been given -- None, a ``(x, y, width, height)`` box, a list of shape
    dicts, old ones without ``shape`` -- as a list of shape dicts, each saying its form."""
    if value is None:
        return []
    if isinstance(value, RegionSettings):
        return list(value.shapes)
    if isinstance(value, (tuple, list)) and len(value) == 4 and \
            all(isinstance(v, (int, float, np.integer, np.floating)) for v in value):
        return from_box(value)
    out = []
    for s in value or ():
        if not isinstance(s, dict) or len(s.get("points") or ()) < 3:
            continue
        shape = dict(s)
        shape["shape"] = shape_of(s)
        out.append(shape)
    return out


def outline(shape: dict) -> np.ndarray:
    """A shape as a polygon (n, 2): a rectangle's corners, an ellipse's `ELLIPSE_POINTS` corners,
    a polygon's own."""
    points = np.asarray(shape.get("points") or [], float).reshape(-1, 2)
    if len(points) < 3:
        return np.zeros((0, 2))
    form = shape_of(shape)
    if form == "ellipse":
        x0, y0, x1, y1 = bounds(points)
        t = np.linspace(0, 2 * np.pi, ELLIPSE_POINTS, endpoint=False)
        return np.c_[(x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(t), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(t)]
    if form == "rectangle":
        return np.asarray(box_corners(*bounds(points)), float)
    return points


def in_region(x, y, shapes) -> np.ndarray:
    """Which of the points ``x``, ``y`` the region keeps: inside a *fit in* shape if there is any,
    and inside no *leave out* shape.  The union of the fit-in shapes minus the union of the
    leave-out ones; the order they were drawn in does not matter.

    SMAP's ``RoiAdder``, as shapes rather than a pixel mask: kept in the settings, saved with a
    workspace or a chain, and meaning the same on a stack of any size.  The edge counts as inside
    (`regions.inside_polygon`), as for the ROIs."""
    from .regions import inside_polygon
    x, y = np.asarray(x, float), np.asarray(y, float)
    shapes = normalise(shapes)
    included = [outline(s) for s in shapes if s.get("kind") == "include"]
    excluded = [outline(s) for s in shapes if s.get("kind") == "exclude"]
    keep = np.ones(x.shape, bool) if not included else np.zeros(x.shape, bool)
    for points in included:
        if len(points) >= 3:
            keep |= inside_polygon(x, y, points)
    for points in excluded:
        if len(points) >= 3:
            keep &= ~inside_polygon(x, y, points)
    return keep


def mask(shapes, shape_hw) -> np.ndarray:
    """The region over a frame of ``shape_hw`` (height, width): True on the pixels whose centre it
    keeps (`in_region`).  Each shape is tested only over its bounding box, so a frame of millions
    of pixels with a few shapes takes milliseconds."""
    from .regions import inside_polygon
    H, W = (int(v) for v in tuple(shape_hw)[-2:])
    shapes = normalise(shapes)
    included = [outline(s) for s in shapes if s.get("kind") == "include"]
    excluded = [outline(s) for s in shapes if s.get("kind") == "exclude"]
    out = np.ones((H, W), bool) if not included else np.zeros((H, W), bool)

    def paint(points, value):
        if len(points) < 3:
            return
        x0, y0 = np.floor(points.min(axis=0)).astype(int)
        x1, y1 = np.ceil(points.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            return
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        inside = inside_polygon(gx.ravel(), gy.ravel(), points).reshape(gx.shape)
        view = out[y0:y1 + 1, x0:x1 + 1]
        if value:
            view |= inside
        else:
            view &= ~inside
    for points in included:
        paint(points, True)
    for points in excluded:
        paint(points, False)
    return out


def keep(x, y, region, layout=None, channel: int = 0) -> np.ndarray:
    """The one test every finder asks: which candidates at whole or fractional pixels ``x``, ``y``
    the region keeps.  ``region`` is anything `normalise` takes, a `RegionSettings` (off: all are
    kept) or a boolean mask over the frame.  With a channel ``layout`` the positions are channel
    ``channel``'s own pixels: put back on the frame (`ChannelLayout.on_frame`) and judged there by
    the shapes and their copies on the other channels (`channel_region`).  Nothing to judge by --
    no region, a region off -- keeps everything."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if isinstance(region, RegionSettings) and not region.active():
        return np.ones(x.shape, bool)
    if isinstance(region, np.ndarray) and region.dtype == bool and region.ndim == 2:
        xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
        H, W = region.shape
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out = np.zeros(x.shape, bool)
        out[inside] = region[yi[inside], xi[inside]]
        return out
    shapes = normalise(region)
    if not shapes:
        return np.ones(x.shape, bool)
    if layout is not None:
        on = layout.on_frame(channel, np.c_[x.ravel(), y.ravel()])
        return in_region(on[:, 0], on[:, 1], channel_region(shapes, layout)).reshape(x.shape)
    return in_region(x, y, shapes)


def shifted(shapes, dx: float, dy: float) -> list:
    """The shapes moved by (dx, dy): a region drawn on the frame for a crop of it that starts at
    (-dx, -dy)."""
    out = []
    for s in normalise(shapes):
        moved = dict(s)
        moved["points"] = [[px + dx, py + dy] for px, py in s["points"]]
        out.append(moved)
    return out


#: how a shape of the region is drawn: what is fitted in, what is left out
REGION_STYLE = {"include": dict(color="#2ca02c", ls="-"),
                "exclude": dict(color="#d62728", ls="--")}


def draw(ax, shapes, layout=None) -> None:
    """The region's shapes as outlines on a frame: green the parts fitted in, dashed red the parts
    left out; on a channel layer (``layout``) their copies on the other channels too
    (`region_copies`), thin and dotted.  The axis keeps its limits: a copy may lie beyond what the
    panel shows."""
    limits = ax.get_xlim(), ax.get_ylim()
    copies = region_copies(shapes, layout) if layout is not None else []
    for shape in normalise(shapes) + copies:
        points = outline(shape)
        if len(points) < 3:
            continue
        closed = np.vstack([points, points[:1]])
        style = dict(REGION_STYLE.get(shape.get("kind"), REGION_STYLE["include"]))
        if "copied_from" in shape:
            style.update(ls=":", alpha=0.8)
        ax.plot(closed[:, 0], closed[:, 1], lw=1.0 if "copied_from" in shape else 1.5, **style)
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])


# ------------------------------------------------------------------ channels of a split chip
def _clip_to_rectangle(points, left, top, right, bottom) -> np.ndarray:
    """The part of polygon ``points`` (n, 2) inside the rectangle, a polygon again (Sutherland and
    Hodgman's clipping, one edge of the rectangle at a time); fewer than three points when none."""
    poly = [tuple(p) for p in np.asarray(points, float).reshape(-1, 2)]
    for axis, bound, keep_above in ((0, left, True), (0, right, False),
                                    (1, top, True), (1, bottom, False)):
        def inside(p):
            return p[axis] >= bound if keep_above else p[axis] <= bound

        def crossing(p, q):
            t = (bound - p[axis]) / (q[axis] - p[axis])
            return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        out = []
        for i, q in enumerate(poly):
            p = poly[i - 1]
            if inside(q):
                if not inside(p):
                    out.append(crossing(p, q))
                out.append(q)
            elif inside(p):
                out.append(crossing(p, q))
        poly = out
        if len(poly) < 3:
            return np.zeros((0, 2))
    return np.asarray(poly, float)


def region_copies(shapes, layout) -> list:
    """The region's shapes copied onto the other channels of a channel layer: each shape's part on
    a channel, through the layout's map (`ChannelLayout.to_reference`, `to_channel`) -- the
    registration where there is one, the mirror alone where there is none -- onto every other
    channel where that part of the sample lies.

    A region means a part of the sample, not of the camera: the cell to fit, the scattered light
    and the DoG's artefacts along the seam to leave out.  Drawn on one channel -- whichever shows
    the structure best -- it applies to all.  Before (2026-11), a shape on one half of a split chip
    left the other half unfitted, or not judged at all, and a *fit in* rectangle on one half fitted
    one channel only.  The shapes, not a mask, go through the map, so the copy lands where the
    sample is, not where the mirror alone puts it (a split camera's halves are a few pixels and a
    per cent of magnification apart).  Clipped to each channel before it is mapped, so that a strip
    drawn along the seam crops both channels' edges and a polynomial registration is never read
    beyond its half.  Copies are polygons on the frame, as the shapes are; marked ``copied_from``,
    the channel they came from."""
    out = []
    n = layout.n_channels
    for shape in normalise(shapes):
        points = outline(shape)
        if len(points) < 3:
            continue
        for k in range(n):
            x, y, w, h = layout.regions[k]
            part = _clip_to_rectangle(points, x - 0.5, y - 0.5, x + w - 0.5, y + h - 0.5)
            if len(part) < 3:
                continue
            reference = layout.to_reference(k, layout.from_frame(k, part))
            for c in range(n):
                if c != k:
                    there = layout.on_frame(c, layout.to_channel(c, reference))
                    out.append({"kind": shape.get("kind"), "shape": "polygon",
                                "points": there.tolist(), "copied_from": k})
    return out


def channel_region(shapes, layout) -> list:
    """The shapes as drawn and their copies on the other channels (`region_copies`): what a
    candidate of any channel is judged by, at its place on the frame."""
    return normalise(shapes) + region_copies(shapes, layout)


def frame_extent(layout) -> tuple:
    """(height, width) a frame must have to hold every channel of ``layout``."""
    return (max(y + h for _, y, _, h in layout.regions), max(x + w for x, _, w, _ in layout.regions))


def channel_masks(shapes, layout, frame_shape: Optional[tuple] = None) -> np.ndarray:
    """The region for each channel of a channel layer, in that channel's own pixels: (C, h, w).

    The mask is made on the frame -- the shapes and their copies through the map
    (`channel_region`) -- and then cut and mirrored exactly as the frames are
    (`ChannelLayout.cut`, as `scmos.for_layout` cuts the noise map), so a candidate of any channel
    looks up its own pixel.  A channel's padding is False: no candidate is found there."""
    shape = tuple(frame_shape)[-2:] if frame_shape is not None else frame_extent(layout)
    shape = (max(shape[0], frame_extent(layout)[0]), max(shape[1], frame_extent(layout)[1]))
    whole = mask(channel_region(shapes, layout), shape)
    return np.ascontiguousarray(layout.cut(whole[None])[0])
