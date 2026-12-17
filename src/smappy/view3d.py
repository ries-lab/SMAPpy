"""The 3D view without a window: a projection, a slab, and engine A.

A `Projection` turns data coordinates into view coordinates ``(x', y',
depth)``; a `Slab` is the box of data that is shown, the 3D ROI.  Engine A
rotates the slab's localizations and renders ``(x', y')`` with the 2D
kernel, so the picture is the 2D image of the tilted slab, with every
layer's own settings.  Nothing here imports Qt.
"""
from __future__ import annotations

import itertools
import math
import time
import weakref
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Optional, Tuple

import numpy as np

from . import lut as luts
from .layer_state import LayerSnapshot, snapshot_layers
from .locs import Localizations
from .regions import Region
from .render import (DisplaySettings, FieldOfView, RenderAxes, RenderSettings,
                     RenderedImage, explicit_sigmas, is_position, normalize, psf_sigmas,
                     render_locs)

PREVIEW_POINTS = 2_000_000       # at most this many while the mouse drags
PREVIEW_SCALE = 2                # and at this many times coarser pixels
# The plain sum is drawn on the GPU above this many rows in the slab, on the
# CPU below it.  The two give the same image; what differs is the cost.  A GPU
# frame pays ~8 ms of readback whatever it drew, so a 300 nm crop ran at 246
# fps on the CPU and 117 on the GPU, while a 10 um crop of a 46 M file ran at
# 3.3 and 33.6 (docs/performance.md).  The crossover was ~100k.
AUTO_GPU_POINTS = 100_000

# A drag frame draws a sample, never the whole table.  Two things bound it: what
# can be seen, and what the machine can do in time.
PREVIEW_PER_PIXEL = 13.0         # points per rendered pixel; beyond this the
                                 # extra ones land on top of each other
TARGET_FPS = 27.0                # the middle of a 25-30 fps band


def _view_dtype(*arrays) -> np.dtype:
    """The precision to project a batch of coordinates in.

    float32 for a float32 table, which is what every reader produces, and
    float64 only if something handed in needs it (the slab's corners, a test
    with Python floats).  Localization coordinates are nanometres over a
    field of a few hundred microns: float32 resolves that to ~4 pm, far below
    a pixel of the finest render, so the promotion these functions used to do
    bought nothing and cost a copy of the table per call.
    """
    seen = [np.asarray(a).dtype for a in arrays if a is not None]
    return np.dtype(np.result_type(np.float32, *seen) if seen else np.float32)


# ------------------------------------------------------------------- slab
@dataclass
class Slab:
    """A box in data coordinates: the volume the 3D view shows.

    Axis-aligned in z; rotated by ``angle`` (degrees) about z in the plane,
    so a line ROI's long axis can be the box's x.
    """
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    size: np.ndarray = field(default_factory=lambda: np.ones(3) * 1000.0)
    angle: float = 0.0

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64).reshape(3)
        self.size = np.asarray(self.size, dtype=np.float64).reshape(3)

    @classmethod
    def from_bounds(cls, x0, x1, y0, y1, z0, z1) -> "Slab":
        return cls([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                   [x1 - x0, y1 - y0, z1 - z0])

    @classmethod
    def from_region(cls, region: Region, z_range: Tuple[float, float]) -> "Slab":
        """A rectangle ROI is the footprint; a line ROI a rotated one."""
        z0, z1 = z_range
        if region.kind == "line":
            p = region.points
            start, end = (p[0] + p[3]) / 2, (p[1] + p[2]) / 2
            d = end - start
            return cls([*((start + end) / 2), (z0 + z1) / 2],
                       [float(np.hypot(*d)), region.width, z1 - z0],
                       angle=math.degrees(math.atan2(d[1], d[0])))
        x0, y0, x1, y1 = region.bounds
        return cls.from_bounds(x0, x1, y0, y1, z0, z1)

    def footprint(self, kind: str) -> Optional[Region]:
        """The 2D ROI of ``kind`` this slab is the box over: a line along its
        first axis as wide as its second, or the rectangle of an unturned
        one; None for a footprint no ROI of that kind can be (a polygon, a
        turned rectangle).  The inverse of `from_region`."""
        if kind == "line":
            half = self.axis_unit(0)[:2] * self.size[0] / 2
            mid = self.center[:2]
            return Region.line(mid - half, mid + half, float(self.size[1]))
        if kind == "rect" and abs(self.angle) % 360 < 1e-9:
            (x0, x1), (y0, y1) = self.axis_range(0), self.axis_range(1)
            return Region.rect(x0, y0, x1, y1)
        return None

    def to_local(self, x, y, z=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data -> slab frame: centred, in-plane rotation undone.

        Kept in the inputs' precision (`_view_dtype`): a float32 table used to
        be promoted to float64 here, which on a 46 M localization file is
        three 366 MB temporaries per call for no accuracy that survives into a
        pixel.  ``z`` None means the slab's own centre plane, and comes back
        as the scalar 0.0 rather than an array of them.
        """
        dtype = _view_dtype(x, y, z)
        c = dtype.type(math.cos(math.radians(self.angle)))
        s = dtype.type(math.sin(math.radians(self.angle)))
        dx = np.subtract(x, float(self.center[0]), dtype=dtype)
        dy = np.subtract(y, float(self.center[1]), dtype=dtype)
        w = 0.0 if z is None else np.subtract(z, float(self.center[2]), dtype=dtype)
        return c * dx + s * dy, -s * dx + c * dy, w

    def mask(self, x, y, z=None) -> np.ndarray:
        u, v, w = self.to_local(x, y, z)
        h = self.size / 2
        inside = (np.abs(u) <= h[0]) & (np.abs(v) <= h[1])
        # z None is the centre plane, which is inside every slab: no array for it
        return inside if z is None else inside & (np.abs(w) <= h[2])

    def corners(self) -> np.ndarray:
        """The 8 corners in data coordinates, (8, 3)."""
        h = self.size / 2
        local = np.array([[sx, sy, sz] for sx in (-h[0], h[0]) for sy in (-h[1], h[1])
                          for sz in (-h[2], h[2])])
        c, s = math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle))
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return local @ rot.T + self.center

    def axis_unit(self, axis: int) -> np.ndarray:
        """The data-space direction of the slab's own axis 0, 1 or 2."""
        c, s = math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle))
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]][axis])

    def axis_range(self, axis: int) -> Tuple[float, float]:
        """The extent along the slab's own axis, as a coordinate on that axis
        (for an unrotated slab: the plain x, y or z range)."""
        mid = float(self.center @ self.axis_unit(axis))
        return (mid - self.size[axis] / 2, mid + self.size[axis] / 2)

    def set_axis_range(self, axis: int, lo: float, hi: float) -> None:
        """Move only what changes: the other face stays where it is."""
        lo, hi = sorted((float(lo), float(hi)))
        unit = self.axis_unit(axis)
        mid = float(self.center @ unit)
        self.center = self.center + unit * ((lo + hi) / 2 - mid)
        self.size[axis] = max(hi - lo, 1e-6)

    def to_dict(self) -> dict:
        return {"center": self.center.tolist(), "size": self.size.tolist(), "angle": self.angle}

    @classmethod
    def from_dict(cls, d: dict) -> "Slab":
        return cls(d["center"], d["size"], d.get("angle", 0.0))

    def __str__(self) -> str:
        return "slab {:.0f} x {:.0f} x {:.0f} nm".format(*self.size)


# ------------------------------------------------------------- projection
def _rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


PRESETS = {"top": (0.0, 0.0, 0.0), "front": (0.0, 90.0, 0.0), "side": (90.0, 90.0, 0.0)}


def _ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def euler_zxz(R: np.ndarray) -> Tuple[float, float, float]:
    """(azimuth, elevation, roll) with ``R = Rz(roll) Rx(elevation) Rz(azimuth)``,
    elevation in [0, 180]."""
    el = math.degrees(math.atan2(math.hypot(R[2, 0], R[2, 1]), R[2, 2]))
    if abs(math.sin(math.radians(el))) < 1e-9:      # gimbal: all of it is one turn about z
        az = math.degrees(math.atan2(R[1, 0], R[0, 0])) * (1 if R[2, 2] > 0 else -1)
        return az % 360, el, 0.0
    az = math.degrees(math.atan2(R[2, 0], R[2, 1]))          # R[2] = sinEl (sinAz, cosAz, .)
    roll = math.degrees(math.atan2(R[0, 2], -R[1, 2]))       # R[:, 2] = sinEl (sinRoll, -cosRoll, .)
    return az % 360, el, roll % 360


@dataclass
class Projection:
    """Data -> view: ``v = R (p - pivot)``; ``(v_x, v_y)`` on screen, ``v_z``
    is depth (towards the viewer positive).

    ``azimuth`` (about data z), ``elevation`` (tilt about view x) and ``roll``
    (about the depth axis) compose ``R``; `rotate_view` turns about the
    view's own axes and re-derives them, so a mouse can rotate without end.
    """
    azimuth: float = 0.0        # about the data z axis
    elevation: float = 0.0      # tilt about the view x axis, 0 = top view
    roll: float = 0.0           # about the view depth axis
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))
    zoom: float = 10.0          # nm per screen pixel
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))   # pan, view nm
    focal: Optional[float] = None   # perspective: None = orthographic
    depth_lambda: Optional[float] = None   # attenuation length; None = off
    opacity: float = 0.0            # 0: plain sum; 1: the front hides the back
    slices: int = 32                # depth slices for the opacity compositing
    color_by_depth: bool = False    # override the layers' colour field
    fix_roll: bool = True           # turntable: turn about data z, tilt z forward / back
    rotate_at_centre: bool = True   # a drag turns about the screen's centre, not the slab's
    # "auto" (the sum, on the GPU when the slab is large: `engine_for`), "cpu"
    # or "gpu" (the same image), "points" or "spheres" (GPU looks)
    engine: str = "auto"
    point_size: float = 0.0         # points mode: radius in nm; 0 = the median precision
    point_alpha: float = 0.05       # points mode: sprite opacity
    ssao_strength: float = 0.7      # spheres mode: ambient occlusion, 0 = off
    ssao_radius: float = 0.0        # spheres mode: in nm; 0 = 3 x the sphere radius

    def __post_init__(self):
        self.pivot = np.asarray(self.pivot, dtype=np.float64).reshape(3)
        self.offset = np.asarray(self.offset, dtype=np.float64).reshape(2)

    @property
    def matrix(self) -> np.ndarray:
        return _rz(self.roll) @ _rx(self.elevation) @ _rz(self.azimuth)

    def apply(self, x, y, z=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x', y', depth) for data points; z defaults to the pivot's.

        The rotation is written out row by row rather than done as
        ``column_stack(...) @ R.T``: the stack and the product are each an
        (N, 3) array, so on a 46 M localization table that pair was 2.2 GB of
        temporaries per call in float64.  Row by row in the table's own
        precision (`_view_dtype`) it is three N-vectors, and 2.2x faster.
        """
        dtype = _view_dtype(x, y, z)
        m = self.matrix.astype(dtype)
        dx = np.subtract(x, float(self.pivot[0]), dtype=dtype)
        dy = np.subtract(y, float(self.pivot[1]), dtype=dtype)
        dz = None if z is None else np.subtract(z, float(self.pivot[2]), dtype=dtype)

        def row(i):
            # z None is the pivot's own plane: its term is zero, not an array
            v = m[i, 0] * dx + m[i, 1] * dy
            return v if dz is None else v + m[i, 2] * dz

        xv, yv, d = row(0), row(1), row(2)
        if self.focal:
            s = 1.0 / np.maximum(1.0 - d / self.focal, 0.05)
            xv, yv = xv * s, yv * s
        return xv, yv, d

    def view_axis(self, axis: int) -> np.ndarray:
        """The data-space direction of view axis 0 (x'), 1 (y') or 2 (depth)."""
        return self.matrix[axis]

    def rotate_by(self, d_azimuth: float, d_elevation: float, d_roll: float = 0.0) -> None:
        """Change the angles themselves (the dials)."""
        self.azimuth = (self.azimuth + d_azimuth) % 360
        self.elevation = (self.elevation + d_elevation) % 360
        self.roll = (self.roll + d_roll) % 360

    def set_matrix(self, R: np.ndarray) -> None:
        self.azimuth, self.elevation, self.roll = euler_zxz(np.asarray(R, float))

    def rotate_view(self, about_vertical: float, about_horizontal: float) -> None:
        """A mouse drag (degrees).  With ``fix_roll`` (turntable) a horizontal
        drag turns about the data's z axis and a vertical one tilts that axis
        forward or back, and the horizon stays level.  Otherwise a trackball:
        the drag turns about the screen's own axes, continuous, no pole.

        Both branches turn the *view* the same way, so the picture follows the
        mouse in either: dragging right carries the face towards the viewer to
        the right.  The turntable subtracts because ``azimuth`` turns the data
        under a fixed camera, where the trackball's ``_ry`` turns the camera --
        the two conventions have opposite signs, and using the same one for
        both is what made a horizontal drag go the wrong way.
        """
        if self.fix_roll:
            self.roll = 0.0
            self.azimuth = (self.azimuth - about_vertical) % 360
            self.elevation = (self.elevation + about_horizontal) % 360
            return
        self.set_matrix(_ry(about_vertical) @ _rx(about_horizontal) @ self.matrix)

    def move_pivot(self, pivot) -> None:
        """A new centre of rotation, without the image moving."""
        pivot = np.asarray(pivot, float).reshape(3)
        shift = self.matrix @ (self.pivot - pivot)
        self.offset = self.offset + shift[:2]
        self.pivot = pivot

    def follow(self, slab: "Slab", turned_by: float = 0.0) -> None:
        """Centre the view on ``slab`` and turn it with the slab by
        ``turned_by`` degrees: a slab following a line ROI that was moved or
        turned stays where it was on screen, seen from the same side.  The
        zoom and the tilt are left as they were."""
        self.azimuth = (self.azimuth - turned_by) % 360   # as `preset` counts the angle
        self.pivot = slab.center.copy()
        self.offset[:] = 0

    def screen_centre(self) -> np.ndarray:
        """The data point in the middle of the screen, at the pivot's depth.

        The pivot's depth because that is a distance the view was framed at:
        the slab's centre plane to begin with, wherever panning has taken the
        screen since.  Exact with perspective too, which scales nothing in
        that plane.
        """
        return self.pivot + self.matrix.T @ np.array([self.offset[0], self.offset[1], 0.0])

    def pivot_at_centre(self) -> None:
        """Turn about what is in the middle of the screen from now on.

        After a pan to another part of a large field the slab's centre is
        somewhere off screen, and a rotation about it swings what one is
        looking at out of the picture.  About the screen's centre it turns in
        place.  Orthographic, the image does not move (`move_pivot`); in
        perspective the eye comes along to face the screen's centre, which is
        where it belongs, and what lies off the pivot's plane shifts a little.
        """
        self.move_pivot(self.screen_centre())

    def move_along_sight(self, distance: float) -> None:
        """Move the eye and the centre of rotation ``distance`` nm into the
        picture (negative: back out).

        The picture changes only in perspective, where what is ahead grows as
        it comes nearer; orthographic, it is the depth of the centre of
        rotation that moves, which is what decides whether a turn swings the
        front of the data or the back.
        """
        self.pivot = self.pivot - self.view_axis(2) * float(distance)

    def preset(self, name: str, slab_angle: float = 0.0) -> None:
        """Top / front / side of the *slab*: its long axis is the screen's x
        in the front view, its depth in the side view."""
        az, el, roll = PRESETS[name]
        self.azimuth, self.elevation, self.roll = (az - slab_angle) % 360, el, roll

    def fov(self, nx: int, ny: int, scale: int = 1) -> FieldOfView:
        """The render grid for a canvas of ``nx`` x ``ny`` pixels, view centred."""
        px = self.zoom * scale
        nx, ny = max(nx // scale, 1), max(ny // scale, 1)
        return FieldOfView(self.offset[0] - nx * px / 2, self.offset[1] - ny * px / 2,
                           px, nx, ny)

    def fit(self, slab: Slab, nx: int, ny: int, margin: float = 1.05) -> None:
        """Centre on the slab and zoom so it fits the canvas."""
        self.pivot = slab.center.copy()
        self.offset[:] = 0
        c = slab.corners()
        xv, yv, _ = self.apply(c[:, 0], c[:, 1], c[:, 2])
        w, h = np.ptp(xv), np.ptp(yv)
        self.zoom = max(w / nx, h / ny, 1e-3) * margin

    def to_dict(self) -> dict:
        return {"azimuth": self.azimuth, "elevation": self.elevation, "roll": self.roll,
                "pivot": self.pivot.tolist(), "zoom": self.zoom,
                "offset": self.offset.tolist(), "focal": self.focal,
                "depth_lambda": self.depth_lambda}


# --------------------------------------------------------------- engine A
def _common_scale(axes: RenderAxes, locs: Localizations) -> Optional[float]:
    """The one scale a rotated view can use, or None if the axes disagree.

    A projection mixes the axes, so it has room for one width only.  That
    still holds when every axis is a position at the same scale -- the picture
    is then the usual one, stretched -- and not when one of them is a photon
    count.
    """
    names = list(axes.names(locs))
    depth = axes.depth_name(locs)
    scales = [axes.x_scale, axes.y_scale]
    if depth is not None:
        names.append(depth)
        scales.append(axes.z_scale)
    if all(is_position(n) for n in names) and len(set(scales)) == 1:
        return scales[0]
    return None


def projected_settings(locs: Localizations, settings: RenderSettings
                       ) -> Tuple[RenderSettings, float]:
    """``settings`` as they apply to a rotated view, and the precision scale.

    The coordinates a 3D engine is handed are already in render units, so the
    settings that go with them are on the *default* axes.  What the mapping
    leaves behind is the width:

    * the usual axes change nothing at all;
    * positions at one common scale keep the localization precision, with the
      scale folded into `SigmaSettings` (sigma = precision x factor, so a
      factor divided by the scale is the precision divided by it) and returned
      for the median the GPU caps with;
    * anything else -- photons against frame -- cannot keep a width per axis
      once they are mixed, so the two explicit widths are averaged into one.
    """
    if settings.mode in ("tracks", "voronoi"):
        # Voronoi cells are of the 2D picture's plane; turned in 3D their
        # localizations are drawn as points, by their precision where the
        # table has one.  Tracks are lines in 3D (`render_tracks_3d`), and
        # come here only on an engine that draws points (the GPU's)
        settings = replace(settings, mode="precision" if "xy_err_nm" in locs else "hist")
    if settings.mode == "dl":
        # a turned view was never seen by a camera: its pixels and its PSF
        # have no direction to lie in, so the nearest thing is one Gaussian
        # as wide as the typical PSF
        sx, _ = psf_sigmas(locs)
        settings = replace(settings, mode="gauss", sigma_y=None,
                           sigma=float(np.median(sx)) if np.size(sx) else 0.0)
    axes = settings.axes
    if axes.is_default:
        return settings, 1.0
    scale = _common_scale(axes, locs)
    if scale is not None and settings.mode == "precision":
        ss = settings.sigma_settings
        return replace(settings, axes=RenderAxes(),
                       sigma_settings=replace(ss, factor=ss.factor / scale,
                                              min_sigma=ss.min_sigma / scale)), scale
    sigma = 0.5 * sum(explicit_sigmas(locs, settings))
    return replace(settings, axes=RenderAxes(), sigma=sigma,
                   mode="gauss" if sigma > 0 else "hist"), 1.0


def slab_candidates(locs: Localizations, select: np.ndarray, slab: Optional[Slab],
                    index=None) -> np.ndarray:
    """The rows worth looking at: the filter's, narrowed to the slab's footprint.

    Without ``index`` this is every row the filter keeps, and finding the few
    thousand inside a small slab then costs a pass over the whole table -- on
    a 46 M localization file, half a second per frame that a crop does not
    reduce, which is what made the 3D view slow however little of it was
    shown.  The index (`smappy.spatial`, the same one the 2D view queries)
    answers the slab's *bounding rectangle* in time proportional to the
    answer; the slab's own mask still decides, so this only avoids reading
    rows that cannot be inside it.

    ``index`` must be over the same table as ``locs``; None is always correct,
    only slower.  A non-boolean ``select`` is already a list of rows, and is
    passed through rather than intersected.
    """
    if select.dtype != bool:
        return np.asarray(select)
    if index is not None and slab is not None:
        c = slab.corners()
        cand = index.query(float(c[:, 0].min()), float(c[:, 0].max()),
                           float(c[:, 1].min()), float(c[:, 1].max()))
        if cand.size < index.n_localizations:      # a crop: the index earned its keep
            # not sorted back into table order: sorting 3 M indices costs more
            # than the tidier gather saves, and the 2D view queries the same
            # index the same way.  Cell order is piecewise ascending anyway.
            return cand[select[cand]]
    return np.flatnonzero(select)


_rows_cache: dict = {}


def _slab_key(slab: Optional[Slab]):
    """A hashable slab: a cache on it survives a rotation, not a moved box."""
    return None if slab is None else (tuple(slab.center), tuple(slab.size), slab.angle)


def selection_rows(locs: Localizations, select: np.ndarray, slab: Optional[Slab],
                   index=None) -> np.ndarray:
    """`slab_candidates`, memoised on the filter and the slab.

    A rotation changes neither -- only the projection -- so every frame of a
    drag asks the same question, and it is asked more than once a frame (the
    engine's choice, `engine_for`, and the render).  Answering it costs
    an index query, or `np.flatnonzero` over the whole table when the slab is
    everything (31 ms at 35 M).

    On the GPU this also keeps the *buffer*: `GPUEngine.selection` is keyed on
    the identity of the array handed to it, so returning the same array means
    the selection is uploaded once per slab rather than once per frame.

    The array is shared -- callers index it, and must not write to it.
    """
    key = _table_key(locs, id(select), _slab_key(slab))
    hit = _rows_cache.get(key)
    if hit is not None and hit[1] is select:
        return hit[0]
    rows = slab_candidates(locs, select, slab, index)
    if len(_rows_cache) > 4:
        _rows_cache.clear()
    # the mask is kept beside the rows so its id cannot be reused meanwhile
    _rows_cache[key] = (rows, select)
    return rows


def draws_points(layer) -> bool:
    """Whether a layer is drawn as localizations, by an engine: not an image,
    which is a plane (`render_image_3d`), nor tracks, which are lines
    (`render_tracks_3d`) -- both on the CPU whatever the engine."""
    return (layer.visible and not layer.is_image and layer.settings is not None
            and layer.settings.mode != "tracks")


def slab_rows(layers, slab: Optional[Slab]) -> int:
    """How many rows the visible point layers draw from for ``slab``
    (`selection_rows`, so memoised: the render asks the same question next)."""
    return sum(selection_rows(layer.locs, layer.mask, slab, layer.index).size
               for layer in layers if draws_points(layer))


def engine_for(projection: Projection, layers, slab: Optional[Slab]) -> str:
    """The engine ``projection.engine`` means for these layers: "auto" is the
    plain sum on the GPU from `AUTO_GPU_POINTS` rows, on the CPU below.

    The two draw the same image, so the switch cannot be seen, only timed --
    which is why it is not a choice anyone is asked to make.
    """
    if projection.engine != "auto":
        return projection.engine
    return "gpu" if slab_rows(layers, slab) >= AUTO_GPU_POINTS else "cpu"


def thinned(rows: np.ndarray, budget: Optional[int]) -> np.ndarray:
    """``budget`` of these rows, evenly spaced; all of them if they already fit.

    Evenly spaced rather than drawn at random.  A draw is what you would reach
    for, but `Generator.choice(n, k, replace=False)` permutes n first (73 ms at
    35 M) and comes back unsorted, so the gather that follows it scatters over
    the table.  `linspace` costs the k it returns, comes back ascending, and is
    deterministic -- so the same budget asks the GPU for the same selection and
    the buffer is reused rather than re-uploaded.

    It is a systematic sample, which is only as good as the row order is
    unrelated to position.  Localization tables are in acquisition order, and
    grouping renumbers but does not sort by position, so it holds: measured on
    a 3 M row file against a random draw of the same size, the sampled density
    over a 64 x 64 grid differed by L1 0.2305 against the draw's 0.2349, and
    both correlate with the whole table at 0.95.  A reader that ever returns a
    spatially sorted table would break this, and want a shuffle instead.

    Thinning is unbiased: every pixel keeps the same fraction, so a preview is
    what a shorter acquisition would have looked like -- noisier, never
    rearranged.  Merging neighbours instead would hold the total but move it,
    which can make a sparse filament look continuous; see docs/performance.md.
    """
    if budget is None or rows.size <= budget or budget < 1:
        return rows
    return rows[np.linspace(0, rows.size - 1, int(budget)).astype(np.int64)]


@dataclass
class PreviewBudget:
    """How many localizations a drag frame may draw, learned from the clock.

    One number cannot serve a base M1 and a 3090 -- and the same machine is an
    order of magnitude apart between a sub-pixel blob zoomed out and a fat one
    zoomed in -- so the budget is what this machine actually got through, at
    this zoom, in ``1 / TARGET_FPS`` seconds.  `record` is fed by `render_3d`.

    Two bounds, and the smaller wins:

    * **what can be seen.**  ``per_pixel`` points per rendered pixel; past that
      they land on each other.  This one applies from the first frame, before
      anything has been timed, and is what stops the opening frame of a whole
      field being the 18 M points it used to be.
    * **what there is time for.**  ``rate`` is points per second, an EMA over
      recent drag frames, so a slower machine simply draws fewer.
    """
    per_pixel: float = PREVIEW_PER_PIXEL
    target: float = 1.0 / TARGET_FPS
    minimum: int = 50_000            # below this, thin no further: it is cheap
    smoothing: float = 0.35          # EMA weight on the newest frame
    rate: Optional[float] = None     # points per second, None until timed

    def points(self, fov: FieldOfView) -> int:
        """The budget for a frame on this grid."""
        seen = self.per_pixel * fov.nx * fov.ny
        timed = self.rate * self.target if self.rate else seen
        return max(self.minimum, int(min(seen, timed)))

    def record(self, drawn: int, seconds: float) -> None:
        """What the last drag frame managed, to size the next one."""
        if drawn <= 0 or seconds <= 0:
            return
        rate = drawn / seconds
        self.rate = rate if self.rate is None else \
            self.smoothing * rate + (1.0 - self.smoothing) * self.rate


def project_layer(locs: Localizations, select: np.ndarray, projection: Projection,
                  slab: Optional[Slab], settings: RenderSettings,
                  preview: bool = False, front: Optional[float] = None,
                  index=None, budget: Optional[int] = None
                  ) -> Tuple[Localizations, np.ndarray]:
    """The selected rows of a table, rotated into a 2D table for the renderer.

    Returns the table (``x_nm``/``y_nm`` are the view coordinates, ``depth``
    a column, the precision and any colour/weight column carried over) and
    the indices it was built from.  ``index`` is the layer's spatial index,
    which narrows the rows the slab is tested against (`slab_candidates`);
    ``budget`` caps how many are drawn (`thinned`), and defaults on a preview
    to `PREVIEW_POINTS` so an unbudgeted caller behaves as it always did.
    """
    if preview and budget is None:
        budget = PREVIEW_POINTS
    x, y = settings.axes.coordinates(locs)
    z = settings.axes.depth(locs)
    # thinned before the mask and the gather, not after: the budget is there to
    # bound the work, and the rows are already the slab's neighbourhood
    idx = thinned(selection_rows(locs, select, slab, index), budget)
    if slab is not None and idx.size:
        keep = slab.mask(x[idx], y[idx], None if z is None else z[idx])
        idx = idx[keep]
    xv, yv, depth = projection.apply(x[idx], y[idx], None if z is None else z[idx])
    columns = {"x_nm": xv.astype(np.float32), "y_nm": yv.astype(np.float32),
               "depth": depth.astype(np.float32)}
    for name in ("xy_err_nm", settings.color_field,
                 settings.weight_field):
        if name and name in locs and name not in columns:
            columns[name] = np.asarray(locs[name])[idx]
    if projection.depth_lambda:
        # dimmer towards the back; the front of the slab is at full weight
        if front is None:
            front = depth.max() if depth.size else 0.0
        attenuation = np.exp(-(front - depth) / projection.depth_lambda).astype(np.float32)
        base = columns.get(settings.weight_field) if settings.weight_field else None
        columns["_weight"] = attenuation if base is None else attenuation * np.asarray(base, np.float32)
    return Localizations(columns, {"units": "nm"}), idx


def column_range(locs: Localizations, name: str) -> Tuple[float, float]:
    values = np.asarray(locs[name], np.float32)
    finite = values[np.isfinite(values)]
    return (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)


def render_layer_3d(locs: Localizations, select: np.ndarray, projection: Projection,
                    slab: Optional[Slab], fov: FieldOfView, settings: RenderSettings,
                    display: DisplaySettings, preview: bool = False,
                    n_threads: int = 0, index=None,
                    budget: Optional[int] = None) -> Tuple[np.ndarray, RenderedImage]:
    """Engine A for one layer: RGB in [0, 1] and the planes.

    With ``projection.opacity`` > 0 the slab is rendered in depth slices and
    composited front to back on the accumulated planes: each slice hides
    what is behind it by ``opacity`` times its own coverage, where coverage
    is the slice's intensity on the scale the plain image would be shown at.
    At 0 this is exactly the plain sum.
    """
    if projection.color_by_depth:
        settings = replace(settings, color_field="depth", color_range=None)
    elif settings.color_field and settings.color_range is None and settings.color_field in locs:
        # one colour scale for the whole table, whatever the slab, slice or
        # preview holds -- as the GPU engine has it
        settings = replace(settings, color_range=column_range(locs, settings.color_field))
    # depth is defined by the slab's corners (or the table's box), so that the
    # colour scale, the slices and the attenuation do not move with the filter
    front, drange = _depth_front_and_range(projection, slab, locs, settings.axes)
    table, _ = project_layer(locs, select, projection, slab, settings, preview, front,
                             index, budget)
    # the projected table is in render units on plain x/y: the mapping has
    # already been applied, and only the width still has to follow it
    settings, _ = projected_settings(locs, settings)
    weight = "_weight" if "_weight" in table else settings.weight_field
    if settings.color_field == "depth":
        settings = replace(settings, color_range=settings.color_range or drange)
    settings = replace(settings, weight_field=weight)
    if projection.opacity <= 0 or projection.slices < 2 or len(table) < 2:
        rendered = render_locs(table, fov, settings, display, n_threads=n_threads)
        return display.apply(rendered, white_background=False), rendered
    rendered = composite_slices(table, fov, settings, display, projection.opacity,
                                max(2, projection.slices // (2 if preview else 1)), n_threads,
                                drange)
    return display.apply(rendered, white_background=False), rendered


def composite_slices(table: Localizations, fov: FieldOfView, settings: RenderSettings,
                     display: DisplaySettings, opacity: float, slices: int,
                     n_threads: int = 0, depth_range=None) -> RenderedImage:
    """Front-to-back compositing of depth slices on the linear planes (CPU)."""
    depth = np.asarray(table["depth"])
    whole = render_locs(table, fov, settings, display, n_threads=n_threads)
    lo, hi = depth_range or (depth.min(), depth.max())
    edges = np.linspace(lo, hi, slices + 1)
    order = np.argsort(depth)
    bins = np.searchsorted(edges[1:-1], depth[order])
    starts = np.searchsorted(bins, np.arange(slices + 1))

    def render_slice(k: int) -> Optional[RenderedImage]:
        idx = order[starts[k]:starts[k + 1]]
        if idx.size == 0:
            return None
        return render_locs(table, fov, settings, display, select=idx, n_threads=n_threads)

    return composite_depth(whole, slices, render_slice, display, opacity)


def composite_depth(whole: RenderedImage, slices: int, render_slice, display: DisplaySettings,
                    opacity: float) -> RenderedImage:
    """Painter's order: from the back (slice 0, smallest depth) to the front
    (largest depth, towards the viewer).  Each slice hides what is already
    there behind it by ``opacity`` x its coverage on the scale the plain image
    is shown at, and adds itself on top."""
    _, imax = normalize(whole.weight, display.pixel_max(whole), display.contrast)
    if imax <= 0:
        return whole
    fov = whole.fov
    weight = np.zeros(fov.shape, np.float32)
    color = np.zeros((*fov.shape, 3), np.float32) if whole.is_colored else None
    for k in range(slices):
        part = render_slice(k)
        if part is None:
            continue
        cover = np.clip(part.weight / imax, 0.0, 1.0) * opacity
        weight = weight * (1.0 - cover) + part.weight
        if color is not None and part.color is not None:
            color = color * (1.0 - cover)[..., None] + part.color
    return RenderedImage(fov, weight, color, n_locs=whole.n_locs)


# ------------------------------------------------------------ engine: GPU
def _depth_front_and_range(projection: Projection, slab: Optional[Slab],
                           locs: Localizations, axes: Optional[RenderAxes] = None):
    """The depth range of the slab's corners (or the table's bounding box)."""
    if slab is not None:
        c = slab.corners()
    else:
        axes = axes or RenderAxes()
        x, y = axes.coordinates(locs)
        z = axes.depth(locs)
        z = np.zeros(1) if z is None else z
        lo = [np.nanmin(x), np.nanmin(y), np.nanmin(z)]
        hi = [np.nanmax(x), np.nanmax(y), np.nanmax(z)]
        c = np.array([[a, b, d] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])
                      for d in (lo[2], hi[2])])
    _, _, d = projection.apply(c[:, 0], c[:, 1], c[:, 2])
    return float(d.max()), (float(d.min()), float(d.max()))


_TOKEN_SERIALS = itertools.count()


class _Token:
    """What `table_token` keeps: weak references to the columns it was made
    for.  Neither pickled nor deep-copied with them -- a copy is a table
    of its own (`__reduce__` makes one that matches no columns)."""

    __slots__ = ("serial", "columns", "__weakref__")

    def __init__(self, columns: dict):
        # the caches' key: never reused, as an id is once its token is gone
        self.serial = next(_TOKEN_SERIALS)
        self.columns = {name: weakref.ref(values) for name, values in columns.items()
                        if _referable(values)}

    def holds(self, columns: dict) -> bool:
        """Whether every column it was made for is still the same array --
        never for one that knows none (a copy's), which every table would
        otherwise match, the rewritten one too."""
        return bool(self.columns) and all(name in columns and ref() is columns[name]
                                          for name, ref in self.columns.items())

    def __reduce__(self):
        return _Token, ({},)


def _referable(values) -> bool:
    try:
        weakref.ref(values)
    except TypeError:
        return False
    return True


def table_token(locs: Localizations) -> object:
    """An object that stands for the table as long as it lives.

    Kept in the metadata, so that a `Localizations.snapshot` -- which copies
    the metadata dict -- carries the same one: every frame of a drag renders
    a new snapshot, and the caches below (and the GPU's table and selection
    buffers) must still see one table.  `snapshot_3d` sets it on the
    session's table before taking the snapshots; one first set on a snapshot
    would die with it, and every frame would upload the table anew.

    But a table made from another by copying its metadata carries the token
    too: a drift correction (`Drift.apply`), *Transform*, *Overlay channels*
    hand back the same rows with new positions, and the 3D window kept
    drawing the old ones from the GPU.  So the token holds only while the
    columns it was made for are the same arrays -- a snapshot shares them, a
    rewritten table does not; a column added since does not count.
    """
    token = locs.metadata.get("_gpu_token")
    if not isinstance(token, _Token) or not token.holds(locs.columns):
        token = _Token(locs.columns)
        locs.metadata["_gpu_token"] = token
    return token


def _id_places(values, lut, offset):
    return luts.as_ramp(values, lut, 0.0, 1.0, False, offset)[0]


def _column_id(locs: Localizations, name: Optional[str]) -> Optional[int]:
    """The colour column's array, in the key: a column made again under the
    same name -- a region's value measured again (`region_colour`), a live
    recipe -- is another upload, not the old colours."""
    return id(locs[name]) if name and name in locs else None


def _table_key(locs: Localizations, *extra):
    """A key that dies with the table: its token's serial, not a bare id."""
    return (table_token(locs).serial, len(locs)) + extra


_median_cache: dict = {}


def point_radius_nm(locs: Localizations, select: np.ndarray, prec_name: Optional[str],
                    projection: Projection) -> float:
    """The sprite radius: what was asked, or the shown points' median precision."""
    if projection.point_size > 0:
        return projection.point_size
    if prec_name is None:
        return 10.0
    key = _table_key(locs, id(select), prec_name)
    if key not in _median_cache:
        values = np.asarray(locs[prec_name], np.float32)
        values = values[select] if select.dtype == bool else values[np.asarray(select)]
        values = values[np.isfinite(values)]
        if len(_median_cache) > 8:
            _median_cache.clear()
        # the mask is kept with the value so its id cannot be reused meanwhile
        _median_cache[key] = (float(np.median(values)) if values.size else 10.0, select)
    return _median_cache[key][0]


def sphere_draw(engine, locs: Localizations, select: np.ndarray, projection: Projection,
                slab: Optional[Slab], fov: FieldOfView, settings: RenderSettings,
                display: DisplaySettings, index=None):
    """One layer's contribution to `GPUEngine.render_spheres`."""
    axes = settings.axes
    x, y = axes.coordinates(locs)
    z = axes.depth(locs)
    settings, _ = projected_settings(locs, settings)
    prec_name = "xy_err_nm" if "xy_err_nm" in locs else None
    color_field = "depth" if projection.color_by_depth else settings.color_field
    cvalues = (locs[color_field] if color_field and color_field != "depth" and color_field in locs
               else None)
    ids = cvalues is not None and luts.is_ids(display.lut)
    if ids:
        # the GPU looks colours up on a range: each id's entry made a place
        # on one (`lut.as_ramp`), so it draws what the CPU draws -- worked
        # out only when the table is uploaded, not on every frame of a drag
        cvalues = partial(_id_places, cvalues, display.lut, display.ids_offset)
    key = _table_key(locs, prec_name, settings.weight_field, color_field,
                     _column_id(locs, color_field),
                     *(("ids", display.ids_offset) if ids else ()))
    engine.table(key, x, y, z, locs[prec_name] if prec_name else None,
                 locs[settings.weight_field] if settings.weight_field else None, cvalues)
    idx = selection_rows(locs, select, slab, index)
    sel = engine.selection((key, id(select), _slab_key(slab)), idx)
    front, drange = _depth_front_and_range(projection, slab, locs, axes)
    if color_field == "depth":
        color_mode, color_range = 2, (settings.color_range or drange)
    elif cvalues is not None:
        color_mode, color_range = 1, (settings.color_range or column_range(locs, color_field))
        if ids:
            color_range = (0.0, float(luts.N - 1))
    else:
        color_mode, color_range = 0, (0.0, 1.0)
    radius_nm = point_radius_nm(locs, select, prec_name, projection)
    radius_px = radius_nm / fov.pixelsize
    # How far the occlusion looks, by default.  Three sphere radii is the
    # contact shadow of one sphere against the next -- a few nanometres, which
    # at the zoom a whole box is looked at is a percent or two of the pixel it
    # lands in, so both occlusion controls read as doing nothing.  The cavities
    # worth seeing are the cloud's, not one sphere's, so the default reaches a
    # twentieth of the box as well.
    ssao_nm = projection.ssao_radius
    if not ssao_nm:
        ssao_nm = 3.0 * radius_nm
        if slab is not None:
            ssao_nm = max(ssao_nm, 0.05 * float(np.min(slab.size)))
    pad = radius_nm * 2
    params = engine.params(
        fov=fov, matrix=projection.matrix, pivot=projection.pivot, focal=projection.focal,
        slab=slab, sigma_mode=settings.mode, sigma=settings.sigma, use_weight=False,
        depth_lambda=projection.depth_lambda, depth_front=front, color_mode=color_mode,
        color_range=color_range, n=sel[1], radius=radius_px,
        depth_range=(drange[0] - pad, drange[1] + pad),
        ssao_radius=ssao_nm / fov.pixelsize, ssao_strength=projection.ssao_strength)
    invert = luts.field_inversion(display.invert) if color_mode > 0 else bool(display.invert)
    if ids:
        invert = False                       # the ids table is not turned round
    return (key, sel, params, display.lut, invert), params


def render_layer_gpu(engine, locs: Localizations, select: np.ndarray, projection: Projection,
                     slab: Optional[Slab], fov: FieldOfView, settings: RenderSettings,
                     display: DisplaySettings, median_precision: float = 0.0,
                     preview: bool = False, index=None, budget: Optional[int] = None):
    """Engine A on the GPU for one layer: the same planes as `render_layer_3d`,
    or, with ``projection.engine == "points"``, an RGB sprite image."""
    axes = settings.axes
    x, y = axes.coordinates(locs)
    z = axes.depth(locs)
    settings, precision_scale = projected_settings(locs, settings)
    median_precision = median_precision / precision_scale
    prec_name = "xy_err_nm" if "xy_err_nm" in locs else None
    color_field = "depth" if projection.color_by_depth else settings.color_field
    cvalues = (locs[color_field] if color_field and color_field != "depth" and color_field in locs
               else None)
    ids = cvalues is not None and luts.is_ids(display.lut)
    if ids:
        # the GPU looks colours up on a range: each id's entry made a place
        # on one (`lut.as_ramp`), so it draws what the CPU draws -- worked
        # out only when the table is uploaded, not on every frame of a drag
        cvalues = partial(_id_places, cvalues, display.lut, display.ids_offset)
    key = _table_key(locs, prec_name, settings.weight_field, color_field,
                     _column_id(locs, color_field),
                     *(("ids", display.ids_offset) if ids else ()))
    engine.table(key, x, y, z, locs[prec_name] if prec_name else None,
                 locs[settings.weight_field] if settings.weight_field else None, cvalues)
    sel_key = (key, id(select), _slab_key(slab), budget)
    front, drange = _depth_front_and_range(projection, slab, locs, axes)
    if color_field == "depth":
        color_mode, color_range = 2, (settings.color_range or drange)
    elif cvalues is not None:
        color_mode = 1
        color_range = (0.0, float(luts.N - 1)) if ids else (
            settings.color_range or column_range(locs, color_field))
    else:
        color_mode, color_range = 0, (0.0, 1.0)
    ss = settings.sigma_settings
    floor = max(ss.min_sigma, ss.min_sigma_pixels * fov.pixelsize)
    cap = ss.max_factor * median_precision if median_precision > 0 else 1e30
    base = dict(fov=fov, matrix=projection.matrix, pivot=projection.pivot, focal=projection.focal,
                slab=slab, sigma_mode=settings.mode, sigma=settings.sigma, factor=ss.factor,
                floor=floor, cap=cap, use_weight=settings.weight_field is not None,
                depth_lambda=projection.depth_lambda, depth_front=front,
                color_mode=color_mode, color_range=color_range,
                # the radius is in nm, so it scales with the zoom (and is the
                # same on the coarser preview grid); 0 = the median precision
                radius=point_radius_nm(locs, select, prec_name, projection) / fov.pixelsize,
                alpha=projection.point_alpha)
    # a coded column is turned round to invert it, an intensity ramp is not
    lut = display.lut
    invert = luts.field_inversion(display.invert) if color_mode > 0 else bool(display.invert)
    if ids:
        invert = False                       # the ids table is not turned round
    idx = thinned(selection_rows(locs, select, slab, index), budget)
    if projection.engine == "points":
        if not preview and idx.size <= PREVIEW_POINTS:
            # Back to front, so the alpha reads right -- but not while the mouse
            # is down: the order depends on the angle, so a drag would re-sort
            # and re-upload every frame, which is why a small selection used to
            # rotate *slower* than a large one (8 fps at 1 M, 45 at 2 M).
            _, _, d = projection.apply(x[idx], y[idx], None if z is None else z[idx])
            idx = idx[np.argsort(d)]
            sel = engine.selection((sel_key, "sorted", projection.azimuth, projection.elevation,
                                    projection.roll), idx)
        else:
            sel = engine.selection(sel_key, idx)
        params = engine.params(n=sel[1], **base)
        return engine.render_points(key, sel, fov, params, lut, invert), None
    sel = engine.selection(sel_key, idx)
    colored = color_mode > 0
    whole = engine.render_planes(key, sel, fov, engine.params(n=sel[1], **base), lut, invert,
                                 colored)
    if projection.opacity > 0 and projection.slices >= 2:
        slices = max(2, projection.slices // (2 if preview else 1))
        edges = np.linspace(drange[0], drange[1], slices + 1)

        def render_slice(k: int):
            params = engine.params(n=sel[1], depth_clip=(edges[k], edges[k + 1]), **base)
            return engine.render_planes(key, sel, fov, params, lut, invert, colored)

        whole = composite_depth(whole, slices, render_slice, display, projection.opacity)
    return display.apply(whole, white_background=False), whole


# ---------------------------------------------------------------- tracks
_segments_cache: dict = {}


def _track_segments(locs: Localizations, select: np.ndarray, settings: RenderSettings):
    """`render.track_segments` over the filter's rows, memoised on the filter.

    Over the filter, not the slab: the slab only decides which segments are
    shown, and a track that leaves it and comes back must not be joined
    across the gap.  A rotation changes neither, so a drag sorts once."""
    from .render import track_segments
    key = _table_key(locs, id(select), settings.track_column)
    hit = _segments_cache.get(key)
    if hit is not None and hit[1] is select:
        return hit[0]
    found = track_segments(locs, settings, select)
    if len(_segments_cache) > 4:
        _segments_cache.clear()
    _segments_cache[key] = (found, select)    # the mask kept so its id is not reused
    return found


def render_tracks_3d(locs: Localizations, select: np.ndarray, projection: Projection,
                     slab: Optional[Slab], fov: FieldOfView, settings: RenderSettings,
                     display: DisplaySettings, preview: bool = False,
                     n_threads: int = 0, budget: Optional[int] = None
                     ) -> Tuple[np.ndarray, RenderedImage]:
    """A tracks layer turned in 3D: each track the line through its
    localizations in time order, as the 2D view draws it, with both ends of
    each segment projected.

    A segment is shown when both its ends are in the slab, so a track is cut
    where it leaves the box and resumes where it comes back.  Its weight and
    colour are the mean of its ends', as in 2D; *colour by depth* colours it
    by its depth and the attenuation dims it by it.  The width stays the
    layer's, in pixels of the picture (on the coarser grid of a drag too).
    The opacity's slices are not applied: a line hides nothing behind it.
    """
    from .render import render_segments
    a, b = _track_segments(locs, select, settings)
    x, y = settings.axes.coordinates(locs)
    z = settings.axes.depth(locs)

    def coords(rows):
        return x[rows], y[rows], None if z is None else z[rows]

    if slab is not None and a.size:
        keep = slab.mask(*coords(a)) & slab.mask(*coords(b))
        a, b = a[keep], b[keep]
    if budget is not None and a.size > budget:
        pick = thinned(np.arange(a.size), budget)
        a, b = a[pick], b[pick]
    xa, ya, da = projection.apply(*coords(a))
    xb, yb, db = projection.apply(*coords(b))
    depth = 0.5 * (np.asarray(da, np.float64) + np.asarray(db, np.float64))
    front, drange = _depth_front_and_range(projection, slab, locs, settings.axes)
    weights = None
    if settings.weight_field is not None and settings.weight_field in locs:
        w = np.asarray(locs[settings.weight_field], np.float64)
        weights = 0.5 * (w[a] + w[b])
    if projection.depth_lambda:
        fade = np.exp(-(front - depth) / projection.depth_lambda)
        weights = fade if weights is None else weights * fade
    colors = None
    if projection.color_by_depth:
        lo, hi = settings.color_range or drange
        colors = luts.colors(depth, display.lut, lo, hi, display.invert, display.ids_offset)
    elif settings.color_field and settings.color_field in locs:
        values = np.asarray(locs[settings.color_field], np.float64)
        lo, hi = settings.color_range or column_range(locs, settings.color_field)
        # an id is not averaged, as in 2D (`render.render_tracks`)
        mid = values[a] if luts.is_ids(display.lut) else 0.5 * (values[a] + values[b])
        colors = luts.colors(mid, display.lut, lo, hi, display.invert, display.ids_offset)
    # the width is in pixels of the full picture: a drag's grid is coarser
    width = settings.line_width * projection.zoom / fov.pixelsize
    rendered = render_segments(xa, ya, xb, yb, fov, width, weights, colors, n_threads)
    drawn = np.zeros(len(locs), bool)          # not union1d: 0.8 s at 1 M (docs/NOTES.md)
    drawn[a] = drawn[b] = True
    rendered.n_locs = int(drawn.sum())
    return display.apply(rendered, white_background=False), rendered


# ----------------------------------------------------------------- images
_imax_cache: dict = {}

# A volume's frame is ray-marched in numpy: about 10 ms per million samples
# (`scipy.ndimage.map_coordinates`, linear).  The samples per ray follow the
# voxels -- two per voxel along the ray -- up to these totals for the frame,
# so a final frame stays near a second and a drag frame near a tenth.
VOLUME_SAMPLES = 30_000_000
PREVIEW_VOLUME_SAMPLES = 3_000_000


def _plane_imax(plane: np.ndarray, display: DisplaySettings) -> Optional[float]:
    """The brightness an image's plane is shown at, from the whole plane.

    From the plane and not from what the screen shows of it, which changes
    with every turn: seen at a slant the plane covers less of the picture,
    and a contrast taken from the picture would brighten it as it turned
    edge on.  A z-stack is handed its projection, so that every plane and
    the volume are shown on one scale."""
    if display.imax is not None:
        return display.imax
    if display.absolute:
        return display.maximum        # an image's values do not count over an area
    key = (id(plane), display.contrast)
    hit = _imax_cache.get(key)
    if hit is not None and hit[1] is plane:
        return hit[0]
    _, imax = normalize(np.asarray(plane, np.float32), None, display.contrast)
    if len(_imax_cache) > 8:
        _imax_cache.clear()
    _imax_cache[key] = (imax, plane)          # the plane kept so its id is not reused
    return imax


def image_plane_points(projection: Projection, fov: FieldOfView, z: float
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each pixel of ``fov`` looks at the plane ``z`` = const: the data
    ``(x, y)`` it sees there, and whether it sees it at all.

    A pixel at view ``(U, V)`` looks along the depth axis.  Orthographic,
    its point is ``pivot + R^T (U, V, d)`` for the depth ``d`` that puts it
    on the plane; in perspective the view coordinates are ``(U, V) t`` with
    ``t = 1 - d / f`` (`Projection.apply`), and the plane fixes ``t``.  A
    plane seen edge on, or one behind the eye, is seen by no pixel.
    """
    R = projection.matrix
    U = (fov.x0 + (np.arange(fov.nx) + 0.5) * fov.pixelsize)[None, :]
    V = (fov.y0 + (np.arange(fov.ny) + 0.5) * fov.pixelsize)[:, None]
    k = float(z) - float(projection.pivot[2])
    a = R[0, 2] * U + R[1, 2] * V            # data z of view (U, V, 0), from the pivot
    c = R[2, 2]
    shape = (fov.ny, fov.nx)
    with np.errstate(divide="ignore", invalid="ignore"):
        if projection.focal:
            f = float(projection.focal)
            # (a t + c d = k with d = f (1 - t)):  t (a - c f) = k - c f
            t = np.broadcast_to((k - c * f) / (a - c * f), shape)
            ok = np.isfinite(t) & (t > 0.05)
            d = f * (1.0 - t)
            xv, yv = U * t, V * t
        else:
            if abs(c) < 1e-9:
                return np.zeros(shape), np.zeros(shape), np.zeros(shape, bool)
            d = (k - a) / c
            ok = np.ones(shape, bool)
            xv, yv = np.broadcast_to(U, shape), np.broadcast_to(V, shape)
    x = projection.pivot[0] + R[0, 0] * xv + R[1, 0] * yv + R[2, 0] * d
    y = projection.pivot[1] + R[0, 1] * xv + R[1, 1] * yv + R[2, 1] * d
    return np.where(ok, x, 0.0), np.where(ok, y, 0.0), ok


def render_image_3d(image, frame: int, display: DisplaySettings, projection: Projection,
                    slab: Optional[Slab], fov: FieldOfView,
                    plane: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, RenderedImage]:
    """An image layer in the 3D view as a plane: laid flat at the height of
    the centre of rotation (the pivot, which the view turns about and zooms
    to), and seen through the projection like the localizations around it.

    A z-stack shows the plane that is at that height, and nothing once the
    pivot is above or below the stack; any other image shows ``plane`` (what
    the layer shows in 2D, `LayerSnapshot.shown_plane`), or its plane
    ``frame``.  Only what is inside the slab is drawn, and it is added to the
    sum like any other layer.
    """
    z = float(projection.pivot[2])
    scale = None
    if image.is_zstack:
        index = image.index_at_z(z)
        plane = None if index is None else image.plane_at(index)
        scale = image.projection("max")
    elif plane is None:
        plane = image.plane_at(frame)
    weight = np.zeros((fov.ny, fov.nx), np.float32)
    if plane is not None:
        x, y, ok = image_plane_points(projection, fov, z)
        if slab is not None:
            ok &= slab.mask(x, y, np.full(x.shape, z))
        if ok.any():
            weight[ok] = image.values_at(x[ok], y[ok], plane=plane)
    rendered = RenderedImage(fov, weight, None, n_locs=0)
    reference = scale if scale is not None else plane
    shown = display if reference is None else replace(display, imax=_plane_imax(reference, display))
    return shown.apply(rendered, white_background=False), rendered


def _volume_box(image) -> np.ndarray:
    """The 8 corners of what a z-stack covers, (8, 3)."""
    x0, y0, x1, y1 = image.bounds
    z0, z1 = image.z_range()
    return np.array([[a, b, c] for a in (x0, x1) for b in (y0, y1) for c in (z0, z1)])


def render_volume_3d(image, display: DisplaySettings, projection: Projection,
                     slab: Optional[Slab], fov: FieldOfView, mode: str = "max",
                     preview: bool = False) -> Tuple[np.ndarray, RenderedImage]:
    """A z-stack seen through the projection as a volume: each screen pixel
    looks along its ray through the stack, inside the slab.

    ``mode`` "max" keeps the brightest value on the ray -- a maximum-intensity
    projection (MIP) from the view's direction, which from the top is the
    stack's own MIP.  "volume" adds the values up from the back to the front,
    each step hiding what is behind it by the 3D view's *opacity* times its
    brightness on the stack's scale (`composite_depth`'s rule, per voxel):
    at opacity 0 it is the sum along the ray, at 1 the near beads hide the far.
    The sum is of what stands above the stack's median, its background:
    a camera's offset and background otherwise add up along every ray into
    a fog, brightest where a ray crosses the most of the box.

    The ray is sampled about twice per voxel (the smaller of the pixel and
    the z step) between where it meets the stack's box and the slab, up to
    `VOLUME_SAMPLES` for the frame (`PREVIEW_VOLUME_SAMPLES` while dragging),
    and the voxels are interpolated linearly; outside the stack is zero.
    """
    from scipy.ndimage import map_coordinates
    volume = image.volume()
    weight = np.zeros((fov.ny, fov.nx), np.float32)
    mip = image.projection("max")
    imax = _plane_imax(mip, display) or 1.0
    floor = 0.0
    if mode == "volume":
        floor = image.background()
        imax = max(imax - floor, 1e-12)

    def finish(w):
        rendered = RenderedImage(fov, w, None, n_locs=0)
        shown = replace(display, imax=imax) if mode == "max" else display
        return shown.apply(rendered, white_background=False), rendered

    # the depths the stack (and the slab) occupy along the line of sight
    corners = _volume_box(image)
    _, _, d = projection.apply(corners[:, 0], corners[:, 1], corners[:, 2])
    d_lo, d_hi = float(d.min()), float(d.max())
    if slab is not None:
        c = slab.corners()
        _, _, ds = projection.apply(c[:, 0], c[:, 1], c[:, 2])
        d_lo, d_hi = max(d_lo, float(ds.min())), min(d_hi, float(ds.max()))
    if projection.focal:
        d_hi = min(d_hi, 0.95 * float(projection.focal))     # not behind the eye
    if d_hi <= d_lo:
        return finish(weight)
    voxel = min(abs(image.z_step_nm), *image.pixelsize_xy)
    n_pixels = fov.nx * fov.ny
    budget = PREVIEW_VOLUME_SAMPLES if preview else VOLUME_SAMPLES
    n = int(np.clip(np.ceil(2.0 * (d_hi - d_lo) / voxel) + 1, 2, max(2, budget // n_pixels)))
    depths = np.linspace(d_lo, d_hi, n)                       # from the back
    step = (d_hi - d_lo) / (n - 1)
    R, pivot = projection.matrix, projection.pivot
    U = (fov.x0 + (np.arange(fov.nx) + 0.5) * fov.pixelsize)[None, :]
    V = (fov.y0 + (np.arange(fov.ny) + 0.5) * fov.pixelsize)[:, None]
    # data = pivot + R^T (U t, V t, d): the screen's part, times t in perspective
    sx, sy, sz = (R[0, i] * U + R[1, i] * V for i in range(3))
    back = np.linalg.inv(image.grid)
    opacity = float(np.clip(projection.opacity, 0.0, 1.0))
    per_voxel = step / voxel                  # how much of a voxel one sample is
    for depth in depths:
        t = 1.0 - depth / projection.focal if projection.focal else 1.0
        x = pivot[0] + t * sx + R[2, 0] * depth
        y = pivot[1] + t * sy + R[2, 1] * depth
        z = pivot[2] + t * sz + R[2, 2] * depth
        x, y, z = np.broadcast_arrays(x, y, z)
        # the voxel indices, linear: pixel j covers [j, j + 1) of the grid
        u = back[0, 0] * x + back[0, 1] * y + back[0, 2] - 0.5
        v = back[1, 0] * x + back[1, 1] * y + back[1, 2] - 0.5
        w = (z - image.z0_nm) / image.z_step_nm
        values = map_coordinates(volume, [w.ravel(), v.ravel(), u.ravel()], order=1,
                                 mode="constant", cval=0.0, prefilter=False
                                 ).reshape(weight.shape).astype(np.float32)
        if slab is not None:
            values *= slab.mask(x, y, z)
        if mode == "max":
            np.maximum(weight, values, out=weight)
            continue
        values = np.maximum(values - np.float32(floor), 0.0)
        if opacity > 0:
            cover = 1.0 - (1.0 - opacity * np.clip(values / imax, 0.0, 1.0)) ** per_voxel
            weight *= (1.0 - cover).astype(np.float32)
        weight += values * np.float32(per_voxel)
    return finish(weight)


def render_any_3d(layer: LayerSnapshot, projection: Projection, slab: Optional[Slab],
                  fov: FieldOfView, preview: bool = False, index=None,
                  budget: Optional[int] = None) -> Tuple[np.ndarray, RenderedImage]:
    """One layer on the CPU, whatever it is: an image as a plane or a z-stack
    as a volume, tracks as lines, localizations by engine A.  The export
    draws every layer this way."""
    if layer.is_image:
        image = layer.image_data
        if image.is_zstack and layer.image_3d in ("max", "volume"):
            return render_volume_3d(image, layer.display, projection, slab, fov,
                                    layer.image_3d, preview)
        return render_image_3d(image, layer.frame, layer.display, projection, slab, fov,
                               plane=None if image.is_zstack else layer.shown_plane())
    if layer.settings.mode == "tracks":
        return render_tracks_3d(layer.locs, layer.mask, projection, slab, fov,
                                layer.settings, layer.display, preview,
                                n_threads=layer.n_threads, budget=budget)
    return render_layer_3d(layer.locs, layer.mask, projection, slab, fov, layer.settings,
                           layer.display, preview, n_threads=layer.n_threads,
                           index=index, budget=budget)


def snapshot_3d(layers) -> Tuple[LayerSnapshot, ...]:
    """Session layers as `render_3d` takes them, frozen on the calling thread.

    `snapshot_layers`, after giving each shown table its `table_token`, so
    that the snapshots of one table share the caches and the GPU buffers.
    """
    for layer in layers:
        if layer.visible and not layer.is_image:
            table_token(layer.state.locs)       # tracks' segments are cached on it too
    return snapshot_layers(layers)


def render_3d(layers, projection: Projection, slab: Optional[Slab], fov: FieldOfView,
              preview: bool = False, engine=None,
              budget: Optional[PreviewBudget] = None) -> np.ndarray:
    """Every visible layer, added up: RGB in [0, 1].  Localizations go through
    the engine; tracks (`render_tracks_3d`) and image layers
    (`render_image_3d`) are drawn on the CPU whatever it is.

    ``layers`` are `LayerSnapshot`s (`snapshot_3d`), which is what a render
    thread is handed; session layers are snapshotted here first, for a
    script or a synchronous render on the thread that owns them.
    ``engine`` is a `smappy.gpu.GPUEngine` for ``projection.engine`` "gpu",
    "points", "spheres" or "auto" (`engine_for`); None means the CPU.

    ``budget`` bounds a *preview* frame and is timed by it, so a drag settles
    at `TARGET_FPS` on whatever machine it is running on; None draws every row
    the slab holds.  A final frame is never budgeted -- the image you measure
    or export is the whole table, and only the drag is a sample.
    """
    if not all(isinstance(layer, LayerSnapshot) for layer in layers):
        layers = snapshot_3d(layers)
    shown = [layer for layer in layers if draws_points(layer)]
    others = [layer for layer in layers if layer.visible and not draws_points(layer)
              and (layer.is_image or layer.settings is not None)]
    if engine is not None and projection.engine == "auto":
        projection = replace(projection, engine=engine_for(projection, shown, slab))
    rgb = np.zeros((fov.ny, fov.nx, 3), np.float32)
    limit = budget.points(fov) if (preview and budget is not None) else None
    started, drawn = time.perf_counter(), 0
    # A final frame is timed too, though it is never thinned: it gives the first
    # drag a rate to start from instead of the visible cap, which on a whole
    # field is one slow frame.  Its grid is PREVIEW_SCALE times finer, so the
    # rate it reports is pessimistic -- the safe direction to be wrong in.
    if engine is not None and projection.engine == "spheres":
        draws, shade_params = [], None
        for layer in shown:
            draw, shade_params = sphere_draw(engine, layer.locs, layer.mask, projection, slab,
                                             fov, layer.settings, layer.display,
                                             index=layer.index)  # opaque: no budget
            draws.append(draw)
        if draws:
            rgb = engine.render_spheres(draws, fov, shade_params)
    for layer in shown:
        # None on custom axes: the index is in the table's own coordinates
        index = layer.index
        # memoised, so this is the count the engines are about to work on
        drawn += min(selection_rows(layer.locs, layer.mask, slab, index).size,
                     limit if limit is not None else np.iinfo(np.int64).max)
        if engine is not None and projection.engine == "spheres":
            image = 0.0
        elif engine is not None and projection.engine in ("gpu", "points"):
            image, _ = render_layer_gpu(engine, layer.locs, layer.mask, projection, slab,
                                        fov, layer.settings, layer.display,
                                        layer.median_precision, preview, index=index,
                                        budget=limit)
        else:
            image, _ = render_layer_3d(layer.locs, layer.mask, projection, slab, fov,
                                       layer.settings, layer.display, preview,
                                       n_threads=layer.n_threads, index=index, budget=limit)
        rgb += image
    for layer in others:
        if not layer.is_image:
            drawn += min(_track_segments(layer.locs, layer.mask, layer.settings)[0].size,
                         limit if limit is not None else np.iinfo(np.int64).max)
        image, _ = render_any_3d(layer, projection, slab, fov, preview, budget=limit)
        rgb += image
    rgb = np.clip(rgb, 0, 1)
    if any(layer.display.white_background for layer in shown + others):
        from .lut import on_white       # once, to the sum, as the 2D view does
        rgb = on_white(rgb)
    if budget is not None:
        budget.record(drawn, time.perf_counter() - started)
    return rgb


def upscale(rgb: np.ndarray, scale: int, ny: int, nx: int) -> np.ndarray:
    """A preview rendered ``scale`` times coarser, blown up to the canvas."""
    if scale == 1:
        return rgb
    big = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    out = np.zeros((ny, nx, 3), np.float32)
    h, w = min(ny, big.shape[0]), min(nx, big.shape[1])
    out[:h, :w] = big[:h, :w]
    return out
