"""Analysis ROIs: their geometry, their history and what was measured in them.

All geometry is in nm.  The data an ROI sees is the session's: one source per
loaded file, the filters and grouping of a layer, so what an ROI sees is what
the image shows, and selection always uses the same filter as rendering,
never the visible field of view.  The project's state travels in the
localization file's metadata, so ROIs and their results are saved with
*File > Save* and come back with the file.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np

from ..group import GROUP_COLUMNS, GroupSettings
from ..layer_state import Tables, ViewState
from ..locs import Localizations
from ..region_table import RegionTable
from ..regions import SITE_X, SITE_Y, Region, SiteFrame
from ..render import RenderAxes


def json_text(value):
    def default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Cannot save {type(obj).__name__}")
    return json.dumps(value, default=default, sort_keys=True)


def digest(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("A position must contain two finite coordinates in nm")
    return p.tolist()


def polygon_vertices(value):
    v = np.asarray(value, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("A polygon needs at least three finite xy vertices")
    # Use local coordinates to avoid cancellation far from the file origin.
    w = v - v[0]
    area = np.sum(w[:, 0] * np.roll(w[:, 1], -1) -
                  w[:, 1] * np.roll(w[:, 0], -1))
    if abs(area) < 1e-10:
        raise ValueError("A polygon must enclose nonzero area")
    return v.tolist()


def ellipse_shape(value) -> dict:
    """``{"center": [x, y], "axes": [a, b], "tilt": degrees}`` as floats,
    or a ValueError: finite, both semi-axes positive."""
    try:
        center = [float(v) for v in value["center"]]
        axes = [abs(float(v)) for v in value["axes"]]
        tilt = float(value.get("tilt", 0.0))
    except (KeyError, TypeError, ValueError):
        raise ValueError("an ellipse is a center, two semi-axes and a tilt, "
                         f"not {value!r}") from None
    if len(center) != 2 or len(axes) != 2 or not np.isfinite(center + axes + [tilt]).all() \
            or min(axes) <= 0:
        raise ValueError("an ellipse needs a finite centre and two positive semi-axes")
    return {"center": center, "axes": axes, "tilt": tilt}


def rows_in(locs, index, region, keep=None):
    """The rows of ``locs`` inside ``region``, sorted, through its spatial
    index: only the rows in the region's bounding box are tested.  ``keep``,
    over the whole table, narrows them first (a file of several)."""
    x0, y0, x1, y1 = region.bounds
    candidates = index.query(x0, x1, y0, y1)
    if keep is not None:
        candidates = candidates[keep[candidates]]
    x = np.asarray(locs["x_nm"][candidates], dtype=float)
    y = np.asarray(locs["y_nm"][candidates], dtype=float)
    return np.sort(candidates[region.mask(x, y)])


def changes_table(step) -> bool:
    """Does this step hand back a new table (`Plugin.changes_locs_for`)?  In
    a region's run its table is what the steps after it measure."""
    try:
        return bool(step.plugin.changes_locs_for(step.settings))
    except Exception:
        return bool(getattr(step.plugin, "changes_locs", False))


def run_changes(run) -> set:
    """The labels of the steps of a logged run that changed the region's
    table -- what the steps after them measured, and so part of their rows'
    signatures (`ROIProject.step_signature`).  A run logs them
    (``changes_table``); for one logged before it did, the plugins are asked,
    and one that is not installed counts as changing nothing."""
    if "changes_table" in run:
        return set(run.get("changes_table") or ())
    from .. import plugins
    out = set()
    for record in run.get("pipeline") or []:
        if not isinstance(record, dict):
            continue
        try:
            cls = plugins.get(str(record.get("plugin") or ""))
            settings = plugins.settings_from(cls.Settings, record.get("parameters") or {})
            if cls().changes_locs_for(settings):
                out.add(record.get("label"))
        except Exception:  # noqa: BLE001, S110 -- not installed: changes nothing
            pass
    return out


def signed(inputs, identity, before=()) -> str:
    """A step's signature (`ROIProject.step_signature`) from its identity."""
    if not before:
        return digest({"inputs": inputs, "step": identity})
    return digest({"inputs": inputs, "step": identity, "after": list(before)})


def record_identity(record) -> Dict[str, Any]:
    """A logged step's identity (`pipeline.Step.identity`): its record
    without its label."""
    return {k: v for k, v in (record or {}).items() if k != "label"}


#: the name the per-region steps' chain panel runs its block under
#: (`gui.region_steps.PATH`): a run of it is the project's own, not a chain's
OWN_STEPS = "Per-region steps"
#: what results of the project's own steps that are no longer among them are
#: shown as, and those of a run that said nothing about who ran it
EARLIER_STEPS = "earlier per-region steps"
SCRIPT = "a script"


def run_name(run) -> str:
    """What the Regions tab calls the results a logged run left: the chain
    that ran it (``"NPC Analysis / each pore"`` -> *NPC Analysis*), the
    block's title for a block run outside a chain or logged before chains
    were named (``"block each pore"``), the project's earlier steps, or *a
    script*."""
    mark = str(run.get("chain") or "")
    if not mark:
        return EARLIER_STEPS if run.get("scope") == "site" else SCRIPT
    if mark.startswith("block "):
        return mark[len("block "):]
    name = mark.split(" / ", 1)[0]
    return EARLIER_STEPS if name == OWN_STEPS else name


@dataclass
class RunGroup:
    """The results on the ROIs that one chain (or script) made and the
    project's own steps did not: shown as a group of its own in the Regions
    tab (`ROIProject.groups`, docs/region-runs-plan.md)."""
    name: str
    labels: List[str]          # its steps that left results, in run order
    rois: List[str]            # the ROIs it left results on
    runs: List[dict]           # the logged runs that made them, newest first

    @property
    def mark(self) -> str:
        """What a run of it is logged under, so its results stay its own."""
        return str(self.runs[0].get("chain") or "") if self.runs else ""


@dataclass
class Browse:
    """Steps to draw or measure the ROI being looked at with: the project's
    own (``name`` empty), or a group's as its run ran them (`browse_steps`).
    ``labels`` are those whose figures are drawn; ``owned`` those whose
    results are the group's, the only ones a measurement of it stores."""
    name: str
    steps: list
    labels: List[str]
    owned: List[str]
    mark: str = ""

    def key(self, label: str) -> str:
        """A step's tab in the ROI results window: its label, and the
        group's name after it for a group's."""
        return f"{label} · {self.name}" if self.name else label


#: shapes a run may draw over its region, and how many points in all: a
#: picture to look at, so a few thousand are plenty.  A plugin outside the
#: package asks ``"polygon" in OVERLAY_KINDS`` before sending one (LocMoFit
#: does), so the name stays and a kind is only ever added.
OVERLAY_KINDS = ("line", "points", "circle", "polygon")
MAX_OVERLAY_POINTS = 5000


def overlay_shapes(shapes) -> List[Dict[str, Any]]:
    """`Result.overlays` checked and made plain: each a known kind with
    finite ``points`` (``(n, 2)``, nm), a circle a positive ``radius``, a
    polygon at least three corners, an optional ``label``.  A wrong one is
    refused, naming what is wrong, as a value that is not a number is: an
    overlay is a promise of a picture.

    A polygon is closed by the drawing, so a last corner repeating the
    first is dropped: stored either way, the same polygon is the same
    entry."""
    out, total = [], 0
    for k, shape in enumerate(shapes):
        kind = shape.get("kind") if isinstance(shape, dict) else None
        if kind not in OVERLAY_KINDS:
            raise ValueError(f"overlay {k} is {kind!r}: one of {', '.join(OVERLAY_KINDS)}")
        p = np.asarray(shape.get("points", []), dtype=float).reshape(-1, 2)
        if not len(p) or not np.isfinite(p).all():
            raise ValueError(f"overlay {k} ({kind}) needs finite points, [[x, y], ...] in nm")
        if kind == "polygon":
            if len(p) > 1 and (p[-1] == p[0]).all():
                p = p[:-1]
            if len(p) < 3:
                raise ValueError(f"overlay {k} (polygon) needs at least 3 corners, "
                                 f"has {len(p)}")
        plain: Dict[str, Any] = {"kind": kind, "points": p.tolist()}
        if kind == "circle":
            r = float(shape.get("radius", 0) or 0)
            if not np.isfinite(r) or r <= 0:
                raise ValueError(f"overlay {k} (circle) needs a positive radius")
            plain["radius"] = r
        if shape.get("label"):
            plain["label"] = str(shape["label"])
        total += len(p)
        out.append(plain)
    if total > MAX_OVERLAY_POINTS:
        raise ValueError(f"the overlays have {total} points; at most "
                         f"{MAX_OVERLAY_POINTS}: they are a picture over the ROI")
    return out


def proposal_values(proposals) -> Dict[str, Any]:
    """`Result.proposals` checked and made plain, each by what its key says
    it is: ``angle`` a finite number of degrees (kept between -180 and
    180), ``centre`` a point, ``range:<attribute>`` a range, ``line:<name>``
    two points, ``keyword:<list>`` a word.  A key of anything else, or a
    value that is not what its key says, is refused, naming it."""
    out: Dict[str, Any] = {}
    for key, value in (proposals or {}).items():
        key = str(key)
        kind, _, name = key.partition(":")
        try:
            if key == "angle":
                out[key] = normal_angle(value)
            elif key == "centre":
                out[key] = [float(v) for v in point(value)]
            elif kind == "range" and name:
                bounds = value_range(value, f"{name} range")
                if bounds is None:
                    raise ValueError("a range proposed is no range: both ends open")
                out[key] = bounds
            elif kind == "line" and name:
                out[key] = line_points(value)
            elif kind == "keyword" and name and value:
                out[key] = str(value)
            else:
                raise ValueError("not a property: angle, centre, range:<attribute>, "
                                 "line:<name> or keyword:<list>")
        except (TypeError, ValueError) as error:
            raise ValueError(f"proposal {key!r}: {error}") from None
    return out


def region_entry(result, plugin=None, keep: bool = False) -> Dict:
    """What one run in one region stores: its `Result.values`, a number
    each, and its `Result.arrays`.

    A value that is not a number (or a string, a flag, None) is refused
    rather than stored: the values are the region table's columns, and a
    list in a column is a table nobody can histogram.  An array belongs in
    `arrays`, kept here as JSON lists beside the values; `RegionTable`
    writes them to the file end to end.

    With ``keep``, what ``plugin.keep(result)`` returns -- the data its
    figure is drawn from -- goes with the row as ``kept``, so the figure can
    come back (`Plugin.restore`) without measuring again.
    """
    values = {}
    for name, value in (result.values or {}).items():
        if isinstance(value, np.generic):
            value = value.item()
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise TypeError(f"value {name!r} is a {type(value).__name__}, not a "
                            "number: put it in Result.arrays")
        values[name] = value
    entry = {"values": values}
    overlays = overlay_shapes(getattr(result, "overlays", None) or [])
    if overlays:
        entry["overlays"] = overlays
    proposals = proposal_values(getattr(result, "proposals", None) or {})
    if proposals:
        entry["proposals"] = proposals
    if result.arrays:
        entry["arrays"] = {name: np.asarray(a).tolist()
                           for name, a in result.arrays.items()}
    if keep and plugin is not None:
        try:
            kept = plugin.keep(result)
        except Exception:
            kept = None             # the numbers stand; only the replot is lost
        if kept:
            entry["kept"] = kept
    return json.loads(json_text(entry))


@dataclass
class ROI:
    file_id: str
    center: list
    id: str = field(default_factory=lambda: uuid4().hex)
    # what the user sees and a column carries (`roi_id`): given once, from the
    # project's counter, and never reused, so removing ROI 3 leaves ROI 5 as
    # 5 -- in the list, on the localizations and in the results alike.  The
    # uuid stays the key the results are stored under.
    number: int = 0
    polygon: Optional[list] = None
    # an ellipse drawn round the structure, ``{"center": [x, y], "axes":
    # [a, b], "tilt": degrees}`` in absolute nm (`Region.ellipse`): the ROI's
    # own shape, as a polygon is, never turned by `angle`.  Replaced, never
    # edited in place.  At most one of the two
    ellipse: Optional[dict] = None
    # named lines, ``{name: [[x0, y0], [x1, y1]]}`` in absolute nm, start
    # then end: an orientation or a distance drawn by hand (SMAP's ``line1``
    # and ``line2``, with names).  Replaced, never edited in place, as
    # `annotations` is
    lines: dict = field(default_factory=dict)
    # the structure's orientation in degrees, ``atan2(dy, dx)`` as a line's
    # (`line_angle_length`), 0 until set: the ROI's own frame (`SiteFrame`),
    # which every measurement in it gets (`SITE_X`), whether or not the
    # project shows it turned (`ROIProject.rotate`).  SMAP's ``rotationpos``
    # line
    angle: float = 0.0
    # who set which of its properties, ``{property: who}``: "hand" in the ROI
    # manager, or the method that measured it (a segmenter, *Write results* (to the ROIs)),
    # so a method run again can leave what was corrected by hand alone --
    # "angle" now; frame and z ranges, lines and keywords set from results
    # later.  A property not in it was never set.  Replaced, never edited
    # in place (`copy_rois`): use `source` and `set_source`
    set_by: dict = field(default_factory=dict)
    use: bool = True
    comment: str = ""
    origin: dict = field(default_factory=lambda: {"method": "manual"})
    # what the user said of it, ``{list: keyword}`` from the project's
    # `ROIProject.annotation_lists`; replaced, never edited in place (see
    # `copy_rois`), and no part of what is measured, so not of a signature
    annotations: dict = field(default_factory=dict)
    # Membership besides the shape (`docs/regions.md`).  ``ids``,
    # ``{column: id}``, keeps only the rows with that id -- a track, a
    # cluster; with ``spatial`` off the shape takes no part and the id alone
    # decides, since a shape drawn round one track also takes in every track
    # that crosses it.  ``ranges``, ``{attribute: [low, high]}``, inclusive,
    # either end None for open, an attribute not in it all of it: the part
    # of the ROI that is measured -- frames and z most often, any attribute
    # of the table (``time_s`` for MINFLUX, ``sigma_nm``) as well.  Replaced,
    # never edited in place (`copy_rois`)
    ids: dict = field(default_factory=dict)
    spatial: bool = True
    ranges: dict = field(default_factory=dict)

    # the two ranges most ROIs have, by the names they had before any
    # attribute could have one: ``roi.frames`` is ``roi.ranges["frame"]``
    @property
    def frames(self) -> Optional[list]:
        return self.ranges.get(FRAME_RANGE)

    @frames.setter
    def frames(self, bounds) -> None:
        self.set_range(FRAME_RANGE, bounds)

    @property
    def z(self) -> Optional[list]:
        return self.ranges.get(Z_RANGE)

    @z.setter
    def z(self, bounds) -> None:
        self.set_range(Z_RANGE, bounds)

    def set_range(self, column: str, bounds) -> None:
        """One attribute's range, ``[low, high]``; None removes it (all of
        it).  A new dict, so that a copy an undo keeps is not changed."""
        bounds = value_range(bounds, f"{column} range")
        others = {k: v for k, v in self.ranges.items() if k != column}
        self.ranges = {**others, column: bounds} if bounds is not None else others

    @property
    def narrowed(self) -> bool:
        """Is anything but the shape part of its membership?"""
        return bool(self.ids) or not self.spatial or bool(self.ranges)

    def region(self, shape: str, size_nm: float, angle: float = 0.0) -> Region:
        """This ROI's shape: its own polygon, or the project's ``shape`` of
        ``size_nm`` around its centre -- which the ROI does not know, since
        changing it is one edit for every ROI of the project.  So the shape
        is worked out when asked for rather than held.  ``angle`` turns a
        square with the structure (`Region.site`): the project's to say,
        since only a project that rotates its ROIs turns it."""
        return Region.site(self.center, shape, size_nm, self.polygon, angle, self.ellipse)

    def source(self, prop: str) -> str:
        """Who set ``prop`` (`set_by`): "hand", a method's name, or "" for
        never set."""
        return str((self.set_by or {}).get(prop, ""))

    def set_source(self, prop: str, who: str) -> None:
        """Note who set ``prop``; "" forgets it.  A new dict, so that a copy
        an undo keeps is not changed with it."""
        others = {k: v for k, v in (self.set_by or {}).items() if k != prop}
        self.set_by = {**others, prop: str(who)} if who else others

    @classmethod
    def from_dict(cls, saved: dict) -> "ROI":
        """An ROI as a file kept it.  Files from before the review flag went
        carry ``reviewed``: it was never shown in the GUI, where every ROI
        counted as reviewed, so it is dropped and ``use`` alone decides.
        Files from before the named lines carry one ``direction``: it is the
        line called ``direction``.  Files from before the angle take it from
        that line, which was the orientation the ROI was drawn with; the line
        stays, as any other."""
        names = {f.name for f in fields(cls)}
        roi = cls(**{k: v for k, v in saved.items() if k in names})
        point(roi.center)
        if roi.polygon is not None:
            polygon_vertices(roi.polygon)
        if roi.ellipse is not None:
            roi.ellipse = ellipse_shape(roi.ellipse)
        lines = {str(k): line_points(v) for k, v in (roi.lines or {}).items()}
        if saved.get("direction") is not None and DIRECTION not in lines:
            lines[DIRECTION] = line_points(saved["direction"])
        roi.lines = lines
        if "angle" in saved:
            roi.angle = normal_angle(saved["angle"])
        elif DIRECTION in lines:
            roi.angle = normal_angle(line_angle_length(lines[DIRECTION])[0])
        # an angle from before its origin was kept was set by hand: here, or
        # as SMAP's rotation line -- never to be overwritten by a method
        roi.set_by = {str(k): str(v) for k, v in (roi.set_by or {}).items() if v}
        if roi.angle and "angle" not in roi.set_by:
            roi.set_source("angle", "hand")
        roi.ids = id_values(roi.ids)
        # files from before any attribute could have a range carry two
        ranges = {str(k): v for k, v in (roi.ranges or {}).items()}
        if saved.get("frames") is not None:
            ranges.setdefault(FRAME_RANGE, saved["frames"])
        if saved.get("z") is not None:
            ranges.setdefault(Z_RANGE, saved["z"])
        roi.ranges = {}
        for column, bounds in ranges.items():
            roi.set_range(column, bounds)
        if not roi.spatial and not roi.ids:
            raise ValueError("an ROI that is not a shape needs an id")
        return roi


def id_values(ids) -> dict:
    """``{column: id}`` with whole-number ids, or a ValueError."""
    out = {}
    for column, value in (ids or {}).items():
        v = float(value)
        if not np.isfinite(v) or v != int(v):
            raise ValueError(f"an id is a whole number: {column} = {value!r}")
        out[str(column)] = int(v)
    return out


def value_range(bounds, name: str = "range") -> Optional[list]:
    """``[low, high]`` as floats, either None for an open end; None when
    both are open (all of it), or a ValueError."""
    if bounds is None:
        return None
    if len(bounds) != 2:
        raise ValueError(f"a {name} is two values, low and high: {bounds!r}")
    out = [None if b is None else float(b) for b in bounds]
    if any(b is not None and not np.isfinite(b) for b in out):
        raise ValueError(f"a {name}'s ends are finite numbers or open: {bounds!r}")
    if out[0] is not None and out[1] is not None and out[0] > out[1]:
        raise ValueError(f"a {name} runs from low to high: {bounds!r}")
    return None if out == [None, None] else out


def narrow(roi: "ROI", locs, rows: np.ndarray) -> np.ndarray:
    """The rows among ``rows`` of ``locs`` that the ROI's ids, frame range
    and z range keep.  A table without the id column has none of the ROI's
    rows; one without ``frame`` or ``z_nm`` has nothing to cut, so the range
    is not applied (a z range on 2D data)."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows) or not roi.narrowed:
        return rows
    keep = np.ones(len(rows), dtype=bool)
    for column, value in roi.ids.items():
        if column not in locs:
            return rows[:0]
        keep &= np.asarray(locs[column])[rows] == value
    for column, bounds in roi.ranges.items():
        if bounds is None or column not in locs:
            continue
        v = np.asarray(locs[column])[rows]
        if bounds[0] is not None:
            keep &= v >= bounds[0]
        if bounds[1] is not None:
            keep &= v <= bounds[1]
    return rows[keep]


class IdLookup:
    """The rows of each value of an id column, by one sort kept while the
    column is the same array: an ROI of a track finds its rows without a
    pass over the table, which over 10^4 track ROIs is the difference
    between a list that scrolls and one that does not."""

    def __init__(self, values):
        self.values = values          # held, so the identity it is keyed on stays
        v = np.asarray(values)
        self.order = np.argsort(v, kind="stable")
        self.sorted = v[self.order]

    def rows(self, wanted) -> np.ndarray:
        """The rows holding any of ``wanted``, sorted."""
        wanted = np.atleast_1d(np.asarray(wanted))
        lo = np.searchsorted(self.sorted, wanted, side="left")
        hi = np.searchsorted(self.sorted, wanted, side="right")
        n = hi - lo
        total = int(n.sum())
        if not total:
            return np.zeros(0, dtype=np.int64)
        # every [lo, hi) run end to end, without a loop over the runs
        starts = np.repeat(lo - np.concatenate(([0], np.cumsum(n)[:-1])), n)
        return np.sort(self.order[starts + np.arange(total)])


# Past this nobody is walking back through a list of edits.
MAX_ROI_STEPS = 20


@dataclass
class ROIStep:
    """One edit of the ROIs, and the ROIs as they were before it."""
    label: str
    rois: Dict[str, "ROI"]


# the attributes of the two ranges every project starts with (`ROI.ranges`)
FRAME_RANGE, Z_RANGE = "frame", "z_nm"
DEFAULT_RANGES = [FRAME_RANGE, Z_RANGE]


def range_kind(column: str) -> str:
    """How a range's attribute is drawn: ``"bars"``, the localizations
    counted over it, for a time or an id, where each value has many; or
    ``"dots"``, the attribute against the position, for a measured quantity
    such as z or sigma, where a band is set by looking at where the points
    lie."""
    name = str(column).lower()
    if name in ("frame", "time", "time_s", "tim", "tid", "id") or name.endswith("_id") \
            or name.startswith("time"):
        return "bars"
    return "dots"


# The line a new project offers.  Before an ROI had an angle it was called
# ``direction``; the angle took that role, and a line is now only a line
LINE = "line"
# the name an old file's one line had, and SMAP's ``rotationpos``: kept, so
# their lines, angles and signatures read as they were written
DIRECTION = "direction"


def range_text(bounds, unit: str = "") -> str:
    """``[low, high]`` as ``low-high``, an open end left blank."""
    lo, hi = (("" if b is None else f"{b:g}") for b in bounds)
    return f"{lo}\u2013{hi}{unit}"


def range_name(column: str) -> str:
    """How a range is named in a sentence: frames, z, or the attribute."""
    return {FRAME_RANGE: "frames", Z_RANGE: "z range"}.get(column, f"{column} range")


def range_description(column: str, bounds) -> str:
    """``frames 3-10``, ``z 20-60 nm``, ``time_s 1.5-``."""
    if column == FRAME_RANGE:
        return "frames " + range_text(bounds)
    if column == Z_RANGE:
        return "z " + range_text(bounds, " nm")
    return f"{column} " + range_text(bounds)


def normal_angle(value) -> float:
    """An angle in degrees, finite, in (-180, 180] as `line_angle_length`
    gives them, so the same orientation is always the same number."""
    angle = float(value)
    if not np.isfinite(angle):
        raise ValueError(f"an ROI's angle must be a finite number, not {value!r}")
    angle = -((-angle + 180.0) % 360.0 - 180.0)
    return 0.0 if angle == 0 else angle


def line_points(line) -> list:
    """``[[x0, y0], [x1, y1]]`` as floats, or a ValueError."""
    a = np.asarray(line, dtype=float)
    if a.shape != (2, 2) or not np.all(np.isfinite(a)):
        raise ValueError(f"a line is two points, start and end: {line!r}")
    return a.tolist()


def line_angle_length(line) -> tuple:
    """A line's angle in degrees, start to end, and its length in nm.

    The angle is SMAP's (``pos2angle``): ``atan2(dy, dx)``, -180 to 180,
    counted from +x towards +y.  The images show y downwards, so a positive
    angle turns clockwise on the screen."""
    (x0, y0), (x1, y1) = np.asarray(line, dtype=float)
    return (float(np.degrees(np.arctan2(y1 - y0, x1 - x0))),
            float(np.hypot(x1 - x0, y1 - y0)))


def line_columns(roi: "ROI", angle: bool = False) -> Dict[str, float]:
    """An ROI's orientation and lines as numbers of its row: with ``angle``,
    ``roi_angle_deg``, the ROI's angle (an annotation, whether or not the
    ROIs are rotated; named as ``roi_x_nm``, since *Cluster shape* measures
    an ``angle_deg``), and ``<name>_angle_deg`` and ``<name>_length_nm``
    per line.  ``angle`` is the project's `ROIProject.uses_angles`: a column
    of zeros in every project that never turned an ROI was only noise in
    the summaries."""
    out = {"roi_angle_deg": float(roi.angle)} if angle else {}
    for name, line in roi.lines.items():
        angle, length = line_angle_length(line)
        out[f"{name}_angle_deg"] = angle
        out[f"{name}_length_nm"] = length
    return out


def parse_line_names(text: str) -> List[str]:
    """``"direction, axis"`` -> ``["direction", "axis"]``: commas or new
    lines, repeats and blanks dropped.  A name is a column's prefix, so it
    keeps to letters, digits and ``_`` (a space becomes ``_``)."""
    names: List[str] = []
    for word in text.replace("\n", ",").split(","):
        word = "_".join(word.split())
        word = "".join(c for c in word if c.isalnum() or c == "_")
        if word and word not in names:
            names.append(word)
    return names


# The lists a new project offers: one, so that the keys do something before
# anyone has written a list of their own.
DEFAULT_ANNOTATION_LISTS = {"quality": ["good", "bad", "unsure"]}


def parse_annotation_lists(text: str) -> Dict[str, List[str]]:
    """``"quality: good, bad\nshape: ring, arc"`` -> ``{"quality": [...], ...}``.

    One list a line, its name before the colon and its keywords after,
    separated by commas -- SMAP's list file, with names.  A line without a
    colon is a list of that name with no keywords yet; blank lines and
    repeated keywords are dropped.
    """
    lists: Dict[str, List[str]] = {}
    for line in text.splitlines():
        name, _, words = line.partition(":")
        name = name.strip()
        if not name:
            continue
        keywords = lists.setdefault(name, [])
        for word in words.split(","):
            word = word.strip()
            if word and word not in keywords:
                keywords.append(word)
    return lists


def annotation_lists_text(lists: Dict[str, List[str]]) -> str:
    """The text `parse_annotation_lists` reads back."""
    return "\n".join(f"{name}: {', '.join(words)}" for name, words in lists.items())


def annotation_columns(roi: ROI, values: Dict[str, Any],
                       angle: bool = False) -> Dict[str, Any]:
    """What was said of an ROI by hand, as columns of its row in the results
    table: its keywords, named after their lists -- ``annotation.<list>``
    where a measurement already has the name -- as text, so the numeric
    summaries pass over them; and its lines' angles and lengths
    (`line_columns`), numbers, so Filter, Sort and the summaries read them."""
    out: Dict[str, Any] = {(name if name not in values else f"annotation.{name}"): keyword
                           for name, keyword in roi.annotations.items()}
    out.update({(name if name not in values else f"annotation.{name}"): value
                for name, value in line_columns(roi, angle).items()})
    return out


def segment_columns(roi: ROI, values: Dict[str, Any]) -> Dict[str, Any]:
    """What *Segment regions* measured on the candidate an ROI was made
    from (``origin["values"]``), as columns of its row in the results table
    -- ``segment.<name>`` where a measurement already has the name -- so
    Filter, Sort and the summaries read them like anything measured.  They
    describe the candidate as it was found, and stay when the ROI is moved."""
    found = (roi.origin or {}).get("values")
    if not isinstance(found, dict):
        return {}
    return {(name if name not in values else f"segment.{name}"): value
            for name, value in found.items()}


def copy_rois(rois: Dict[str, "ROI"]) -> Dict[str, "ROI"]:
    """A copy that later edits cannot reach.  Shallow per ROI, which is
    enough because an ROI is only ever edited by assigning its fields --
    ``roi.use = ...``, ``roi.polygon = [...]``, never ``roi.center[0] = ...``
    -- so the lists and the origin dict can be shared."""
    return {roi_id: replace(roi) for roi_id, roi in rois.items()}


class ROIHistory:
    """Undo and redo for the set of ROIs, apart from the session's undo.

    The session's undo is for tables (`smappy.undo` says why only tables);
    this one is for the ROI manager's edits: a segmenter's run, an ROI
    added, removed, excluded or reshaped.  Not for evaluations, which can be
    run again, and whose results stay with the ROI's id -- so an ROI brought
    back by an undo brings its numbers back with it.  Whole copies of the
    ROIs rather than diffs: an ROI is a few small fields, and a step of a
    few thousand costs less than a millisecond's worth of thinking about
    what a diff would have to cover.
    """

    def __init__(self, max_steps: int = MAX_ROI_STEPS):
        self.max_steps = max_steps
        self._undo: List[ROIStep] = []
        self._redo: List[ROIStep] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> Optional[str]:
        return self._undo[-1].label if self._undo else None

    @property
    def redo_label(self) -> Optional[str]:
        return self._redo[-1].label if self._redo else None

    def push(self, step: ROIStep) -> None:
        self._undo.append(step)
        del self._undo[:-self.max_steps]
        self._redo.clear()

    def undo(self, rois: Dict[str, "ROI"]) -> Optional[ROIStep]:
        """Put the ROIs before the last edit into `rois`; the edit undone."""
        return self._travel(rois, self._undo, self._redo)

    def redo(self, rois: Dict[str, "ROI"]) -> Optional[ROIStep]:
        return self._travel(rois, self._redo, self._undo)

    @staticmethod
    def _travel(rois, source, target) -> Optional[ROIStep]:
        if not source:
            return None
        step = source.pop()
        target.append(ROIStep(step.label, copy_rois(rois)))
        # in place: whoever holds the project's dict keeps holding the ROIs
        rois.clear()
        rois.update(copy_rois(step.rois))
        return step

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()


FORMAT_VERSION = 2

# Columns the session writes onto the table itself, rather than the data
# bringing them: `Session.load` adds `filenumber`, and grouping adds the group
# columns in place.  Whether they are there yet says nothing about the
# localizations, so the fingerprint counts them as always present -- present
# rather than absent so that the fingerprints already saved, which were taken
# from loaded, usually grouped tables, still match.
BOOKKEEPING = ("filenumber",) + GROUP_COLUMNS


class Source:
    """What the project needs of a source; the data stays in the session."""

    def __init__(self, source_id: str, name: str, path: Optional[str], number: int):
        self.id = source_id
        self.name = name
        self.path = path
        self.number = number          # the table's `filenumber`
        self.state: Optional[ViewState] = None
        # the other layers' views of this file, by layer: what the panes
        # draw beside `state` (`ROIProject.view`)
        self.layer_states: Dict[int, ViewState] = {}
        self.fingerprint = ""


def drawn_shape(region: Region) -> dict:
    """`ROIProject.add_roi`'s keywords for a region drawn in the 2D view, as the kind the ROI
    manager edits: a circle or an ellipse an ellipse (its handles), a polygon its corners, a
    rectangle four corners, a line the band round it with the line itself kept as the ROI's line
    named ``line`` -- its direction and length, which the band alone loses.  Until 2026-12 every
    kind became a polygon, a circle one of 63 corners that could not be edited as a circle."""
    if region.kind in ("circle", "ellipse"):
        (cx, cy) = (float(v) for v in region.points[0])
        if region.kind == "circle":
            a = b = float(region.radius)
            tilt = 0.0
        else:
            (a, b), tilt = (float(v) for v in region.axes), float(region.tilt)
        return {"center": [cx, cy], "ellipse": {"center": [cx, cy], "axes": [a, b], "tilt": tilt}}
    polygon = region.vertices().tolist()
    centre = np.asarray(polygon, float).mean(axis=0)
    out = {"center": [float(centre[0]), float(centre[1])], "polygon": polygon}
    if region.kind == "line":
        p0, p1 = region.ends()
        out["lines"] = {LINE: [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]]}
    return out


class ROIProject:
    """The ROIs, their results and the steps that made them, over the
    session's files (`Session.rois`).

    The data stays in the session: a plugin may replace the table (a drift
    correction, a fit), and the project follows (`sync`).  ``layer`` says
    which layer's filter and grouping the ROIs follow; the layer's *file*
    choice is deliberately ignored, since an ROI already knows its file.
    The panes draw every visible layer that shows the file, as the main
    view does (`view`); the ROIs are measured on this one.  A
    script makes ROIs through a headless session, ``Session(locs).rois``, so
    it sees the filters and grouping the GUI would.
    """

    def __init__(self, session):
        self.session = session
        self.layer = 0
        self.preview_nm = 0.0        # the ROI image's width; 0 = two ROI widths
        self._states: Dict[str, ViewState] = {}
        self._built = None            # what the sources were built from
        # (id and length of a table, file number) -> that file's rows of it:
        # computed once, not once per ROI measured
        self._file_masks: Dict[tuple, np.ndarray] = {}
        # (id of a column array, column) -> its `IdLookup`, for ROIs of an id
        self._lookups: Dict[tuple, IdLookup] = {}
        # an ROI of an id's positions in frame order (`trace`), by what they
        # depend on: drawing a few hundred tracks per redraw finds each once
        self._traces: Dict[tuple, np.ndarray] = {}
        # which logged runs could have made a row, by the row's step
        # (`_makers`), with the state of the log it was built from
        self._makers_cache = None
        # a logged run's steps, resolved once (`run_steps`), by its id
        self._run_steps: Dict[str, list] = {}
        self.sources: Dict[str, Source] = {}
        self.rois: Dict[str, ROI] = {}
        self.size_nm = 300.0  # circle diameter or square side length
        self.shape = "circle"
        self.tile_nm = 0.0    # a grid over each file for a systematic walk; 0 = none
        # Whether the ROIs are shown and measured in their own frame, turned
        # by each ROI's angle (`ROI.angle`, `SiteFrame`).  Chosen in the ROI
        # manager like a view, but it decides what is measured -- a square
        # turns with the structure, `SITE_X` / `SITE_Y` are turned -- so it
        # is saved with the project, not in `navigation`, and enters each
        # ROI's signature (`geometry`).  Off, every angle is ignored.
        self.rotate = False
        # the layer's, which `sync` puts here
        self.filters: Dict[str, tuple] = {}
        self.inverted: frozenset = frozenset()      # the layer's bounds turned around
        self.grouped = False
        # The results, one table per evaluation by its name, a row per ROI
        # (`RegionTable`): the newest result of each evaluation on each ROI,
        # with the step that made it.  Kept in the order they were last
        # written, so the newest is last.  Rows of ROIs that were removed
        # stay until the project is saved (`tables_dict`), so an undo brings
        # the ROI back with its numbers.
        self.tables: Dict[str, RegionTable] = {}
        # What was run, newest last: the pipeline, when, and whether a chain
        # or one site's re-evaluation did it -- a log, without the results,
        # which are in `tables`
        self.runs = []
        self.navigation = {}  # GUI state only; never used for extraction
        # ROI ids in the order they are listed and their results reported
        # (`sort`); empty: by number.  The numbers themselves never change.
        self.order: List[str] = []
        # the keyword lists an ROI is annotated from (`ROI.annotations`)
        self.annotation_lists: Dict[str, List[str]] = {
            k: list(v) for k, v in DEFAULT_ANNOTATION_LISTS.items()}
        # the names a line is drawn under (`ROI.lines`)
        self.line_names: List[str] = [LINE]
        # the attributes the ROI manager offers ranges of (*ranges*), in
        # order; an ROI keeps a range of one taken out of the list
        self.range_columns: List[str] = list(DEFAULT_RANGES)
        # the ROIs selected in the ROI manager's list, which an action on
        # the ROIs takes (`chosen`): a way of looking, never saved, and
        # empty -- all of them -- with no manager open, in a chain or batch
        self.selected: List[str] = []
        # The per-region steps, a `chain.Block`: what the steps window edits
        # and runs, and what the ROI manager measures an ROI with.  It
        # travels with the project because the columns of a results table
        # mean nothing without knowing which steps produced them, with what
        # parameters.  No steps: the newest run's, or the default ones
        # (`resolved`).
        from ..chain import Block
        self.block = Block()
        # What a segmenter's Preview proposed and nobody has added yet:
        # ``{"file_id", "method", "sites": [{"center", "use"}], "replaces":
        # [roi ids]}``, or None.  Drawn by the manager and never saved -- it
        # exists so that a finder's settings can be tried without each try
        # leaving ROIs behind to be removed by hand.
        self.segment_preview = None
        self.history = ROIHistory()
        # the number the next ROI is given (`ROI.number`): it only counts up
        # and is saved with the ROIs, so an undone ROI's number is not handed
        # to the next one, and its redo brings it back unchanged
        self.next_number = 1

    def set_geometry(self, size_nm, shape=None):
        size = positive(size_nm, "ROI size")
        shape = shape or self.shape
        if shape not in ("circle", "square"):
            raise ValueError("Shape must be circle or square")
        self.size_nm, self.shape = size, shape

    def set_rotate(self, on: bool) -> None:
        """Show the ROIs turned to their angles, and turn the shared square
        with each, or not.  Not an edit of the ROIs (nothing to undo): their
        angles, and the frame they are measured in, stay either way."""
        self.rotate = bool(on)

    @property
    def uses_angles(self) -> bool:
        """Whether the ROIs' angles mean anything here: the project rotates
        them, or one has been turned.  Then each ROI's row has its angle,
        ``roi_angle_deg`` (`line_columns`)."""
        return self.rotate or any(r.angle for r in self.rois.values())

    def site_angle(self, roi) -> float:
        """The angle an ROI is *shown* at, and the shared square turned by:
        its own while the project rotates, else 0.  What is measured in it
        is in its own frame either way (`frame`)."""
        return float(roi.angle) if self.rotate else 0.0

    def frame(self, roi) -> SiteFrame:
        """The ROI's own frame (`SiteFrame`): its centre and its angle,
        whether or not the project shows it turned.  A plugin that wants
        the structure's axes reads them (`SITE_X`) and cannot be fed the
        wrong ones by an unticked *rotate*; an ROI never turned has angle 0,
        and its frame is the file's axes about its centre."""
        return SiteFrame(roi.center, float(roi.angle))

    def set_angle(self, roi_id, angle, by: str = "hand") -> None:
        """Turn an ROI: its orientation, in degrees, and who set it
        (`ROI.set_by`).  Undoable; its results go out of date, since it
        is the frame they are measured in (`geometry`)."""
        roi = self.rois[roi_id]
        angle = normal_angle(angle)
        if angle == roi.angle and by == roi.source("angle"):
            return
        with self.edit(f"Turn ROI {roi.number}"):
            roi.angle = angle
            roi.set_source("angle", by)

    def set_tiles(self, size_nm):
        """Cover each file with a grid of squares this wide; 0 turns it off."""
        self.tile_nm = 0.0 if not size_nm else positive(size_nm, "Tile size")

    def tiles(self, file_id):
        """The grid over one file, row by row: ``(x0, y0, x1, y1)`` in nm.

        Tiles are not stored: they follow the file's extent and the one size,
        so they never go stale.  What they are for is a systematic walk --
        every part of the data looked at once, in a fixed order, rather than
        whichever bright spot the eye landed on.
        """
        if not self.tile_nm or file_id not in self.sources:
            return []
        x0, y0, x1, y1 = self.state(file_id).index.bounds
        size = self.tile_nm
        nx = max(1, int(np.ceil((x1 - x0) / size)))
        ny = max(1, int(np.ceil((y1 - y0) / size)))
        return [(x0 + i * size, y0 + j * size, x0 + (i + 1) * size, y0 + (j + 1) * size)
                for j in range(ny) for i in range(nx)]

    def tile_at(self, file_id, x, y):
        """The index of the tile a point falls in, or None outside the grid.

        Tiles share their edges, so the ranges are half open: a point on a
        boundary belongs to the tile it opens, and only the far edge of the
        last row and column falls back to the tile it closes.
        """
        tiles = self.tiles(file_id)
        for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
            if tx0 <= x < tx1 and ty0 <= y < ty1:
                return i
        for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
            if tx0 <= x <= tx1 and ty0 <= y <= ty1:
                return i
        return None

    @contextmanager
    def edit(self, label: str):
        """An undoable edit of the ROIs: ``with project.edit("Remove ROI 3"):``.

        Yields the step, whose label may be finished once the edit knows
        what it did; nothing is recorded when the ROIs come out unchanged,
        so a run that found nothing leaves no step to undo.
        """
        step = ROIStep(label, copy_rois(self.rois))
        yield step
        if step.rois != self.rois:
            self.history.push(step)

    def undo(self) -> Optional[str]:
        """Undo the last edit of the ROIs; what it was, or None."""
        step = self.history.undo(self.rois)
        return step.label if step else None

    def redo(self) -> Optional[str]:
        step = self.history.redo(self.rois)
        return step.label if step else None

    def annotate(self, roi_id, name: str, keyword: Optional[str], by: str = "hand") -> None:
        """Give an ROI ``keyword`` from list ``name``; None or "" clears it.
        Undoable, as any edit of the ROIs; ``by`` who did (`ROI.set_by`,
        ``keyword:<list>``)."""
        roi = self.rois[roi_id]
        if keyword and keyword not in self.annotation_lists.get(name, ()):
            raise ValueError(f"{keyword!r} is not in the list {name!r}")
        if (roi.annotations.get(name) or None) == (keyword or None):
            return
        with self.edit(f"Annotate ROI {roi.number}"):
            annotations = {k: v for k, v in roi.annotations.items() if k != name}
            if keyword:
                annotations[name] = keyword
            roi.annotations = annotations        # replaced: see `copy_rois`
            roi.set_source(f"keyword:{name}", by)

    def set_annotation_lists(self, lists: Dict[str, List[str]]) -> None:
        """New keyword lists.  An ROI keeps its keywords even where a list no
        longer has them -- a list rewritten by mistake must not wipe a day's
        annotation -- and they show until it is given another."""
        self.annotation_lists = {str(k): [str(w) for w in v] for k, v in lists.items()}

    def chosen(self) -> List[str]:
        """The ROIs an action on the ROIs takes: the selected ones
        (`selected`) that still exist, or all of them when none is.  *use*
        is for the analysis; what is changed is chosen by selecting."""
        picked = [i for i in self.selected if i in self.rois]
        return picked or list(self.rois)

    def measured(self) -> List[str]:
        """The ROIs a measurement over the ROIs takes (*Measure all*, a block
        over the ROIs): the included ones, or, while two or more are selected
        in the list, those of them that are included -- the selection, as
        for an action on the ROIs (`chosen`), but not a selection of one,
        which is the ROI being looked at, and stepping through the ROIs
        selects each in turn.  In a chain or batch nothing is selected.  In
        the order they were made."""
        included = [i for i, roi in self.rois.items() if roi.use]
        picked = {i for i in self.selected if i in self.rois}
        if len(picked) < 2:
            return included
        return [i for i in included if i in picked]

    def set_range_columns(self, names) -> None:
        """The attributes the ROI manager offers ranges of, in order, each
        once; none at all is the default two."""
        out: List[str] = []
        for name in names:
            name = str(name).strip()
            if name and name not in out:
                out.append(name)
        self.range_columns = out or list(DEFAULT_RANGES)

    def set_line_names(self, names: List[str]) -> None:
        """New line names.  An ROI keeps a line whose name went, as it keeps
        a keyword whose list went."""
        self.line_names = parse_line_names(",".join(str(n) for n in names))

    def set_ranges(self, roi_ids, frames=..., z=..., ranges=None, by: str = "hand") -> None:
        """Set ranges of these ROIs, in one undo step: ``ranges``,
        ``{attribute: [low, high] or None}``, and ``frames`` / ``z`` as
        shorthands for the ``frame`` and ``z_nm`` ones (``...`` leaves one as
        it is).  None clears a range (all of it).  What is measured in an
        ROI is that part of it, so its results go out of date.  ``by`` is
        who did (`ROI.set_by`, ``range:<attribute>``)."""
        wanted = dict(ranges or {})
        if frames is not ...:
            wanted[FRAME_RANGE] = frames
        if z is not ...:
            wanted[Z_RANGE] = z
        wanted = {str(c): value_range(b, f"{c} range") for c, b in wanted.items()}
        roi_ids = [i for i in roi_ids if i in self.rois]
        what = " and ".join(range_name(c) for c in wanted)
        if not roi_ids or not what:
            return
        label = (f"Set {what} of ROI {self.rois[roi_ids[0]].number}" if len(roi_ids) == 1
                 else f"Set {what} of {len(roi_ids)} ROIs")
        with self.edit(label):
            for roi_id in roi_ids:
                roi = self.rois[roi_id]
                for column, bounds in wanted.items():
                    roi.set_range(column, bounds)
                    roi.set_source(f"range:{column}", by)

    def set_line(self, roi_id, name: str, line, by: str = "hand") -> None:
        """Draw the line ``name`` of an ROI; None removes it.  Undoable;
        ``by`` who did (`ROI.set_by`, ``line:<name>``)."""
        roi = self.rois[roi_id]
        line = None if line is None else line_points(line)
        if roi.lines.get(name) == line:
            return
        verb = "Clear" if line is None else "Draw"
        with self.edit(f"{verb} {name} of ROI {roi.number}"):
            lines = {k: v for k, v in roi.lines.items() if k != name}
            if line is not None:
                lines[name] = line
            roi.lines = lines                     # replaced: see `copy_rois`
            roi.set_source(f"line:{name}", by if line is not None else "")

    def reverse_line(self, roi_id, name: str) -> bool:
        """Swap a line's start and end (its angle turns by 180 degrees);
        False when the ROI has no such line."""
        line = self.rois[roi_id].lines.get(name)
        if line is None:
            return False
        roi = self.rois[roi_id]
        with self.edit(f"Reverse {name} of ROI {roi.number}"):
            roi.lines = {**roi.lines, name: [line[1], line[0]]}
            roi.set_source(f"line:{name}", "hand")
        return True

    def add_roi(self, file_id, center, polygon=None, origin=None, ids=None,
                spatial=True, frames=None, z=None, ellipse=None):
        """A new ROI, numbered.  ``ids``, ``spatial``, ``frames`` and ``z``
        narrow what it holds beyond its shape (`ROI.ids`); ``polygon`` or
        ``ellipse`` is its own shape."""
        roi = self.draft_roi(file_id, center, polygon=polygon, origin=origin, ids=ids,
                             spatial=spatial, frames=frames, z=z, ellipse=ellipse)
        roi.number = self.next_number
        self.next_number += 1
        self.rois[roi.id] = roi
        return roi

    def draft_roi(self, file_id, center, polygon=None, origin=None, ids=None,
                  spatial=True, frames=None, z=None, ellipse=None) -> "ROI":
        """An ROI as `add_roi` makes it, but not added: unnumbered and in no
        list -- a draft, which `measure_draft` measures before it is kept."""
        if file_id not in self.sources:
            raise KeyError(file_id)
        if polygon is not None and ellipse is not None:
            raise ValueError("an ROI has a polygon or an ellipse, not both")
        roi = ROI(file_id, point(center), polygon=(None if polygon is None else
                  polygon_vertices(polygon)),
                  ellipse=None if ellipse is None else ellipse_shape(ellipse),
                  ids=id_values(ids), spatial=bool(spatial))
        roi.frames, roi.z = frames, z
        if not roi.spatial and not roi.ids:
            raise ValueError("an ROI that is not a shape needs an id")
        if origin is not None:
            roi.origin = json.loads(json_text(origin))
        return roi

    def drawn_file(self, region: Region) -> Optional[str]:
        """The file a region drawn in the 2D view belongs to: the one most of the localizations
        inside it come from -- the 2D view may show several files at once -- else the file the
        ROI manager shows, or the only one."""
        from ..plugins.roi import current_file
        locs = getattr(self.session, "locs", None)
        if locs is not None and len(locs) and "filenumber" in locs and len(self.sources) > 1:
            from ..render import positions
            x, y = positions(locs)
            inside = np.asarray(region.mask(x, y), bool)
            if inside.any():
                numbers, counts = np.unique(np.asarray(locs["filenumber"])[inside],
                                            return_counts=True)
                source = self.source_of(int(numbers[np.argmax(counts)]))
                if source is not None:
                    return source.id
        return current_file(self)

    def add_drawn(self, region: Region, file_id: Optional[str] = None) -> "ROI":
        """The region drawn in the 2D view as an ROI, its outline kept as it is, in one undo
        step: the ROI manager's *Add drawn region* and the drawn ROI's right-click menu.
        ``file_id``: the file it belongs to; None, the one `drawn_file` finds."""
        file_id = file_id if file_id is not None else self.drawn_file(region)
        if file_id is None:
            raise ValueError("no file to add the ROI to: open localizations first")
        shape = drawn_shape(region)
        lines = shape.pop("lines", None)
        with self.edit(f"Add the drawn {region.kind}"):
            roi = self.add_roi(file_id, **shape)
            if lines:
                roi.lines = {name: line_points(points) for name, points in lines.items()}
                roi.set_source(f"line:{LINE}", "hand")
        return roi

    def add_site(self, file_id, site: dict, by: str = "") -> "ROI":
        """A segmenter's site as an ROI: ``center`` and whichever of
        ``polygon``, ``ellipse``, ``ids``, ``spatial``, ``origin``, ``use``,
        ``annotations`` (``{list: keyword}``, the list made or extended
        where it lacks the keyword) and ``angle`` it has.  The angle is the segmenter's, measured as it
        measures (``angle_by``, else ``by``, else the origin's method,
        kept in `ROI.set_by`): a
        method that orients what it finds hands it back this way, and none
        is built in here."""
        roi = self.add_roi(file_id, site["center"], polygon=site.get("polygon"),
                           ellipse=site.get("ellipse"), origin=site.get("origin"),
                           ids=site.get("ids"), spatial=site.get("spatial", True))
        roi.use = bool(site.get("use", True))
        for name, keyword in (site.get("annotations") or {}).items():
            # a segmenter's keyword, as a hand's would be: its list made
            # where it is missing, and who gave it kept
            if keyword not in self.annotation_lists.get(name, ()):
                self.annotation_lists = {**self.annotation_lists,
                                         name: list(self.annotation_lists.get(name, []))
                                         + [keyword]}
            roi.annotations = {**roi.annotations, name: keyword}
            method = str((roi.origin or {}).get("method", "")).rsplit("/", 1)[-1]
            roi.set_source(f"keyword:{name}", by or method or "method")
        angle = site.get("angle")
        if angle is not None and np.isfinite(float(angle)):
            roi.angle = normal_angle(angle)
            method = str((roi.origin or {}).get("method", "")).rsplit("/", 1)[-1]
            roi.set_source("angle", site.get("angle_by") or by or method or "method")
        return roi

    def numbers(self) -> Dict[str, int]:
        """Each ROI's number (`ROI.number`), by its id."""
        return {roi_id: roi.number for roi_id, roi in self.rois.items()}

    def roi_numbered(self, number) -> Optional[ROI]:
        """The ROI with this number -- a result row's ``roi_id`` -- or None."""
        try:
            number = int(number)
        except (TypeError, ValueError):
            return None
        return next((r for r in self.rois.values() if r.number == number), None)

    def number_rois(self, next_number=None) -> None:
        """Numbers for the ROIs that have none (a file from before they were
        kept), in the order the ROIs were made and after the highest in use,
        and a counter past all of them."""
        start = max([int(next_number or 1)]
                    + [r.number + 1 for r in self.rois.values() if r.number > 0])
        seen = set()
        for roi in self.rois.values():
            if roi.number <= 0 or roi.number in seen:
                roi.number = start
                start += 1
            seen.add(roi.number)
        self.next_number = start

    def move_roi(self, roi_id, center, by: str = ""):
        """Translate the entire ROI, including its polygon and lines.  An ROI
        of an id alone (``spatial`` off) has no place to move: its rows are
        its id's wherever they are.  ``by``, when given, is noted as who set
        its centre (`ROI.set_by`)."""
        roi = self.rois[roi_id]
        if not roi.spatial:
            raise ValueError(f"ROI {roi.number} is {self.describe(roi)}, not a shape: "
                             "it cannot be moved")
        center = point(center)
        delta = np.asarray(center) - roi.center
        if roi.polygon is not None:
            roi.polygon = (np.asarray(roi.polygon) + delta).tolist()
        if roi.ellipse is not None:
            roi.ellipse = {**roi.ellipse,
                           "center": (np.asarray(roi.ellipse["center"]) + delta).tolist()}
        roi.lines = {name: (np.asarray(line) + delta).tolist()
                     for name, line in roi.lines.items()}
        roi.center = center
        if by:
            roi.set_source("centre", by)

    def geometry(self, roi):
        """The ROI's shape and lines, as its measurements' signature takes
        them.  The line called ``direction`` keeps the key the one direction
        had, and the others go under ``lines`` only when there are any, so
        the signatures saved before named lines still match."""
        if not roi.spatial:
            out = {"spatial": False}
        elif roi.polygon is not None:
            out = {"center": roi.center, "polygon": roi.polygon}
        elif roi.ellipse is not None:
            out = {"center": roi.center, "ellipse": roi.ellipse}
        else:
            out = {"center": roi.center, "shape": self.shape, "size_nm": self.size_nm}
        # the frame what is measured is in (`SITE_X`): only when turned, so
        # an ROI never given an angle keeps the signature it always had --
        # and one that is, while the project rotates, the one it had then.
        # Not rotating, a shared square stays upright, which is another
        # region than the turned one
        if roi.angle:
            out["angle"] = float(roi.angle)
            if not self.rotate and roi.spatial and roi.polygon is None \
                    and roi.ellipse is None and self.shape == "square":
                out["upright"] = True
        out["direction"] = roi.lines.get(DIRECTION)
        others = {k: v for k, v in roi.lines.items() if k != DIRECTION}
        if others:
            out["lines"] = others
        # only when set, so an ROI of a shape alone keeps the signature it
        # had before an ROI could be anything else
        # the frame and z ranges by the keys they had before any attribute
        # could have one, so the signatures saved then still match
        if roi.ids:
            out["ids"] = roi.ids
        if roi.frames:
            out["frames"] = roi.frames
        if roi.z:
            out["z"] = roi.z
        others = {k: v for k, v in roi.ranges.items() if k not in (FRAME_RANGE, Z_RANGE)}
        if others:
            out["ranges"] = others
        return out

    def region(self, roi) -> Optional[Region]:
        """The ROI's shape, with this project's shared shape and size; None
        for an ROI of an id alone, which has none (as a region of an id
        column has none)."""
        if not roi.spatial:
            return None
        return roi.region(self.shape, self.size_nm, self.site_angle(roi))

    def describe(self, roi) -> str:
        """What the ROI is, in a few words: its shape, or its id."""
        parts = []
        if roi.spatial:
            angle = self.site_angle(roi)
            parts.append(f"{self.shape} ROI {self.size_nm:.0f} x {self.size_nm:.0f}"
                         if angle and roi.polygon is None and roi.ellipse is None
                         else str(self.region(roi)))
            if angle:
                parts[-1] += f" at {angle:.0f}\u00b0"
        parts += [f"{column} {value}" for column, value in roi.ids.items()]
        parts += [range_description(c, b) for c, b in roi.ranges.items()]
        return ", ".join(parts)

    def members(self, roi, locs, index=None, keep=None) -> np.ndarray:
        """The rows of ``locs`` (a table of the ROI's file, ``index`` its
        spatial index) the ROI holds, sorted: inside its shape -- or with its
        id, for an ROI of an id alone -- and kept by its ids and ranges
        (`narrow`).  ``keep``, over the whole table, narrows them first."""
        if roi.spatial:
            rows = rows_in(locs, index, self.region(roi), keep)
        else:
            column = next(iter(roi.ids))
            if column not in locs:
                return np.zeros(0, dtype=np.int64)
            rows = self.lookup(locs, column).rows(roi.ids[column])
            if keep is not None:
                rows = rows[np.asarray(keep)[rows]]
        return narrow(roi, locs, rows)

    def lookup(self, locs, column: str) -> IdLookup:
        """The `IdLookup` of ``locs[column]``, made once per column array."""
        values = locs[column]
        key = (id(values), column)
        found = self._lookups.get(key)
        if found is None or found.values is not values:
            if len(self._lookups) > 16:
                self._lookups.clear()
            found = self._lookups[key] = IdLookup(values)
        return found

    # ------------------------------------------- what an ROI of an id looks like
    @property
    def drafts_tracks(self) -> bool:
        """Does a click in the ROI manager draft an ROI of a track rather
        than a shape?  As chosen (the geometry's *shape*, ``track``), and
        until something is chosen, whenever the layer draws tracks: what is
        on screen is then lines, and a circle round a line takes in every
        track that crosses it.  A choice, not `shape`, which every ROI of a
        shape is drawn with and a track has none of."""
        chosen = self.navigation.get("draft")
        if chosen is not None:
            return chosen == "track"
        render = getattr(self, "render", None)
        return render is not None and render.mode == "tracks"

    def track_at(self, file_id, x: float, y: float, reach: float) -> Optional[dict]:
        """``{column: id}`` of the track whose line passes nearest (x, y),
        among those with a localization within ``reach`` nm; None when there
        is none.  The column is the one the layer draws tracks by, or the
        first track column (`tracking.columns.track_column`, a ValueError
        naming the integer columns when there is none).  Every localization
        of the file counts, unfiltered, as an ROI of an id holds them
        (`trace`)."""
        from ..regions import polyline_distance
        from ..tracking.columns import track_column
        ungrouped = self.state(file_id).tables.ungrouped
        locs = ungrouped.locs
        render = getattr(self, "render", None)
        column = track_column(locs, render.track_column if render is not None else "")
        near = rows_in(locs, ungrouped.index, Region.site([x, y], "circle", 2 * reach))
        ids = np.unique(np.asarray(locs[column])[near])
        ids = ids[ids >= 0]                # -1: linked to nothing
        lookup = self.lookup(locs, column)
        frames = np.asarray(locs["frame"]) if "frame" in locs else None
        best, best_d = None, np.inf
        for value in ids:
            rows = lookup.rows(value)
            if frames is not None:
                rows = rows[np.argsort(frames[rows], kind="stable")]
            line = np.column_stack((np.asarray(locs["x_nm"], float)[rows],
                                    np.asarray(locs["y_nm"], float)[rows]))
            d = polyline_distance(line, x, y)
            if d < best_d:
                best, best_d = value, d
        return None if best is None else {column: int(best)}

    def draws_track(self, roi) -> bool:
        """Is this ROI drawn as a track -- a line through its localizations
        in frame order -- rather than an outline?  Only an ROI of an id
        alone, as its origin says (`ColumnROIsSettings.draw`), and, where it
        says nothing, when its id column names tracks."""
        if roi.spatial:
            return False
        draw = (roi.origin or {}).get("draw")
        if draw in ("track", "outline"):
            return draw == "track"
        from ..tracking.columns import TRACK_COLUMNS
        return any(c in TRACK_COLUMNS or "track" in c for c in roi.ids)

    def trace(self, roi) -> np.ndarray:
        """The positions of the localizations an ROI holds, ``(n, 2)``, in
        frame order: what an ROI of an id is drawn through, and where it is.
        Of every localization of its file, no filter applied: membership
        alone, as an ROI's outline does not change with the filters."""
        ungrouped = self.state(roi.file_id).tables.ungrouped
        locs = ungrouped.locs
        key = (roi.id, id(locs), json_text([roi.ids, roi.ranges, roi.spatial,
                                            roi.center, roi.polygon, roi.ellipse]))
        found = self._traces.get(key)
        if found is None:
            rows = self.members(roi, locs, ungrouped.index)
            if "frame" in locs:
                rows = rows[np.argsort(np.asarray(locs["frame"])[rows], kind="stable")]
            found = np.column_stack((np.asarray(locs["x_nm"], float)[rows],
                                     np.asarray(locs["y_nm"], float)[rows]))
            if len(self._traces) > 20000:
                self._traces.clear()
            self._traces[key] = found
        return found

    def outline(self, roi):
        """``(xs, ys)`` to draw an ROI by: its shape's outline; for an ROI of
        an id, its track or the convex hull round its localizations."""
        if roi.spatial:
            return self.region(roi).outline()
        xy = self.trace(roi)
        if not self.draws_track(roi) and len(xy) >= 3:
            from ..plugins.region_column import hull
            vertices = hull(xy)
            if vertices is not None:
                v = np.asarray(vertices + vertices[:1])
                return v[:, 0], v[:, 1]
        return xy[:, 0], xy[:, 1]

    def view_region(self, roi, line: str = "") -> Optional[Region]:
        """The ROI as the 2D view's own ROI (`Session.set_roi`), which the
        3D view's slab follows: along its line ``line`` -- or the first of
        the project's line names it has -- as a line ROI as wide as the ROI
        reaches across it, else its shape, else (an ROI of an id) the
        rectangle round what it is drawn as.

        A line first because a line ROI is what the 3D window turns its box
        and its view with: an ROI drawn round a structure with a line along
        it is looked at along that line, as a profile of it is taken.  While
        the project rotates, an ROI with no ``line`` asked for is looked at
        along its angle instead, through its centre, as the ROI manager
        shows it.
        """
        if roi.spatial:
            region = self.region(roi)
        else:
            xs, ys = self.outline(roi)
            if not len(xs):
                return None
            region = Region.rect(float(np.min(xs)), float(np.min(ys)),
                                 float(np.max(xs)), float(np.max(ys)))
        lines = dict(roi.lines or {})
        if self.rotate and line not in lines:
            frame = self.frame(roi)
            xs, ys = region.outline()
            u, _ = frame.columns(xs, ys)
            if len(u) and np.ptp(u) > 0:
                return Region.line(*frame.to_data([[u.min(), 0.0], [u.max(), 0.0]]),
                                   self._across(region, frame))
        if line not in lines:
            line = next((n for n in list(self.line_names) + list(lines)
                         if n in lines), "")
        if not line:
            return region
        p0, p1 = (np.asarray(p, float) for p in lines[line])
        d = p1 - p0
        length = float(np.hypot(*d))
        if length <= 0:
            return region
        xs, ys = region.outline()
        across = (np.asarray(xs) - p0[0]) * -d[1] / length \
            + (np.asarray(ys) - p0[1]) * d[0] / length
        width = float(np.ptp(across)) if len(across) else 0.0
        return Region.line(p0, p1, width if width > 0 else length)

    @staticmethod
    def _across(region, frame) -> float:
        """How wide a region is across its frame's x axis."""
        _, v = frame.columns(*region.outline())
        return float(np.ptp(v)) if len(v) else 0.0

    def rim_distance(self, roi, x: float, y: float) -> float:
        """How far a point is from what the ROI is drawn as: its outline, or
        its track's line -- which the ROI manager selects a track by."""
        if roi.spatial:
            return self.region(roi).rim_distance(x, y)
        from ..regions import polyline_distance
        xs, ys = self.outline(roi)
        return polyline_distance(np.column_stack((xs, ys)), x, y)

    def extent(self, roi):
        """``(centre, half width)``: the square, in nm, an ROI's preview
        should show -- its shape's bounds, or its localizations'."""
        if roi.spatial:
            x0, y0, x1, y1 = self.region(roi).bounds
        else:
            xy = self.trace(roi)
            if not len(xy):
                return np.asarray(roi.center, float), self.size_nm / 2
            (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
        return (np.array([(x0 + x1) / 2, (y0 + y1) / 2]),
                max(x1 - x0, y1 - y0) / 2)

    def summary(self, roi) -> str:
        """A line on what an ROI holds: how many localizations over which
        frames, and for a track its path's length -- what the ROI manager
        says over the ROI's image."""
        ungrouped = self.state(roi.file_id).tables.ungrouped
        locs = ungrouped.locs
        rows = self.members(roi, locs, ungrouped.index)
        parts = [self.describe(roi), f"{len(rows)} localizations"]
        if len(rows) and "frame" in locs:
            f = np.asarray(locs["frame"])[rows]
            parts[-1] += f" in frames {int(f.min())}\u2013{int(f.max())}"
        if self.draws_track(roi) and len(rows) > 1:
            steps = np.hypot(*np.diff(self.trace(roi), axis=0).T)
            parts.append(f"path {steps.sum():.0f} nm, steps {np.median(steps):.0f} nm "
                         "(median)")
        return ", ".join(parts)

    def indices(self, roi):
        state = self.state(roi.file_id)
        return self.members(roi, state.locs, state.index,
                            keep=np.asarray(state.filter.mask))

    def extract(self, roi):
        """What the ROI shows: the shown table's filtered rows inside it."""
        return self.state(roi.file_id).locs[self.indices(roi)]

    # ------------------------------------------------ measuring in an ROI
    def region_context(self, roi, **extra):
        """The context a plugin measuring this ROI is given.

        The ordinary contract, confined to the ROI (`docs/regions.md`):
        ``ctx.locs`` is the ROI's rows of its file, unfiltered, of the table
        the layer shows (the grouped one cut to the ROI where there is one);
        ``ctx.ungrouped()`` the localizations among them, and
        ``ctx.layer_selection(i)`` each layer's filter over those;
        ``ctx.table(i)`` hands out each layer's table cut the same way;
        ``ctx.region`` is the ROI's shape.  Which rows belong is the ROI's shape alone -- a
        filter is applied inside it, never to decide membership -- and no
        drawn ROI or 3D slab narrows it further: the region replaces them.
        Every table carries the ROI's own frame beside ``x_nm`` / ``y_nm``,
        `SITE_X` / `SITE_Y`, and ``ctx.frame`` is that frame (`SiteFrame`).
        """
        region = self.region(roi)
        return self._context(region, self._region_tables(roi, region),
                             region_id=roi.id, frame=self.frame(roi), **extra)

    def _context(self, region, tables, **extra):
        """A context over what `_region_tables` cut: one per run, since a
        context keeps what it was told, over tables the steps share."""
        from ..plugins import Context
        pinned, rows, layer, session = tables
        locs, selection = pinned[layer]["ungrouped"]
        return Context(session=session, locs=locs, selection=selection, layer=layer,
                       pinned=pinned, rows=rows, region=region, rois=self, **extra)

    def inputs(self, roi):
        """What a measurement of this ROI depends on: the ROI's own inputs and
        every layer's filters and grouping -- a plugin in an ROI may read any
        layer (`_region_tables`), so a filter changed on any of them makes
        its numbers out of date."""
        state = self.state(roi.file_id)
        from ..region_runs import _layer_inputs, unmeasured
        skip = set(unmeasured(self.session.locs))
        out = {"source": self.sources[roi.file_id].fingerprint,
               "geometry": self.geometry(roi),
               "filters": {f: b for f, b in state.filter.ranges.items() if f not in skip},
               "grouped": self.grouped,
               "group_settings": asdict(self.group_settings) if self.grouped else None}
        out["layers"] = [_layer_inputs(lay) for lay in self.session.layers
                         if not lay.is_image]
        turned = sorted(f for f in state.filter.inverted if f not in skip)
        if turned:          # only when there is one: older signatures stay current
            out["inverted"] = turned
        return out


    # ------------------------------------------------- what is still current
    def resolved(self, steps=None, block=None):
        """The steps that would run: resolved once, for callers that share them.

        ``block`` -- a `chain.Block`, or a list of its steps -- or the
        project's own, or -- when that has none -- the steps of the newest
        run, which is what a script that handed its steps straight to
        `evaluate` leaves behind.  Falling back to the installed plugins
        instead would report steps nobody ran.
        """
        from . import pipeline as pipeline_module
        from ..chain import Block
        if steps is not None:
            return list(steps)
        if block is None:
            block = self.block
        elif not isinstance(block, Block):
            block = Block(steps=list(block))
        if not block.steps:
            for run in reversed(self.runs):
                if run.get("chain"):
                    continue        # a chain's steps are its own, not the window's
                block = pipeline_module.block_from_run(run.get("pipeline") or [])
                if block.steps:
                    break
        if not block.steps:
            block = pipeline_module.default_block()
        return pipeline_module.block_steps(block)

    def block_steps(self):
        """The project's own block's steps, with no fallback: what the ROI
        manager measures the ROI being looked at with."""
        from . import pipeline as pipeline_module
        return pipeline_module.block_steps(self.block)

    def step_signature(self, step, inputs, before=()):
        """What this step's result depends on: the data *and* the parameters.

        The record used to carry one signature over the ROI's inputs alone,
        so editing an evaluator's parameter left every stored number looking
        perfectly current -- the one case where "out of date" matters most.
        ``before`` are the identities of the steps before it that change the
        region's table (`changes_table`): in a block what a step measures is
        what they left, so editing one of them is editing it.
        """
        return signed(inputs, step.identity(), before)

    def signatures(self, steps, inputs):
        """`step_signature` for each step, by label, in order."""
        out, before = {}, []
        for step in steps:
            out[step.label] = self.step_signature(step, inputs, before)
            if changes_table(step):
                before.append(step.identity())
        return out

    def entries(self, roi_id, steps=None):
        """The newest stored entry for each step of this ROI, and its state.

        ``{label: (entry or None, state)}`` where state is "current" (same
        data and same parameters), "stale" (something changed) or
        "missing".  Only the steps that would run are reported: a step taken
        out of the pipeline stops contributing columns.
        """
        steps = self.resolved(steps)
        inputs = json.loads(json_text(self.inputs(self.rois[roi_id])))
        wanted = self.signatures(steps, inputs)
        # by signature as well as by label: a step that was renamed, or moved
        # up the pipeline, measured the same thing and its numbers stand.  The
        # label is what the columns are called, and calling them something
        # else is not a reason to run anything again.
        by_signature: Dict[str, Dict] = {}
        by_label: Dict[str, Dict] = {}
        for label, table in self._newest_first():
            entry = table.entry(roi_id)
            if entry is None:
                continue
            by_label[label] = entry
            if entry.get("signature"):
                by_signature.setdefault(entry["signature"], entry)
        found = {}
        for label, signature in wanted.items():
            if signature in by_signature:
                found[label] = (by_signature[signature], "current")
            elif label in by_label:
                found[label] = (by_label[label], "stale")
            else:
                found[label] = (None, "missing")
        return found

    def evaluations(self, roi_id):
        """Every evaluation this ROI has had that still describes it.

        ``{label: (entry, step)}``: under each name, the newest stored result
        that was computed from the ROI's data as it is now (place, file,
        filter, grouping), and the step that made it -- plugin, version,
        parameters -- as its run recorded it.  The name is what makes two
        evaluations different: the same evaluator renamed and run with other
        settings is a second evaluation beside the first, so the two can be
        compared, and running it again under its old name replaces the old
        numbers.  Whether the GUI's pipeline, a chain or a script ran it does
        not matter: a result belongs to the ROI, and says itself how it was
        made.
        """
        return {label: (entry, step) for label, (entry, step, current, _)
                in self.stored(roi_id).items() if current}

    def stored(self, roi_id):
        """Every evaluation this ROI has, current or not: ``{label: (entry,
        step, current, run)}``, newest first, where ``run`` is the logged run
        that made it (`_row_state`; None when the log has none).  What
        `evaluations` keeps the current ones of, and what shows a stale one
        as stale rather than not at all (`latest`, `groups`)."""
        key = str(roi_id)
        if not any(key in table for table in self.tables.values()):
            return {}          # its data is not cut out for nothing: 60 us an ROI
        inputs = json.loads(json_text(self.inputs(self.rois[roi_id])))
        data = digest(inputs)
        found = {}
        for label, table in self._newest_first():
            entry = table.entry(roi_id)
            if entry is None:
                continue
            step = table.step(roi_id)
            current, run = self._row_state(label, entry, step, inputs,
                                           table.data_signature(roi_id) == data)
            found[label] = (entry, step, current, run)
        return found

    def _makers(self):
        """Which logged runs could have made a row, by the row's step:
        ``{(label, identity digest): [(run, before digest, before), ...]}``,
        newest run first, one per distinct ``before`` -- the identities of
        the steps before it in that run that changed the region's table, which
        its signature was made with (`step_signature`).  An older run with the
        same step and the same ``before`` is left out: it could not have made
        anything the newer one did not (`kept_runs`).  Built once per state
        of the log."""
        key = (id(self.runs), len(self.runs))
        if self._makers_cache is not None and self._makers_cache[0] == key:
            return self._makers_cache[1]
        out: Dict[tuple, list] = {}
        for run in reversed(self.runs):
            changing = run_changes(run)
            before = []
            for record in run.get("pipeline") or []:
                if not isinstance(record, dict):
                    continue
                identity = record_identity(record)
                makers = out.setdefault((record.get("label"), digest(identity)), [])
                tag = digest(before)
                if all(tag != t for _, t, _ in makers):
                    makers.append((run, tag, list(before)))
                if record.get("label") in changing:
                    before.append(identity)
        self._makers_cache = (key, out)
        return out

    def kept_runs(self, roi_ids=None):
        """The runs of the log worth saving: each that could have made a row
        of these ROIs (all by default) that is stored (`_makers`), and the
        newest run of steps that are not a chain's, which `resolved` falls
        back to when the project has no block of its own.

        The log grows with every run -- a *Measure all* that carried every
        result forward, a click that measured one ROI again -- and a run
        whose rows a later run of the same steps replaced says nothing a
        file needs: the results say how they were made, and the runs left
        are what checks them and names them (`groups`)."""
        ids = None if roi_ids is None else {str(i) for i in roi_ids}
        makers = self._makers()
        keep = set()
        for label, table in self.tables.items():
            used = {k for rid, k in zip(table.ids, table.step_of)
                    if k >= 0 and (ids is None or rid in ids)}
            for k in used:
                key = (label, digest(record_identity(table.steps[k])))
                keep.update(id(run) for run, _, _ in makers.get(key, ()))
        for run in reversed(self.runs):
            if not run.get("chain") and run.get("pipeline"):
                keep.add(id(run))
                break
        return [run for run in self.runs if id(run) in keep]

    # ---------------------------------------------- what chains measured
    def _owner(self, label, step):
        """The logged run a row of ``label`` made by ``step`` belongs to: the
        newest with that step (`_makers`), or None."""
        if not step:
            return None
        makers = self._makers().get((label, digest(record_identity(step))))
        return makers[0][0] if makers else None

    def groups(self) -> List[RunGroup]:
        """The results on the ROIs that the project's own steps did not
        make, by who made them: a `RunGroup` per chain (or script), newest
        first.

        A table is the project's when its label is one of the project's
        steps -- its rows are that step's, current or stale (`entries`).
        Any other row belongs to the newest logged run with its step
        (`_owner`), and the run's name (`run_name`) is its group: a chain run
        again, or one ROI measured again under its name, stays one group.
        Rows the log cannot place (a step no run has, the maths table) are
        in no group; their numbers are still in *measured values*."""
        own = {step.label for step in self.block_steps()}
        found: Dict[str, dict] = {}
        for label, table in self.tables.items():
            if label in own:
                continue
            by_step: Dict[int, List[str]] = {}
            for rid, k in zip(table.ids, table.step_of):
                if k >= 0 and rid in self.rois:
                    by_step.setdefault(k, []).append(rid)
            for k, ids in by_step.items():
                run = self._owner(label, table.steps[k])
                if run is None:
                    continue
                group = found.setdefault(run_name(run), {"labels": {}, "rois": {},
                                                         "runs": {}})
                group["labels"].setdefault(label, set()).add(id(run))
                group["rois"].update(dict.fromkeys(ids))
                group["runs"][id(run)] = run
        position = {id(run): n for n, run in enumerate(self.runs)}
        out = []
        for name, group in found.items():
            runs = sorted(group["runs"].values(), key=lambda r: -position.get(id(r), -1))
            order = {}
            for run in reversed(runs):          # the newest run's order wins
                for n, record in enumerate(run.get("pipeline") or []):
                    order[record.get("label")] = n
            labels = sorted(group["labels"], key=lambda l: (order.get(l, 1 << 30), l))
            rois = [i for i in self.rois if i in group["rois"]]
            out.append(RunGroup(name, labels, rois, runs))
        out.sort(key=lambda g: -position.get(id(g.runs[0]), -1))
        return out

    def run_steps(self, run) -> list:
        """A logged run's steps, ready to run (`pipeline.block_from_run`):
        what its results are drawn and measured again with.  A step whose
        plugin is not installed is left out (`pipeline.block_steps`)."""
        from . import pipeline as pipeline_module
        key = str(run.get("id") or id(run))
        if key not in self._run_steps:
            block = pipeline_module.block_from_run(run.get("pipeline") or [])
            self._run_steps[key] = pipeline_module.block_steps(block)
        return self._run_steps[key]

    def group_run(self, roi_id, group: RunGroup):
        """The run that made this ROI's results of ``group``: the newest of
        those that own one of its rows here; None when it has none here."""
        position = {id(run): n for n, run in enumerate(self.runs)}
        best = None
        for label in group.labels:
            table = self.tables.get(label)
            if table is None or roi_id not in table:
                continue
            run = self._owner(label, table.step(roi_id))
            if run is not None and run_name(run) == group.name and (
                    best is None or position.get(id(run), -1) > position.get(id(best), -1)):
                best = run
        return best

    def drawn(self, group: RunGroup) -> List[str]:
        """The steps of ``group`` whose figures the ROI results window shows:
        those ticked in the Regions tab (*draw*), kept in ``navigation`` by
        the group's name so a chain run again keeps them; every one until
        some are unticked -- only the tab looked at is drawn, so a tab costs
        nothing until it is opened."""
        chosen = (self.navigation.get("draw") or {}).get(group.name)
        return list(group.labels) if chosen is None else [
            label for label in group.labels if label in chosen]

    def set_drawn(self, name: str, labels) -> None:
        draw = dict(self.navigation.get("draw") or {})
        draw[name] = list(labels)
        self.navigation["draw"] = draw

    def group_states(self, roi_id, group: RunGroup) -> Dict[str, str]:
        """``{label: state}`` of ``group``'s steps on this ROI: "current",
        "stale", "failed" or "missing" -- as the project's own steps' titles
        say it (`latest`)."""
        stored = self.stored(roi_id)
        out = {}
        for label in group.labels:
            entry, step, current, _ = stored.get(label, (None, None, False, None))
            owner = self._owner(label, step) if entry is not None else None
            if owner is None or run_name(owner) != group.name:
                out[label] = "missing"          # not here, or another's row
            elif "error" in entry:
                out[label] = "failed"
            else:
                out[label] = "current" if current else "stale"
        return out

    def measure_group(self, group: RunGroup, roi_ids=None, **kw):
        """*Measure all* of a group: its newest run's steps again over these
        ROIs (every included one by default), what is current carried
        forward, the group's own results stored and logged under its name --
        the chain's block again, not the chain's other steps."""
        if not group.runs:
            raise ValueError(f"{group.name}: no run to measure with")
        steps = self.run_steps(group.runs[0])
        if not steps:
            raise ValueError(f"{group.name}: none of its steps is installed here")
        return self.evaluate(steps=steps, roi_ids=roi_ids, reuse=True,
                             chain=group.mark, labels=list(group.labels), **kw)

    def adopt_group(self, group: RunGroup):
        """*Add to per-region steps*: the steps of the group's newest run,
        with their recorded settings and labels, appended to the project's
        block, so they are the user's to edit and run from now on.  A step
        whose label the block already has is not added (the block's own is
        kept); ``(added, skipped)`` labels.  Refused while the block repeats
        over an id column: the group's results are on the ROIs."""
        from ..chain import BLOCK_ROIS
        from . import pipeline as pipeline_module
        if self.block.regions != BLOCK_ROIS:
            raise ValueError("the per-region steps repeat over "
                             f"{self.block.regions}, not the ROIs: set *for each* "
                             "to ROIs first")
        if not group.runs:
            raise ValueError(f"{group.name}: no run to take the steps from")
        taken = pipeline_module.block_from_run(group.runs[0].get("pipeline") or [])
        have = {step.title() for step in self.block.steps}
        added, skipped = [], []
        for step in taken.steps:
            if step.title() in have:
                skipped.append(step.title())
                continue
            self.block.steps.append(step)
            have.add(step.title())
            added.append(step.title())
        return added, skipped

    def browse_steps(self, roi_id, groups=None) -> List[Browse]:
        """What the ROI being looked at is drawn and measured with: the
        project's own steps, then each group with results on it and a step
        ticked to draw, with the steps of the run that made them -- each run
        as its own block, in its own scratch table, as it ran
        (`evaluate_one`).  A measurement after a filter in a chain is drawn
        again after the same filter."""
        own = self.block_steps()
        labels = [step.label for step in own]
        out = [Browse("", own, labels, labels)]
        for group in self.groups() if groups is None else groups:
            run = self.group_run(roi_id, group)
            if run is None:
                continue
            steps = self.run_steps(run)
            here = {step.label for step in steps}
            owned = [label for label in group.labels if label in here]
            drawn = [label for label in self.drawn(group) if label in here]
            if steps and owned:
                out.append(Browse(group.name, steps, drawn, owned,
                                  str(run.get("chain") or "")))
        return out

    def _row_state(self, label, entry, step, inputs, same_data):
        """``(current, run)`` for one stored row: whether it was measured on
        the ROI's data as it is now, by the run that made it, and that run
        (None when no logged run has its step).

        A row is signed with the step that made it and, in a block, the
        steps before it there that changed the table (`step_signature`):
        so it is checked against each logged run with its step, by the steps
        before it in that run -- a measurement after a filter is current
        while the ROI's data are, whatever the project's own steps are now.
        The newest run whose signature matches made it; when none does, the
        newest run with its step is the one it is out of date against."""
        if not (entry.get("signature") and step):
            return same_data, None        # stored without a step to check against
        identity = record_identity(step)
        makers = self._makers().get((label, digest(identity)), [])
        signature = entry["signature"]
        for run, _, before in makers:
            if signature == signed(inputs, identity, before):
                return True, run
        # a run the log does not have (a file's absorbed results, a step
        # renamed since): its step alone, as rows were signed before
        if (not any(not before for _, _, before in makers)
                and signature == digest({"inputs": inputs, "step": identity})):
            return True, None
        return False, makers[0][0] if makers else None

    def evaluation_steps(self, label, roi_ids=None):
        """The distinct steps that made the evaluation called ``label`` on these
        ROIs (all included ones by default): one, unless some ROIs were
        evaluated again with other settings and some not."""
        ids = self._included() if roi_ids is None else list(roi_ids)
        out = []
        for roi_id in ids:
            entry, step = self.evaluations(roi_id).get(label, (None, None))
            if step and step not in out:
                out.append(step)
        return out

    def labels(self, plugin=None, roi_ids=None):
        """The names of the current evaluations on these ROIs, newest
        evaluator first, optionally only those made by ``plugin``."""
        ids = self._included() if roi_ids is None else list(roi_ids)
        out = []
        for roi_id in ids:
            for label, (entry, step) in self.evaluations(roi_id).items():
                if label not in out and (plugin is None or step.get("plugin") == plugin):
                    out.append(label)
        return out

    def _included(self):
        return [i for i in self.ordered_ids() if self.rois[i].use]

    # ------------------------------------------------------------- order
    def ordered_ids(self) -> List[str]:
        """Every ROI id, in the order the list and the results show them:
        as sorted (`sort`), with any ROI added since after the rest; by
        number when unsorted.  An ROI keeps its number whatever the order."""
        if not self.order:
            return list(self.rois)
        known = [i for i in self.order if i in self.rois]
        placed = set(known)
        return known + [i for i in self.rois if i not in placed]

    def sort_rows(self) -> Dict[str, Dict[str, Any]]:
        """What a sort or a filter reads of each ROI: where it is (its
        centre, ``roi_x_nm`` and ``roi_y_nm``, and ``in_drawn_roi``), the newest stored values of every evaluation,
        current or not, and what its segmenter measured, named as in the
        results table, and its keywords."""
        from . import pipeline as pipeline_module
        inside = self.in_drawn_roi()
        out = {}
        for roi_id, roi in self.rois.items():
            steps = {}
            for label, table in self.tables.items():
                entry = table.entry(roi_id) if roi_id in table else None
                if entry and "values" in entry:
                    steps[label] = entry
            values = pipeline_module.merged_values({"steps": steps})
            values.update(segment_columns(roi, values))
            place = {"roi_x_nm": float(roi.center[0]), "roi_y_nm": float(roi.center[1]),
                     "in_drawn_roi": None if inside is None else inside[roi_id]}
            out[roi_id] = {**place, **values, **annotation_columns(roi, values, self.uses_angles)}
        return out

    def drawn_roi(self) -> Optional[Region]:
        """The ROI drawn in the render window, where an ROI's centre can be
        tested against it: None when nothing is drawn, or when the picture
        is of other columns than the positions (photons against frame), on
        which the ROIs' centres mean nothing."""
        session = self.session
        drawn = getattr(session, "roi", None)
        if not isinstance(drawn, Region):
            return None
        axes = getattr(session, "axes", None)
        if axes is not None and not getattr(axes(self.layer), "is_default", True):
            return None
        return drawn

    def in_drawn_roi(self) -> Optional[Dict[str, bool]]:
        """``{roi id: centre inside the drawn ROI}`` -- SMAP's UseSitesInROI
        -- or None when there is no drawn ROI to test (`drawn_roi`).  An ROI
        of a file the layer does not show is outside, whatever its centre:
        files share coordinates, and the drawn ROI was drawn on the files
        the picture shows."""
        drawn = self.drawn_roi()
        if drawn is None:
            return None
        shown = None
        layers = getattr(self.session, "layers", None) or []
        if layers:
            lay = layers[min(self.layer, len(layers) - 1)]
            shown = getattr(getattr(lay, "state", None), "files", None)
        ids = list(self.rois)
        if not ids:
            return {}
        centers = np.array([self.rois[i].center for i in ids], dtype=float)
        inside = np.asarray(drawn.mask(centers[:, 0], centers[:, 1]), dtype=bool)
        out = {}
        for roi_id, ok in zip(ids, inside):
            source = self.sources.get(self.rois[roi_id].file_id)
            if shown is not None and (source is None or source.number not in shown):
                ok = False
            out[roi_id] = bool(ok)
        return out

    def rows_of(self, roi_ids) -> np.ndarray:
        """Which rows of the session's table lie in any of these ROIs, as a
        mask: each ROI's shape in its own file, through that file's index,
        no filter deciding membership (`docs/regions.md`)."""
        locs = self.session.locs
        inside = np.zeros(len(locs), dtype=bool)
        for roi_id in roi_ids:
            roi = self.rois[roi_id]
            source = self.sources[roi.file_id]
            ungrouped = self.state(roi.file_id).tables.ungrouped
            found = self.members(roi, ungrouped.locs, ungrouped.index)
            in_file = self._file_mask(locs, source.number)
            inside[found if in_file is None else np.flatnonzero(in_file)[found]] = True
        return inside

    def sort_columns(self) -> List[str]:
        """The names a sort or a filter can use: every measured column, then
        the keyword lists."""
        names: List[str] = []
        for row in self.sort_rows().values():
            for name in row:
                if name not in names and name not in self.annotation_lists:
                    names.append(name)
        return sorted(names) + [n for n in self.annotation_lists if n not in names]

    def sort(self, keys) -> List[str]:
        """Order the ROIs by ``keys``, ``[(column, descending)]``
        (`order.sort_ids`); the order, which is also kept."""
        from .order import sort_ids
        numbers = {i: r.number for i, r in self.rois.items()}
        self.order = sort_ids(self.sort_rows(), keys, self.annotation_lists, numbers)
        return list(self.order)

    def sort_first(self, name: str, keyword: str) -> List[str]:
        """Order the ROIs with ``keyword`` of list ``name`` first, then the
        list's other keywords in its order, then those without one.  The
        plain sort by a list puts its first keyword first, which -- 704
        *single* of 746 -- moved nothing one could see."""
        from .order import sort_ids
        words = list(self.annotation_lists.get(name, []))
        lists = {**self.annotation_lists,
                 name: [keyword] + [w for w in words if w != keyword]}
        numbers = {i: r.number for i, r in self.rois.items()}
        self.order = sort_ids(self.sort_rows(), [(name, False)], lists, numbers)
        return list(self.order)

    def unsort(self) -> None:
        self.order = []

    def filter_rois(self, text: str, roi_ids=None) -> Dict[str, bool]:
        """Which ROIs meet ``text`` (`order.condition`), ``{id: bool}``,
        without changing anything; a name no ROI has is refused, since it is
        nearly always a typing error that would exclude every ROI."""
        from .order import condition
        test, names = condition(text)
        if "in_drawn_roi" in names and self.drawn_roi() is None:
            raise ValueError("in_drawn_roi needs an ROI drawn in the render window, "
                             "on the picture of positions")
        rows = self.sort_rows()
        known = set(self.sort_columns())
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"no ROI has {', '.join(map(repr, unknown))}: there is "
                             + (", ".join(sorted(known)) or "nothing measured yet"))
        ids = self.ordered_ids() if roi_ids is None else list(roi_ids)
        return {i: test(rows[i]) for i in ids}

    def stale_steps(self, roi_id, steps=None):
        """The steps of this ROI that would have to run to be sure."""
        steps = self.resolved(steps)
        states = self.entries(roi_id, steps)
        return [step for step in steps
                if states[step.label][1] != "current"]

    def needs_evaluation(self, steps=None, roi_ids=None):
        """Which included ROIs have a step that is not current."""
        steps = self.resolved(steps)
        ids = list(self.rois) if roi_ids is None else list(roi_ids)
        return [i for i in ids if self.rois[i].use
                and self.stale_steps(i, steps)]

    # -------------------------------------------------------------- running
    def evaluate(self, block=None, roi_ids=None, progress=None, steps=None,
                 reuse=False, chain="", report=None, stop=None, after=None,
                 tag=False, labels=None):
        """Run a block's steps over every included ROI.

        ``block`` is a `chain.Block`, or a list of `chain.Step`s, resolved
        here into steps; by default the project's own (`resolved`).  Each step contributes columns to a
        site's row, and a step that raises costs its own columns and not the
        ROI, nor the ROIs after it.

        With `reuse`, a step whose stored result is still current is copied
        forward instead of run again -- which is what "re-evaluate what
        changed" means: editing one evaluator's parameter costs that
        evaluator over the sites, not the whole pipeline over all of them.
        ``chain`` marks the run as a chain's (`chain.evaluate_sites`).
        ``progress(done, total)`` is told after every ROI; ``report(text)``
        gets the status line -- percentage, rate, time left
        (`region_runs.Progress`); ``stop`` (an Event, or a callable such as a
        dialog's ``wasCanceled``) ends the run between ROIs, keeping the ones
        measured.  ``after`` and ``tag`` are a block's (`_evaluate_record`);
        ``labels`` the steps whose results are stored, all by default
        (`evaluate_one`).
        """
        steps = self.resolved(steps, block)
        ids = list(self.rois) if roi_ids is None else list(roi_ids)
        ids = [i for i in ids if self.rois[i].use]
        from ..region_runs import Progress, stopped
        records = {}
        status = Progress(len(ids), report, progress, what="ROIs")
        for n, roi_id in enumerate(ids):
            if stopped(stop):
                break
            record, _, _ = self._evaluate_record(roi_id, steps, reuse=reuse,
                                                 after=after, tag=tag)
            records[roi_id] = record
            status(n + 1)
        run = self._log(steps, len(records), chain=chain,
                        stopped=len(records) < len(ids))
        self._store(records, steps, labels)
        # the records go back to the caller, who counts what failed; what
        # is kept of them is in `tables`
        return {**run, "records": records}

    def _log(self, steps, regions, **marks):
        """A run in the log: its pipeline, when, how many ROIs, and the
        marks given (``chain``, ``scope``) when they say something."""
        run = {"id": uuid4().hex, "time": datetime.now(timezone.utc).isoformat(),
               "pipeline": [step.as_record() for step in steps], "regions": regions,
               # what the steps after these measured, so that their rows'
               # signatures can be checked without the plugins (`run_changes`)
               "changes_table": [step.label for step in steps if changes_table(step)]}
        run.update({k: v for k, v in marks.items() if v})
        self.runs.append(run)
        return run

    def _store(self, records, steps, labels=None):
        """Records into the tables: each step's entry the ROI's row of the
        table named after the step, with the step's record beside it; only
        the steps in ``labels`` when given."""
        made = {step.label: step.as_record() for step in steps}
        for roi_id, record in records.items():
            for label, entry in (record.get("steps") or {}).items():
                if labels is not None and label not in labels:
                    continue
                table = self.tables.pop(label, None) or RegionTable(label)
                table.set(roi_id, entry, made.get(label), record.get("signature", ""))
                self.tables[label] = table          # newest last

    def _newest_first(self):
        return reversed(list(self.tables.items()))

    def _evaluate_record(self, roi_id, steps, reuse=False, force=(), run="stale",
                         after=None, tag=False):
        """One ROI: a complete record, and the results of what actually ran.

        `force` names steps to run even when their stored result is current,
        which is how a figure is got back: the numbers are in the record but
        a plot is a closure over the data it drew, and nothing in a file can
        bring that back -- unless the row kept what its figure is drawn from
        (`Plugin.keep`), which is then restored instead of measuring again.

        `run="forced"` runs nothing else -- a stored result that is out of
        date is carried forward as it is, still signed with what made it, so
        it goes on reading as out of date.  That is the ROI manager with
        re-evaluation turned off: scrolling a list stays free, and what is
        shown is what was measured, labelled for what it is.

        The steps run in one `RegionScratch`: a step that hands back a new
        table hands it to the steps after it.  So once a step has to run,
        every step before it that changes the table runs as well, whatever
        is stored.  ``after(roi_id, scratch, original)`` is told the region's
        tables at the end (a block's write-back); ``tag`` gives them the
        rows they came from.
        """
        from ..region_runs import RegionScratch
        roi = self.rois[roi_id]
        inputs = json.loads(json_text(self.inputs(roi)))
        wanted = self.signatures(steps, inputs)
        known = self.entries(roi_id, steps) if reuse else {}
        plan = []
        for step in steps:
            entry, state = known.get(step.label, (None, "missing"))
            keep = entry is not None and (state == "current" or run == "forced")
            plan.append([step, entry, state, keep])
        last = max((k for k, (step, _, _, keep) in enumerate(plan)
                    if not keep or step.label in force), default=-1)
        for k in range(last):
            if changes_table(plan[k][0]):
                plan[k][3] = False                   # its table is needed
        scratch = None
        record = {"inputs": inputs, "signature": digest(inputs),
                  "file_id": roi.file_id, "steps": {}}
        results = {}
        updated = []
        for step, entry, state, keep in plan:
            if keep and step.label not in force:
                record["steps"][step.label] = dict(entry)
                results[step.label] = None          # kept, so not drawn
                continue
            if keep and entry.get("kept") and not changes_table(step):
                # the figure from what the row kept: no measuring again
                try:
                    restored = step.plugin.restore(entry["kept"])
                except Exception:
                    restored = None
                if restored is not None:
                    record["steps"][step.label] = dict(entry)
                    results[step.label] = restored
                    continue
            if scratch is None:                     # only if something runs
                region = self.region(roi)
                scratch = RegionScratch(self._region_tables(roi, region), region,
                                        roi_id, tag=tag, frame=self.frame(roi))
                original = scratch.locs
            if state != "current":
                # a step re-run only for its figure tells nobody anything
                # new, and storing it again would grow the file per click
                updated.append(step.label)
            entry, result = self._one_step(step, scratch)
            entry["signature"] = wanted[step.label]
            record["steps"][step.label] = entry
            results[step.label] = result
        if after is not None and scratch is not None:
            after(roi_id, scratch, original)
        return record, results, updated

    def _one_step(self, step, scratch):
        """One evaluator on one ROI, as (what is recorded, what it returned).

        The record is data and outlives the session; the result is the live
        object, with the figures the evaluator drew, and is kept by nobody
        unless the caller wants it.  A failure is recorded, not raised.
        A new table the step hands back becomes the ROI's for the steps after
        it (`RegionScratch.apply`).
        """
        try:
            result = step.plugin.run(scratch.context(
                rois=self, grouping=step.plugin.grouping), step.settings)
            scratch.apply(result, step.label)
            # an ROI is looked at one by one: it keeps what its figures are
            # drawn from (an id column's regions do not, `evaluate_regions`)
            return region_entry(result, step.plugin, keep=True), result
        except Exception as error:
            return {"error": f"{type(error).__name__}: {error}"}, None

    def evaluate_one(self, roi_id, block=None, steps=None, reuse=False,
                     force=(), store=False, run="stale", labels=None, mark=""):
        """The pipeline on a single ROI, figures and all.

        What `evaluate` does per site, for the one site being looked at, and
        handing back each step's whole `Result` rather than only the numbers
        it recorded, and the labels of the steps whose stored result it
        replaced -- which is what lets the ROI manager draw what the
        evaluators drew while the list is walked through.

        `reuse` takes the stored numbers for the steps that are still current
        and runs only the rest, so that a list can be scrolled through
        without recomputing what has not changed; `force` runs a step anyway,
        for the figure of the tab being looked at.  With `store` the record
        joins the runs as a one-site run, which is what makes a re-evaluation
        on selection worth anything: without it the same stale step would be
        re-run on every visit and the site table would never catch up.  A
        step re-run only for its figure has nothing new to say and is not
        stored again.

        ``labels`` are the steps whose results are stored (all by default):
        a chain's group measured again stores its own steps' results, not
        those of a step before them that the project's own steps also have
        (`browse_steps`); ``mark`` is what the run is logged under, the
        group's, so its results stay the group's.
        """
        steps = self.resolved(steps, block)
        record, results, updated = self._evaluate_record(roi_id, steps, reuse=reuse,
                                                         force=force, run=run)
        if labels is not None:
            updated = [label for label in updated if label in labels]
        if store and updated:
            self._log(steps, 1, scope="site", chain=mark)
            self._store({roi_id: record}, steps, labels)
        return record, results, updated

    def measure_draft(self, roi, steps=None):
        """The steps on an ROI not yet added (`draft_roi`): ``(record,
        results)`` as `evaluate_one` hands them back, nothing stored or
        logged -- so a draft can be judged by its numbers before *Add*, and
        clicking on leaves no trace.  The draft stands in the list only for
        the run: everything that cuts out an ROI's data reads it from there.
        `adopt_draft` keeps the record once the ROI is added."""
        if roi.id in self.rois:
            raise ValueError("this ROI is added already: measure it with evaluate_one")
        steps = self.resolved(steps)
        self.rois[roi.id] = roi
        try:
            record, results, _ = self._evaluate_record(roi.id, steps)
        finally:
            self.rois.pop(roi.id, None)
        return record, results

    def adopt_draft(self, roi_id, record, steps=None) -> List[str]:
        """Store a draft's record (`measure_draft`) for the ROI added from it,
        as a one-ROI run, so *Add* does not measure again what was just
        measured.  Only the steps whose result still describes the ROI as
        added are kept -- same data, filters and shape (the record's
        signature) and the step's settings unchanged; the labels kept are
        handed back, and what is left out the next measurement runs."""
        roi = self.rois[roi_id]
        steps = self.resolved(steps)
        inputs = json.loads(json_text(self.inputs(roi)))
        if not record or record.get("signature") != digest(inputs):
            return []
        wanted = self.signatures(steps, inputs)
        entries = record.get("steps") or {}
        labels = [s.label for s in steps if s.label in entries
                  and entries[s.label].get("signature") == wanted[s.label]]
        if labels:
            self._log(steps, 1, scope="site")
            self._store({roi_id: record}, steps, labels)
        return labels

    def latest(self, roi_id, steps=None):
        """The newest result for this ROI, step by step, and what it is worth.

        ``(record, states)``: a record assembled from the newest entry of
        each step the pipeline would run, and ``{label: state}`` saying which
        of them is still current.  `None` when the ROI has nothing stored for
        any of those steps.

        Per step rather than per record, because the two things that go out
        of date do not go out of date together: moving an ROI invalidates all
        of its steps, editing one evaluator's parameter invalidates that
        evaluator over every ROI.
        """
        steps = self.resolved(steps)
        if not steps:
            # nothing resolves -- the evaluators that made these numbers are
            # not installed here.  Show what was stored rather than nothing,
            # and say that only the data behind it could be checked.
            data = digest(json.loads(json_text(self.inputs(self.rois[roi_id]))))
            record = {"file_id": self.rois[roi_id].file_id, "steps": {}}
            states = {}
            for label, table in self._newest_first():
                entry = table.entry(roi_id)
                if entry is not None:
                    record["steps"][label] = entry
                    states[label] = ("unverified" if table.data_signature(roi_id) == data
                                     else "stale")
            return (record, states) if states else (None, {})
        found = self.entries(roi_id, steps)
        # and what else has measured this ROI: a chain's evaluators, or a
        # renamed one that is no longer in the pipeline -- out of date ones
        # too, marked: a corner count that left the panel without a word
        # when the ROI moved read as never measured
        for label, (entry, _, current, _) in self.stored(roi_id).items():
            found.setdefault(label, (entry, "current" if current else "stale"))
        if all(entry is None for entry, _ in found.values()):
            return None, {label: state for label, (_, state) in found.items()}
        record = {"file_id": self.rois[roi_id].file_id,
                  "steps": {label: entry for label, (entry, _) in found.items()
                            if entry is not None}}
        return record, {label: state for label, (_, state) in found.items()}

    def results(self, steps=None, labels=None):
        """The site table: a row per included ROI that has results.

        A row holds what *Segment regions* measured on the ROI's candidate
        (`segment_columns`) and every evaluation the ROI has that still describes it
        (`evaluations`), whoever ran it -- the evaluation window's pipeline,
        a chain, a script -- the pipeline's first, then the rest by name.  A
        column keeps its plain name while one evaluation writes it, and is
        qualified with the evaluation's name when two do
        (`pipeline.merged_values`), so two settings of one evaluator run
        under two names read side by side.

        With ``labels`` only those evaluations are in it, so a column is
        called as its evaluator calls it: what an analysis of one evaluation
        reads (`plugins.roi.SiteAnalysisPlugin`).

        With ``steps`` the row is instead those steps only, and is left out
        while any of them is out of date or missing: what a pipeline would
        report, for a caller that wants exactly that.
        """
        from . import pipeline as pipeline_module
        if steps is not None:
            return self._pipeline_results(steps)
        order = {}
        try:
            order = {step.label: n for n, step in enumerate(self.resolved())}
        except Exception:
            pass
        rows = []
        for roi_id in self._included():
            found = self.evaluations(roi_id)
            names = sorted((l for l in found if labels is None or l in labels),
                           key=lambda l: (order.get(l, len(order)), l))
            values = pipeline_module.merged_values(
                {"steps": {label: found[label][0] for label in names}})
            roi = self.rois[roi_id]
            # what the segmenter measured is in the table too, unless the
            # table is of chosen evaluations only
            own = segment_columns(roi, values) if labels is None else {}
            if values or own:
                values = {**values, **own}
                rows.append({"roi_id": roi.number, "file_id": roi.file_id, **values,
                             **annotation_columns(roi, values, self.uses_angles)})
        return rows

    def _pipeline_results(self, steps):
        from . import pipeline as pipeline_module
        steps = self.resolved(steps)
        rows = []
        for roi in (self.rois[i] for i in self.ordered_ids()):
            if not roi.use:
                continue
            record, states = self.latest(roi.id, steps)
            if record is None or any(states.get(step.label) in ("stale", "missing", None)
                                     for step in steps):
                continue
            record = {**record, "steps": {step.label: record["steps"][step.label]
                                          for step in steps}}
            values = pipeline_module.merged_values(record)
            if values:
                rows.append({"roi_id": roi.number, "file_id": roi.file_id, **values,
                             **annotation_columns(roi, values, self.uses_angles)})
        return rows

    def find(self, file_id, plugin=None, settings=None, parameters=None):
        """Add the ROIs a segmentation plugin finds on one file.

        Each is included as the finder judged it (``use``); `evaluate` and
        `results` take every included ROI, as the GUI does.
        """
        origin, proposals = self.propose(file_id, plugin, settings, parameters)
        found = []
        for proposed in proposals:
            roi = self.add_roi(file_id, proposed["center"],
                               origin={**origin, **proposed["origin"]})
            roi.use = proposed["use"]
            found.append(roi)
        return found

    def add_preview(self) -> List[ROI]:
        """Add a segmenter's preview (`segment_preview`) as it stands: the
        ROIs it would remove go, its proposals become ROIs with the origin
        and *use* a run would give them, as one step of the ROI undo.

        The same as running the segmenter again with the same settings --
        which a minute's search on a large file makes worth avoiding, and
        which on a file whose filter has changed since would not give what
        was looked at.  Each site may carry the ROI's ``polygon``, ``ids``
        and ``spatial`` (*from an id column*)."""
        preview = self.segment_preview
        if preview is None:
            raise ValueError("there is no preview to add: run a segmenter's Preview")
        file_id = preview["file_id"]
        if file_id not in self.sources:
            raise ValueError("the file the preview was made on is gone")
        name = str(preview.get("method") or "preview").rsplit("/", 1)[-1]
        made = []
        with self.edit(name) as step:
            replaced = [i for i in preview.get("replaces") or () if i in self.rois]
            for roi_id in replaced:
                self.rois.pop(roi_id, None)
            for site in preview["sites"]:
                made.append(self.add_site(file_id, site, by=name))
            step.label = f"{name}: {len(made)} ROIs" + (
                f" for {len(replaced)}" if replaced else "")
        self.segment_preview = None
        return made

    def propose(self, file_id, plugin=None, settings=None, parameters=None,
                exclude=()):
        """``(origin, proposals)``: what `find` would add, adding nothing.

        Each proposal is ``{"center", "use", "origin"}``, the last what the
        finder measured, to go into the ROI's origin beside the provenance.
        The ROIs in `exclude` are left out of the ones the finder keeps its
        distance from -- the ones a run would remove first, so that a
        preview of a replacing run proposes what the run will add.
        """
        from ..plugins import settings_from, settings_values
        from ..plugins.segment import SegmentRegions
        if plugin is None:
            plugin = SegmentRegions()
        if settings is None:
            settings = settings_from(plugin.Settings, parameters or {})
        state = self.state(file_id)
        origin = {"method": getattr(plugin, "path", "") or getattr(plugin, "name", ""),
                  "version": str(getattr(plugin, "version", "1")),
                  "parameters": settings_values(settings),
                  "filters": state.filter.ranges, "grouped": self.grouped,
                  "group_settings": asdict(self.group_settings) if self.grouped else None}
        exclude = set(exclude)
        existing = [roi.center for roi in self.rois.values()
                    if roi.file_id == file_id and roi.id not in exclude]
        proposals = []
        for proposed in plugin.propose(state.locs[state.filter.indices], settings,
                                       existing):
            # a centre, or a dict for a finder that also judges what it found:
            # its "use", and what it measured, kept with the ROI's origin
            if isinstance(proposed, dict):
                proposals.append({"center": point(proposed["center"]),
                                  "use": bool(proposed.get("use", True)),
                                  "origin": dict(proposed.get("origin", {}))})
            else:
                proposals.append({"center": point(proposed), "use": True, "origin": {}})
        return origin, proposals

    def absorb_run(self, run):
        """A run as an older file kept it -- its records inside -- into the
        log and the tables; a run without records is only logged."""
        records = run.get("records") or {}
        header = {k: v for k, v in run.items() if k != "records"}
        header.setdefault("regions", len(records))
        self.runs.append(header)
        made = {s.get("label"): s for s in run.get("pipeline") or []}
        for roi_id, record in records.items():
            for label, entry in (record.get("steps") or {}).items():
                table = self.tables.pop(label, None) or RegionTable(label)
                table.set(roi_id, entry, made.get(label), record.get("signature", ""))
                self.tables[label] = table

    def tables_dict(self, roi_ids=None):
        """The tables as plain data, keeping only the rows of ``roi_ids``
        (all when None): what the project's JSON carries."""
        out = []
        for table in self.tables.values():
            doc = table.to_dict(roi_ids)
            if doc["ids"]:
                out.append(doc)
        return out

    # ------------------------------------------------------------- sources
    def sync(self) -> None:
        """Follow the session: files, filters, grouping.  Cheap when nothing moved."""
        locs = self.session.locs
        names = self.session.file_names() or (["(unsaved)"] if len(locs) else [])
        signature = (id(locs), len(locs), tuple(names))
        if self._built != signature:
            self._rebuild(names)
            self._built = signature
        layer = self.session.layers[self.layer_index()]
        self.filters = layer.ranges
        self.inverted = layer.inverted
        self.grouped = layer.grouped
        # so the manager's images look like the main view -- except for the
        # axes, which stay the positions: a site is a place, and a versatile
        # render is a picture of two columns rather than of anywhere
        self.render = replace(layer.state.settings, axes=RenderAxes())
        self.display = layer.state.display
        for source in self.sources.values():         # the states follow the layer
            if source.state is not None:
                self._apply(source)
            for i, state in source.layer_states.items():
                if i < len(self.session.layers) and not self.session.layers[i].is_image:
                    self._follow(state, self.session.layers[i])

    def layer_index(self) -> int:
        """The layer the ROIs follow, as `layer` names it: the first
        localization layer in place of an image layer or one not there."""
        layers = self.session.layers
        index = min(self.layer, len(layers) - 1)
        return self.session.first_locs_layer() if layers[index].is_image else index

    @staticmethod
    def _follow(state: ViewState, layer) -> None:
        """Put a session layer's bounds, grouping and look on a file's view
        of it: the axes stay the positions, as `sync` keeps them."""
        state.settings = replace(layer.state.settings, axes=RenderAxes())
        state.display = layer.state.display
        state.use_grouped = layer.grouped
        state.set_ranges(layer.ranges, layer.inverted)

    def _rebuild(self, names: List[str]) -> None:
        """Sources for the session's files, keeping the ids ROIs refer to."""
        by_number = {s.number: s for s in self.sources.values()}
        self.sources = {}
        self._states = {}
        for number, name in enumerate(names):
            info = self.session.files[number] if number < len(self.session.files) else None
            old = by_number.get(number)
            source = Source(old.id if old else f"file{number}", name,
                                   info.path if info else None, number)
            source.fingerprint = self._fingerprint(source)
            self.sources[source.id] = source
        # ROIs of files that are gone stay in the project but cannot be used
        self._states.clear()

    def _fingerprint(self, source: Source) -> str:
        """What an evaluation was run on: the data, not the file's name.

        Row count, column names and a sample of the positions -- enough to
        notice a corrected or refitted table, cheap enough to recompute on
        every staleness check, and unchanged by a rename or a "save as" --
        or by a save and reopen, which adds `filenumber` to a table that
        never came from a file (see `BOOKKEEPING`).  The columns written from
        regions' results (`region_runs.REGION_COLUMNS`) are not counted either:
        an ROI's number or its measured value written onto its localizations
        changes nothing it was measured on, and used to make the very
        evaluation it came from out of date.
        """
        from ..region_runs import unmeasured
        locs = self.session.locs
        written = set(unmeasured(locs))
        names = sorted((set(locs.columns) - written) | set(BOOKKEEPING))
        if not len(locs):
            return digest([0, names])
        rows = np.arange(len(locs))
        if "filenumber" in locs and len(self.sources) > 1:
            rows = rows[np.asarray(locs["filenumber"]) == source.number]
        sample = rows[:: max(1, len(rows) // 512)][:512]
        values = [np.asarray(locs[c])[sample] for c in ("x_nm", "y_nm") if c in locs]
        return digest([len(rows), names,
                       [np.round(v.astype(float), 3).tolist() for v in values]])

    def _slice(self, source: Source) -> Localizations:
        locs = self.session.locs
        if "filenumber" not in locs or len(self.sources) <= 1:
            return locs
        return locs[np.asarray(locs["filenumber"]) == source.number]

    @property
    def group_settings(self) -> GroupSettings:
        """The session's: there is one grouped table, and the ROIs see it."""
        return self.session.group_settings

    def _apply(self, source: Source) -> None:
        """Put the layer's bounds, grouping and look on this source's state."""
        state = source.state
        if state is None:
            return
        settings, display = getattr(self, "render", None), getattr(self, "display", None)
        if settings is not None:
            state.settings, state.display = settings, display
        state.tables.settings = self.session.group_settings
        state.use_grouped = self.grouped
        state.set_ranges(self.filters, getattr(self, "inverted", ()))

    def _tables(self, source: Source) -> Tables:
        """The tables an ROI of this file looks at.  One file: the session's
        own, grouped table and all.  One of several: its rows of the session's
        table, and of the session's grouped table -- linking never joins two
        files (`GroupSettings.block_fields`), so those rows are what linking
        the file alone would give, without linking anything again."""
        session = self.session
        if "filenumber" not in session.locs or len(self.sources) <= 1:
            return session.tables

        def link(settings, attach_columns, number=source.number):
            # this file linked, if it is not yet: a session links file by file
            grouped = session.tables.grouped(files=[number]).locs
            if "filenumber" not in grouped:
                return grouped
            return grouped[np.asarray(grouped["filenumber"]) == number]
        return Tables(self._slice(source), session.group_settings, link=link)

    def state(self, file_id) -> ViewState:
        """The data an ROI of this file sees: the session's rows for that file,
        under the layer's filter and grouping."""
        source = self.sources[file_id]
        if source.state is None:
            source.state = ViewState(tables=self._tables(source))
            self._apply(source)
        return source.state

    def view(self, file_id) -> tuple:
        """The session's layers as the panes draw file ``file_id``: what the
        main view shows of that file, so the two look alike.

        A `LayerSnapshot` per layer, in order, for `render_panels` to add up.
        Each visible localization layer that shows this file is its own view
        of the file's rows, under that layer's bounds, grouping and look --
        the layer the ROIs follow being `state`; image layers are drawn as
        they are, and hidden layers are left out, as there.  A layer showing
        other files only is left out too: drawn with its own files it put
        another file's molecules over this file's ROIs, and with this file's
        it showed what the main view does not.  When that leaves no
        localization layer, the one the ROIs follow is drawn regardless, as
        before: a pane with nothing in it is no use for placing ROIs.  The
        axes are the positions whatever the layers' (`sync`).
        """
        from ..layer_state import LayerSnapshot, snapshot_layer
        source = self.sources[file_id]
        primary = self.layer_index()
        out, drawn = [], False
        for i, layer in enumerate(self.session.layers):
            if not layer.visible or layer.is_image:
                out.append(snapshot_layer(layer))
                continue
            if layer.files is not None and source.number not in layer.files:
                out.append(LayerSnapshot(name=layer.name, visible=False))
                continue
            if i == primary:
                state = self.state(file_id)
            else:
                state = source.layer_states.get(i)
                if state is None:
                    state = ViewState(tables=self.state(file_id).tables)
                    self._follow(state, layer)
                    source.layer_states[i] = state
            out.append(state.snapshot(name=layer.name))
            drawn = True
        if not drawn:
            out[primary] = self.state(file_id).snapshot(
                name=self.session.layers[primary].name)
        return tuple(out)

    # ------------------------------------------------ measuring in an ROI
    def _file_mask(self, locs: Localizations, number: int) -> Optional[np.ndarray]:
        """Which rows of ``locs`` are file ``number``'s; None when all are."""
        if "filenumber" not in locs or len(self.sources) <= 1:
            return None
        key = (id(locs), len(locs), number)
        if key not in self._file_masks:
            if len(self._file_masks) > 16:
                self._file_masks.clear()
            self._file_masks[key] = np.asarray(locs["filenumber"]) == number
        return self._file_masks[key]

    def session_rows(self, roi) -> np.ndarray:
        """The ROI's rows of the session's table, the localizations: found
        through its file's own index, as every region context's are."""
        source = self.sources[roi.file_id]
        ungrouped = self.state(roi.file_id).tables.ungrouped
        found = self.members(roi, ungrouped.locs, ungrouped.index)
        in_file = self._file_mask(self.session.locs, source.number)
        return found if in_file is None else np.flatnonzero(in_file)[found]

    def _region_tables(self, roi, region):
        """Every localization layer of the session, cut to the ROI.

        The rows are found through the file's own index (the ROI belongs to
        one file) and are rows of the session's table; each layer's
        selection is its own filter over them -- not the session's
        selection, which is cut to the drawn ROI and the slab -- and its
        grouped table is offered, cut the same way, where it has a current
        one.  The ROI manager's own state for the file decides nothing here
        but where to look.
        """
        from ..plugins import Selection
        session = self.session
        source = self.sources[roi.file_id]
        rows = self.session_rows(roi)
        # linked here if a layer shows blinks and nothing defers it;
        # otherwise offered only where it is current.  Before the rows are
        # cut: linking writes `group_id` onto the localizations, and a cut
        # taken first lacked it, so the blinks could not be traced back
        here = [source.number]          # the ROI's file, whatever the layers show
        locsets = {i: (session.tables.available(files=here) if lay.grouped else
                       session.tables.peek_grouped() if session.tables.covers(here)
                       else None)
                   for i, lay in enumerate(session.layers) if not lay.is_image}
        frame = self.frame(roi)
        locs = with_frame(session.locs[rows], frame)
        tables = {}
        where = self.describe(roi)
        # not the region filter, nor bounds on values written from regions:
        # an ROI is measured whatever its results (`region_runs.unmeasured`)
        from ..region_runs import unmeasured
        skip = unmeasured(session.locs)
        for i, lay in enumerate(session.layers):
            if lay.is_image:
                continue
            mask = np.asarray(lay.selection(i, skip).mask, dtype=bool)
            entry = {"ungrouped": (locs, Selection(mask[rows], layer=i, roi=region,
                                                   name=f"{lay.name}, {where}"))}
            locset = locsets[i]
            if locset is not None:
                keep = self._file_mask(locset.locs, source.number)
                g = self._blinks(roi, region, locset, keep, rows)
                entry["grouped"] = (with_frame(locset.locs[g], frame), Selection(
                    np.asarray(lay.state.filter_for(locset).mask_without(*skip),
                               dtype=bool)[g],
                    layer=i, roi=region, name=f"{lay.name}, blinks merged, {where}"))
            tables[i] = entry
        layer = min(self.layer, len(session.layers) - 1)
        if session.layers[layer].is_image:
            layer = session.first_locs_layer()
        return tables, rows, layer, session

    def _blinks(self, roi, region, locset, keep, rows) -> np.ndarray:
        """The grouped table's rows of an ROI.  Of a shape alone, the blinks
        inside it, as before; of an id or a range, the blinks its
        localizations (``rows`` of the session's table) belong to, through
        ``group_id`` -- a blink's merged values (a mean of the ids, its first
        frame) would decide membership otherwise -- so a blink half in the
        frame range is in it, as a blink across two regions is in both."""
        if not roi.narrowed:
            return rows_in(locset.locs, locset.index, region, keep)
        locs = self.session.locs
        if "group_id" not in locs or "group_id" not in locset.locs:
            return self.members(roi, locset.locs, locset.index, keep)
        wanted = np.unique(np.asarray(locs["group_id"])[rows])
        g = self.lookup(locset.locs, "group_id").rows(wanted)
        return g if keep is None else g[np.asarray(keep)[g]]

    # --------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        """The project as JSON-compatible data, for the localization file."""
        # an ROI of an id or a range is written as format 2, which a smappy
        # from before refuses rather than reading it as the circle round its
        # centre; a project of shapes alone stays 1, readable by either
        narrowed = any(r.narrowed for r in self.rois.values())
        return {"format_version": FORMAT_VERSION if narrowed else 1,
                "size_nm": self.size_nm, "shape": self.shape,
                "preview_nm": self.preview_nm, "tile_nm": self.tile_nm,
                "rotate": self.rotate,
                "navigation": self.navigation,
                "annotation_lists": self.annotation_lists,
                "line_names": self.line_names,
                "range_columns": self.range_columns,
                "order": [i for i in self.order if i in self.rois],
                "sources": [{"id": s.id, "number": s.number, "name": s.name}
                            for s in self.sources.values()],
                "rois": [asdict(r) for r in self.rois.values()],
                "next_number": self.next_number,
                "runs": self.kept_runs(self.rois),
                # the results, a columnar table per evaluation (`RegionTable`)
                "tables": self.tables_dict(self.rois),
                # the block is provenance for the columns in `runs`, so it
                # is saved with them rather than only in the workspace
                "block": self.block.to_dict()}

    def from_dict(self, doc: Optional[dict]) -> None:
        """Restore ROIs, runs and navigation saved with a file."""
        self.rois = {}
        self.next_number = 1
        self.runs = []
        # another log: what was built from the last one goes with it (a list
        # made now may be given the freed one's id)
        self._makers_cache = None
        self._run_steps = {}
        self.tables = {}
        self.navigation = {}
        self.rotate = False
        self.set_annotation_lists(DEFAULT_ANNOTATION_LISTS)
        self.line_names = [LINE]
        self.range_columns = list(DEFAULT_RANGES)
        self.order = []
        from ..chain import Block
        self.block = Block()
        self.segment_preview = None
        self.history.clear()        # another file's edits
        if not doc:
            return
        doc = json.loads(json_text(doc)) if not isinstance(doc, dict) else doc
        if doc.get("format_version", FORMAT_VERSION) > FORMAT_VERSION:
            raise ValueError("this file's ROIs were written by a newer smappy")
        self.set_geometry(doc.get("size_nm", self.size_nm), doc.get("shape", self.shape))
        self.preview_nm = float(doc.get("preview_nm", 0.0) or 0.0)
        self.set_tiles(doc.get("tile_nm", 0.0) or 0.0)
        self.navigation = dict(doc.get("navigation", {}))
        self.rotate = bool(doc.get("rotate", False))
        self.set_annotation_lists(doc.get("annotation_lists", DEFAULT_ANNOTATION_LISTS))
        self.set_line_names(doc.get("line_names", [DIRECTION]))
        self.set_range_columns(doc.get("range_columns", DEFAULT_RANGES))
        self.order = [str(i) for i in doc.get("order", [])]
        # ids the file used, mapped onto the files this session has
        by_number = {s.number: s for s in self.sources.values()}
        remap = {}
        for saved in doc.get("sources", []):
            source = by_number.get(saved.get("number"))
            if source is not None:
                remap[saved["id"]] = source.id     # the name stays the session's
        if self.navigation.get("file") in remap:
            self.navigation["file"] = remap[self.navigation["file"]]
        for saved in doc.get("rois", []):
            roi = ROI.from_dict(saved)
            roi.file_id = remap.get(roi.file_id, roi.file_id)
            if roi.file_id in self.sources:
                self.rois[roi.id] = roi
        self.number_rois(doc.get("next_number"))
        for run in doc.get("runs", []):
            records = {i: r for i, r in (run.get("records") or {}).items()
                       if i in self.rois}
            self.absorb_run({**run, "records": records})
        for saved in doc.get("tables", []):
            table = RegionTable.from_dict(saved)
            table.keep_only(self.rois)
            if len(table):
                self.tables[table.label] = table
        self.block = block_from(doc)
        self.runs = self.kept_runs()      # a file from before runs were pruned
        self._makers_cache = None

    # ---------------------------------------------------------------- misc
    @property
    def preview_width(self) -> float:
        """What the ROI image covers, in nm."""
        # twice the ROI: its surroundings, with the structure still filling
        # the picture (three times left it small)
        return self.preview_nm or 2.0 * self.size_nm

    def rois_of(self, file_id) -> List[ROI]:
        return [r for r in self.rois.values() if r.file_id == file_id]

    def file_number(self, file_id) -> int:
        source = self.sources.get(file_id)
        return source.number + 1 if source is not None else 0

    def source_of(self, number: int) -> Optional[Source]:
        return next((s for s in self.sources.values() if s.number == number), None)


def with_frame(locs: Localizations, frame: SiteFrame) -> Localizations:
    """A region's table with its frame's columns, `SITE_X` and `SITE_Y`,
    beside the absolute ones: a new table over the same arrays, so the
    session's own never carries them."""
    if "x_nm" not in locs or "y_nm" not in locs:
        return locs
    u, v = frame.columns(locs["x_nm"], locs["y_nm"])
    return Localizations({**locs.columns, SITE_X: u, SITE_Y: v}, dict(locs.metadata))


def block_from(doc: dict):
    """The project's block as a saved project holds it: ``block``, a
    `chain.Block`'s own form, or -- in a file from before the project held
    one -- its steps as ``pipeline`` (workspace instances, a block among them
    as ``plugin: Chain/Block`` with its ``chain``) and its own fields as
    ``block_options``.  Read tolerantly: a file outlives the code that wrote
    it, and a step that cannot be read costs that step."""
    from ..chain import Block, ChainError, Step
    if isinstance(doc.get("block"), dict):
        try:
            return Block.from_dict(doc["block"])
        except ChainError:
            return Block()
    options = doc.get("block_options") or {}
    steps = []
    for raw in doc.get("pipeline") or []:
        if not isinstance(raw, dict) or not raw.get("plugin"):
            continue
        enabled = bool(raw.get("enabled", True))
        try:
            if raw["plugin"] == "Chain/Block" and isinstance(raw.get("chain"), dict):
                inner = Block.from_dict(raw["chain"])
                inner.label = str(raw.get("label") or "") or inner.label
                inner.enabled = enabled
                steps.append(inner)
                continue
        except ChainError:
            continue
        values = raw.get("values")
        steps.append(Step(plugin=str(raw["plugin"]), label=str(raw.get("label") or ""),
                          values=dict(values) if isinstance(values, dict) else {},
                          enabled=enabled))
    own = {k: options[k] for k in ("regions", "write_back", "write_values", "merge")
           if k in options}
    try:
        block = Block.from_dict({**own, "steps": []})
    except ChainError:
        block = Block()
    block.steps = steps
    return block
