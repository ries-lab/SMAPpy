"""Several channels on one frame: where each is, and how it maps onto the first.

This is the one layer that knows the geometry: it sits right after the
loader (`ChannelSource`), and everything after it -- detection, the fit,
registration, drift -- sees only the channels, (n, C, h, w), and maps
between them.  Three parameters, each with its own owner and lifetime:

* **the geometry** -- each channel's rectangle *on the camera chip*, in whole
  pixels, and its mirror -- belongs to the microscope (`microscope_db`) and
  is coarse.  On the chip rather than on the frame, it holds for any camera
  ROI: the layer takes the ROI's corner off (`ChannelLayout.on_camera`);
* **the registration** -- a projective map of each channel's pixels onto
  channel 0's, after the cut and the flip -- belongs to a calibration (the
  model, or beads, `register_channels`) and is fine.  After the flip it is
  close to the identity: a shift of a pixel or two, a scale and a rotation a
  few per mille from 1 and 0 (`describe_map`, which reads it about the
  channel's centre, where the shift does not mix with the rest).  A
  rectangle placed a pixel off costs nothing: the registration's shift takes
  it up, which is what lets the geometry be coarse and stable;
* **the drift** -- a shift of each channel over time -- belongs to the
  acquisition (`multichannel.ChannelDrift`).

A dual-colour splitter is the same three: two rectangles, one flipped, a map
near the identity (`docs/4pi.md`, M8).

A 4Pi microscope records four phase images of every molecule, a two-colour
splitter two: the same field of view seen more than once, in rectangles of
the camera frame -- or in separate files, which the readers put side by side
in one frame (`smappy.io.quadrants`), so that everything that handles frames
(the camera, the frame view, the raw frames kept with the table) keeps
handling one frame.  A `ChannelLayout` says, for each channel,

* the rectangle of the frame it occupies, ``(x, y, width, height)``;
* whether it is mirrored, in x or y, against the first -- undone when the
  rectangle is cut, which is exact: a flip moves pixels, it does not
  resample them; and
* the map from its pixels (after the flip) onto channel 0's: a 3x3
  projective matrix on column vectors ``(x, y, 1)``, identity for channel 0.
  After the flip what is left is nearly a translation, which is what the
  fitter's diagonal link represents well (`smappy.dualfit._linearise`).

Channel 0 is the reference: positions are reported in its pixels, and the
other channels' ROIs are cut where the map puts the molecule.

The channels need not be one size: a dual-colour splitter's seam is where it
was measured or typed, not always in the middle.  A block keeps one array,
the smaller channels padded at their far side, and each channel's own size
(`ChannelLayout.sizes`) says where its pixels end.  A camera ROI may cut into
a channel: what is left is smaller, and ``origins`` says where its first
pixel lies in the channel's whole rectangle, so that the maps -- measured
between whole rectangles -- and the positions reported keep their meaning
whatever ROI the movie was taken with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .params import param


@dataclass
class ChannelLayout:
    regions: List[Tuple[int, int, int, int]]          # (x, y, width, height) per channel
    flips: List[Tuple[bool, bool]] = None             # (flip x, flip y) per channel
    maps: List[np.ndarray] = None                     # channel c -> channel 0, 3x3
    name: str = ""
    #: per channel, where the first pixel of its rectangle as cut lies in its whole rectangle (after the
    #: flip): (0, 0) unless a camera ROI cut into it (`on_camera`).  The maps are between whole rectangles.
    origins: List[Tuple[int, int]] = None
    #: per channel, a map that is not projective -- a dual-colour registration's polynomial -- with
    #: ``to_reference`` and ``to_channel`` between whole rectangles, used in place of ``maps``, which then
    #: hold its projective part for what wants a matrix (`describe_map`).  Not kept in the record.
    warps: list = None
    _inverse: list = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.regions = [tuple(int(v) for v in r) for r in self.regions]
        n = len(self.regions)
        if not 1 <= n <= 4:
            raise ValueError("a layout has one to four channels")
        if any(w <= 0 or h <= 0 for _, _, w, h in self.regions):
            raise ValueError(f"a channel's rectangle is empty: {self.regions}")
        self.flips = [tuple(bool(v) for v in f) for f in (self.flips or [(False, False)] * n)]
        self.origins = [tuple(int(v) for v in o) for o in (self.origins or [(0, 0)] * n)]
        maps = self.maps if self.maps is not None else [np.eye(3)] * n
        self.maps = [np.asarray(m, float).reshape(3, 3) for m in maps]
        self.warps = list(self.warps) if self.warps is not None else [None] * n
        if len(self.flips) != n or len(self.maps) != n or len(self.origins) != n or len(self.warps) != n:
            raise ValueError("one flip, one map and one origin per channel")
        self._inverse = [np.linalg.inv(m) for m in self.maps]

    @property
    def n_channels(self) -> int:
        return len(self.regions)

    @property
    def sizes(self) -> List[Tuple[int, int]]:
        """Each channel's own (width, height)."""
        return [r[2:] for r in self.regions]

    @property
    def size(self) -> Tuple[int, int]:
        """A block's channel (width, height): the largest channel's, the others padded to it."""
        return (max(w for w, _ in self.sizes), max(h for _, h in self.sizes))

    @property
    def same_size(self) -> bool:
        return len(set(self.sizes)) == 1

    # ---------------------------------------------------------------- cutting
    def cut(self, frames: np.ndarray) -> np.ndarray:
        """(n, H, W) frames -> (n, C, h, w) channels, each flipped to match
        channel 0; a channel smaller than the block padded with zeros beyond
        its own size."""
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        W, H = self.size
        out = []
        for (x, y, w, h), (fx, fy) in zip(self.regions, self.flips):
            if y + h > frames.shape[-2] or x + w > frames.shape[-1]:
                raise ValueError(f"the channel at x={x}, y={y} ({w} x {h}) does not fit "
                                 f"in the {frames.shape[-1]} x {frames.shape[-2]} frame")
            part = frames[:, y:y + h, x:x + w]
            if fx:
                part = part[:, :, ::-1]
            if fy:
                part = part[:, ::-1, :]
            if (w, h) != (W, H):
                part = np.pad(part, ((0, 0), (0, H - h), (0, W - w)))
            out.append(part)
        return np.stack(out, axis=1)

    def fits(self, shape: Tuple[int, int]) -> bool:
        """Whether every rectangle lies inside a frame of ``shape`` (height, width)."""
        return all(y + h <= shape[0] and x + w <= shape[1] for x, y, w, h in self.regions)

    # ---------------------------------------------------------------- mapping
    def to_reference(self, channel: int, xy) -> np.ndarray:
        """Channel ``channel``'s pixel positions (n, 2), in channel 0's."""
        warp = self.warps[channel]
        if not self._cut_into and warp is None:
            return _apply(self.maps[channel], xy)
        xy = np.asarray(xy, float).reshape(-1, 2) + self.origins[channel]
        out = warp.to_reference(xy) if warp is not None else _apply(self.maps[channel], xy)
        return out - self.origins[0]

    def to_channel(self, channel: int, xy) -> np.ndarray:
        """Channel 0's pixel positions (n, 2), in channel ``channel``'s."""
        warp = self.warps[channel]
        if not self._cut_into and warp is None:
            return _apply(self._inverse[channel], xy)
        xy = np.asarray(xy, float).reshape(-1, 2) + self.origins[0]
        out = warp.to_channel(xy) if warp is not None else _apply(self._inverse[channel], xy)
        return out - self.origins[channel]

    @property
    def _cut_into(self) -> bool:
        return any(self.origins[c] != (0, 0) for c in range(self.n_channels))

    def on_frame(self, channel: int, xy) -> np.ndarray:
        """A channel's pixel positions back on the frame, the flip undone:
        where to draw them over the raw frame."""
        xy = np.asarray(xy, float).reshape(-1, 2).copy()
        x0, y0, w, h = self.regions[channel]
        fx, fy = self.flips[channel]
        if fx:
            xy[:, 0] = w - 1 - xy[:, 0]
        if fy:
            xy[:, 1] = h - 1 - xy[:, 1]
        return xy + (x0, y0)

    def frame_matrix(self, channel: int) -> np.ndarray:
        """`on_frame` as a 3x3: a channel's own pixels onto the frame."""
        x, y, w, h = self.regions[channel]
        fx, fy = self.flips[channel]
        return np.array([[-1. if fx else 1., 0., x + (w - 1 if fx else 0)],
                         [0., -1. if fy else 1., y + (h - 1 if fy else 0)],
                         [0., 0., 1.]])

    def nominal_map(self, channel: int) -> np.ndarray:
        """3x3, channel ``channel``'s positions on the frame onto channel 0's: its own pixels, the
        layout's map, back on the frame.  For a split's halves with no map, where a molecule's
        second image would be if the splitter were perfect -- the start a registration refines."""
        return self.frame_matrix(0) @ self.maps[channel] @ np.linalg.inv(self.frame_matrix(channel))

    def channel_at(self, x, y) -> np.ndarray:
        """Which channel's rectangle each frame position (x, y) lies in, -1 for none."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.full(x.shape, -1, np.int8)
        for c, (rx, ry, w, h) in enumerate(self.regions):
            inside = (x >= rx - 0.5) & (x < rx + w - 0.5) & (y >= ry - 0.5) & (y < ry + h - 0.5)
            out[inside & (out < 0)] = c
        return out

    def from_frame(self, channel: int, xy) -> np.ndarray:
        """Positions on the frame, in a channel's own pixels: `on_frame` undone."""
        xy = np.asarray(xy, float).reshape(-1, 2) - self.regions[channel][:2]
        _, _, w, h = self.regions[channel]
        fx, fy = self.flips[channel]
        if fx:
            xy[:, 0] = w - 1 - xy[:, 0]
        if fy:
            xy[:, 1] = h - 1 - xy[:, 1]
        return xy

    def frame_extent(self, channel: int) -> Tuple[float, float, float, float]:
        """``imshow``'s extent (left, right, bottom, top) that draws a channel's own image where it
        lies on the frame, its flip undone: pixel centres on whole frame pixels."""
        x, y, w, h = self.regions[channel]
        fx, fy = self.flips[channel]
        left, right = x - 0.5, x + w - 0.5
        top, bottom = y - 0.5, y + h - 0.5
        return ((right, left) if fx else (left, right)) + ((top, bottom) if fy else (bottom, top))

    # ---------------------------------------------------------------- record
    def to_dict(self) -> dict:
        out = {"name": self.name, "regions": [list(r) for r in self.regions],
               "flips": [list(f) for f in self.flips],
               "maps": [m.tolist() for m in self.maps]}
        if self._cut_into:
            out["origins"] = [list(o) for o in self.origins]
        return out

    @classmethod
    def from_dict(cls, record: dict) -> "ChannelLayout":
        return cls([tuple(r) for r in record["regions"]],
                   [tuple(f) for f in record.get("flips") or []] or None,
                   [np.asarray(m) for m in record.get("maps") or []] or None,
                   record.get("name", ""),
                   [tuple(o) for o in record.get("origins") or []] or None)

    def with_maps(self, maps: Sequence[np.ndarray]) -> "ChannelLayout":
        return ChannelLayout(self.regions, self.flips, list(maps), self.name, self.origins)

    def _with(self, regions, origins) -> "ChannelLayout":
        return ChannelLayout(regions, self.flips, self.maps, self.name, origins, self.warps)

    def on_camera(self, roi_offset=(0, 0), shape: Optional[Tuple[int, int]] = None,
                  cut_into: bool = False) -> "ChannelLayout":
        """The layout on the frames of a camera ROI whose corner is at
        ``roi_offset`` on the chip: every rectangle moved by it.  The maps
        are between channel images and do not change.

        With ``cut_into``, a ROI may cut into a channel -- at its corner, or,
        given the frames' ``shape`` (height, width), at its far side: what is
        left of the channel is cut, and its ``origins`` keep where it lies in
        the whole rectangle.  Without it such a ROI is refused, as 4Pi's
        geometry wants every channel whole."""
        ox, oy = (int(round(v)) for v in roi_offset)
        regions, origins = [], []
        for (x, y, w, h), (fx, fy), (px, py) in zip(self.regions, self.flips, self.origins):
            x, y = x - ox, y - oy
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = x + w, y + h
            if shape is not None and cut_into:
                x2, y2 = min(x2, shape[1]), min(y2, shape[0])
            if (x1, y1, x2, y2) != (x, y, x + w, y + h) and not cut_into:
                raise ValueError(f"the camera ROI, at ({ox}, {oy}) on the chip, cuts off a channel "
                                 f"of {self.name or 'the layout'}")
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"the camera ROI, at ({ox}, {oy}) on the chip, leaves nothing of a "
                                 f"channel of {self.name or 'the layout'}")
            # where the first pixel of what is left lies in the whole rectangle, after the flip: a
            # flipped channel's first pixel is at the far side of what is left
            left, top = x1 - x, y1 - y
            nw, nh = x2 - x1, y2 - y1
            origins.append((px + (w - nw - left if fx else left), py + (h - nh - top if fy else top)))
            regions.append((x1, y1, nw, nh))
        return self._with(regions, origins)


def split_halves(arrangement: dict, roi, name: str = "") -> ChannelLayout:
    """A two-way split as a layout on the chip, for frames with camera ROI ``roi`` (x0, y0, width,
    height): the arms' ``regions`` by half where the arrangement has them (a microscope's entry,
    `microscope_db.Microscope.arrangement`), else the frame cut at
    ``arrangement["split_position"]`` -- a chip position, None for the frame's middle -- along the
    ``layout``'s axis.  The ``main_channel`` half first; the other flipped against it as the
    halves' ``mirrors`` say, else along the split's axis when ``mirrored``.  The words are the
    chip settings' (`calibrate.dual.resolve_arrangement`)."""
    x0, y0, width, height = (int(v) for v in roi)
    across = arrangement["layout"].startswith("right-left")
    halves = ("left", "right") if across else ("upper", "lower")
    main = arrangement["main_channel"]
    other = halves[1] if main == halves[0] else halves[0]
    regions = arrangement.get("regions")
    if regions:
        rects = [tuple(int(v) for v in regions[main]), tuple(int(v) for v in regions[other])]
    else:
        start, extent = (x0, width) if across else (y0, height)
        split = arrangement.get("split_position")
        split = int(round(start + extent / 2 if split is None else split))
        if not start < split < start + extent:
            raise ValueError(f"the split at {split} px is outside the frame "
                             f"({start} to {start + extent} px)")
        if across:
            low, high = (x0, y0, split - x0, height), (split, y0, x0 + width - split, height)
        else:
            low, high = (x0, y0, width, split - y0), (x0, split, width, y0 + height - split)
        rects = [low, high] if main == halves[0] else [high, low]
    mirrors = arrangement.get("mirrors")
    if mirrors:
        a, b = str(mirrors.get(main) or ""), str(mirrors.get(other) or "")
        flip = (("x" in a) != ("x" in b), ("y" in a) != ("y" in b))
    else:
        mirrored = arrangement.get("mirrored", arrangement["layout"].endswith("mirrored"))
        flip = (across, not across) if mirrored else (False, False)
    return ChannelLayout(rects, [(False, False), flip], name=name)


def describe_map(matrix, size: Tuple[int, int]) -> dict:
    """A channel's map read about its centre: the shift there (px), the
    scale along x and y, the rotation (mrad) and the projective part's
    largest effect at a corner (px).  What a registration is worth looking
    at, in the units it is near: a map read about the corner would mix a
    rotation of a few mrad into a shift of a pixel."""
    w, h = size
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    m = np.asarray(matrix, float) / matrix[2, 2]
    centre = _apply(m, c[None])[0]
    step = 1.0
    jx = (_apply(m, (c + [step, 0])[None])[0] - centre) / step
    jy = (_apply(m, (c + [0, step])[None])[0] - centre) / step
    affine = np.eye(3)
    affine[:2, :2] = np.c_[jx, jy]
    affine[:2, 2] = centre - affine[:2, :2] @ c
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    projective = np.abs(_apply(m, corners) - _apply(affine, corners)).max()
    return {"shift_px": (centre - c).tolist(), "scale": [float(np.hypot(*jx)), float(np.hypot(*jy))],
            "rotation_mrad": float(1000 * np.arctan2(jx[1], jx[0])),
            "projective_px": float(projective)}


def _apply(matrix: np.ndarray, xy) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    h = np.c_[xy, np.ones(len(xy))] @ matrix.T
    return h[:, :2] / h[:, 2:3]


def side_by_side(channels: int, width: int, height: int, name: str = "") -> ChannelLayout:
    """Channels of ``width`` x ``height`` placed left to right, unflipped:
    what the readers of separate channel images make (`smappy.io.quadrants`)."""
    return ChannelLayout([(c * width, 0, width, height) for c in range(channels)], name=name)


def from_corners(x: Sequence[int], y: Sequence[int], width: int, height: int,
                 flip_x: Sequence[bool] = (), flip_y: Sequence[bool] = (),
                 name: str = "") -> ChannelLayout:
    """A layout from each channel's corner and one size, as SMAP's 4Pi
    settings give it (``x4pi``, ``y4pi``, ``width4pi``, ``height4pi``,
    ``mirror4pi``)."""
    n = len(x)
    fx = list(flip_x) + [False] * (n - len(flip_x))
    fy = list(flip_y) + [False] * (n - len(flip_y))
    return ChannelLayout([(int(x[c]), int(y[c]), width, height) for c in range(n)],
                         list(zip(fx, fy)), name=name)


#: The Bewersdorf-design 4Pi-SMS of the example data (zenodo 14287640): four
#: 168-pixel images side by side on a 2048 x 168 strip, the last two mirrored
#: in x -- SMAP's ``Yale4Pi_settings_3D.txt`` (``x4pi=[151 389 1474 1713]``,
#: ``mirror4pi=[0 0 1 1]``).
YALE_4PI = from_corners([151, 389, 1474, 1713], [0, 0, 0, 0], 168, 168,
                        flip_x=[False, False, True, True], name="4Pi-SMS (Yale)")


# ----------------------------------------------------------------- 4Pi's channels part
#: where a 4Pi's phase channels are on the chip, in the words its *channels* part offers
FOURPI_LAYOUTS = (("auto", "the microscope's, the file's or the model's"), ("microscope", "the microscope's"),
                  ("file", "as the file lays them out"), ("typed", "typed corners"),
                  ("yale", "4Pi-SMS (Bewersdorf lab)"))
FOURPI_TYPED = ("x_corners", "y_corners", "width", "height", "mirrored")


@dataclass
class FourPiChannelsSettings:
    """Where a 4Pi's phase channels are on the chip: the *channels* part of Spline 4Pi and of the PSF
    calibration window's 4Pi beads, one part so that the two read a chip alike (`fourpi_layout`).
    The maps between the channels are not here: they are the model's, learnt with the PSF."""
    layout: str = param("auto", label="layout", choices=FOURPI_LAYOUTS,
                        help="where the phase channels are: the file's own layout, the "
                             "microscope's (the database), typed, or the 4Pi-SMS design; "
                             "auto: quadrant files' own, else the microscope's, else what the "
                             "file recorded, else the model's")
    x_corners: str = param("0, 200, 400, 600", label="x corners", unit="px",
                           help="each channel's left edge on the chip, comma-separated")
    y_corners: str = param("0, 0, 0, 0", label="y corners", unit="px",
                           help="each channel's top edge on the chip")
    width: int = param(200, label="width", unit="px", min=8,
                       help="one channel's width")
    height: int = param(200, label="height", unit="px", min=8, beside=True,
                        help="one channel's height")
    mirrored: str = param("", label="mirrored in x",
                          help="the channels mirrored left-right, by number from 1, "
                               "comma-separated; empty: none")

    def choice(self, own) -> str:
        """The layout chosen, *auto* spelt out: the file's own where it lays its channels out, i.e.
        where its frames are already cut into them (``own``; a quadrant file)."""
        if self.layout == "auto":
            return "file" if own is not None else "microscope"
        return self.layout

    def title(self) -> str:
        return "channels: " + dict(FOURPI_LAYOUTS).get(self.layout, self.layout)

    def shown(self) -> dict:
        """The typed corners only while the channels are typed."""
        typed = self.layout == "typed"
        return {name: typed for name in FOURPI_TYPED}


def _numbers(text: str) -> list:
    return [int(round(float(w))) for w in str(text).replace(";", ",").split(",") if w.strip()]


def _on_frames(microscope, roi, shape) -> Optional[ChannelLayout]:
    """The entry's chip layout on frames of ``shape`` with corner ``roi``, or None where a channel lies
    outside them."""
    try:
        entry = microscope.on_camera(roi)
    except ValueError:                               # the camera ROI cuts a channel off
        return None
    return entry if shape is None or entry.fits(tuple(shape)[-2:]) else None


def layout_difference(part: FourPiChannelsSettings, recorded, roi=(0, 0), microscope=None,
                      shape=None) -> Optional[str]:
    """A line to warn with where *auto* chose between the microscope's channels and others the run
    recorded; None where they agree, or where the layout was chosen."""
    if part.layout != "auto" or recorded is None or microscope is None:
        return None
    entry = _on_frames(microscope, roi, shape)
    if entry is None:
        return ("the channels in the microscope's entry do not fit this file's frames: the file's record of "
                "them is used; correct the entry in the microscope manager")
    if entry.n_channels != recorded.n_channels:
        said = f"{entry.n_channels} channels, not {recorded.n_channels}"
    else:
        # the maps between the channels are no part of it: neither has any
        moved = [c + 1 for c in range(entry.n_channels) if tuple(entry.regions[c]) != tuple(recorded.regions[c])]
        turned = [c + 1 for c in range(entry.n_channels) if tuple(entry.flips[c]) != tuple(recorded.flips[c])]
        bits = [f"{what} of channel {', '.join(map(str, which))}"
                for what, which in (("the rectangle", moved), ("the mirroring", turned)) if which]
        if not bits:
            return None
        said = " and ".join(bits)
    return (f"the microscope's entry and the file's record differ in where the channels are ({said}): the "
            f"entry's are used; correct it in the microscope manager, or choose the file's under channels")


def fourpi_layout(part: FourPiChannelsSettings, own=None, roi=(0, 0), microscope=None,
                  recorded=None, shape=None) -> ChannelLayout:
    """The phase channels on the frames: the file's own layout ``own`` (quadrant files), the microscope's
    (``microscope``, the chip layout its database entry gives, or None), typed, or 4Pi-SMS -- the last three
    on the chip, put on the frames of a camera ROI with corner ``roi``.

    ``recorded`` is where the control software says the channels were, on these frames: a copy of the
    instrument's configuration, so on *auto* the entry goes first -- it is where a wrong flip or order is
    corrected, and a record that won would undo the correction without a word (`layout_difference`).  An
    entry that does not fit frames of ``shape`` describes another arrangement, and the record stands."""
    choice = part.choice(own)
    if choice == "file":
        if own is None and recorded is None:
            raise ValueError("this file does not lay out its channels itself (only the "
                             "quadrant .mat files and the 4Pi software's scans do): use the "
                             "microscope's, or type them")
        return own if own is not None else recorded
    if choice == "microscope":
        if part.layout == "auto" and recorded is not None and (
                microscope is None or _on_frames(microscope, roi, shape) is None):
            return recorded
        if microscope is None:
            raise ValueError("the microscope database gives no channel rectangles for this "
                             "file's microscope and camera: add them to its entry (a region "
                             "per channel), or type the corners")
        return microscope.on_camera(roi)
    if choice == "yale":
        return YALE_4PI.on_camera(roi)
    x, y = _numbers(part.x_corners), _numbers(part.y_corners)
    if len(x) != len(y) or not 1 <= len(x) <= 4:
        raise ValueError("give one x and one y corner per channel, one to four of them")
    mirrored = set(_numbers(part.mirrored))
    return from_corners(x, y, part.width, part.height,
                        flip_x=[c + 1 in mirrored for c in range(len(x))]).on_camera(roi)


def maps_from_uipsf_v1(T, centre, transpose: bool = True) -> List[np.ndarray]:
    """uiPSF v1's channel affines as this module's maps, channel c -> 0.

    v1 keeps, for channels 1.., a 3x3 ``T`` acting on row vectors
    ``(a, b, 1)`` about the image centre: channel 0's position mapped into
    channel c is ``(p0 - centre) @ T + centre``.  Its (a, b) are v1's (row,
    column), which for a ``.mat`` it read transposed are this package's
    (x, y) -- ``transpose`` -- and its rows and columns otherwise.  Channel 0
    is the identity; the matrices returned go the other way, c -> 0.
    """
    T = np.asarray(T, float)
    c = np.asarray(centre, float).reshape(-1)[:2]
    if not transpose:
        swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)
    maps = [np.eye(3)]
    for t in T:
        # row-vector affine about the centre -> column-vector homogeneous matrix
        forward = np.eye(3)
        forward[:2, :2] = t[:2, :2].T
        forward[:2, 2] = t[2, :2] + c - t[:2, :2].T @ c
        if not transpose:
            forward = swap @ forward @ swap
        maps.append(np.linalg.inv(forward))
    return maps


def local_scale(layout: ChannelLayout, channel: int, x, y, step: float = 1.0):
    """d(x_c)/d(x_0) and d(y_c)/d(y_0) at channel-0 positions: the diagonal
    the fitter's link can carry (`smappy.dualfit._linearise`)."""
    from .dualfit import _linearise
    return _linearise(lambda p: layout.to_channel(channel, p), np.asarray(x, float),
                      np.asarray(y, float), step)


def warp_onto_reference(image: np.ndarray, layout: ChannelLayout, channel: int,
                        grid: Optional[np.ndarray] = None) -> np.ndarray:
    """A channel's images (n, h, w) resampled onto channel 0's pixels, for
    detection only -- never for the fit, which cuts each channel at its own
    pixels (`multichannel.cut_channel_rois`).  Bilinear; outside the channel, zero."""
    from scipy.ndimage import map_coordinates
    image = np.asarray(image, np.float32)
    h, w = image.shape[-2:]
    if np.allclose(layout.maps[channel], np.eye(3)):
        return image
    if grid is None:
        grid = channel_grid(layout, channel, (h, w))
    out = np.empty_like(image)
    for k in range(len(image)):
        out[k] = map_coordinates(image[k], grid, order=1, mode="constant", cval=0.0)
    return out


#: how a channel is put onto channel 0's pixels for detection (`detection_lookup`)
RESAMPLING = ("nearest", "shift", "bilinear")


@dataclass
class Lookup:
    """One channel's way onto channel 0's pixels, prepared once per layout and frame size: a flat index
    per pixel (nearest), a whole-pixel offset (shift), or the coordinates to interpolate at (bilinear)."""
    mode: str
    index: Optional[np.ndarray] = None       # (h * w,) into the channel's flattened pixels
    inside: Optional[np.ndarray] = None      # (h * w,) bool: the pixel lies in the channel
    offset: Tuple[int, int] = (0, 0)         # (dx, dy): channel 0's pixel (x, y) is the channel's (x + dx, y + dy)
    grid: Optional[np.ndarray] = None        # (2, h, w) for map_coordinates


def detection_lookup(layout: ChannelLayout, channel: int, shape: Tuple[int, int],
                     mode: str = "nearest") -> Lookup:
    """How channel ``channel`` is read onto channel 0's pixels, for detection.

    Detection only places the boxes; each channel's box is then cut at its own pixel from the exact map
    (`multichannel.channel_candidates`), so how this resamples never reaches a fitted position.
    *nearest* rounds the map per pixel -- rotation and scale kept to half a pixel everywhere, a block read
    by one gather; *shift* moves the channel by the map's offset at the centre, rounded -- a slice, which
    leaves out the rotation and the scale; *bilinear* interpolates, per frame.  Measured on the 4Pi-SMS
    example (docs/4pi.md): see `multichannel.detection_image`.
    """
    if mode not in RESAMPLING:
        raise ValueError(f"resampling must be one of {RESAMPLING}")
    h, w = shape
    if mode == "bilinear":
        return Lookup(mode, grid=channel_grid(layout, channel, shape))
    if mode == "shift":
        centre = np.array([[(w - 1) / 2, (h - 1) / 2]])
        dx, dy = np.rint(layout.to_channel(channel, centre)[0] - centre[0]).astype(int)
        return Lookup(mode, offset=(int(dx), int(dy)))
    rows, cols = np.rint(channel_grid(layout, channel, shape)).astype(np.int64)
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    index = np.where(inside, rows * w + cols, 0).ravel()
    return Lookup(mode, index=index, inside=inside.ravel())


def onto_reference(images: np.ndarray, lookup: Lookup, layout: ChannelLayout = None,
                   channel: int = 0) -> np.ndarray:
    """A channel's images (n, h, w) on channel 0's pixels by ``lookup``; outside the channel, zero."""
    images = np.asarray(images, np.float32)
    n, h, w = images.shape
    if lookup.mode == "bilinear":
        from scipy.ndimage import map_coordinates
        out = np.empty_like(images)
        for k in range(n):
            out[k] = map_coordinates(images[k], lookup.grid, order=1, mode="constant", cval=0.0)
        return out
    if lookup.mode == "shift":
        dx, dy = lookup.offset
        out = np.zeros_like(images)
        ys, yt = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
        xs, xt = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
        out[:, yt, xt] = images[:, ys, xs]
        return out
    out = images.reshape(n, h * w)[:, lookup.index]
    if not lookup.inside.all():
        out[:, ~lookup.inside] = 0.0
    return out.reshape(n, h, w)


def channel_grid(layout: ChannelLayout, channel: int, shape: Tuple[int, int]) -> np.ndarray:
    """Where each of channel 0's pixels lies in channel ``channel``, as
    (row, column) coordinates for `scipy.ndimage.map_coordinates`."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    there = layout.to_channel(channel, np.c_[xx.ravel(), yy.ravel()])
    return np.stack([there[:, 1].reshape(h, w), there[:, 0].reshape(h, w)])


# ---------------------------------------------------------------- from beads
#
# A layout without a model's maps -- a model learned without them, a camera
# moved since -- is registered from beads.  A bead looks different in every
# phase channel at any one z: the interference moves its light between them.
# Summed over the whole stack -- every z step, every phase step -- the
# interference averages out and each channel shows the bead's envelope, whose
# centre is where the bead is.  The centres are fitted with a Gaussian, the
# channels are put roughly on top of each other by the projections' cross-
# correlation, paired, and the map of each channel onto channel 0 is the
# robust projective fit the dual-colour calibration uses
# (`calibrate.dual.fit_dual_transform`).  With fewer pairs than that needs,
# an affine map by least squares from three pairs, and below three a
# translation, their mean offset.  What a centroid of the envelope cannot see -- where the
# model's PSF of each channel is centred -- the fit's own measurement of the
# channels' offsets takes up (`multichannel.measure_channel_drift`).

@dataclass
class Registration:
    """Maps of each channel onto channel 0, and how well the beads agree."""
    maps: List[np.ndarray]
    pairs: List[int]                 # per channel
    rms_px: List[float]              # residual of the pairs about the map, per channel
    kind: List[str]                  # "projective" or "translation", per channel


def bead_positions(image: np.ndarray, border: int = 6, sigma: float = 1.5,
                   threshold: float = 0.2, roisize: int = 11) -> np.ndarray:
    """Sub-pixel (x, y) of the beads in one projection: maxima of the
    smoothed image above ``threshold`` of its brightest, each fitted with a
    free-width Gaussian in a ``roisize`` box (`fit_beads`)."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    image = np.asarray(image, np.float64)
    smooth = gaussian_filter(image - np.median(image), sigma)
    peaks = (smooth == maximum_filter(smooth, size=2 * border + 1)) & \
        (smooth > threshold * smooth.max())
    half = roisize // 2
    h, w = image.shape
    ys, xs = np.nonzero(peaks)
    keep = (xs >= max(half, border)) & (xs < w - max(half, border)) & \
        (ys >= max(half, border)) & (ys < h - max(half, border))
    return fit_beads(image, xs[keep], ys[keep], roisize)


def fit_beads(image: np.ndarray, xs, ys, roisize: int = 11) -> np.ndarray:
    """The sub-pixel (x, y) of the beads at the whole pixels ``xs``, ``ys``, each a free-width Gaussian in
    a ``roisize`` box, which must lie inside the image."""
    from . import _fit3d
    if not len(xs):
        return np.empty((0, 2))
    image, half = np.asarray(image, np.float64), roisize // 2
    rois = np.stack([image[y - half:y + half + 1, x - half:x + half + 1] for x, y in zip(xs, ys)])
    rois = rois - rois.min(axis=(1, 2), keepdims=True)
    # scaled to a few thousand photons, so the Poisson fit weighs the pixels sensibly
    rois = (rois / rois.max(axis=(1, 2), keepdims=True) * 1000).astype(np.float32)
    theta = _fit3d.fit_gauss_free(np.ascontiguousarray(rois), 1.5, 50, 0)[0]
    return np.c_[xs - half + theta[:, 0], ys - half + theta[:, 1]]


def _shift(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Where ``other`` is relative to ``reference``, (dx, dy), by the peak of
    their cross-correlation, to a fraction of a pixel."""
    from scipy.signal import fftconvolve
    a = reference - reference.mean()
    b = other - other.mean()
    c = fftconvolve(b, a[::-1, ::-1], mode="same")
    iy, ix = np.unravel_index(np.argmax(c), c.shape)

    def vertex(m, i):
        if 0 < i < len(m) - 1:
            d = m[i - 1] - 2 * m[i] + m[i + 1]
            return 0.5 * (m[i - 1] - m[i + 1]) / d if d != 0 else 0.0
        return 0.0
    return np.array([ix - c.shape[1] // 2 + vertex(c[iy, :], ix),
                     iy - c.shape[0] // 2 + vertex(c[:, ix], iy)])


def _spread(points: np.ndarray) -> float:
    """How far (x, y) ``points`` reach along their narrowest direction: the rms about
    their mean along it, px."""
    centred = np.asarray(points, float) - np.mean(points, axis=0)
    return float(np.linalg.svd(centred, compute_uv=False)[-1] / np.sqrt(len(centred)))


def register_channels(projections, settings=None, match_px: float = 3.0,
                      min_spread_px: float = 3.0) -> Registration:
    """Maps of every channel onto channel 0 from bead projections.

    ``projections`` is one (C, h, w) array per bead acquisition: each
    channel's image summed over the stack (`bead_projections`).  Beads of
    every acquisition are pooled.  Beads that reach less than
    ``min_spread_px`` (rms) along some direction give a shift alone: a
    rotation or scale needs beads apart, and at 20 mrad it moves the
    channels by less than a tenth of a pixel over the 3 px they reach.
    """
    from .calibrate.dual import bead_registration, fit_dual_transform
    from .dualfit import _match
    settings = settings or bead_registration()
    projections = [np.asarray(p, np.float64) for p in projections]
    C = projections[0].shape[0]
    found = [[bead_positions(p[c]) for c in range(C)] for p in projections]
    maps, pairs, rms, kinds = [np.eye(3)], [0], [0.0], ["identity"]
    for c in range(1, C):
        # the coarse offset from every acquisition's correlation, summed
        coarse = np.median([_shift(p[0], p[c]) for p in projections], axis=0)
        source, target = [], []
        for beads in found:
            ref, other = beads[0], beads[c]
            a, b = _match(ref, other - coarse, match_px)
            source.append(other[b])
            target.append(ref[a])
        source, target = np.concatenate(source), np.concatenate(target)
        if len(source) == 0:
            raise ValueError(f"no bead of channel {c + 1} pairs with one of channel 1: "
                             "check the layout, or the beads' brightness")
        if len(source) >= 3 and _spread(source) < min_spread_px:
            # pairs that all sit in one place fix a shift and nothing else: the one-bead scans of
            # the 2017 tubulin data, the same bead three times within a pixel, made an "exact"
            # affine map that turned the channels by radians a few pixels away (docs/4pi.md §26)
            matrix = np.eye(3)
            matrix[:2, 2] = np.mean(target - source, axis=0)
            kind = "translation"
        elif len(source) >= settings.min_pairs:
            matrix = fit_dual_transform(source, target, settings).transformation
            kind = "projective"
        elif len(source) >= 3:
            # too few for the robust projective fit, enough for an affine
            # map: on the 4Pi-SMS example's 5 beads, a shift alone left
            # 0.6 px, the channels' rotation of a few mrad
            coefficients = np.linalg.lstsq(np.c_[source, np.ones(len(source))], target,
                                           rcond=None)[0]
            matrix = np.eye(3)
            matrix[:2, :] = coefficients.T
            kind = "affine"
        else:
            matrix = np.eye(3)
            matrix[:2, 2] = np.mean(target - source, axis=0)
            kind = "translation"
        residual = _apply(matrix, source) - target
        maps.append(np.asarray(matrix, float))
        pairs.append(len(source))
        rms.append(float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
        kinds.append(kind)
    return Registration(maps, pairs, rms, kinds)


def bead_projections(paths, layout: ChannelLayout) -> list:
    """Each bead acquisition at ``paths`` (files or folders, anything
    `open_stack` reads; a folder is searched for them) summed over all its
    frames and cut into its channels: (C, h, w) each."""
    from pathlib import Path
    from .io.tiff import open_stack
    files = []
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(path)
        if path.is_dir():
            files += sorted(p for p in path.rglob("*")
                            if p.suffix.lower() in (".mat", ".dcimg", ".tif", ".tiff"))
        else:
            files.append(path)
    out, seen = [], set()
    for f in files:
        source = open_stack(f)
        key = tuple(str(p) for p in source.files)
        if key in seen:                # a series opened through another of its files
            continue
        seen.add(key)
        total = None
        for _, block in source.frames(chunk=200):
            s = np.asarray(block, np.float64).sum(axis=0)
            total = s if total is None else total + s
        lay = getattr(source, "layout", None) or layout
        out.append(lay.cut(total[None])[0])
    if not out:
        raise ValueError(f"no bead acquisitions at {paths}")
    return out



# ---------------------------------------------------------------- the layer

from .io.tiff import ImageSource  # noqa: E402  (tiff imports this module only in functions)


@dataclass
class ChannelSource(ImageSource):
    """An acquisition read as its channels: blocks of (n, C, h, w).

    Wraps any `ImageSource` -- a DCIMG file, quadrant files, a TIFF -- with
    the layout on its frames (`ChannelLayout.on_camera`, the camera ROI taken
    off).  ``shape`` is one channel's, the space every position is reported
    in.  ``base`` is the source as the camera wrote it.
    """
    base: ImageSource = None
    layout: ChannelLayout = None

    @classmethod
    def wrap(cls, base: ImageSource, layout: ChannelLayout) -> "ChannelSource":
        if not layout.fits(base.shape):
            raise ValueError(f"the channels ({layout.regions}) do not fit the "
                             f"{base.shape[1]} x {base.shape[0]} frames")
        w, h = layout.size
        return cls(files=list(base.files), shape=(h, w), dtype=base.dtype,
                   n_frames=base.n_frames, n_frames_declared=base.n_frames_declared,
                   mm_metadata=base.mm_metadata, summary=base.summary, base=base,
                   layout=layout)

    @property
    def n_channels(self) -> int:
        return self.layout.n_channels

    def __getattr__(self, name):
        # what the wrapped source knows beyond frames -- a simulation's
        # camera, settings and truth -- read through, as the fit reads them
        base = self.__dict__.get("base")
        if base is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(base, name)

    def frames(self, chunk: int = 100, start: int = 0, stop: Optional[int] = None):
        self.base.tags = self.tags
        for first, block in self.base.frames(chunk=chunk, start=start, stop=stop):
            yield first, self.layout.cut(block)

    def frame(self, index: int) -> np.ndarray:
        """One frame's channels, (C, h, w)."""
        return self.layout.cut(self.base.frame(index)[None])[0]

    def frames_at(self, indices):
        for index, frame in self.base.frames_at(indices):
            yield index, self.layout.cut(frame[None])[0]

    def watch(self, chunk: int = 100, **kwargs):
        for first, block in self.base.watch(chunk=chunk, **kwargs):
            yield first, self.layout.cut(block)


# ---------------------------------------------------------------- the file

REGISTRATION_FORMAT = "smappy-channel-registration"


def save_registration(path, layout: ChannelLayout, registration: Optional[Registration] = None,
                      source: str = "") -> None:
    """A registration as JSON: the geometry it was measured on, each
    channel's map onto channel 0, and -- for reading by eye -- each map
    about its channel's centre (`describe_map`) and the beads' agreement."""
    import datetime
    import json
    from pathlib import Path
    record = {"format": REGISTRATION_FORMAT, "version": 1,
              "date": datetime.date.today().isoformat(), "source": str(source),
              "layout": layout.to_dict(),
              "maps_about_centre": [describe_map(m, size) for m, size in zip(layout.maps, layout.sizes)]}
    if registration is not None:
        record["pairs"] = list(registration.pairs)
        record["rms_px"] = list(registration.rms_px)
        record["kind"] = list(registration.kind)
    Path(path).write_text(json.dumps(record, indent=1), encoding="utf-8")


def load_registration(path) -> ChannelLayout:
    """The layout and maps a registration file holds."""
    import json
    from pathlib import Path
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("format") != REGISTRATION_FORMAT:
        raise ValueError(f"{Path(path).name} is not a channel registration")
    return ChannelLayout.from_dict(record["layout"])


def registration_path(beads) -> "Path":
    """Where a registration measured on ``beads`` is kept: beside the bead
    file, or in the bead folder."""
    from pathlib import Path
    beads = Path(beads)
    return (beads / "channel_registration.json" if beads.is_dir()
            else beads.with_name(beads.stem + "_channels.json"))
