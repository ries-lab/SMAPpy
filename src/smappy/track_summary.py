"""A movie's tracks in numbers and pictures: what *Tracking summary*
(`plugins/track_summary.py`) shows and counts, on arrays.

**The movie.**  The raw frames, not a rendering: what the camera saw, with a
box around each walker for as long as it walks.  A split camera's two halves
are put on top of each other the way the localizations were -- the first
half's pixels as they are, the second half read at the places in the sample
the bead map sends them to (`colour_images`): the points mapped, mirror
included, never the image resampled, as *Track view*'s kymograph reads it.
The first colour (GFP on M5) is green, the second (far-red) magenta, where
both are bright white; one colour is grey.  Under alternating excitation a
movie frame is a pair of camera frames, each colour from its own (SMAP's
*Tracks_to_movie* does the same): every frame is then of both colours, and
nothing flickers.

**Contrast** is fixed for the whole movie, per colour, between percentiles
of its frames (`scale_to_bytes`): brightness that changes over the movie
shows as change, and a dim far-red dye is as visible as a bright GFP.

**The boxes** (`box_paths`, `Movie`): a walker's position at each movie frame
from its first localization to its last, interpolated between localizations,
so a box does not blink where a fit is missing.  Green for a walker of the
first colour alone, magenta of the second, white for a walker whose partner
in the other colour moves with it.

**Enlarged by an even factor** (`auto_zoom`) before the boxes are drawn: a
box's line is then thinner than a camera pixel, and an MP4, which keeps its
colour at half the resolution (4:2:0), keeps each camera pixel's colour to
itself -- unenlarged, green and magenta neighbours bled into grey.

**What is counted** (`summary` in the plugin, the pieces here): tracks per
class per square micrometre of the cell and per minute; the share of
walkers that move with a partner; speeds and run lengths per colour; the
background per colour.  The static layer is each pixel's running median
over time (`dynamic_layer.running_median`), and its pedestal the level under
its spots, smooth (`dynamic_layer.pedestal_map`).  The cell is where the
pedestal is above the midpoint of its 2nd to 98th percentile (`cell_mask`):
the lit cell against the dark around it, as the fitter's benchmarks counted
walkers per area; a half lit evenly, with no such edge, is all cell.  The
background is the pedestal's median inside the cell, in photons: cytosolic
molecules, out-of-focus haze and autofluorescence, which are reported only
this way for now.

**Run length** is the extent of a track along its long axis
(`kymograph.track_axis`), the distance a motor covered while it was seen;
a walker that enters or leaves focus or the field is cut short, so it is a
lower bound, as every run length from widefield tracks is.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

#: green and magenta for the first and second colour (`kymograph.MERGE`);
#: a box of a dual walker is white
BOX_COLOURS = {0: (0, 255, 0), 1: (255, 0, 255), 2: (255, 255, 255)}
#: the contrast of each colour: these percentiles of its frames are black and
#: full brightness
CONTRAST = (1.0, 99.8)
#: frames read for the contrast and the cell: every this many
SAMPLE_EVERY = 5
#: the running median for the static layer, own frames either side (the
#: fitter's default)
STATIC_HALF = 40
#: a half whose pedestal varies by less than this share of its level is lit evenly
EVEN = 0.25
#: *Classify tracks*' classes by code (``track_class``), and the walker's code
from .track_classes import CLASSES  # noqa: E402
WALKER = CLASSES.index("walker")
#: what the data of a run says it is, so a batch's results are found by it
KIND = "tracking summary"


# ------------------------------------------------------------- the frames
def frame_pairs(n_frames: int, own: dict[int, int | None]) -> dict[int, np.ndarray]:
    """Which camera frame each colour shows in each movie frame:
    ``{colour: frames}``.  Under alternating excitation (a parity per colour
    in ``own``) movie frame k shows camera frame 2k + the colour's parity;
    else frame k, for every colour."""
    if all(p is None for p in own.values()):
        return {c: np.arange(n_frames) for c in own}
    n = min((n_frames - (p or 0) + 1) // 2 for p in own.values())
    return {c: 2 * np.arange(n) + (p or 0) for c, p in own.items()}


def movie_index(frame, own: dict[int, int | None]) -> np.ndarray:
    """A camera frame's movie frame: half of it under alternating excitation."""
    frame = np.asarray(frame, np.int64)
    return frame if all(p is None for p in own.values()) else frame // 2


def colour_images(stack: np.ndarray, grid: tuple[np.ndarray, np.ndarray],
                  to_frame: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """``stack`` (n, h, w) read at the grid's chip pixels ``(xs, ys)`` (each
    (gh, gw)), which ``to_frame`` ((m, 2) -> (m, 2)) turns into frame pixels,
    by bilinear interpolation; NaN off the frame, which the contrast leaves
    out and the movie shows black.  The first half of a split
    camera is its own pixels (``to_frame`` a shift by whole pixels: a cut);
    the second is read where the bead map sends the first half's pixels
    (`raw_offset.ChipMap.to_secondary`)."""
    from scipy.ndimage import map_coordinates
    xs, ys = grid
    where = to_frame(np.c_[xs.ravel(), ys.ravel()].astype(np.float64))
    n, h, w = stack.shape
    off = ((where[:, 0] < -0.5) | (where[:, 0] > w - 0.5)
           | (where[:, 1] < -0.5) | (where[:, 1] > h - 0.5))
    if not off.any() and np.allclose(where, np.round(where)):
        ix, iy = np.round(where[:, 0]).astype(np.int64), np.round(where[:, 1]).astype(np.int64)
        return np.asarray(stack[:, iy, ix], np.float32).reshape((n,) + xs.shape)
    out = np.empty((n,) + xs.shape, np.float32)
    for i in range(n):
        v = map_coordinates(np.asarray(stack[i], np.float32), [where[:, 1], where[:, 0]],
                            order=1, mode="nearest")
        v[off] = np.nan
        out[i] = v.reshape(xs.shape)
    return out


def overlap(grid: tuple[np.ndarray, np.ndarray], to_frame: Callable, shape: tuple[int, int]
            ) -> tuple[slice, slice]:
    """The rows and columns of the grid that ``to_frame`` sends into a frame
    of ``shape`` (h, w) for most of their length: where the second half sees
    the sample too.  The halves of a split camera are rarely level -- on M5
    the far-red one is 42 pixels lower -- and a strip only one colour sees
    would show as a band of the other's black."""
    xs, ys = grid
    where = to_frame(np.c_[xs.ravel(), ys.ravel()].astype(np.float64)).reshape(xs.shape + (2,))
    h, w = shape
    inside = ((where[..., 0] >= -0.5) & (where[..., 0] <= w - 0.5)
              & (where[..., 1] >= -0.5) & (where[..., 1] <= h - 0.5))
    rows = np.flatnonzero(inside.mean(axis=1) > 0.5)
    cols = np.flatnonzero(inside.mean(axis=0) > 0.5)
    if not len(rows) or not len(cols):
        raise ValueError("the channel map sends no part of the first half into the second: "
                         "is it this camera's map?")
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def scale_to_bytes(images: np.ndarray, low: float = CONTRAST[0],
                   high: float = CONTRAST[1]) -> np.ndarray:
    """``images`` (n, h, w) as 8 bits between the ``low`` and ``high``
    percentiles of every `SAMPLE_EVERY`-th frame: one scale for the movie."""
    sample = np.asarray(images[::SAMPLE_EVERY], np.float32)
    v = sample[np.isfinite(sample)]
    if not len(v):
        return np.zeros(images.shape, np.uint8)
    a, b = np.percentile(v, [low, high])
    scale = 255.0 / (b - a if b > a else 1.0)
    out = np.empty(images.shape, np.uint8)
    for i in range(len(images)):            # a frame at a time: no float copy of the movie
        out[i] = np.clip((np.nan_to_num(images[i]) - a) * scale, 0, 255).astype(np.uint8)
    return out


def static_layer(images: np.ndarray, half_frames: int = STATIC_HALF
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(static, level, pedestal)`` of a colour's movie frames: each pixel's
    running median (n, h, w), what stays put, stuck spots included; its
    median over time (h, w); and the pedestal under its spots
    (`dynamic_layer.pedestal_map`).  The frames less ``static`` are what
    moves or comes and goes, on black: the movie's *static layer removed*."""
    from .dynamic_layer import pedestal_map, running_median
    static = running_median(np.asarray(images, np.float32), half_frames, SAMPLE_EVERY)
    level = np.median(static[::SAMPLE_EVERY], axis=0).astype(np.float32)
    return static, level, pedestal_map(level)


def cell_mask(level: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """The lit cell: where ``level`` (the pedestal, smooth) is above the
    midpoint of its 2nd to 98th percentile.  A half lit evenly -- the
    percentiles less than `EVEN` of the brighter one's height above the
    camera ``offset`` apart -- has no edge to find, and is lit all over."""
    lo, hi = np.percentile(level, [2.0, 98.0])
    if hi - lo < EVEN * max(hi - offset, 1e-9):
        return np.ones(level.shape, bool)
    return level > (lo + hi) / 2


# ------------------------------------------------------------- the boxes
@dataclass
class BoxPath:
    """One walker's box: its kind (0 first colour, 1 second, 2 dual), the
    movie frames it is shown in, and its centre there in grid pixels."""
    track: int
    kind: int
    frames: np.ndarray
    x: np.ndarray
    y: np.ndarray


def pair_boxes(ids, kinds: dict[int, int], pair_of: dict[int, int] | None
               ) -> tuple[np.ndarray, dict[int, int]]:
    """``(box ids, kinds)``: one box per co-moving pair, not one per track.

    A pair is two tracks, one per colour; each drew its own white box, the
    two a little apart where the bead map leaves the colours off or the
    frames alternate.  Every track of a pair with a walker of kind 2 (dual)
    in it is renumbered to the pair's first track, so `box_paths` follows
    their localizations together -- the mean of both colours' positions in
    each movie frame, over the frames either has.  ``pair_of`` is each
    track's pair id (*Classify tracks*' ``pair``, -1 or absent for none)."""
    ids = np.asarray(ids, np.int64)
    if not pair_of:
        return ids, dict(kinds)
    members: dict[int, list[int]] = {}
    for t, p in pair_of.items():
        if p is not None and p >= 0:
            members.setdefault(int(p), []).append(int(t))
    out_kinds = dict(kinds)
    to = {}
    for tracks in members.values():
        if len(tracks) < 2 or not any(kinds.get(t) == 2 for t in tracks):
            continue
        first = min(tracks)
        for t in tracks:
            out_kinds.pop(t, None)
            if t != first:
                to[t] = first
        out_kinds[first] = 2
    if not to:
        return ids, out_kinds
    keys = np.array(sorted(to), np.int64)
    pos = np.clip(np.searchsorted(keys, ids), 0, len(keys) - 1)
    hit = keys[pos] == ids
    box = ids.copy()
    box[hit] = np.array([to[int(k)] for k in keys], np.int64)[pos[hit]]
    return box, out_kinds


def box_paths(ids, movie_frame, x_px, y_px, kinds: dict[int, int]) -> list[BoxPath]:
    """A path per track of ``kinds`` (``{track id: kind}``): from its first
    movie frame to its last, its position interpolated between its
    localizations (two in one movie frame averaged)."""
    ids = np.asarray(ids, np.int64)
    x_px, y_px = np.asarray(x_px, np.float64), np.asarray(y_px, np.float64)
    movie_frame = np.asarray(movie_frame, np.int64)
    order = np.argsort(ids, kind="stable")
    sid = ids[order]
    out = []
    for tid, kind in kinds.items():
        a, b = np.searchsorted(sid, [tid, tid + 1])
        rows = order[a:b]
        if not len(rows):
            continue
        uf, inv = np.unique(movie_frame[rows], return_inverse=True)
        n = np.bincount(inv)
        xm = np.bincount(inv, x_px[rows]) / n
        ym = np.bincount(inv, y_px[rows]) / n
        frames = np.arange(uf[0], uf[-1] + 1)
        out.append(BoxPath(int(tid), int(kind), frames, np.interp(frames, uf, xm),
                           np.interp(frames, uf, ym)))
    return out


def draw_box(rgb: np.ndarray, cx: float, cy: float, half: float, colour, width: int = 1) -> None:
    """A square outline centred on (cx, cy), ``half`` pixels to each side,
    ``width`` pixels thick, clipped to the picture."""
    h, w = rgb.shape[:2]
    x0, x1 = round(cx - half), round(cx + half)
    y0, y1 = round(cy - half), round(cy + half)
    xa, xb = max(x0, 0), min(x1 + 1, w)
    ya, yb = max(y0, 0), min(y1 + 1, h)
    if xa >= xb or ya >= yb:
        return
    for k in range(width):
        for y in (y0 + k, y1 - k):
            if 0 <= y < h:
                rgb[y, xa:xb] = colour
        for x in (x0 + k, x1 - k):
            if 0 <= x < w:
                rgb[ya:yb, x] = colour


def scale_bar(rgb: np.ndarray, pixel_nm: float) -> float:
    """A white bar of a round length, at most a fifth of the width, bottom
    right; its length in nm."""
    h, w = rgb.shape[:2]
    target = w * pixel_nm / 5
    length_nm = max((v for v in (500, 1000, 2000, 5000, 10000, 20000, 50000) if v <= target),
                    default=500)
    n = max(round(length_nm / pixel_nm), 1)
    thick = max(2, h // 150)
    margin = max(4, h // 40)
    rgb[h - margin - thick:h - margin, max(w - margin - n, 0):w - margin] = 255
    return float(length_nm)


# ------------------------------------------------------------- the movie
@dataclass
class Movie:
    """The colours' frames on one grid (8 bit, (n, h, w) each), drawn frame
    by frame on request -- enlarged ``zoom`` times, the boxes, the time and a
    scale bar -- so a long movie is never held as RGB at its enlarged size.
    A `Plot` with one plays it (`Plot.movie`); `write` saves it."""
    channels: Sequence[np.ndarray]
    boxes: list[BoxPath] = field(default_factory=list)
    pixel_nm: float = 100.0
    zoom: int = 2
    box_nm: float = 1000.0
    frame_s: float | None = None         # seconds per movie frame; None: frames
    first: int = 0                          # the movie frame of the channels' first
    stamp: bool = True
    bar: bool = True
    fps: float = 10.0

    def __post_init__(self):
        # per movie frame, the boxes shown in it
        self._by_frame: dict[int, list[tuple[float, float, int]]] = {}
        for b in self.boxes:
            for f, x, y in zip(b.frames, b.x, b.y):
                self._by_frame.setdefault(int(f), []).append((float(x), float(y), b.kind))

    @property
    def n(self) -> int:
        return len(self.channels[0])

    def busiest(self) -> int:
        """The movie frame with most boxes: what a still of the movie shows."""
        counts = [len(self._by_frame.get(self.first + k, ())) for k in range(self.n)]
        return int(np.argmax(counts)) if counts else 0

    def label(self, k: int) -> str:
        t = self.first + int(k)
        return f"{t * self.frame_s:.2f} s" if self.frame_s else f"frame {t}"

    def frame(self, k: int) -> np.ndarray:
        """Movie frame ``k`` as 8-bit RGB: one colour grey, two green and magenta."""
        k = int(k)
        g = self.channels[0][k]
        if len(self.channels) == 1:
            rgb = np.repeat(g[..., None], 3, axis=2)
        else:
            m = self.channels[1][k]
            rgb = np.stack([m, g, m], axis=2)
        z = max(int(self.zoom), 1)
        if z > 1:
            rgb = np.repeat(np.repeat(rgb, z, axis=0), z, axis=1)
        rgb = np.ascontiguousarray(rgb)
        half = self.box_nm / self.pixel_nm / 2 * z
        width = max(1, z // 3)
        for x, y, kind in self._by_frame.get(self.first + k, ()):
            # a grid pixel's centre is its index: (i + 0.5) z - 0.5 enlarged
            draw_box(rgb, (x + 0.5) * z - 0.5, (y + 0.5) * z - 0.5, half, BOX_COLOURS[kind], width)
        if self.bar:
            scale_bar(rgb, self.pixel_nm / z)
        if self.stamp:
            from .picture import stamp
            rgb = stamp(rgb, self.label(k))
        return rgb

    def write(self, path, fps: float | None = None, quality: str = "high",
              description: str = ""):
        """The movie as a TIFF, MP4 or GIF, by the extension (`movie.write_stack`)."""
        from .movie import write_stack
        return write_stack(path, (self.frame(k) for k in range(self.n)), self.n,
                           fps=fps or self.fps, quality=quality,
                           pixel_nm=self.pixel_nm / max(int(self.zoom), 1),
                           interval=self.frame_s, along="frames", description=description,
                           enlarge=1)             # enlarged already, by ``zoom``


def auto_zoom(width_px: int, target: int = 900, most: int = 6) -> int:
    """An even enlargement that makes the picture about ``target`` pixels
    wide, at least 2 and at most ``most``."""
    z = max(2, round(target / max(width_px, 1)))
    return min(z + z % 2, most)


# ------------------------------------------------------------- the numbers
def run_lengths(ids, x, y, wanted: Sequence[int]) -> np.ndarray:
    """Per track of ``wanted``, the extent of its positions along its long
    axis (nm): the distance it covered while seen."""
    from .kymograph import track_axis
    ids = np.asarray(ids, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    order = np.argsort(ids, kind="stable")
    sid = ids[order]
    out = np.full(len(wanted), np.nan)
    for j, tid in enumerate(wanted):
        a, b = np.searchsorted(sid, [tid, tid + 1])
        rows = order[a:b]
        if len(rows) < 2:
            continue
        centre, axis = track_axis(x[rows], y[rows])
        out[j] = float(np.ptp((np.c_[x[rows], y[rows]] - centre) @ axis))
    return out


def densities(counts: dict[str, int], area_um2: float, minutes: float | None
              ) -> dict[str, float]:
    """Each count per square micrometre and minute (NaN without an area or a
    duration)."""
    if not area_um2 or not minutes or area_um2 <= 0 or minutes <= 0:
        return {f"{k}_per_um2_min": float("nan") for k in counts}
    return {f"{k}_per_um2_min": float(v) / area_um2 / minutes for k, v in counts.items()}


def describe(values) -> dict[str, float]:
    """n, median, mean and the quartiles of the finite ``values``."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        nan = float("nan")
        return {"n": 0, "median": nan, "mean": nan, "q25": nan, "q75": nan}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"n": len(v), "median": float(med), "mean": float(v.mean()),
            "q25": float(q25), "q75": float(q75)}


#: the per-walker lists a summary keeps per colour, which pooling joins
LISTS = ("speeds_nm_s", "run_lengths_nm")


def pool(rows: Sequence[dict]) -> dict[str, dict[str, float]]:
    """Many movies' summaries (the plugin's ``data``, one per movie)
    pooled, per colour: every movie's walkers' speeds and run lengths
    described together, and each number of a movie as its median over the
    movies."""
    out: dict[str, dict[str, float]] = {}
    keys = sorted({k for r in rows for k, v in r.items()
                   if k.startswith("colour") and isinstance(v, dict)})
    for key in keys:
        parts = [r[key] for r in rows if isinstance(r.get(key), dict)]
        pooled: dict[str, float] = {"movies": len(parts)}
        for name in LISTS:
            values = np.concatenate([np.asarray(p.get(name) or [], np.float64) for p in parts]
                                    or [np.zeros(0)])
            stem = name.replace("speeds", "speed").replace("lengths", "length")
            for stat, v in describe(values).items():
                pooled[f"{stem}_{stat}"] = v
        scalars = sorted({k for p in parts for k, v in p.items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for name in scalars:
            v = np.array([p.get(name, np.nan) for p in parts], np.float64)
            pooled[f"{name}_median"] = (float(np.nanmedian(v)) if np.isfinite(v).any()
                                        else float("nan"))
        out[key] = pooled
    return out


def pool_batch(folder) -> dict[str, dict[str, float]]:
    """The *Tracking summary* steps of a batch's output folder pooled
    (`pool`): every file's ``results.json`` read for the steps whose data
    says it is a summary (`KIND`)."""
    import json
    from pathlib import Path
    rows = []
    for path in sorted(Path(folder).glob("*/results.json")):
        for step in json.loads(path.read_text(encoding="utf-8")).get("steps") or []:
            data = step.get("data") if isinstance(step, dict) else None
            if isinstance(data, dict) and data.get("kind") == KIND:
                rows.append(data)
    return pool(rows)
