"""The engine of *Fit moving spots* (`plugins/fit_tracks.py`): a fit made for walkers in dense,
dim, high-background widefield movies -- kinesin on microtubules, one dye in each half of a split
camera, often lit alternately.

What the kinesin benchmarks showed works (``benchmarks/kinesin_sim/RESULTS.md``; the plan,
``docs/track-fit-plan.md``), per half of the chip and in that half's own frames:

1. **own frames** from each half's brightness (`dynamic_layer.own_frames`);
2. **the static layer** -- each pixel's running median over +-N own frames -- taken out, a flat
   pedestal map put in: the dynamic layer (`dynamic_layer.layers`);
3. **the motion filter** on the dynamic layer (`motion_filter.walker_score`, `path_points`): the
   points of paths along which something moves steadily;
4. **detection** at a low cutoff and a **fit** in a small box (7 px) with the fitter's engine,
   each candidate marked by whether the usual cutoff finds it too (`TieredFinder`);
5. **what is kept**: the fits that pass the usual cutoff and the usual quality filter, and the
   dim ones the filter vouches for -- near a path's point in their frame, passing a loose filter
   (`motion_filter.admit`);
6. **the static layer's spots** (on request, `static_spots`): the running median fitted where it
   was computed exactly, every ``static_every``-th own frame, kept as the usual fits are, marked
   ``layer`` 1 -- the stuck molecules, which *Classify tracks* counts; a dynamic fit within
   ``duplicate_nm`` of one in that frame is the same molecule seen twice and is dropped.  Every
   fit says whether it lies in the half's lit part (``lit``: the pedestal map above the middle
   of its 2-98 % range), and the lit part's area is kept (`TrackEngine.lit_area_um2`), so a
   density is per area actually lit -- not diluted by the dark edges of a disc of illumination.

The fit itself is the standard one: `multichannel.SplitEngine`'s per-channel
`pipeline.LocalizationEngine`s, handed the dynamic layer as counts.  The movie is held whole:
the running median needs N own frames on either side of each, and the motion filter's FFT the
whole stack -- so there is no live fit, and a movie must fit in memory (movie 6, 300 frames of
304 x 980 px, is 180 MB as read, about 1 GB at the peak).

The overlay of the halves, the linking and the tracks as regions are the plugin's, after the
fit (`FitTracks.finish`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .locs import Localizations

__all__ = ["TrackOptions", "TieredFinder", "TrackEngine", "passes", "lit_mask", "USUAL_FILTER",
           "LOOSE_FILTER"]

#: the usual quality filter, what a fit passing the usual cutoff must also pass to be kept:
#: the kinesin benchmarks' (``compare.FILTER``)
USUAL_FILTER = {"xy_err_nm": 25.0, "logl_rel": -2.0, "sigma_nm": 250.0}
#: the loose filter an admitted dim fit passes: the path vouches for it, so its precision may be
#: poor -- with the usual filter almost none pass (RESULTS.md section 3)
LOOSE_FILTER = {"xy_err_nm": 60.0, "logl_rel": -np.inf, "sigma_nm": 350.0}


def passes(locs, limits: Dict[str, float]) -> np.ndarray:
    """Which rows pass ``limits``: ``xy_err_nm`` and ``sigma_nm`` at most, ``logl_rel`` at
    least; a limit whose column the table lacks is passed."""
    n = len(locs)
    ok = np.ones(n, bool)
    for name, limit in limits.items():
        if name not in locs or not np.isfinite(limit):
            continue
        v = np.asarray(locs[name], float)
        with np.errstate(invalid="ignore"):
            ok &= (v >= limit) if name == "logl_rel" else (v <= limit)
    return ok


@dataclass
class TrackOptions:
    """Steps 1-5's numbers, as the plugin's form sets them (`plugins.fit_tracks`)."""
    excitation: str = "auto"                 # `dynamic_layer.EXCITATION`
    static_half_frames: int = 40             # 0: no static layer, the raw frames fitted
    static_every: int = 5
    motion: bool = True
    speeds_um_s: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0)
    n_directions: int = 16
    threshold: float = 4.0
    usual_cutoff: float = 1.2
    usual_filter: Optional[Dict[str, float]] = None      # None: `USUAL_FILTER`
    loose_filter: Optional[Dict[str, float]] = None      # None: `LOOSE_FILTER`
    near_nm: float = 200.0
    static_spots: bool = True                # step 6: fit the static layer's samples too
    duplicate_nm: float = 150.0              # a dynamic fit this near a static spot: dropped

    def __post_init__(self):
        self.usual_filter = dict(USUAL_FILTER if self.usual_filter is None else self.usual_filter)
        self.loose_filter = dict(LOOSE_FILTER if self.loose_filter is None else self.loose_filter)


def lit_mask(pedestal: np.ndarray) -> np.ndarray:
    """The lit part of a half (h, w) bool: its pedestal map (`dynamic_layer.pedestal_map`) above
    the middle of its 2-98 % range.  A disc of illumination on a dark chip splits there; a half lit
    evenly is lit nearly everywhere -- its range is noise around one level, half above the middle.
    (How the walker densities of the single-colour movies were measured, 2026-11-29.)"""
    p = np.asarray(pedestal, np.float64)
    if not p.size:
        return np.zeros(p.shape, bool)
    lo, hi = np.percentile(p, [2.0, 98.0])
    if not hi > lo:
        return np.ones(p.shape, bool)
    return p > 0.5 * (lo + hi)


def _at(mask: np.ndarray, x_px, y_px) -> np.ndarray:
    """``mask`` at pixel positions (x, y), False outside it."""
    h, w = mask.shape
    ix = np.floor(np.asarray(x_px, np.float64) + 0.5)
    iy = np.floor(np.asarray(y_px, np.float64) + 0.5)
    ok = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    out = np.zeros(len(ix), bool)
    out[ok] = mask[iy[ok].astype(np.int64), ix[ok].astype(np.int64)]
    return out


# ------------------------------------------------------------------- detection
_FRAME, _ROW = 2 ** 40, 2 ** 20


def _keys(frame, x, y) -> np.ndarray:
    return (np.asarray(frame, np.int64) * _FRAME + np.asarray(y, np.int64) * _ROW
            + np.asarray(x, np.int64))


class TieredFinder:
    """A peak finder at a low cutoff that remembers which of its candidates the usual cutoff
    finds too: one filtering, two thresholds on it.

    The benchmarks fitted twice, at the usual cutoff and a low one, and matched the fits by
    distance; here every candidate is fitted once and keeps whether it passed the usual cutoff,
    found again after the fit by its frame and peak pixel (`strong`).  Both cutoffs are of the
    finder's kind -- dynamic (a factor of the frame's noise) or absolute.
    """

    def __init__(self, finder, usual_cutoff: float):
        self.finder = finder
        self.usual = type(finder.cutoff)(usual_cutoff)
        self._strong: List[np.ndarray] = []

    def __call__(self, photons, first_frame: int = 0, n_threads: Optional[int] = None,
                 counts=None):
        from .detect import find_candidates
        f = self.finder
        threads = f.n_threads if n_threads is None else n_threads
        if counts is not None:
            photons = counts.photons(photons, threads)
        filtered = f.filter(photons, n_threads=threads)
        found = find_candidates(filtered, f.cutoff, n_threads=threads, split=f.split)
        strong = find_candidates(filtered, self.usual, n_threads=threads, split=f.split)
        found.frame = found.frame + first_frame
        self._strong.append(_keys(strong.frame + first_frame, strong.x, strong.y))
        return found, filtered

    def strong(self, frame, x, y) -> np.ndarray:
        """Whether the candidates at (frame, peak pixel x, y) passed the usual cutoff."""
        known = np.concatenate(self._strong) if self._strong else np.zeros(0, np.int64)
        return np.isin(_keys(frame, np.rint(x), np.rint(y)), known)

    def reset(self) -> None:
        self._strong = []

    def cutoffs(self, filtered, n_threads=None):
        return self.finder.cutoffs(filtered, n_threads)

    def __getattr__(self, name):
        if name.startswith("__") or name == "finder":
            raise AttributeError(name)
        return getattr(self.finder, name)

    def __str__(self) -> str:
        return f"{self.finder}, usual {self.usual}"


# ------------------------------------------------------------------- one half
def fit_half(stack: np.ndarray, engine, finder, camera, options: TrackOptions,
             own_frame_s: float, fit_frames: Optional[Sequence[int]] = None,
             score=None, report: Callable[[str], None] = lambda text: None) -> dict:
    """Steps 2-5 on one half's own frames ``stack`` (n, h, w, photons), fitted by ``engine`` (a
    `pipeline.LocalizationEngine` on the half's own pixels) with ``finder`` (a `TieredFinder`,
    maybe in a region's wrapper).  ``fit_frames``: the frames of ``stack`` to fit (all when
    None) -- a Preview fits one; ``score``: a `motion_filter.MotionScore` computed before, so a
    new threshold needs no new filter.

    Returns ``locs`` (kept fits, frames counted in ``stack``, positions as ``engine`` reports
    them -- the half's own pixels, or the chip for a whole-chip engine -- in nm, with ``admitted``, ``motion_score``, ``vx_nm_s``, ``vy_nm_s``), ``all`` (every
    fit before the choice, with ``usual``), ``points`` (the paths' points, frames of ``stack``,
    px), ``score``, ``static``, ``dynamic`` and ``pedestal``.
    """
    from . import motion_filter as mf
    from .dynamic_layer import layers
    stack = np.asarray(stack, np.float32)
    n = len(stack)
    if options.static_half_frames > 0 and n > 1:
        report("static layer")
        static, dynamic, pedestal = layers(stack, options.static_half_frames, options.static_every)
    else:
        static, dynamic, pedestal = None, stack, None
    (px, py), _ = camera.pixelsize_nm_or_default
    pixel_nm = float(np.sqrt(px * py))
    points = {"t": np.zeros(0, np.int64), "x": np.zeros(0), "y": np.zeros(0),
              "score": np.zeros(0), "vx": np.zeros(0), "vy": np.zeros(0), "path": np.zeros(0, np.int64)}
    if options.motion and n >= 9:
        if score is None:
            report("motion filter")
            speeds = mf.speeds_px(options.speeds_um_s, pixel_nm, own_frame_s)
            score = mf.walker_score(dynamic, speeds, options.n_directions, static_half_frames=0)
        points = mf.path_points(score, options.threshold)

    report("fit")
    if np.ndim(camera.offset) != 0:
        raise ValueError("a camera offset per pixel is not supported here: the dynamic layer is "
                         "handed to the fit as counts with one offset")
    fitted, strong = _fit_stack(dynamic, engine, finder, camera,
                                range(n) if fit_frames is None else fit_frames)
    f = np.asarray(fitted["frame"])
    ox, oy = camera.roi_offset
    usual = strong & passes(fitted, options.usual_filter)
    loose = passes(fitted, options.loose_filter)
    seconds = own_frame_s if own_frame_s > 0 else np.nan
    pts = {"frame": points["t"], "x": (points["x"] + ox) * px, "y": (points["y"] + oy) * py,
           "score": points["score"], "vx": points["vx"] * px / seconds,
           "vy": points["vy"] * py / seconds}
    a = mf.admit(f, fitted["x_nm"], fitted["y_nm"], usual, loose, pts, options.near_nm)
    columns = dict(fitted.columns)
    columns.update({"admitted": a["admitted"].astype(np.int8),
                    "motion_score": a["motion_score"].astype(np.float32),
                    "vx_nm_s": a["vx"].astype(np.float32), "vy_nm_s": a["vy"].astype(np.float32)})
    every = Localizations({**columns, "usual": usual.astype(np.int8)}, dict(fitted.metadata))
    kept = Localizations(columns, dict(fitted.metadata))[a["keep"]]

    # step 6: the static layer's spots, where its median was computed exactly
    lit = lit_mask(pedestal) if pedestal is not None else None
    static_locs, duplicates = None, 0
    if options.static_spots and static is not None and fit_frames is None:
        report("static spots")
        samples = np.arange(0, n, max(int(options.static_every), 1))
        sf, s_strong = _fit_stack(static[samples], engine, finder, camera, range(len(samples)))
        keep = s_strong & passes(sf, options.usual_filter)
        sf = sf[keep]
        sf.columns["frame"] = samples[np.asarray(sf["frame"], np.int64)].astype(np.int64)
        m = len(sf)
        extra = {"admitted": np.zeros(m, np.int8), "motion_score": np.full(m, np.nan, np.float32),
                 "vx_nm_s": np.full(m, np.nan, np.float32), "vy_nm_s": np.full(m, np.nan, np.float32)}
        static_locs = Localizations({**sf.columns, **extra}, dict(sf.metadata))
        same = duplicate_rows(kept["frame"], kept["x_nm"], kept["y_nm"], static_locs["frame"],
                              static_locs["x_nm"], static_locs["y_nm"], options.duplicate_nm)
        duplicates = int(same.sum())
        kept = kept[~same]
    parts = [(kept, 0)] + ([(static_locs, 1)] if static_locs is not None else [])
    for part, layer in parts:
        part.columns["layer"] = np.full(len(part), layer, np.int8)
        if lit is not None:
            part.columns["lit"] = _at(lit, np.asarray(part["x_nm"]) / px - ox,
                                      np.asarray(part["y_nm"]) / py - oy).astype(np.int8)
    if static_locs is not None and len(static_locs):
        from .locs import concat
        kept = concat([kept, static_locs]) if len(kept) else static_locs
    lit_area = (float(lit.sum()) * px * py * 1e-6) if lit is not None else None
    return {"locs": kept, "all": every, "points": points, "score": score, "static": static,
            "dynamic": dynamic, "pedestal": pedestal, "lit_area_um2": lit_area,
            "duplicates": duplicates}


def _fit_stack(stack, engine, finder, camera, frames):
    """``(fits, strong)`` of the frames ``frames`` of ``stack`` (photons), handed to ``engine`` as
    counts; ``strong``: which fits' candidates the usual cutoff found too (`TieredFinder`).  Frames
    are counted in ``stack``."""
    counts = np.asarray(stack, np.float32) / np.float32(camera.adu_to_photons) + np.float32(camera.offset)
    getattr(finder, "reset", lambda: None)()
    frames = [int(k) for k in frames]
    if len(frames) == len(counts) and frames == list(range(len(counts))):
        engine.detect(counts, 0)
    else:
        for k in frames:
            engine.detect(counts[k:k + 1], k)
    batch = engine.take()
    fitted = engine.fitted(batch) if batch is not None else None
    if fitted is None or not len(fitted):
        fitted = Localizations({"frame": np.zeros(0, np.int64), "x_nm": np.zeros(0, np.float32),
                                "y_nm": np.zeros(0, np.float32)}, {})
    f = np.asarray(fitted["frame"])
    # the fit reports positions on the chip, the camera ROI's corner added (none on a half's own
    # pixels, `SplitEngine`); the candidates are in the frames' pixels
    ox, oy = camera.roi_offset
    strong = (finder.strong(f, np.asarray(fitted["peak_x_pix"]) - ox,
                            np.asarray(fitted["peak_y_pix"]) - oy)
              if "peak_x_pix" in fitted else np.zeros(len(f), bool))
    return fitted, strong


def duplicate_rows(frame, x, y, s_frame, s_x, s_y, distance_nm: float) -> np.ndarray:
    """Which rows (``frame``, ``x``, ``y``) lie within ``distance_nm`` of a row of the second set
    in the same frame: the dynamic fits that are a static spot seen again."""
    from scipy.spatial import cKDTree
    frame, s_frame = np.asarray(frame, np.int64), np.asarray(s_frame, np.int64)
    out = np.zeros(len(frame), bool)
    if not len(frame) or not len(s_frame) or not distance_nm > 0:
        return out
    for k in np.intersect1d(np.unique(frame), np.unique(s_frame)):
        a, b = np.flatnonzero(frame == k), np.flatnonzero(s_frame == k)
        d, _ = cKDTree(np.c_[np.asarray(s_x, float)[b], np.asarray(s_y, float)[b]]).query(
            np.c_[np.asarray(x, float)[a], np.asarray(y, float)[a]])
        out[a] = d <= distance_nm
    return out


# ------------------------------------------------------------------- the engine
#: the table's metadata key of `TrackEngine.record`
RECORD = "track_fit"


class TrackEngine:
    """The movie in, steps 1-5 per half at its end (`end`), the kept fits out -- driven by
    `pipeline.drive` as every fitter's engine is: `push` holds the blocks, `flush` has nothing
    to give, `end` (the source's end) does the work.

    ``finders`` is one per half (`TieredFinder`s, maybe in a region's wrapper); ``layout`` the
    halves on the frames (`channels.ChannelLayout`), None for the whole chip as one half.  The
    table's positions are on the chip, as every fitter's, with ``camera_channel`` the half (none
    for the whole chip, one colour);
    ``frame`` is the movie's.  After `end`, `own_frames` holds each half's own frames (movie
    numbers) and `said` how they were found; ``report`` hears the steps.
    """

    def __init__(self, camera, finders, model, fit, layout=None, options: Optional[TrackOptions] = None,
                 frame_time_s: Optional[float] = None, report: Callable[[str], None] = lambda text: None):
        from .pipeline import LocalizationEngine
        self.camera, self.layout, self.model = camera, layout, model
        self.options = options or TrackOptions()
        self.frame_time_s = frame_time_s
        if self.options.motion and not frame_time_s:
            raise ValueError("the motion filter needs the frame time, for its speeds in um/s: set "
                             "it in the microscope part (frame time)")
        self.report = report
        self.finders = list(finders)
        if layout is not None:
            from .multichannel import SplitEngine
            self._split = SplitEngine(camera, self.finders, model, layout, fit)
            self.engines = self._split.engines
        else:
            self._split = None
            self.engines = [LocalizationEngine(camera, self.finders[0], model, fit)]
        self.chip = None                      # the layout on the chip, as the table records it
        self._blocks: List[np.ndarray] = []
        self._first: Optional[int] = None
        self.own_frames: List[np.ndarray] = []
        self.said: List[str] = []
        self.paths: List[int] = []
        self.lit_area_um2: List[Optional[float]] = []      # per half, its lit part (`lit_mask`)
        self.duplicates: List[int] = []                     # per half, dynamic fits dropped
        self.stats = {"frames": 0, "localizations": 0, "admitted": 0, "candidates": 0,
                      "rois": 0, "detect_seconds": 0.0, "fit_seconds": 0.0}

    @property
    def finder(self):
        return self.finders[0]

    def push(self, frames: np.ndarray, first_frame: int = 0) -> None:
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        if self._first is None:
            self._first = int(first_frame)
        self._blocks.append(frames)
        self.stats["frames"] += len(frames)
        return None

    def flush(self) -> None:
        return None

    def halves(self, photons: np.ndarray) -> List[np.ndarray]:
        """The frames (n, H, W) cut into each half's own pixels, flipped as the layout says."""
        if self.layout is None:
            return [photons]
        cut = self.layout.cut(photons)
        return [cut[:, c, :h, :w] for c, (w, h) in enumerate(self.layout.sizes)]

    def end(self) -> Optional[Localizations]:
        if not self._blocks:
            return None
        from .camera import to_photons
        from .dynamic_layer import brightness, own_frames
        frames = np.concatenate(self._blocks)
        self._blocks = []
        first = self._first or 0
        photons = to_photons(frames, self.camera)
        del frames
        halves = self.halves(photons)
        own, self.said = own_frames(brightness(halves), self.options.excitation)
        parts = []
        self.own_frames, self.paths, self.lit_area_um2, self.duplicates = [], [], [], []
        for c, half in enumerate(halves):
            o = own[c]
            step = float(np.median(np.diff(o))) if len(o) > 1 else 1.0
            tell = ((lambda text, c=c: self.report(f"colour {c + 1}: {text}")) if len(halves) > 1
                    else self.report)
            done = fit_half(half[o], self.engines[c], self.finders[c], self.engines[c].camera,
                            self.options, step * (self.frame_time_s or 0.0), report=tell)
            locs = done["locs"]
            locs.columns["frame"] = (first + o[np.asarray(locs["frame"], np.int64)]).astype(np.int64)
            locs = self._on_chip(c, locs)
            parts.append(locs)
            self.own_frames.append(first + o)
            self.paths.append(int(len(np.unique(done["points"]["path"]))))
            self.lit_area_um2.append(done["lit_area_um2"])
            self.duplicates.append(done["duplicates"])
            self.stats["admitted"] += int(np.sum(np.asarray(locs["admitted"]) > 0))
        for engine in self.engines:
            for key in ("candidates", "rois", "detect_seconds", "fit_seconds"):
                self.stats[key] += engine.stats.get(key, 0)
        from .locs import concat
        parts = [p for p in parts if len(p)]
        if not parts:
            return None
        joined = concat(parts) if len(parts) > 1 else parts[0]
        joined = joined[np.argsort(np.asarray(joined["frame"]), kind="stable")]
        self.stats["localizations"] = len(joined)
        return joined

    def _on_chip(self, c: int, locs: Localizations) -> Localizations:
        if self._split is not None:
            return self._split._on_chip(c, locs)
        return locs                           # one colour: no half to name

    def own_index(self, frame, camera_channel) -> np.ndarray:
        """Each row's own frame: its place among its half's own frames (`own_frames`), what the
        linker counts jumps and memory in."""
        frame = np.asarray(frame, np.int64)
        half = (np.zeros(len(frame), np.int64) if camera_channel is None
                else np.asarray(camera_channel, np.int64))
        out = np.zeros(len(frame), np.int64)
        for c, o in enumerate(self.own_frames):
            m = half == c
            out[m] = np.searchsorted(o, frame[m])
        return out

    def record(self) -> dict:
        """What a reader of the table needs of the fit, kept in its metadata (`RECORD`): per
        half (``camera_channel``, colour) the own frames' first and step -- under alternating
        excitation every other frame -- the lit area, the static layer's sampling and the
        dynamic fits dropped as duplicates of static spots."""
        halves = []
        for c, o in enumerate(self.own_frames):
            step = int(np.median(np.diff(o))) if len(o) > 1 else 1
            halves.append({"first": int(o[0]) if len(o) else 0, "step": max(step, 1),
                           "lit_area_um2": self.lit_area_um2[c] if c < len(self.lit_area_um2) else None,
                           "duplicates": self.duplicates[c] if c < len(self.duplicates) else 0})
        return {"halves": halves, "frame_time_s": self.frame_time_s,
                "static_every": int(self.options.static_every),
                "static_spots": bool(self.options.static_spots and self.options.static_half_frames > 0)}

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations ({s['admitted']} admitted) from "
                f"{s['frames']} frames")

