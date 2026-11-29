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
   (`motion_filter.admit`).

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

__all__ = ["TrackOptions", "TieredFinder", "TrackEngine", "passes", "USUAL_FILTER", "LOOSE_FILTER"]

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

    def __post_init__(self):
        self.usual_filter = dict(USUAL_FILTER if self.usual_filter is None else self.usual_filter)
        self.loose_filter = dict(LOOSE_FILTER if self.loose_filter is None else self.loose_filter)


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
    counts = dynamic / np.float32(camera.adu_to_photons) + np.float32(camera.offset)
    getattr(finder, "reset", lambda: None)()
    frames = range(n) if fit_frames is None else [int(k) for k in fit_frames]
    if fit_frames is None:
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
    # pixels, `SplitEngine`); the candidates and the paths are in the frames' pixels
    ox, oy = camera.roi_offset
    strong = (finder.strong(f, np.asarray(fitted["peak_x_pix"]) - ox,
                            np.asarray(fitted["peak_y_pix"]) - oy)
              if "peak_x_pix" in fitted else np.zeros(len(f), bool))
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
    return {"locs": kept, "all": every, "points": points, "score": score, "static": static,
            "dynamic": dynamic, "pedestal": pedestal}


# ------------------------------------------------------------------- the engine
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
        self.own_frames, self.paths = [], []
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

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations ({s['admitted']} admitted) from "
                f"{s['frames']} frames")

