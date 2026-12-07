"""Putting the stages together.

:class:`LocalizationEngine` is the actual driver: images are pushed in, ROIs
accumulate until there are enough to fit efficiently, and localizations come
out.  It never asks how many frames there will be, so the same object serves an
offline file and a live acquisition; :func:`fit_stack` is just a loop over a
file wrapped around it.

All state that has to survive between blocks -- the ROI buffer -- lives here,
so the stages themselves stay stateless functions.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .camera import fit_photons
from .detect import Candidates, PeakFinder
from .locs import Localizations, fit_to_localizations, to_nm, valid
from .metadata import CameraMetadata
from .psf import PSFModel
from .fit_rois import ROIStack, cut_rois
from .params import param


@dataclass
class FitSettings:
    """Everything about the fit that is not the camera or the PSF model."""

    roisize: int = param(13, label="fit box", unit="px", min=5,
                         help="the square cut around each candidate and "
                              "fitted")
    iterations: int = param(50, min=1, advanced=True,
                            help="the most steps a fit may take")
    # speed and memory only, never the result: for scripts, not the form
    max_block_rois: int = param(15000, label="boxes per fit", min=100,
                                hidden=True,
                                help="how many are collected before they "
                                     "are fitted together; speed and memory "
                                     "only")
    n_threads: int = param(0, label="threads", min=0, help="0: one per core",
                           hidden=True)
    max_fit_distance: Optional[float] = param(None, label="max fit distance",
                                              unit="px", advanced=True,
                                              help="reject fits that ran "
                                                   "off; auto: keep all")
    # off by default: a map has to be made first (`scmos`), and with it off the
    # fit is exactly what it was before maps existed
    per_pixel_noise: bool = param(False, label="per-pixel noise", advanced=True,
                                  help="an sCMOS's offset and read noise pixel by "
                                       "pixel, from the camera's noise map")

    def block_rois(self) -> int:
        """SMAP scales the block with the ROI area; keep that behaviour."""
        return max(1, int(self.max_block_rois * 100 / self.roisize ** 2))


@dataclass
class LocalizationEngine:
    """Turns blocks of raw frames into localizations.

    ``push`` returns localizations whenever enough ROIs have accumulated,
    otherwise ``None``.  ``flush`` fits whatever is left.  For online use, call
    ``flush`` on a timer as well, so sparse data still yields results promptly.
    """

    camera: CameraMetadata
    finder: PeakFinder
    model: PSFModel
    settings: FitSettings = field(default_factory=FitSettings)

    #: the camera's noise map cut to the frames (`scmos.FitNoise`): read on
    #: the first block when `FitSettings.per_pixel_noise` is on, or given
    noise: Optional["FitNoise"] = None
    #: the ROIs' centres (n, 2) in these frames' pixels onto the camera chip, for a field-dependent
    #: PSF: the camera ROI's corner added if None; a split chip's channel puts its own pixels back
    #: where they lie (`multichannel.SplitEngine`)
    on_chip: Optional[object] = None
    #: fit each block in a worker thread while the next blocks are converted, searched and cut,
    #: `flush` then handing back the block before -- for a whole file driven by `drive`, which takes
    #: the last one from `end`; a live fit or a preview wants each block's at once.  The same table
    #: in the same order either way (`MultiChannelEngine.overlap`, whose shape this is)
    overlap: bool = False

    _rois: List[np.ndarray] = field(default_factory=list, init=False)
    _variances: List[np.ndarray] = field(default_factory=list, init=False)
    _candidates: List[Candidates] = field(default_factory=list, init=False)
    _buffered: int = field(default=0, init=False)
    _pending: Optional[object] = field(default=None, init=False)     # the fit in the worker
    _worker: Optional[object] = field(default=None, init=False)
    stats: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.stats = {"frames": 0, "candidates": 0, "rois": 0, "localizations": 0,
                      "dropped_at_border": 0, "rejected": 0, "duplicates": 0,
                      "detect_seconds": 0.0, "fit_seconds": 0.0}

    # --------------------------------------------------------------- driving it
    def push(self, frames: np.ndarray, first_frame: int = 0
             ) -> Optional[Localizations]:
        """Process a block of raw frames ``(n, y, x)``."""
        self.detect(frames, first_frame)
        if self._buffered >= self.settings.block_rois():
            return self.flush()
        return None

    def detect(self, frames: np.ndarray, first_frame: int = 0) -> None:
        """A block of raw frames converted, searched and cut into the buffer, not fitted."""
        t0 = time.perf_counter()
        noise = self._noise(frames)
        counts = raw_counts(frames, self.camera, noise)
        if counts is not None:
            # the raw frames searched, and only the boxes in photons (`detect.Counts`)
            candidates, _ = self.finder(frames, first_frame=first_frame,
                                        n_threads=self.settings.n_threads, counts=counts)
            rois = cut_rois(frames, candidates, self.settings.roisize,
                            first_frame=first_frame, counts=counts,
                            n_threads=self.settings.n_threads)
        else:
            photons = fit_photons(frames, self.camera, noise, n_threads=self.settings.n_threads)
            candidates, _ = self.finder(photons, first_frame=first_frame,
                                        n_threads=self.settings.n_threads)
            rois = cut_rois(photons, candidates, self.settings.roisize,
                            first_frame=first_frame, n_threads=self.settings.n_threads)
        self.stats["detect_seconds"] += time.perf_counter() - t0
        self.stats["frames"] += len(frames)
        self.stats["candidates"] += len(candidates)
        self.stats["dropped_at_border"] += len(candidates) - len(rois)

        if len(rois):
            self._rois.append(rois.images)
            self._candidates.append(rois.candidates)
            if noise is not None:
                from .scmos import cut
                self._variances.append(cut(noise.variance, rois.candidates,
                                           self.settings.roisize))
            self._buffered += len(rois)

    def flush(self) -> Optional[Localizations]:
        """Fit everything buffered so far: its localizations -- or, with `overlap`, those of the
        block fitted before, this one's fit started in the worker."""
        batch = self.take()
        if not self.overlap:
            return None if batch is None else self.fitted(batch)
        # Conversion, peak finding and cutting ran in this thread between the fits, every core
        # idle but the few they keep busy: 55-67 % of Spline 3D's loop at ten molecules a frame
        # (docs/performance.md).  One fit in flight, so the blocks come back in order and memory
        # holds at most two blocks of ROIs.
        before = self.end()
        if batch is not None:
            if self._worker is None:
                from concurrent.futures import ThreadPoolExecutor

                from .resources import carry
                self._worker = ThreadPoolExecutor(1, thread_name_prefix="smappy-fit",
                                                  initializer=carry())
            self._pending = self._worker.submit(self.fitted, batch)
        return before

    def end(self) -> Optional[Localizations]:
        """The fit still in the worker, waited for (`overlap`); None when there is none."""
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        return pending.result()

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.shutdown(wait=False)

    def take(self):
        """The buffer emptied, as one batch for `fitted`; None when it is empty."""
        if not self._rois:
            return None
        images = np.concatenate(self._rois) if len(self._rois) > 1 else self._rois[0]
        candidates = _concat_candidates(self._candidates)
        per_pixel = (np.concatenate(self._variances) if self._variances else None)
        self._rois, self._variances, self._candidates, self._buffered = [], [], [], 0
        return images, candidates, per_pixel

    def fitted(self, batch) -> Localizations:
        """A batch from `take` fitted: its localizations, in nanometres."""
        images, candidates, per_pixel = batch
        stack = ROIStack(images, candidates, self.settings.roisize)
        t0 = time.perf_counter()
        variance = self.camera.readout_variance
        extra = {}
        if per_pixel is not None:
            # each pixel's own variance, added to the data here and to the
            # model in the fitter: the background stays the background
            variance, extra["variance"] = 0.0, per_pixel
            stack = ROIStack(stack.images + per_pixel, candidates, self.settings.roisize)
        if getattr(self.model, "field_dependent", False):
            # each ROI's centre on the chip, for a PSF that varies over it
            centres = np.stack([stack.candidates.x, stack.candidates.y], 1).astype(float)
            if self.on_chip is not None:
                extra["chip_xy"] = self.on_chip(centres)
            else:
                extra["chip_xy"] = centres + np.asarray(self.camera.roi_offset, float)
        result = self.model.fit(with_readout(stack.images, variance),
                                iterations=self.settings.iterations,
                                n_threads=self.settings.n_threads, **extra)
        without_readout(result, self.model, variance)
        self.stats["fit_seconds"] += time.perf_counter() - t0
        self.stats["rois"] += len(stack)

        locs = fit_to_localizations(result, stack, self.model, self.camera)
        keep = valid(locs, self.settings.max_fit_distance)
        self.stats["rejected"] += int((~keep).sum())
        locs = locs[keep]
        # a streak's two ends found as two candidates, fitted to the one molecule
        once = one_per_molecule(np.asarray(locs["x_pix"]), np.asarray(locs["y_pix"]),
                                np.asarray(locs["frame"]), np.asarray(locs["peak_x_pix"]),
                                np.asarray(locs["peak_y_pix"]))
        self.stats["duplicates"] += int((~once).sum())
        locs = locs[once]
        self.stats["localizations"] += len(locs)

        return to_nm(locs, *self.camera.pixelsize_nm_or_default, keep_pixels=False)

    def _noise(self, frames: np.ndarray):
        """The noise map for these frames, read once; None without one."""
        if self.noise is None and getattr(self.settings, "per_pixel_noise", False):
            from .scmos import for_frames
            self.noise = for_frames(self.camera, np.shape(frames)[-2:])
            self.stats["noise_map"] = self.noise.path
        return self.noise

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations from {s['frames']} frames "
                f"({s['detect_seconds']:.1f} s detection, "
                f"{s['fit_seconds']:.1f} s fitting)")


def raw_counts(frames: np.ndarray, camera: CameraMetadata, noise=None):
    """How ``frames`` become photons, for peak finding on the raw frames
    (`detect.Counts`); None where they are searched in photons: a noise map's
    per-pixel offsets, an offset per pixel, or frames that are not numbers."""
    if noise is not None:
        return None
    camera.require("conversion", "offset")
    frames = np.asarray(frames)
    if np.ndim(camera.offset) != 0 or frames.dtype.kind not in "uif":
        return None
    from .detect import Counts
    return Counts(float(camera.offset), float(camera.adu_to_photons), float(camera.excess_noise))


#: Two fits of one frame closer than this (pixels) are one molecule's (`one_per_molecule`).
SAME_MOLECULE_PIXELS = 1.0


def one_per_molecule(x: np.ndarray, y: np.ndarray, frame: np.ndarray, peak_x: np.ndarray,
                     peak_y: np.ndarray, distance: float = SAME_MOLECULE_PIXELS) -> np.ndarray:
    """Which fits to keep where two of a frame ended on the same molecule: the one nearest its own box's centre.

    Far from focus an astigmatic spot is a streak several pixels long, and the
    peak finder (a strict 3 x 3 maximum of the difference of Gaussians, at
    1.2 px) finds a maximum at each end of it, the ends 4 -- 5 px apart.  Each
    end is a candidate, both boxes hold the whole spot, and both fits converge
    to the one molecule.  On the DECODE benchmark's isolated molecules
    (`docs/decode/benchmark.md`) Spline 3D fitted 12 -- 20 % of those at
    300 -- 700 nm from focus twice, none near it; the two-colour fitters, whose
    channels' ends do not pair either, 19 -- 29 % (`docs/decode/plex-plan.md`
    §14), the two fits a median 15 -- 28 nm apart.  The candidates cannot be
    told apart before the fit (two molecules 5 px apart look the same), so the
    duplicates are dropped after it -- by `LocalizationEngine.flush` and
    `multichannel.MultiChannelEngine.flush`.

    A single-emitter fit cannot put two molecules within a pixel of each other
    (both fits slide to the light's centre), so two fits that close are one: of
    the two-colour pairs within 100 nm, 97 -- 100 % came from one simulated
    molecule, and the rest were two molecules 400 -- 800 nm apart fitted, both,
    between them.  The kept fit is the one nearest its own candidate -- the box
    that holds most of the spot -- and the rule is greedy, so a chain of three
    keeps one.
    """
    n = len(x)
    keep = np.ones(n, bool)
    if n < 2:
        return keep
    from scipy.spatial import cKDTree

    frame = np.asarray(frame, np.int64)
    span = float(np.nanmax(np.abs(np.r_[x, y]))) + 4 * distance + 1.0
    points = np.c_[(frame - frame.min()) * 2 * span + np.asarray(x, float), np.asarray(y, float)]
    finite = np.isfinite(points).all(axis=1)
    index = np.flatnonzero(finite)
    pairs = cKDTree(points[finite]).query_pairs(distance, output_type="ndarray")
    if not len(pairs):
        return keep
    pairs = index[pairs]
    off = np.hypot(np.asarray(x, float) - peak_x, np.asarray(y, float) - peak_y)
    # each pair once, the better fit first; a fit already dropped drops no other
    better = off[pairs[:, 0]] <= off[pairs[:, 1]]
    first = np.where(better, pairs[:, 0], pairs[:, 1])
    second = np.where(better, pairs[:, 1], pairs[:, 0])
    for i in np.argsort(off[first], kind="stable"):
        if keep[first[i]]:
            keep[second[i]] = False
    return keep


def with_readout(images: np.ndarray, variance: float) -> np.ndarray:
    """The ROIs with the read noise's variance added to every pixel.

    With the background a free parameter, this is the read-noise term of an
    sCMOS likelihood (Huang et al. 2013): the fit's background takes the
    constant, so every model value it evaluates -- in the likelihood, its
    weights and the Cramer-Rao bound -- is the model plus the variance.
    `without_readout` takes it off the background afterwards.
    """
    if not variance:
        return images
    return np.asarray(images, np.float32) + np.float32(variance)


def without_readout(result, model, variance: float) -> None:
    """Take the variance `with_readout` added back off the fitted background.

    In place, on every background the fit has: one, or one per channel of a
    global fit whose background is free.  The error is unchanged -- a
    constant moves the value and not its spread.
    """
    if not variance:
        return
    slot = getattr(model, "slot", None)
    if slot is None:
        columns = [3]                        # every single-channel model's
    else:
        shared = model.shared[3]
        columns = sorted({slot(3, c) for c in range(1 if shared else model.n_channels)})
    result.theta[:, columns] -= np.float32(variance)


def prefetch(source: Iterable, depth: int = 2) -> Iterator:
    """Yield from ``source`` while a background thread reads ahead.

    Reading frames from disk and processing them are independent, and both
    release the GIL for most of their work, so overlapping them costs one
    thread and hides the read time almost entirely.  ``depth`` bounds how many
    blocks may be held in memory at once, which keeps this usable for a long
    acquisition.
    """
    if depth <= 0:
        yield from source
        return

    items: "queue.Queue" = queue.Queue(maxsize=depth)
    sentinel = object()
    # A consumer may walk away: a fit that is stopped, a live run that times
    # out, a `for ... break`.  Without this the reader sits on a full queue
    # for the life of the process, holding its blocks -- and a daemon thread
    # parked mid-`put` is what turns an unrelated re-entrant event loop into
    # a crash later on.
    stop = threading.Event()

    def offer(item) -> bool:
        """Hand one item over; False once nobody is listening any more."""
        while not stop.is_set():
            try:
                items.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def reader():
        try:
            for item in source:
                if not offer(item):
                    return
        except BaseException as error:  # re-raised in the consumer
            offer(error)
        finally:
            offer(sentinel)

    from .resources import carried
    thread = threading.Thread(target=carried(reader), daemon=True)   # a job's reader is its too
    thread.start()
    try:
        while True:
            item = items.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while True:                     # unblock a reader waiting on a full queue
            try:
                items.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=1.0)


def _concat_candidates(parts: List[Candidates]) -> Candidates:
    if len(parts) == 1:
        return parts[0]
    return Candidates(
        frame=np.concatenate([p.frame for p in parts]),
        x=np.concatenate([p.x for p in parts]),
        y=np.concatenate([p.y for p in parts]),
        value=np.concatenate([p.value for p in parts]),
    )


def fit_stack(frames: Iterable[Tuple[int, np.ndarray]], camera: CameraMetadata,
              finder: PeakFinder, model: PSFModel,
              settings: Optional[FitSettings] = None,
              sink: Optional[Callable[[Localizations], None]] = None,
              progress: Optional[Callable[[LocalizationEngine], None]] = None,
              read_ahead: int = 2, overlap: bool = False
              ) -> Tuple[Localizations, LocalizationEngine]:
    """Run the pipeline over an iterable of ``(first_frame, block)``.

    ``sink`` is called with each finished block of localizations -- pass the
    ``append`` method of a :class:`~smappy.io.hdf5.LocalizationWriter` to
    stream to disk instead of keeping everything in memory.

    ``read_ahead`` blocks are fetched from ``frames`` by a background thread;
    set it to 0 to read strictly in step with processing.  ``overlap`` fits
    each block while the next is found (`LocalizationEngine.overlap`): for a
    whole file, not for frames still arriving.
    """
    engine = LocalizationEngine(camera, finder, model, settings or FitSettings(),
                                overlap=overlap)
    return drive(engine, frames, sink=sink, progress=progress,
                 read_ahead=read_ahead), engine


def drive(engine, frames: Iterable[Tuple[int, np.ndarray]],
          sink: Optional[Callable[[Localizations], None]] = None,
          progress: Optional[Callable[[object], None]] = None,
          read_ahead: int = 2,
          flush_seconds: Optional[float] = None) -> Localizations:
    """Push blocks through anything with ``push`` and ``flush``.

    Split out of `fit_stack` so that the multi-channel engine
    (`smappy.multichannel.MultiChannelEngine`), which buffers one ROI per
    channel rather than single ones, is driven by the same loop.

    ``flush_seconds`` fits what is buffered at least that often, for a live
    source: the buffer holds thousands of ROIs, and a sparse acquisition would
    otherwise show nothing for minutes (`smappy.live.LiveFit` does the same).
    It is checked once per block, so a source that pauses should send empty
    blocks while it waits (`watch_stack(idle_blocks=True)`).
    """
    collected = Localizations()

    def emit(locs: Optional[Localizations]) -> None:
        if locs is None or len(locs) == 0:
            return
        if sink is not None:
            sink(locs)
        else:
            collected.extend(locs)

    last_flush = time.monotonic()
    for first_frame, block in prefetch(frames, read_ahead):
        # an empty block is a live source saying nothing has arrived
        # (`watch_stack(idle_blocks=True)`): only the clock below has work
        if len(block):
            emit(engine.push(block, first_frame))
        if flush_seconds is not None and time.monotonic() - last_flush >= flush_seconds:
            emit(engine.flush())
            last_flush = time.monotonic()
        if progress is not None:
            progress(engine)
    emit(engine.flush())
    # an engine that holds frames back for context it has not seen yet -- DECODE's, which
    # localizes a frame with its neighbours -- localizes them at the end of the source
    end = getattr(engine, "end", None)
    if end is not None:
        emit(end())
    return collected


def provenance(camera: CameraMetadata, finder: PeakFinder, model: PSFModel,
               settings: FitSettings, source=None) -> dict:
    """A record of how a result was produced, for the output file."""
    info = {
        "source": str(source) if source is not None else None,
        "camera": camera.to_dict(),
        "detection": {"filter": str(finder.filter), "cutoff": str(finder.cutoff)},
        "psf_model": str(model),
        "fit": {"roisize": settings.roisize, "iterations": settings.iterations,
                "rois_per_block": settings.block_rois(),
                "max_fit_distance": settings.max_fit_distance},
        # the map's file, so the table says which pixels' noise it was fitted with
        "noise_map": (camera.noise_map if getattr(settings, "per_pixel_noise", False)
                      else None),
        "smappy_version": _version(),
    }
    calibration = getattr(model, "calibration", None)
    if calibration is not None:
        info["calibration"] = {
            "file": str(calibration.source),
            "dz_nm": calibration.dz, "z0": calibration.z0,
            "grid": list(calibration.shape),
            "em_on": calibration.em_on,
            # what *Field correction* needs to draw the same spline again and measure its bias there
            "fit_box_px": settings.roisize,
            "field": ("node splines" if getattr(calibration, "field_splines", None) is not None
                      else "centre spline"),
        }
        depth = (calibration.parameters or {}).get("sample_depth")
        if depth:
            info["calibration"]["sample_depth"] = depth
        conversion = calibration.parameters.get("smappy_conversion")
        if conversion:  # a SMAP spline of x-mirrored beads, flipped on load
            info["calibration"]["conversion"] = conversion
    return info


def _version() -> str:
    """The installed version, for the provenance of every output file.

    The distribution is ``smappy-smlm`` while the import name is ``smappy``, so
    the lookup has to use the distribution's name -- asking for "smappy" finds
    nothing (or, worse, an unrelated package of that name) and would quietly
    stamp every file with the fallback.
    """
    from . import _installed_version
    return _installed_version()
