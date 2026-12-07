"""One emitter seen in several channels of a frame, fitted as one: the engine.

For any `ChannelLayout` -- the two halves of a two-colour splitter, the four
phase images of a 4Pi microscope, in rectangles of one chip or in separate
files side by side -- with one set of conventions: every channel's ROI is cut
at its own integer pixel, nothing is resampled for the fit, and the sub-pixel
remainder of where the layout's map puts the molecule rides in the fitter's
link, with the map's local scale as the link's factor (`build_link`).

What differs is where the candidates come from.  A 4Pi molecule's four
images differ only by the interference, which shifts its light between them,
so a molecule bright in one channel may be nearly dark in the next.  Summing
the channels -- mapped onto channel 0 for this, and only for this -- cancels
the interference (the four phases are a quarter turn apart) and gives every
molecule its whole signal, twice the signal-to-noise of one channel: one peak
per molecule, nothing to pair.  SMAP found peaks per channel and merged them
(``PeakCombiner``), which a dark channel defeats.

Two colours are the other way round: each dye is bright in one channel and
may be all but dark in the other, so a sum would add one channel's noise to
the other's signal.  Their molecules are found in each channel with its own
cutoff and paired (`paired_candidates`), as SMAP's ``PeakCombiner`` did on
the halves of a chip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .channels import ChannelLayout, detection_lookup, local_scale, onto_reference
from .detect import Candidates
from .dualfit import MATCH_PIXELS, PairedROIs, _concat_pairs, _match, paired_to_localizations
from .pipeline import SAME_MOLECULE_PIXELS, one_per_molecule  # noqa: F401  (re-exported)

#: how the engine finds its molecules: on the channels' sum (4Pi), or in each channel, paired (two colours)
DETECTION = ("sum", "pairs")


def detection_image(channels: np.ndarray, layout: ChannelLayout, lookups: Optional[list] = None,
                    n_threads: int = 0, resampling: str = "nearest") -> np.ndarray:
    """(n, C, h, w) channels -> (n, h, w): their sum on channel 0's pixels.

    Each channel is read onto channel 0's pixels by ``lookups`` (`channels.detection_lookup`, made here
    with ``resampling`` when not given) and added; the peak finder's own filter smooths the sum, so the
    pixels the nearest-pixel lookup skips or doubles -- a row or column where the scale differs from one,
    a step where a rotation crosses a rounding boundary -- cost no more than half a pixel of alignment in
    one channel of the four.
    """
    if not layout.same_size:
        raise ValueError("the channels' sum needs channels of one size; these are "
                         f"{layout.sizes}: find the molecules in each channel instead")
    n, C, h, w = channels.shape
    if lookups is None:
        lookups = [None] + [detection_lookup(layout, c, (h, w), resampling) for c in range(1, C)]
    kernel = _channel_sum_kernel(channels, layout, lookups)
    if kernel is not None:
        return kernel(n_threads)
    total = np.array(channels[:, 0], np.float32)
    for c in range(1, C):
        if np.allclose(layout.maps[c], np.eye(3)):
            total += channels[:, c]
            continue
        total += onto_reference(channels[:, c], lookups[c])
    return total


def _channel_sum_kernel(channels: np.ndarray, layout: ChannelLayout, lookups: list):
    """`detection_image`'s sum in the extension's threaded kernel (`csrc/photons.hpp`), as a
    function of the thread count, for nearest-pixel lookups of float32 channels; None otherwise.

    The same float32 additions in the same order as the loop it replaces, so the same image to the
    last bit (tested): on one core the loop was two thirds of the 4Pi channel sum's time.
    """
    from . import detect
    kernel = getattr(detect._fit3d, "channel_sum", None)
    if kernel is None or channels.dtype != np.float32:
        return None
    _, C, h, w = channels.shape
    identity = np.array([c == 0 or np.allclose(layout.maps[c], np.eye(3)) for c in range(C)], np.uint8)
    index = np.zeros((C, h * w), np.int64)
    inside = np.zeros((C, h * w), np.uint8)
    for c in range(1, C):
        if identity[c]:
            continue
        lookup = lookups[c]
        if lookup is None or lookup.mode != "nearest":
            return None
        index[c], inside[c] = lookup.index, lookup.inside
    data = np.ascontiguousarray(channels)
    return lambda n_threads: kernel(data, index, inside, identity, int(n_threads))


def paired_candidates(found: List[Candidates], layout: ChannelLayout,
                      match_px: float = MATCH_PIXELS,
                      drift: "Optional[ChannelDrift]" = None) -> Tuple[Candidates, int]:
    """Two channels' peaks as one list on channel 0's pixels, and how many were pairs.

    SMAP's ``PeakCombiner``'s steps, on the channels' own pixels: the second
    channel's peaks put on channel 0 by the map; mutual nearest neighbours within ``match_px`` merged
    as a mean weighted by the square root of their values, their value the sum; every peak only one
    channel saw kept too -- a lone peak in channel 0, the lone ones of channel 1, then the pairs, per
    frame -- and every position rounded to channel 0's pixel.  Where the box goes in the other channel
    is then `channel_candidates`'.  ``drift`` (the channel move, `channel_move`) is where channel 1
    lies beyond the map: its peaks are taken back by it before they are mapped, so a splitter moved
    since the beads still pairs.
    """
    if len(found) != 2:
        raise ValueError(f"pairing takes two channels, not {len(found)}")
    ref_all, other_all = found
    frames, xs, ys, values = [], [], [], []
    matched = 0
    for frame in np.unique(np.r_[ref_all.frame, other_all.frame]):
        ref = ref_all[ref_all.frame == frame]
        other = other_all[other_all.frame == frame]
        here = np.c_[ref.x, ref.y].astype(float)
        own = np.c_[other.x, other.y].astype(float)
        if drift is not None and len(other):
            own = own - drift.at(np.array([frame]))[0, 1]
        mapped = layout.to_reference(1, own) if len(other) else np.empty((0, 2))
        weight_ref = np.sqrt(np.maximum(ref.value, 0.0))
        weight_other = np.sqrt(np.maximum(other.value, 0.0))
        a, b = _match(here, mapped, match_px)
        merged = ((here[a] * weight_ref[a, None] + mapped[b] * weight_other[b, None])
                  / np.maximum(weight_ref[a] + weight_other[b], 1e-12)[:, None])
        matched += len(a)
        lone_ref = np.setdiff1d(np.arange(len(here)), a)
        lone_other = np.setdiff1d(np.arange(len(mapped)), b)
        positions = np.vstack([here[lone_ref], mapped[lone_other], merged])
        frames.append(np.full(len(positions), frame, np.int64))
        xs.append(positions[:, 0])
        ys.append(positions[:, 1])
        values.append(np.concatenate([ref.value[lone_ref], other.value[lone_other],
                                      ref.value[a] + other.value[b]]))
    if not frames:
        return Candidates.empty(), 0
    return (Candidates(np.concatenate(frames), np.rint(np.concatenate(xs)).astype(np.int32),
                       np.rint(np.concatenate(ys)).astype(np.int32),
                       np.concatenate(values).astype(np.float32)), matched)


def channel_candidates(candidates: Candidates, layout: ChannelLayout, roisize: int,
                       drift: "Optional[ChannelDrift]" = None):
    """Where each candidate's ROI goes in every channel.

    Returns ``(positions, residual, keep)``: integer (x, y) per channel
    (n, C, 2), the sub-pixel remainder of the map (n, C, 2) -- zero for
    channel 0 -- and which candidates have every ROI inside its channel.
    ``drift`` moves each channel's position by its offset in the
    candidate's frame (`ChannelDrift`).
    """
    half = (roisize - 1) // 2
    ref = np.c_[candidates.x, candidates.y].astype(float)
    n, C = len(ref), layout.n_channels
    positions = np.zeros((n, C, 2), np.int64)
    residual = np.zeros((n, C, 2))
    keep = np.ones(n, bool)
    shift = None if drift is None else drift.at(candidates.frame)
    for c in range(C):
        w, h = layout.sizes[c]                      # each channel's own pixels, not its padding
        exact = ref if c == 0 else layout.to_channel(c, ref)
        if shift is not None:
            exact = exact + shift[:, c]
        at = np.rint(exact)
        positions[:, c] = at
        residual[:, c] = exact - at
        keep &= ((at[:, 0] >= half) & (at[:, 0] < w - half)
                 & (at[:, 1] >= half) & (at[:, 1] < h - half))
    return positions, residual, keep


def build_link(candidates: Candidates, residual: np.ndarray, layout: ChannelLayout,
               roisize: int, n_parameters: int, photon_factors=None) -> np.ndarray:
    """The ``(n, 2, C, P)`` link the global fitter takes: each channel is
    evaluated at ``factor * global + offset`` in its own ROI's pixels.

    x and y are offset by each channel's sub-pixel remainder and scaled by the
    map's local factor (`channels.local_scale`) -- *about the ROI centre*,
    where every channel's ROI was cut, not about its corner: hence the
    ``(1 - factor) * half`` added to the offset.  For a splitter that is
    nearly a translation that term is a hundredth of a pixel; along a mirror
    the factor is -1, and without it the partner channel was evaluated
    outside its ROI -- its photons fitted to nothing and the colour was lost.
    Every other parameter is offset 0, factor 1 -- the channels' shares of
    the light are in their models -- but the photons', where
    ``photon_factors`` gives one per channel: a two-colour splitter's ratio,
    for a photon number shared by the channels
    (`plugins.fit._TwoChannelFit.photon_factors`)."""
    n, C = len(candidates), layout.n_channels
    link = np.zeros((n, 2, C, n_parameters), np.float32)
    link[:, 1] = 1.0
    link[:, 0, :, 0] = residual[:, :, 0]
    link[:, 0, :, 1] = residual[:, :, 1]
    half = (int(roisize) - 1) / 2.0
    for c in range(1, C):
        fx, fy = local_scale(layout, c, candidates.x, candidates.y)
        link[:, 1, c, 0] = fx
        link[:, 1, c, 1] = fy
        link[:, 0, c, 0] += (1.0 - fx) * half
        link[:, 0, c, 1] += (1.0 - fy) * half
    if photon_factors is not None:
        link[:, 1, :, 2] = np.asarray(photon_factors, np.float32)
    return link


def cut_channel_rois(channels: np.ndarray, candidates: Candidates, positions: np.ndarray,
                     roisize: int, first_frame: int = 0, counts=None,
                     n_threads: int = 0) -> np.ndarray:
    """(n, C, roisize, roisize): every candidate's ROI in every channel, each
    at its own integer pixel; with ``counts`` (`detect.Counts`) cut from raw
    counts and converted to photons, the boxes alone."""
    from .fit_rois import _block_index, cut_boxes
    half = (roisize - 1) // 2
    index = _block_index(candidates.frame, first_frame, len(channels))
    if channels.ndim == 4 and channels.flags.c_contiguous:
        # the channels as one block of frames (n C, h, w): candidate i's box in channel c is cut
        # from frame index[i] C + c
        n, C, h, w = channels.shape
        block = channels.reshape(n * C, h, w)
        many = (index[:, None] * C + np.arange(C)).ravel()
        boxes = cut_boxes(block, many, (positions[:, :, 1] - half).ravel(),
                          (positions[:, :, 0] - half).ravel(), roisize, counts, n_threads)
        return boxes.reshape(len(index), C, roisize, roisize)
    span = np.arange(-half, half + 1)
    out = []
    for c in range(channels.shape[1]):
        rows = positions[:, c, 1][:, None] + span
        cols = positions[:, c, 0][:, None] + span
        out.append(channels[index[:, None, None], c, rows[:, :, None], cols[:, None, :]])
    boxes = np.stack(out, axis=1)
    if counts is not None:
        boxes = counts.photons(boxes)
    return np.ascontiguousarray(boxes, np.float32)


@dataclass
class ChannelDrift:
    """How far each channel's molecules are from where the layout's map puts
    them, over time: (m, C, 2) pixel offsets at ``frames``, interpolated
    between and held beyond -- a smooth curve sampled finely, or one row for
    a constant offset.

    Measured by fitting with x and y free in every channel
    (`measure_channel_drift`).  It takes up a slow drift of the channels
    against each other -- the 4Pi cavity's optics move -- and a constant
    error of the registration alike, including the part a bead registration
    cannot see: where the model's PSF of each channel is centred.  SMAP's
    ``Channeldrift4Pi`` measured it once, on the first 3000 frames.
    """
    frames: np.ndarray
    offsets: np.ndarray
    data: Optional[dict] = None                # each channel's pairs, for the figure (`measure_channel_drift`)

    def at(self, frame) -> np.ndarray:
        frame = np.asarray(frame, float)
        out = np.empty((len(frame),) + self.offsets.shape[1:])
        for c in range(self.offsets.shape[1]):
            for axis in range(2):
                out[:, c, axis] = np.interp(frame, self.frames, self.offsets[:, c, axis])
        return out

    def to_dict(self) -> dict:
        return {"frames": self.frames.tolist(), "offsets_px": self.offsets.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelDrift":
        return cls(np.asarray(d["frames"], float), np.asarray(d["offsets_px"], float))


# ------------------------------------------------------------------------- the drift kept
# The drift's prefit fits ten blocks of 500 frames before the fit starts -- on the 4Pi-SMS tubulin
# movie as long as fitting 5000 frames -- and gave the same curve on every run of the same movie and
# settings.  So it is kept beside the movie, as the two-colour fitters' channel move is
# (`channel_move.cache_path`), keyed by everything it was measured from (`drift_cache_key`).  The
# curve is kept, not the fits it was made of: a run that reads it draws the curve alone.

def drift_cache_key(movie, calibration, settings: dict) -> str:
    """What a channel drift depends on: the movie (its path, size and time, so a file written again
    is measured again), the model's bytes, and the settings and layout it was measured with."""
    import hashlib
    import json
    from pathlib import Path
    h = hashlib.sha256()
    path = Path(movie)
    stat = path.stat() if path.is_file() else None
    seen = [str(path.resolve()), stat and (stat.st_size, stat.st_mtime_ns)]
    for part in (json.dumps(seen, default=str), json.dumps(settings, sort_keys=True, default=str)):
        h.update(part.encode())
    if calibration and Path(calibration).is_file():
        h.update(hashlib.sha256(Path(calibration).read_bytes()).hexdigest().encode())
    return h.hexdigest()[:16]


def drift_cache_path(movie):
    """Beside the movie: ``<movie>.channel_drift.json``, every measurement of it by its key."""
    from pathlib import Path
    p = Path(movie)
    return p.with_name(p.name + ".channel_drift.json")


def cached_drift(movie, key: str) -> Optional[ChannelDrift]:
    import json
    try:
        found = json.loads(drift_cache_path(movie).read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError):
        return None
    try:
        return None if found is None else ChannelDrift.from_dict(found)
    except (KeyError, TypeError, ValueError):
        return None                     # an entry of another version: measured again


def keep_drift(movie, key: str, drift: ChannelDrift) -> None:
    """Kept beside the movie; a folder that cannot be written to keeps nothing, silently."""
    import json
    path = drift_cache_path(movie)
    try:
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        known = {}
    known[key] = drift.to_dict()
    try:
        path.write_text(json.dumps(known), encoding="utf-8")
    except OSError:
        pass


def measure_channel_drift(locs, channels: int, pixelsize_nm, block_of=None,
                          min_count: int = 20, over_time: bool = True, span=None) -> ChannelDrift:
    """Each channel's offset from channel 0, from a fit with x and y free per channel: its
    ``dx_nm_ch<c>`` and ``dy_nm_ch<c>`` (`dualfit.paired_to_localizations`) over the better half of the
    localizations by their lateral error, combined as the two-channel fitters' channel move is
    (`channel_move`): over time a robust, error-weighted smoothing spline over the frames
    (`channel_move.over_time`), else their robust weighted mean (`channel_move.constant`).

    It was the median of each block, interpolated linearly between the blocks' centres; the spline
    weighs each fit by its error, leaves out the pairs that are no pair, and follows a drift without
    the steps of a block's noise (2026-11-23).  ``block_of`` maps a frame to its block, which now only
    counts the blocks with enough fits; ``span`` (first, last) the frames the curve covers (default: the
    fits')."""
    from . import channel_move as cm
    frame = np.asarray(locs["frame"], float)
    block = np.zeros(len(frame), int) if block_of is None else np.asarray(block_of(frame), int)
    px, py = (pixelsize_nm, pixelsize_nm) if np.isscalar(pixelsize_nm) else pixelsize_nm
    err = np.asarray(locs["x_err_nm"], float)
    good = np.isfinite(err) & (err <= np.nanmedian(err))
    counts = np.bincount(block[good] - block.min(), minlength=1) if good.any() else np.zeros(1)
    if not good.any() or counts.max() < min_count:
        raise ValueError(f"fewer than {min_count} well-fitted localizations in every block: "
                         "nothing to measure the channels' drift by")
    blocks_used = int((counts >= min_count).sum())
    first, last = span if span is not None else (float(frame[good].min()), float(frame[good].max()))
    timed = over_time and blocks_used > 1 and last > first
    grid = np.linspace(first, last, cm.CURVE_SAMPLES) if timed else np.array([first])
    offsets = np.zeros((len(grid), channels, 2))
    data = {}
    for c in range(1, channels):
        d = np.c_[np.asarray(locs[f"dx_nm_ch{c}"], float) / px, np.asarray(locs[f"dy_nm_ch{c}"], float) / py]
        ok = good & np.all(np.isfinite(d), 1)
        if ok.sum() < min_count:
            continue
        e = err[ok] / px
        if timed:
            _, curve, _ = cm.over_time(frame[ok], d[ok], e, first, last)
            offsets[:, c] = curve
        else:
            offsets[:, c] = cm.constant(d[ok], e)[0]
        data[c] = {"frame": frame[ok], "shift": d[ok],
                   "z_nm": np.asarray(locs["z_nm"], float)[ok] if "z_nm" in locs else None}
    drift = ChannelDrift(grid, offsets)
    drift.data = data
    return drift


@dataclass
class MultiChannelEngine:
    """`LocalizationEngine` for several channels: one ROI per channel and
    candidate, one fit.

    It takes blocks of channels, (n, C, h, w), as `channels.ChannelSource`
    reads them -- the geometry is that layer's -- and needs of the layout
    only its maps and its channels' size.  Positions come out in channel 0's
    own pixels: the sample's coordinates, whatever rectangle of whichever
    camera channel 0 was cut from.  The table keeps the layout, to draw them
    back on the raw frame.
    """

    camera: "CameraMetadata"
    finder: "PeakFinder"
    model: "PSFModel"              # Global4PiPSF, GlobalSplinePSF
    layout: ChannelLayout
    settings: "FitSettings" = None
    drift: Optional[ChannelDrift] = None
    #: "sum" (4Pi: one peak per molecule on the channels' sum) or "pairs" (two colours: each channel
    #: searched with its own cutoff, the peaks paired, `paired_candidates`)
    detection: str = "sum"
    #: the link's photon factor per channel (`build_link`), or None for one
    photon_factors: Optional[Tuple[float, ...]] = None
    #: which paired molecules to fit, by their (x, y) on channel 0: a fit region drawn there
    select: Optional[object] = None
    #: the camera's noise map cut into the channels (`scmos.for_layout`): read on the first
    #: block when `FitSettings.per_pixel_noise` is on, or given
    noise: Optional[object] = None
    #: the frames' (height, width) as the camera wrote them, which the map is cut to; the
    #: channels' extent if None (`scmos.for_layout`)
    frame_shape: Optional[Tuple[int, int]] = None

    #: fit each block in a worker thread while the next blocks are read and their molecules found,
    #: `flush` then handing back the block before -- for a whole file driven by `pipeline.drive`,
    #: which takes the last one from `end`; a live fit or a preview wants each block's at once
    overlap: bool = False
    #: keep the last block's ROIs and link in `rois` (a preview draws a molecule's data and model)
    keep_rois: bool = False
    rois: Optional[PairedROIs] = field(default=None, init=False)

    _pairs: List[PairedROIs] = field(default_factory=list, init=False)
    _buffered: int = field(default=0, init=False)
    _pending: Optional[object] = field(default=None, init=False)     # the fit in the worker
    _worker: Optional[object] = field(default=None, init=False)
    #: how the channels are put onto channel 0 to find the molecules (`channels.RESAMPLING`)
    resampling: str = "nearest"
    _lookups: Optional[list] = field(default=None, init=False)
    stats: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        from .pipeline import FitSettings
        if self.settings is None:
            self.settings = FitSettings()
        if self.model.n_channels != self.layout.n_channels:
            raise ValueError(f"the model has {self.model.n_channels} channels, the layout "
                             f"{self.layout.n_channels}")
        if self.detection not in DETECTION:
            raise ValueError(f"detection must be one of {DETECTION}")
        self.stats = {"frames": 0, "candidates": 0, "pairs": 0, "localizations": 0,
                      "dropped_at_border": 0, "rejected": 0,
                      "detect_seconds": 0.0, "fit_seconds": 0.0, "duplicates": 0}
        if self.detection == "pairs":
            self.stats["matched"] = 0

    def push(self, frames: np.ndarray, first_frame: int = 0):
        import time
        from .camera import fit_photons
        from .pipeline import raw_counts

        started = time.perf_counter()
        frames = np.asarray(frames)
        w, h = self.layout.size
        if frames.ndim != 4 or frames.shape[1:] != (self.layout.n_channels, h, w):
            raise ValueError(f"expected blocks of {self.layout.n_channels} channels of {w} x {h} "
                             f"(a ChannelSource's), got {frames.shape}")
        noise = self._noise()
        # each channel searched in its raw counts and only the boxes in photons (`detect.Counts`);
        # not the channels' sum, whose lookups leave the pixels outside a channel at zero, so an
        # offset would not cancel there
        counts = raw_counts(frames, self.camera, noise) if self.detection == "pairs" else None
        if counts is not None:
            channels = frames
            candidates = self.find(channels, first_frame, counts)
        else:
            channels = fit_photons(frames, self.camera, noise, n_threads=self.settings.n_threads)
            candidates = self.find(channels, first_frame)
        roisize = self.settings.roisize
        positions, residual, keep = channel_candidates(candidates, self.layout, roisize,
                                                       self.drift)
        candidates, positions, residual = candidates[keep], positions[keep], residual[keep]
        images = cut_channel_rois(channels, candidates, positions, roisize, first_frame, counts,
                                  self.settings.n_threads)
        link = build_link(candidates, residual, self.layout, roisize,
                          len(self.model.parameters), self.photon_factors)
        self.stats["detect_seconds"] += time.perf_counter() - started
        self.stats["frames"] += len(frames)
        self.stats["candidates"] += len(keep)
        self.stats["dropped_at_border"] += int((~keep).sum())
        if len(candidates):
            variance = None
            if noise is not None:
                from .scmos import cut_channels
                variance = cut_channels(noise.variance, positions, roisize)
            self._pairs.append(PairedROIs(images, link, candidates, roisize, residual, variance, positions))
            self._buffered += len(candidates)
        if self._buffered >= self.settings.block_rois():
            return self.flush()
        return None

    def _noise(self):
        """The noise map in the channels, read once; None without one."""
        if self.noise is None and getattr(self.settings, "per_pixel_noise", False):
            from .scmos import for_layout
            self.noise = for_layout(self.camera, self.layout, self.frame_shape)
            self.stats["noise_map"] = self.noise.path
        return self.noise

    def find(self, channels: np.ndarray, first_frame: int = 0, counts=None) -> Candidates:
        """The molecules of a block of channels in photons, on channel 0's pixels (`detection`);
        with ``counts`` the channels are raw counts (`detect.Counts`, "pairs" only)."""
        if self.detection == "pairs":
            found = []
            extra = {} if counts is None else {"counts": counts}
            for c, (w, h) in enumerate(self.layout.sizes):
                own = np.ascontiguousarray(channels[:, c, :h, :w])
                found.append(self.finder(own, first_frame=first_frame, n_threads=self.settings.n_threads,
                                         **extra)[0])
            candidates, matched = paired_candidates(found, self.layout, drift=self.drift)
            self.stats["matched"] += matched
            if self.select is not None:
                candidates = candidates[self.select(candidates.x, candidates.y)]
            return candidates
        if self._lookups is None:
            h, w = channels.shape[-2:]
            self._lookups = [None] + [detection_lookup(self.layout, c, (h, w), self.resampling)
                                      for c in range(1, self.layout.n_channels)]
        summed = detection_image(channels, self.layout, self._lookups, self.settings.n_threads)
        return self.finder(summed, first_frame=first_frame, n_threads=self.settings.n_threads)[0]

    def flush(self):
        """The buffered molecules fitted: their localizations -- or, with `overlap`, those of the
        block fitted before, this one's fit started in the worker."""
        if not self._pairs:
            return self.end() if self.overlap else None
        pairs = _concat_pairs(self._pairs)
        self._pairs, self._buffered = [], 0
        if self.keep_rois:
            self.rois = pairs
        if not self.overlap:
            return self._fitted(pairs)
        # Detection runs in this thread, single-threaded, and the C++ fit on every core with the
        # GIL released: one after the other, the cores idled through detection -- 60 % of the
        # Nup96 movie's time once the fit was fast (docs/4pi.md section 28).  One fit in flight,
        # so the blocks come back in order and memory holds at most two blocks of ROIs.
        before = self.end()
        if self._worker is None:
            from concurrent.futures import ThreadPoolExecutor

            from .resources import carry
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="smappy-fit",
                                              initializer=carry())
        self._pending = self._worker.submit(self._fitted, pairs)
        return before

    def end(self):
        """The fit still in the worker, waited for (`overlap`); None when there is none."""
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        return pending.result()

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.shutdown(wait=False)

    def _fitted(self, pairs: PairedROIs):
        import time
        from .locs import to_nm, valid
        from .pipeline import with_readout, without_readout

        started = time.perf_counter()
        extra = {}
        if getattr(self.model, "field_dependent", False):
            # each channel's ROI centre on the camera chip, where its field splines are blended: its own
            # pixels back on the frame (the flip undone) and the camera ROI's corner added, as the
            # positions reported below and a one-channel fit's (`pipeline`) are
            roi = np.array(self.camera.roi_offset, float)
            extra["chip_xy"] = np.stack([self.layout.on_frame(c, pairs.positions[:, c]) + roi
                                         for c in range(self.layout.n_channels)], 1)
        if pairs.variance is not None:
            # each pixel's own variance, in the data and, inside the fitter, the model
            result = self.model.fit(pairs.images + pairs.variance, pairs.link,
                                    iterations=self.settings.iterations,
                                    n_threads=self.settings.n_threads, variance=pairs.variance, **extra)
        else:
            variance = self.camera.readout_variance
            result = self.model.fit(with_readout(pairs.images, variance), pairs.link,
                                    iterations=self.settings.iterations,
                                    n_threads=self.settings.n_threads, **extra)
            without_readout(result, self.model, variance)
        self.stats["fit_seconds"] += time.perf_counter() - started
        self.stats["pairs"] += len(pairs)

        locs = paired_to_localizations(result, pairs, self.model, self.camera)
        cal = getattr(self.model, "calibration", None)
        if hasattr(cal, "phase_per_nm"):
            # each channel's photons as the ROI holds them, less the fitted background: the
            # shared photon number hides how the light splits, and the split against the phase
            # is the check of the model's channel phases and modulation (`fourpi.channel_shares`)
            from .fourpi import roi_photons
            sums = roi_photons(pairs.images, [np.asarray(locs[f"background_ch{c}"]) / self.camera.excess_noise
                                              for c in range(self.model.n_channels)])
            for c in range(self.model.n_channels):
                locs.columns[f"roi_photons_ch{c}"] = (sums[:, c] * self.camera.excess_noise).astype(np.float32)
        # On the camera chip, as every fitter reports positions (docs/microscope-database.md,
        # "the coordinates"): the main channel's own pixels put back where they lie on the frame,
        # its flip undone, and the camera ROI's corner added -- so a two-channel fit and a
        # whole-chip fit of the same movie put a molecule at the same place.
        roi = np.array(self.camera.roi_offset, float)
        for xs, ys in (("x_pix", "y_pix"), ("peak_x_pix", "peak_y_pix")):
            own = np.c_[np.asarray(locs[xs], float), np.asarray(locs[ys], float)] - roi
            chip = self.layout.on_frame(0, own) + roi
            locs.columns[xs] = chip[:, 0].astype(np.float64)
            locs.columns[ys] = chip[:, 1].astype(np.float64)
        keep = valid(locs, self.settings.max_fit_distance)
        self.stats["rejected"] += int((~keep).sum())
        locs = locs[keep]
        # a streak's two ends found as two candidates, fitted to the one molecule -- on the channels'
        # sum too: a 4Pi fit of the 2017 tubulin data had 9 % of its fits within a pixel of another of the
        # same frame, which the authors' fit of the same frames has as one (docs/4pi.md §26)
        once = one_per_molecule(np.asarray(locs["x_pix"]), np.asarray(locs["y_pix"]),
                                np.asarray(locs["frame"]), np.asarray(locs["peak_x_pix"]),
                                np.asarray(locs["peak_y_pix"]))
        self.stats["duplicates"] += int((~once).sum())
        locs = locs[once]
        self.stats["localizations"] += len(locs)
        if hasattr(cal, "phase_per_nm"):
            # what 4Pi z needs to turn the phase into z (`plugins/fourpi_z.py`), and the ROI the
            # channels' photons were summed over, to draw the model's split on the same pixels
            locs.metadata["fourpi"] = {"phase_per_nm": float(cal.phase_per_nm),
                                       "period_nm": float(cal.period_nm),
                                       "calibration": str(cal.source),
                                       "roisize": int(pairs.roisize)}
        locs.metadata["channel_layout"] = self.layout.to_dict()
        if self.drift is not None:
            locs.metadata["channel_drift"] = self.drift.to_dict()
        return to_nm(locs, *self.camera.pixelsize_nm_or_default, keep_pixels=False)

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations from {s['frames']} frames of "
                f"{self.layout.n_channels} channels ({s['detect_seconds']:.1f} s detection, "
                f"{s['fit_seconds']:.1f} s fitting)")


class SplitEngine:
    """A split camera's channels fitted each on its own, with a single-channel model: what a 1C
    fitter does with *channels* on *two channels* (`plugins.fit.ChannelsSettings`).

    One `pipeline.LocalizationEngine` per channel, each on its channel's own pixels as the
    layout cuts them -- so each is thresholded on its own noise, which is what lets a dim channel
    be detected at all -- with no pairing and no joint fit.  Each localization is put back on the
    camera chip where its channel saw it (`ChannelLayout.on_frame`, the ROI's corner added), as
    every fitter reports positions, and keeps which channel that was in ``camera_channel`` (0 the
    main one).  Nothing maps one channel onto the other: that is a registration's business, made
    from such a table (`calibrate.transform`).

    ``finders`` is one per channel: a region drawn on the frame judges each channel's candidates
    where they lie there (`plugins.fit.ChannelRegionFinder`).  A field-dependent model reads each
    ROI's place on the chip, its channel's pixels put back there as the positions are (`_on_chip`).
    """

    def __init__(self, camera, finders, model, layout: ChannelLayout, settings,
                 overlap: bool = False):
        from dataclasses import replace
        from .pipeline import LocalizationEngine
        self.camera, self.layout = camera, layout
        self.settings = settings
        #: fit while the next block is found, as `LocalizationEngine.overlap`: here, not in each
        #: channel's engine, so the channels' fits of one push stay one block, in the same order
        self.overlap = overlap
        self._pending = self._worker = None
        self.chip = None                           # the layout on the chip, as the table records it
        own = replace(camera, roi=None)            # each channel's own pixels; the chip comes after
        roi = np.array(camera.roi_offset, float)
        self.engines = [LocalizationEngine(own, finder, model, settings,
                                           on_chip=lambda xy, c=c: layout.on_frame(c, xy) + roi)
                        for c, finder in enumerate(finders)]

    @property
    def stats(self) -> dict:
        out: dict = {}
        for engine in self.engines:
            for key, value in engine.stats.items():
                # counts and times add up; a name (the noise map's file) is the channels' one
                out[key] = value if isinstance(value, str) else out.get(key, 0) + value
        out["frames"] = self.engines[0].stats["frames"]      # one frame, however many channels
        return out

    @property
    def finder(self):
        return self.engines[0].finder

    def _channels(self, frames):
        block = self.layout.cut(np.asarray(frames))
        for c, (w, h) in enumerate(self.layout.sizes):
            yield c, np.ascontiguousarray(block[:, c, :h, :w])

    def _noise(self, frames) -> None:
        """Each channel's engine given its part of the noise map, cut and flipped
        as its pixels are (`scmos.for_layout`), on the first block."""
        if not getattr(self.settings, "per_pixel_noise", False) or self.engines[0].noise is not None:
            return
        from .scmos import channel, for_layout
        whole = for_layout(self.camera, self.layout, np.shape(frames)[-2:])
        for c, (engine, size) in enumerate(zip(self.engines, self.layout.sizes)):
            engine.noise = channel(whole, c, size)
            engine.stats["noise_map"] = whole.path

    def push(self, frames: np.ndarray, first_frame: int = 0):
        self._noise(frames)
        batches = []
        for c, own in self._channels(frames):
            engine = self.engines[c]
            engine.detect(own, first_frame)
            if engine._buffered >= engine.settings.block_rois():
                batches.append((c, engine.take()))
        return self._fit(batches)

    def flush(self):
        return self._fit([(c, engine.take()) for c, engine in enumerate(self.engines)])

    def _fit(self, batches):
        """The channels' batches fitted and joined -- or, with `overlap`, those of the push before,
        these started in the worker."""
        batches = [(c, b) for c, b in batches if b is not None]
        if not self.overlap:
            return self._fitted(batches)
        before = self.end()
        if batches:
            if self._worker is None:
                from concurrent.futures import ThreadPoolExecutor

                from .resources import carry
                self._worker = ThreadPoolExecutor(1, thread_name_prefix="smappy-fit",
                                                  initializer=carry())
            self._pending = self._worker.submit(self._fitted, batches)
        return before

    def _fitted(self, batches):
        out = []
        for c, batch in batches:
            found = self.engines[c].fitted(batch)
            if found is not None and len(found):
                out.append(self._on_chip(c, found))
        return self._joined(out)

    def end(self):
        """The fit still in the worker, waited for (`overlap`); None when there is none."""
        pending, self._pending = self._pending, None
        return None if pending is None else pending.result()

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.shutdown(wait=False)

    def detect(self, photons: np.ndarray, first_frame: int = 0):
        """``(positions on the frame (n, 2), the filtered image on the frame, cutoff per
        channel)`` for one frame of photons: what a Preview draws."""
        filtered_frame = np.zeros(np.asarray(photons).shape[-2:], np.float32)
        found, cutoffs = [], []
        for c, own in self._channels(photons):
            candidates, filtered = self.engines[c].finder(own, first_frame=first_frame)
            found.append(self.layout.on_frame(c, np.c_[candidates.x, candidates.y]))
            cutoffs.append(float(np.max(self.engines[c].finder.cutoffs(filtered)[0])))
            x, y, w, h = self.layout.regions[c]
            part = np.asarray(filtered)[0, :h, :w]
            fx, fy = self.layout.flips[c]
            part = part[:, ::-1] if fx else part
            part = part[::-1] if fy else part
            filtered_frame[y:y + h, x:x + w] = part
        return np.concatenate(found) if found else np.empty((0, 2)), filtered_frame[None], cutoffs

    def _on_chip(self, channel: int, locs):
        from .locs import in_pixels
        (px, py), _ = self.camera.pixelsize_nm_or_default
        roi = np.array(self.camera.roi_offset, float)
        x, y = in_pixels(locs, "x_pix", "y_pix")
        chip = self.layout.on_frame(channel, np.c_[x, y]) + roi
        locs.columns["x_nm"] = chip[:, 0] * px
        locs.columns["y_nm"] = chip[:, 1] * py
        if "peak_x_pix" in locs:
            peak = self.layout.on_frame(channel, np.c_[locs["peak_x_pix"], locs["peak_y_pix"]]) + roi
            locs.columns["peak_x_pix"] = peak[:, 0]
            locs.columns["peak_y_pix"] = peak[:, 1]
        # a flipped channel's x error is the same size, its sign is no column
        locs.columns["camera_channel"] = np.full(len(locs), channel, np.int8)
        return locs

    @staticmethod
    def _joined(parts):
        if not parts:
            return None
        from .locs import concat
        joined = concat(parts) if len(parts) > 1 else parts[0]
        order = np.argsort(np.asarray(joined["frame"]), kind="stable")
        return joined[order]

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations from {s['frames']} frames of "
                f"{len(self.engines)} channels, each fitted on its own "
                f"({s['detect_seconds']:.1f} s detection, {s['fit_seconds']:.1f} s fitting)")
