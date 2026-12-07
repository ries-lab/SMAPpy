"""A movie split in two layers: what stays put and what changes -- the dynamic layer that
*Fit moving spots* (`plugins/fit_tracks.py`) fits.

A kinesin walking along a microtubule in a dense widefield movie sits on a background of
molecules that do not move: stuck motors, the cell's shading, out-of-focus haze.  A fit of the
raw frames sees the walker beside a static spot as one blob, and the dynamic cutoff, set by the
static spots' brightness, rejects the dim walkers.  Each pixel's **running median** over time
takes out what stays put and keeps what passes by: a walker at 0.2 um/s crosses a pixel (100 nm)
in half a second, a few frames among the median's 81.  The **dynamic layer** is the frames less
that median, plus a smooth *pedestal* -- the static layer's level without its spots -- so the
fitter sees a spot on the background it would have seen there, and its noise estimate is near
the truth away from static spots.

**The pedestal is a map, not a number** (`pedestal_map`): the static layer's median over time,
then a median over 15 x 15 pixels, which a static spot (a few pixels across) does not move,
smoothed by a Gaussian of 5 pixels.  The
benchmarks first added one number, the median of the whole half; in movie 6 61 % of the GFP half
lies outside the lit disc, so it was 223 photons where the disc's level is 508, and the fits
inside the disc had a noise model 2.3 times too low (main's 72fa8cd4, measured with the disc's
median).  The fitter does not know where the disc is; the map gives every pixel its own
surroundings' level -- inside the disc, outside it and across its edge.

What was measured (``benchmarks/kinesin_sim/RESULTS.md`` section 1, on simulations with a known
truth): fitted in a 7 px box, the dynamic layer with N = 40 own frames finds about twice the
in-focus walkers a raw fit finds, at the same precision.  N must exceed the frames a walker takes
to cross the PSF (~250 nm / v): N = 10 erased walkers at 0.2 um/s, N = 40 kept them and cost fast
ones nothing.

**Holes** -- a molecule gone (bleached, left) while the median still holds it -- are dips below
the pedestal; the peak finder looks for maxima above it, so they are never fitted.  The noise
under a static spot is underestimated (the pedestal stands in for the static spot's shot noise);
a fitter that takes the static layer as a known background per pixel is the better answer and is
left for later (``docs/track-fit-plan.md``).

**Own frames.**  With alternating excitation each half of a split camera is lit every other
frame, and only those frames are its own: the running median, the motion filter and the linking
count in them.  Which frames light which half is found from each half's brightness
(`own_frames`), never from the laser metadata, whose parity flipped between movies of one day and
has been wrong.

**The median sampled.**  The exact median over 81 frames at every frame is 13 s per half of
movie 6 (150 own frames of 304 x 490 px); it changes slowly, so it is computed at every 5th frame
and interpolated linearly between (`running_median`), 2.5 s.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

__all__ = ["EXCITATION", "brightness", "own_frames", "running_median", "pedestal_map", "layers"]

#: how the halves are lit: one choice of the fitter's *excitation* part
EXCITATION = (("auto", "alternating (from brightness)"), ("simultaneous", "simultaneous"),
              ("first 1", "alternating, frame 0 lights colour 1"),
              ("first 2", "alternating, frame 0 lights colour 2"))
#: a half lit every other frame is this many times brighter (above the darkest frame) in its own
#: frames than in the others; below it, *auto* takes every frame as the half's own
MIN_CONTRAST = 1.5


def brightness(halves: Sequence[np.ndarray]) -> np.ndarray:
    """Each half's mean per frame, (n_frames, n_halves): ``halves`` is one stack (n, h, w) per
    half, in photons."""
    return np.stack([np.asarray(h, np.float64).mean(axis=(1, 2)) for h in halves], axis=1)


def own_frames(bright: np.ndarray, mode: str = "auto") -> Tuple[List[np.ndarray], List[str]]:
    """The frames each half is lit in, and a line per half saying how that was decided.

    ``bright`` is `brightness`'s (n_frames, n_halves).  *simultaneous*: every frame is every
    half's.  *first 1* / *first 2*: alternating, frame 0 lighting colour 1 (half 0) or colour 2
    (half 1), the other half the other frames.  *auto*: alternating, the parity found from the
    brightness of the half whose lit frames stand out most -- a vote of the frame pairs (2k,
    2k+1), which of the two is brighter, so bleaching over the movie does not move it -- and the
    other half lit in the other frames; every frame is every half's where even that half's lit
    frames are less than `MIN_CONTRAST` times its dark ones (above its darkest frame).
    """
    bright = np.asarray(bright, np.float64)
    if bright.ndim == 1:
        bright = bright[:, None]
    n, halves = bright.shape
    every = np.arange(n)
    if mode == "simultaneous" or n < 2:
        return [every] * halves, ["every frame"] * halves
    if mode in ("first 1", "first 2"):
        first = 0 if mode == "first 1" else 1          # the half frame 0 lights
        out, said = [], []
        for c in range(halves):
            parity = 0 if c == first else 1
            out.append(every[parity::2])
            said.append(f"{('even', 'odd')[parity]} frames (typed)")
        return out, said
    if mode != "auto":
        raise ValueError(f"no excitation {mode!r}: one of {', '.join(k for k, _ in EXCITATION)}")
    # each half's parity by a vote of the frame pairs, and how clearly its lit frames stand out
    m = n // 2
    parity, contrast = [], []
    for c in range(halves):
        b = bright[:, c]
        even, odd = b[0:2 * m:2], b[1:2 * m:2]
        p = 0 if np.mean(even >= odd) >= 0.5 else 1
        lit, dark = (even, odd) if p == 0 else (odd, even)
        floor = float(np.min(b))
        parity.append(p)
        contrast.append(float((np.median(lit) - floor + 1e-9) / (np.median(dark) - floor + 1e-9)))
    best = int(np.argmax(contrast))
    if contrast[best] < MIN_CONTRAST:
        return [every] * halves, [f"every frame (lit throughout: {contrast[best]:.1f}x between the "
                                  f"parities)"] * halves
    # the half that stands out most decides, and the other is lit in the other frames: a dim half
    # is often brighter under the other laser than under its own (the far-red half of M5's movies
    # in the 488 nm frames), and its own vote would be wrong
    out, said = [], []
    for c in range(halves):
        p = parity[best] if c == best else 1 - parity[best]
        out.append(every[p::2])
        said.append(f"{('even', 'odd')[p]} frames" + (f" ({contrast[best]:.0f}x brighter)" if c == best
                                                       else " (the other half's other frames)"))
    return out, said


def _reflected(t: np.ndarray, offsets: np.ndarray, n: int) -> np.ndarray:
    """Frame indices ``t + offsets``, reflected at 0 and at ``n - 1`` (as
    `motion_filter._running_median`)."""
    idx = np.abs(t[:, None] + offsets[None, :])
    idx = np.where(idx > n - 1, 2 * (n - 1) - idx, idx)
    return np.clip(idx, 0, n - 1)


def running_median(stack: np.ndarray, half_frames: int, every: int = 5,
                   threads: int = 0) -> np.ndarray:
    """Each pixel's median over frames ``t - half_frames .. t + half_frames`` (all of them, the
    ends reflected), computed exactly at every ``every``-th frame and the last, and linearly
    interpolated between: the static layer.  ``every = 1`` is exact at every frame.

    The samples run on ``threads`` threads (0: one per core); numpy's partition releases the
    interpreter, so they run side by side.
    """
    s = np.asarray(stack, np.float32)
    n = len(s)
    if n == 0:
        return s.copy()
    half = max(int(half_frames), 0)
    every = max(int(every), 1)
    samples = np.unique(np.r_[np.arange(0, n, every), n - 1])
    offsets = np.arange(-half, half + 1)
    idx = _reflected(samples, offsets, n)
    medians = np.empty((len(samples),) + s.shape[1:], np.float32)

    def one(k: int) -> None:
        medians[k] = np.median(s[idx[k]], axis=0)

    from concurrent.futures import ThreadPoolExecutor

    from .resources import threads as allowed
    workers = threads if threads > 0 else allowed()
    # each sample copies 2 half + 1 frames: a few GB of them at once at most
    workers = max(1, min(workers, len(samples), int(2e9 // max(s[0].nbytes * len(offsets), 1))))
    if workers == 1:
        for k in range(len(samples)):
            one(k)
    else:
        from .resources import carry
        with ThreadPoolExecutor(workers, initializer=carry()) as pool:
            list(pool.map(one, range(len(samples))))
    if len(samples) == n:
        return medians
    # every frame between two samples, linearly
    t = np.arange(n)
    k = np.clip(np.searchsorted(samples, t, side="right") - 1, 0, len(samples) - 2)
    w = ((t - samples[k]) / (samples[k + 1] - samples[k])).astype(np.float32)
    out = medians[k] * (1 - w)[:, None, None]
    out += medians[k + 1] * w[:, None, None]
    return out


#: the pedestal's median filter, pixels: much wider than a static spot, narrower than the disc
PEDESTAL_PX = 15


def pedestal_map(static: np.ndarray, size_px: int = PEDESTAL_PX) -> np.ndarray:
    """The level under the static layer's spots, per pixel (h, w): its median over time, then a
    median over ``size_px`` x ``size_px`` pixels -- a static spot covers a few pixels, fewer than
    half the window, so the median does not see it; the disc's edge stays an edge, blunted."""
    from scipy.ndimage import median_filter
    static = np.asarray(static, np.float32)
    level = np.median(static, axis=0) if static.ndim == 3 else static
    from scipy.ndimage import gaussian_filter
    # a median filter leaves plateaus with sharp steps between them, which the peak finder's
    # difference of Gaussians answers with maxima of its own: smoothed over a third of the window
    flat = median_filter(level, size=int(size_px), mode="nearest")
    return gaussian_filter(flat, size_px / 3.0, mode="nearest").astype(np.float32)


def layers(own: np.ndarray, half_frames: int = 40, every: int = 5,
           threads: int = 0, pedestal_px: int = PEDESTAL_PX) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(static, dynamic, pedestal)`` of one half's own frames in photons: the running median
    (`running_median`), the frames less it plus the pedestal, and the pedestal (`pedestal_map`),
    the level the fitter then sees the spots on."""
    own = np.asarray(own, np.float32)
    static = running_median(own, half_frames, every, threads)
    pedestal = (pedestal_map(static, pedestal_px) if static.size
                else np.zeros(own.shape[1:], np.float32))
    dynamic = own - static
    dynamic += pedestal
    return static, dynamic, pedestal
