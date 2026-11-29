"""Finding molecules that move steadily -- walking motors -- in a movie,
without localizing them first: a bank of space-time matched filters.

A kinesin in a dense, dim widefield movie is often too faint to be fitted
in one frame, yet it is there frame after frame, a little further along.
Summing the frames *shifted back along a velocity* adds its light up in one
place while the noise adds up only as its square root; a spot moving at
another velocity, or not at all, is smeared.  Done for a bank of velocities
(speeds times directions), the best response at each pixel and time says
whether something moves there and how fast.  This is the velocity filter
of particle-image velocimetry and of moving-target detection, applied to
single molecules.

Three things make it work on real kinesin movies (found on movie 6 of the
M5 data, 2026-11-29; the probe is in ``benchmarks/kinesin_motion/probe``):

* **Background first** (`remove_background`): the haze, smooth in space, is
  subtracted frame by frame, and then each pixel's running median over
  time, which takes out what stays put -- stuck molecules, the cell -- but
  not a molecule that passes by.  Then each pixel is divided by its own
  noise (`noise_map`), so that a score means the same in the bright middle
  of the lit disc and at its dim edge.
* **Persistence, not a sum** (`motion_score`): the window is cut into parts
  (three of three frames by default) and each part's response is a z-score;
  the score is the *smallest* of them.  A plain sum over the window, or its
  odd part (v against -v), answered with a pinwheel of velocities around
  every spot that blinked on or appeared, because one bright frame carries
  the whole sum.  The minimum asks that the spot be there early, in the
  middle and late, where the velocity puts it.
* **Shifts in Fourier space**: each part is a sum of three frames, each
  multiplied by its own phase ramp, so one velocity costs a few complex
  multiplications and one inverse FFT per part -- no interpolation, and the
  shift is exact (all-pass), so white noise keeps its variance at every
  velocity and the scores of different velocities compare.

Per-window velocities are noisy (a window is 9 frames), so the filter is a
detector: `find_peaks` takes the local maxima of the score, `link_paths`
joins them over time and `walking_paths` keeps the paths that move in the
direction their velocities say, with the velocity fitted over the whole
path.  Its points can seed a fit or a linker.

With alternating excitation each colour is lit every other frame; the
filter runs per half of the camera, on that half's own frames
(`own_frames`), so a velocity is in pixels per *own* frame.

*Fit moving spots* (`plugins/fit_tracks.py`, `track_fit`) calls the filter with the long
window on its dynamic layer, computes the score once (`walker_score`) so that a Preview finds
the paths at a new threshold without it (`path_points`), and keeps the dim fits within 200 nm
of a path's point (`admit`): the filter vouches for fits, it never removes one.

`velocity_projection` and `kymograph` draw the result over the whole frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["to_photons", "own_frames", "remove_background", "noise_map",
           "velocity_bank", "window_parts", "motion_score", "MotionScore",
           "find_peaks", "link_paths", "walking_paths", "detect_walkers",
           "SPEEDS_UM_S", "LONG_STATIC_HALF_FRAMES", "speeds_px", "walker_score", "path_points",
           "admit", "velocity_projection", "kymograph", "shuffle_frames"]


def to_photons(frames, offset: float, conversion: float) -> np.ndarray:
    """ADU to photo-electrons, float32: ``(frames - offset) * conversion``."""
    return (np.asarray(frames, np.float32) - np.float32(offset)) * np.float32(conversion)


def own_frames(colour_per_frame: Sequence[int], colour: int) -> np.ndarray:
    """The frames ``colour``'s laser lit, from a per-frame list of colours
    (a simulation's ``metadata["excitation"]["colour_per_frame"]``, or
    ``[c, other] * n`` for a movie whose parity is known)."""
    return np.flatnonzero(np.asarray(colour_per_frame) == colour)


def shuffle_frames(stack: np.ndarray, seed: int = 0) -> np.ndarray:
    """The frames in random order: the negative control that keeps every
    spot and every flash but no motion -- what is found there is false."""
    return stack[np.random.default_rng(seed).permutation(len(stack))]


# ----------------------------------------------------------- the background

def _running_median(stack: np.ndarray, half: int, step: int) -> np.ndarray:
    """Each pixel's median over frames ``t - half .. t + half`` (every
    ``step``-th one), the ends reflected.  Frames in chunks, so the window's
    copy stays a few hundred MB at most."""
    T = len(stack)
    offsets = np.arange(-half, half + 1, step)
    out = np.empty_like(stack)
    chunk = max(1, int(2e8 // max(stack[0].nbytes * len(offsets), 1)))
    for a in range(0, T, chunk):
        t = np.arange(a, min(a + chunk, T))
        idx = np.abs(t[:, None] + offsets[None, :])               # reflect at 0
        idx = np.where(idx > T - 1, 2 * (T - 1) - idx, idx)       # and at the end
        idx = np.clip(idx, 0, T - 1)
        out[t] = np.median(stack[idx], axis=1)
    return out


def remove_background(stack: np.ndarray, haze_sigma_px: float = 6.0,
                      static_half_frames: int = 10, static_step: int = 2) -> np.ndarray:
    """What moves, with the haze and what stays put taken out.

    The haze is what is smooth in space: a Gaussian of ``haze_sigma_px`` of
    each frame, subtracted (``0`` skips it).  What stays put is each
    pixel's running median over ``+- static_half_frames`` frames, every
    ``static_step``-th (``0`` skips it): a stuck molecule, the cell's
    shading.  A walker at 0.5 px per frame crosses a pixel in a few frames,
    far fewer than the 11 the median sees, so it is not in the median.
    The median rather than the mean: a passing spot pulls a mean up and
    leaves a dark trail behind it; a median ignores it.
    """
    from scipy.ndimage import gaussian_filter
    s = np.asarray(stack, np.float32)
    if haze_sigma_px > 0:
        s = s - gaussian_filter(s, (0, haze_sigma_px, haze_sigma_px), mode="nearest")
    if static_half_frames > 0 and len(s) > 2:
        s = s - _running_median(s, int(static_half_frames), max(int(static_step), 1))
    return s


def noise_map(stack: np.ndarray, smooth_px: float = 8.0, n_frames: int = 60) -> np.ndarray:
    """Each pixel's noise in a background-removed stack: the robust spread
    over time (1.4826 times the median absolute deviation, on up to
    ``n_frames`` frames), smoothed in space.  Dividing by it makes a score
    mean as much in the bright middle of an illuminated disc as at its
    dim edge or outside it, where a global threshold would otherwise find
    every false detection in the bright part."""
    from scipy.ndimage import gaussian_filter
    s = np.asarray(stack, np.float32)
    take = np.unique(np.linspace(0, len(s) - 1, min(n_frames, len(s))).astype(int))
    sub = s[take]
    med = np.median(sub, axis=0)
    sd = 1.4826 * np.median(np.abs(sub - med), axis=0)
    sd = gaussian_filter(sd, smooth_px, mode="nearest") if smooth_px > 0 else sd
    floor = max(float(np.median(sd)) * 1e-3, 1e-6)
    return np.maximum(sd, floor).astype(np.float32)


# --------------------------------------------------------------- the filter

def velocity_bank(speeds_px: Sequence[float], n_directions: int = 16,
                  zero: bool = False) -> np.ndarray:
    """Velocities (vx, vy) in px per frame: each speed in ``n_directions``
    directions, and (0, 0) first when ``zero``.  The directions' spacing
    should keep the window's far end within about the PSF's width:
    ``speed * window/2 * 2 pi / n_directions`` below ~1 px."""
    v = [(0.0, 0.0)] if zero else []
    angles = np.arange(n_directions) * 2 * np.pi / n_directions
    for sp in speeds_px:
        v.extend((sp * np.cos(a), sp * np.sin(a)) for a in angles)
    return np.array(v, float).reshape(-1, 2)


def window_parts(n_parts: int = 3, part_frames: int = 3) -> Tuple[Tuple[int, int], ...]:
    """The parts of the window around frame t, as (first, end) offsets:
    ``n_parts`` consecutive runs of ``part_frames`` frames, centred on t.
    3 x 3 is (-4, -1), (-1, 2), (2, 5).  Longer parts gather more light (low
    SNR) but smear a fast walker whose speed falls between the bank's."""
    total = n_parts * part_frames
    first = -((total - 1) // 2)
    return tuple((first + i * part_frames, first + (i + 1) * part_frames)
                 for i in range(n_parts))


@dataclass
class MotionScore:
    """The filter's answer per voxel (t, y, x): the best ``score`` over the
    velocities (a z-score, the smallest of the window's parts) and the
    ``index`` of the velocity it was found at in ``velocities``.  Frames
    whose window runs off the movie have score -inf."""
    score: np.ndarray
    index: np.ndarray
    velocities: np.ndarray

    def velocity(self, t, y, x) -> np.ndarray:
        """The velocities (n, 2) at voxels (t, y, x)."""
        return self.velocities[self.index[t, y, x]]


def _robust_z(r: np.ndarray, every: int = 7) -> np.ndarray:
    """``r`` as a z-score, in place: less its median, over 1.4826 MAD, both
    from every ``every``-th value (a sort of all of them would cost more
    than the FFT)."""
    flat = r.reshape(-1)[::every]
    med = np.median(flat)
    mad = 1.4826 * np.median(np.abs(flat - med))
    r -= med
    r /= max(float(mad), 1e-12)
    return r


def motion_score(stack: np.ndarray, velocities: np.ndarray,
                 parts: Sequence[Tuple[int, int]] = window_parts(),
                 psf_sigma_px: float = 1.3, workers: int = -1,
                 progress=None) -> MotionScore:
    """The persistent velocity score of every voxel (see the module).

    For velocity v and a part (a, b) of the window, the response at t is
    the PSF-matched sum of frames t + a .. t + b - 1, each moved by -k v so
    that a spot moving at v lands where it is at t:

        R_part(t) = IFFT[ PSF * sum_k F_{t+k} exp(2 pi i f.v k) ]

    with F the frames' transforms.  Each part's response is made a z-score
    over the movie (median and MAD, on a subsample), the score is the
    smallest over the parts, and the best over the velocities is kept.
    ``stack`` should be background-removed and noise-normalised
    (`remove_background`, `noise_map`).

    The probe this replaces computed the parts from a running sum over the
    whole movie, which needed ``exp(2 pi i f.v t)`` for every frame t; the
    sum over a part's few frames needs only the ramps of its offsets k, and
    single precision throughout (`scipy.fft`, where `numpy.fft` returns
    double): about 5x faster.
    """
    from scipy import fft
    s = np.asarray(stack, np.float32)
    T, H, W = s.shape
    velocities = np.asarray(velocities, float).reshape(-1, 2)
    lo = min(a for a, _ in parts)
    hi = max(b for _, b in parts)
    t0, t1 = -lo, T - hi + 1                    # frames whose whole window is inside
    score = np.full(s.shape, -np.inf, np.float32)
    index = np.zeros(s.shape, np.int16)
    if t1 <= t0 or not len(velocities):
        return MotionScore(score, index, velocities)
    fy = fft.fftfreq(H).astype(np.float32)[:, None]
    fx = fft.rfftfreq(W).astype(np.float32)[None, :]
    psf = np.exp(-2 * (np.pi * psf_sigma_px) ** 2 * (fx ** 2 + fy ** 2)).astype(np.float32)
    F = fft.rfft2(s, workers=workers)
    F *= psf
    n_t = t1 - t0
    best = score[t0:t1]
    arg = index[t0:t1]
    acc = np.empty((n_t,) + F.shape[1:], np.complex64)
    for i, (vx, vy) in enumerate(velocities):
        ramp = (2 * np.pi * (fx * vx + fy * vy)).astype(np.float32)
        worst = None
        for a, b in parts:
            acc[:] = 0
            for k in range(a, b):
                acc += F[t0 + k:t1 + k] * np.exp(1j * ramp * k).astype(np.complex64)
            r = fft.irfft2(acc, s=(H, W), workers=workers).astype(np.float32, copy=False)
            r = _robust_z(r)
            worst = r if worst is None else np.minimum(worst, r, out=worst)
        better = worst > best
        best[better] = worst[better]
        arg[better] = i
        if progress is not None:
            progress((i + 1) / len(velocities))
    return MotionScore(score, index, velocities)


# --------------------------------------------------------- from score to paths

def find_peaks(result: MotionScore, threshold: float = 6.0, radius_px: int = 2,
               skip_zero: bool = True) -> Dict[str, np.ndarray]:
    """The local maxima of the score in each frame above ``threshold`` --
    per frame, not in (t, y, x): a walker's score is a ridge along its
    path in time, whose maxima in time would leave one peak per walker
    where the linker needs one per frame.  Each peak's frame ``t`` (of the stack given), position ``x``, ``y`` (px,
    refined by the score's centroid over 3 x 3), ``score`` and velocity
    ``vx``, ``vy`` (px per frame).  A maximum at velocity (0, 0) is dropped
    when ``skip_zero``: it stays put."""
    from scipy.ndimage import maximum_filter
    sc = result.score
    size = (1, 2 * radius_px + 1, 2 * radius_px + 1)
    m = (sc == maximum_filter(sc, size=size, mode="constant", cval=-np.inf)) & (sc > threshold)
    t, y, x = np.nonzero(m)
    v = result.velocities[result.index[t, y, x]]
    if skip_zero:
        moving = np.hypot(v[:, 0], v[:, 1]) > 0
        t, y, x, v = t[moving], y[moving], x[moving], v[moving]
    # a centroid of the score above threshold around each maximum
    H, W = sc.shape[1:]
    xs = np.zeros(len(t))
    ys = np.zeros(len(t))
    ws = np.zeros(len(t))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(y + dy, 0, H - 1)
            xx = np.clip(x + dx, 0, W - 1)
            w = np.maximum(sc[t, yy, xx] - threshold, 0)
            w = np.where(np.isfinite(w), w, 0)
            xs += w * xx
            ys += w * yy
            ws += w
    ok = ws > 0
    xf = np.where(ok, xs / np.where(ok, ws, 1), x).astype(float)
    yf = np.where(ok, ys / np.where(ok, ws, 1), y).astype(float)
    return {"t": t.astype(np.int64), "x": xf, "y": yf,
            "score": sc[t, y, x].astype(float), "vx": v[:, 0], "vy": v[:, 1]}


def link_paths(peaks: Dict[str, np.ndarray], max_jump_px: float = 2.5,
               memory: int = 1, min_length: int = 5) -> np.ndarray:
    """A path id per peak (-1: in no path of ``min_length`` peaks), by
    SMAPpy's linker on the peaks' positions -- each frame's peaks joined to
    the next frame's within ``max_jump_px``, bridging ``memory`` frames."""
    from .tracking.link import link_tracks
    if not len(peaks["t"]):
        return np.zeros(0, np.int64)
    tid, _ = link_tracks(peaks["x"], peaks["y"], peaks["t"], max_jump_nm=max_jump_px,
                         memory=memory, min_length=min_length)
    return np.where(tid >= 0, tid, -1).astype(np.int64)


def walking_paths(peaks: Dict[str, np.ndarray], path: np.ndarray,
                  min_displacement_px: float = 3.0, min_alignment: float = 0.7,
                  ) -> Dict[str, np.ndarray]:
    """The paths that walk: they get at least ``min_displacement_px`` from
    start to end, and the velocities the filter found along them point the
    way they go (the median cosine against the net motion at least
    ``min_alignment``) -- a diffusing molecule's peaks point every way.
    Returns per walking path its ``id``, ``n`` peaks, first and last frame
    ``t0``, ``t1``, the ``displacement`` (px) and ``alignment``, and the
    velocity ``vx``, ``vy`` (px per frame) of a straight line fitted to its
    positions against time; and ``walking``, a boolean per peak."""
    t = np.asarray(peaks["t"], float)
    x, y = np.asarray(peaks["x"]), np.asarray(peaks["y"])
    vv = np.column_stack([peaks["vx"], peaks["vy"]])
    keys = ("id", "n", "t0", "t1", "displacement", "alignment", "vx", "vy")
    out = {k: [] for k in keys}
    walking = np.zeros(len(t), bool)
    for k in np.unique(path[path >= 0]):
        rows = np.flatnonzero(path == k)
        rows = rows[np.argsort(t[rows])]
        d = np.array([x[rows[-1]] - x[rows[0]], y[rows[-1]] - y[rows[0]]])
        disp = float(np.hypot(*d))
        if disp < min_displacement_px:
            continue
        speed = np.hypot(vv[rows, 0], vv[rows, 1])
        align = float(np.median((vv[rows] @ d) / (speed * disp + 1e-12)))
        if align < min_alignment:
            continue
        tt = t[rows] - t[rows].mean()
        den = max(float(tt @ tt), 1e-12)
        out["id"].append(int(k))
        out["n"].append(len(rows))
        out["t0"].append(int(t[rows[0]]))
        out["t1"].append(int(t[rows[-1]]))
        out["displacement"].append(disp)
        out["alignment"].append(align)
        out["vx"].append(float(tt @ x[rows]) / den)
        out["vy"].append(float(tt @ y[rows]) / den)
        walking[rows] = True
    res = {k: np.asarray(v) for k, v in out.items()}
    res["walking"] = walking
    return res


def detect_walkers(stack: np.ndarray, speeds_px: Sequence[float], n_directions: int = 16,
                   threshold: float = 6.0, parts=window_parts(), psf_sigma_px: float = 1.3,
                   haze_sigma_px: float = 6.0, static_half_frames: int = 10,
                   max_jump_px: float = 2.5, min_length: int = 5,
                   min_displacement_px: float = 3.0, min_alignment: float = 0.7,
                   progress=None):
    """The whole detector on one half's own frames, in photons: background,
    noise, the score, peaks, paths, walking paths.  Returns
    ``(peaks, path, walking, result)``: the peaks (`find_peaks`), their
    ``path`` ids (`link_paths`), the walking paths (`walking_paths`) and the
    `MotionScore`."""
    s = remove_background(stack, haze_sigma_px, static_half_frames)
    s /= noise_map(s)
    vel = velocity_bank(speeds_px, n_directions, zero=True)
    result = motion_score(s, vel, parts, psf_sigma_px, progress=progress)
    peaks = find_peaks(result, threshold)
    path = link_paths(peaks, max_jump_px, min_length=min_length)
    walking = walking_paths(peaks, path, min_displacement_px, min_alignment)
    return peaks, path, walking, result


# ------------------------------------------- the long window, and fits it vouches for

#: the speeds the moving-spot fitter's bank holds, um/s: kinesin's range, benchmarked
#: (``benchmarks/kinesin_motion/run.py``)
SPEEDS_UM_S = (0.2, 0.4, 0.6, 0.8, 1.0)
#: the long window: what stays put taken out over +-40 own frames, not +-10.  The short window
#: erases walkers slower than ~0.2 um/s (they sit in its median); at a matched rate of false
#: paths the long one finds the slow ones for a few fast ones (RESULTS.md section 2).  The
#: moving-spot fitter hands the filter its dynamic layer, which is that already
LONG_STATIC_HALF_FRAMES, LONG_STATIC_STEP = 40, 4


def speeds_px(speeds_um_s: Sequence[float], pixel_nm: float, own_frame_s: float) -> np.ndarray:
    """Speeds in um/s as pixels per own frame, what `velocity_bank` takes."""
    return np.asarray(speeds_um_s, float) * 1000.0 / float(pixel_nm) * float(own_frame_s)


def walker_score(stack: np.ndarray, speeds: Sequence[float], n_directions: int = 16,
                 parts=window_parts(), psf_sigma_px: float = 1.3, haze_sigma_px: float = 6.0,
                 static_half_frames: int = LONG_STATIC_HALF_FRAMES,
                 static_step: int = LONG_STATIC_STEP, progress=None) -> MotionScore:
    """The score of `detect_walkers`, with the long window, computed once so that the paths can
    be found at any threshold (`path_points`) without it.  ``stack`` is one half's own frames in
    photons; ``static_half_frames = 0`` for a stack whose static layer is already taken out (the
    dynamic layer, `dynamic_layer.layers`).  ``speeds`` in pixels per own frame (`speeds_px`)."""
    s = remove_background(stack, haze_sigma_px, static_half_frames, static_step)
    s /= noise_map(s)
    return motion_score(s, velocity_bank(speeds, n_directions, zero=True), parts, psf_sigma_px,
                        progress=progress)


def path_points(result: MotionScore, threshold: float = 4.0, max_jump_px: float = 2.5,
                min_length: int = 5, min_displacement_px: float = 3.0,
                min_alignment: float = 0.7) -> Dict[str, np.ndarray]:
    """The walking paths' points at ``threshold``: per point its frame ``t`` (of the stack),
    ``x``, ``y`` (px), ``score``, its ``path`` and the path's velocity ``vx``, ``vy`` (px per
    frame, the line fitted over the whole path: `walking_paths`)."""
    peaks = find_peaks(result, threshold)
    path = link_paths(peaks, max_jump_px, min_length=min_length)
    walk = walking_paths(peaks, path, min_displacement_px, min_alignment)
    w = walk["walking"]
    velocity = {int(i): (vx, vy) for i, vx, vy in zip(walk["id"], walk["vx"], walk["vy"])}
    v = np.array([velocity[int(p)] for p in path[w]], float).reshape(-1, 2)
    return {"t": peaks["t"][w], "x": peaks["x"][w], "y": peaks["y"][w],
            "score": peaks["score"][w], "path": path[w], "vx": v[:, 0], "vy": v[:, 1]}


#: frames far apart in one coordinate, so that one tree answers every frame (`admit`)
_STRIDE = 1e7


def admit(frame, x, y, usual, loose, points: Dict[str, np.ndarray], near: float = 200.0
          ) -> Dict[str, np.ndarray]:
    """Which fits to keep, of those a low cutoff found: the motion filter vouches for dim ones.

    Every fit that passes the usual cutoff and the usual quality filter (``usual``, a mask) is
    kept.  Of the rest, those that pass the loose filter (``loose``) and lie within ``near`` of a
    walking path's point in their frame are kept too -- *admitted*: a fit too dim to trust alone,
    where the filter saw something move along a path.  The filter never removes a fit.

    ``frame``, ``x``, ``y`` per fit; ``points`` the paths' points with ``frame``, ``x``, ``y``,
    ``score``, ``vx``, ``vy`` in the same units (`path_points`' converted).  Returns per fit
    ``keep`` and ``admitted`` (masks) and, from the nearest point within ``near`` in its frame
    (NaN where none is), the filter's ``motion_score``, ``vx`` and ``vy``.

    What it gave (RESULTS.md sections 3 and 7): on movie 6 about 20 more GFP walkers per 100
    um^2 above the shuffled-frames control, and 7 of 8 of those only it finds are walkers by
    eye.  With the usual filter on admitted fits almost none pass -- a dim fit's precision is
    poor -- so they pass a loose one.
    """
    from scipy.spatial import cKDTree
    frame = np.asarray(frame, np.float64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    usual, loose = np.asarray(usual, bool), np.asarray(loose, bool)
    n = len(frame)
    score = np.full(n, np.nan)
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    near_path = np.zeros(n, bool)
    pf = np.asarray(points.get("frame", ()), np.float64)
    if n and len(pf):
        tree = cKDTree(np.c_[np.asarray(points["x"], float) + pf * _STRIDE,
                             np.asarray(points["y"], float)])
        d, i = tree.query(np.c_[x + frame * _STRIDE, y], distance_upper_bound=near)
        near_path = np.isfinite(d)
        j = i[near_path]
        score[near_path] = np.asarray(points["score"], float)[j]
        vx[near_path] = np.asarray(points["vx"], float)[j]
        vy[near_path] = np.asarray(points["vy"], float)[j]
    admitted = ~usual & loose & near_path
    return {"keep": usual | admitted, "admitted": admitted, "motion_score": score,
            "vx": vx, "vy": vy}


# ------------------------------------------------------------------- pictures

def velocity_projection(result: MotionScore, low: float = 3.0, high: float = 12.0,
                        frames: Optional[slice] = None) -> np.ndarray:
    """An RGB picture (H, W, 3) of the whole movie: each pixel's best score
    over time as brightness (``low`` black, ``high`` full), the direction of
    the velocity it was found at as hue -- a walker draws a line of one
    colour along its filament, and the colour says which way it went."""
    from matplotlib.colors import hsv_to_rgb
    sc = result.score if frames is None else result.score[frames]
    ix = result.index if frames is None else result.index[frames]
    t = np.argmax(sc, axis=0)
    best = np.take_along_axis(sc, t[None], 0)[0]
    v = result.velocities[np.take_along_axis(ix, t[None], 0)[0]]
    hue = (np.arctan2(v[..., 1], v[..., 0]) / (2 * np.pi)) % 1.0
    value = np.clip((np.where(np.isfinite(best), best, low) - low) / max(high - low, 1e-9), 0, 1)
    sat = np.where(np.hypot(v[..., 0], v[..., 1]) > 0, 1.0, 0.0)
    return hsv_to_rgb(np.stack([hue, sat, value], axis=-1))


def kymograph(stack: np.ndarray, x, y, t, extend_px: float = 8.0, width_px: int = 1,
              frames: Optional[Tuple[int, int]] = None):
    """The intensity along the straight line through points (x, y) (px,
    a path's), against frame: rows are frames, columns 0.5 px steps along
    the line, averaged over ``+- width_px`` across it.  The line is the
    points' principal axis, oriented along their motion in time and
    extended by ``extend_px`` at both ends.  Returns ``(image, s, f)``: the
    picture, the positions along the line and the frames."""
    from scipy.ndimage import map_coordinates
    p = np.column_stack([x, y]).astype(float)
    c = p.mean(axis=0)
    u = np.linalg.svd(p - c, full_matrices=False)[2][0]
    s = (p - c) @ u
    if len(s) > 1 and np.corrcoef(np.asarray(t, float), s)[0, 1] < 0:
        u, s = -u, -s
    pos = np.arange(s.min() - extend_px, s.max() + extend_px, 0.5)
    nrm = np.array([-u[1], u[0]])
    f0, f1 = frames if frames is not None else (int(np.min(t)) - 10, int(np.max(t)) + 11)
    f = np.arange(max(f0, 0), min(f1, len(stack)))
    rows = []
    for fr in f:
        vals = [map_coordinates(stack[fr], [c[1] + pos * u[1] + o * nrm[1],
                                            c[0] + pos * u[0] + o * nrm[0]], order=1)
                for o in range(-width_px, width_px + 1)]
        rows.append(np.mean(vals, axis=0))
    return np.array(rows), pos, f
