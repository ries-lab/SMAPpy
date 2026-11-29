"""A kymograph of one track: the raw movie sampled along the track, against time.

The localizations of a track say where a fit put the spot; a kymograph says
what the camera saw there, frame after frame, including what no fit found --
the frames a walker was too dim to detect, a partner in the other colour, a
second motor on the same microtubule.  So it is drawn from the raw frames, not
from the localizations, along a curve through the track:

* `line_points`: the track's main axis (the principal axis of its positions),
  extended by a margin beyond its ends -- right for a motor walking along a
  straight stretch of microtubule, and what the along-track position is
  measured on.
* `path_points`: the track's own path, its positions smoothed in time order
  and resampled evenly by arc length, with straight ends -- for a track that
  bends, where a straight line would leave the spot halfway along.

Both hand back the points every half pixel and the unit normal at each; then
`sample` reads the frames at those points, averaged over a few pixels across
(a spot is some 2 px wide, a microtubule wanders), by bilinear interpolation.
Everything is in pixels of the frame: the caller turns nanometres into the
pixels of the half the colour is seen in (`plugins.track_view`), so a
mirrored, registered second half is read at the same places in the sample as
the first, by mapping the *points*, never by resampling the image.

`own_frames` decides which movie frames are a colour's own under alternating
excitation, from the frames its localizations are in; `held` gives each frame
of a window the colour's latest own frame, so the rows of both colours
interleave in time without assuming both are in every frame.
"""
from __future__ import annotations

import numpy as np

#: the share of a colour's localizations that must lie on one frame parity for
#: its excitation to be read as alternating.  A colour fitted in every frame
#: has about half on each; one lit every other frame almost all on its own --
#: the off frames still give a few fits (bleed-through, the other laser).
ALTERNATING_SHARE = 0.8
#: fewer localizations than this decide nothing: a parity of 5 of 6 is chance
MIN_FOR_PARITY = 8


def track_axis(x, y) -> tuple[np.ndarray, np.ndarray]:
    """The centre and the unit direction of the track's main axis: the mean
    of the positions and the first principal axis of their spread."""
    p = np.c_[np.asarray(x, np.float64), np.asarray(y, np.float64)]
    c = p.mean(axis=0)
    if len(p) < 2:
        return c, np.array([1.0, 0.0])
    axis = np.linalg.svd(p - c, full_matrices=False)[2][0]
    return c, axis / np.linalg.norm(axis)


def forward(axis: np.ndarray, x, y, t) -> np.ndarray:
    """``axis`` turned so that the track moves along it forward in time (the
    slope of position against time is >= 0), so the speed comes out positive
    and a backstep is a step down."""
    along = np.c_[x, y] @ axis
    t = np.asarray(t, np.float64)
    if len(t) > 1 and np.ptp(t) > 0 and np.polyfit(t, along, 1)[0] < 0:
        return -axis
    return axis


def line_points(x, y, t, margin: float, step: float) -> tuple[np.ndarray, np.ndarray,
                                                              np.ndarray]:
    """Points along the track's main axis every ``step``, from ``margin``
    before its start to ``margin`` beyond its end: ``(points (m, 2), s (m,),
    normals (m, 2))``, ``s`` the position along the axis measured from the
    track's centre, increasing in the direction it moves (`forward`)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    c, axis = track_axis(x, y)
    axis = forward(axis, x, y, t)
    along = (np.c_[x, y] - c) @ axis
    s = np.arange(along.min() - margin, along.max() + margin + step / 2, step)
    normal = np.array([-axis[1], axis[0]])
    return c + s[:, None] * axis, s, np.repeat(normal[None], len(s), axis=0)


def smoothed(x, y, t, window: int) -> np.ndarray:
    """The positions in time order, each the mean of ``window`` around it
    (fewer at the ends): the track's path without its localization noise."""
    order = np.argsort(np.asarray(t), kind="stable")
    p = np.c_[np.asarray(x, np.float64), np.asarray(y, np.float64)][order]
    window = int(max(1, min(window, len(p))))
    if window == 1:
        return p
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(p, size=window, axis=0, mode="nearest")


def path_points(x, y, t, margin: float, step: float, window: int = 5
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points along the track's smoothed path (`smoothed`) every ``step`` of
    arc length, extended straight by ``margin`` along the first and last
    stretch's direction: ``(points, s, normals)`` as `line_points`, ``s`` the
    arc length from the path's start (0 at its first smoothed position)."""
    p = smoothed(x, y, t, window)
    keep = np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]
    p = p[keep]
    if len(p) < 2:
        return line_points(x, y, t, margin, step)
    seg = np.hypot(*np.diff(p, axis=0).T)
    arc = np.r_[0.0, np.cumsum(seg)]
    s_in = np.arange(0.0, arc[-1] + step / 2, step)
    inner = np.c_[np.interp(s_in, arc, p[:, 0]), np.interp(s_in, arc, p[:, 1])]

    def direction(a, b):
        d = b - a
        n = np.linalg.norm(d)
        return d / n if n > 0 else np.array([1.0, 0.0])
    # each end's direction over its first stretch -- up to a margin long, never
    # past the middle -- not over one noisy step
    reach = int(np.clip(np.searchsorted(arc, min(margin, arc[-1] / 2)), 1, len(p) - 1))
    head = direction(p[reach], p[0])
    tail = direction(p[len(p) - 1 - reach], p[-1])
    s_out = np.arange(step, margin + step / 2, step)
    before = p[0] + s_out[::-1, None] * head
    after = p[-1] + s_out[:, None] * tail
    points = np.r_[before, inner, after]
    s = np.r_[-s_out[::-1], s_in, arc[-1] + s_out]
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    return points, s, np.c_[-tangent[:, 1], tangent[:, 0]]


def project(x, y, points: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Each position's place along the curve: the ``s`` of its nearest point
    (on a straight line its projection, to the step)."""
    from scipy.spatial import cKDTree
    _, i = cKDTree(points).query(np.c_[x, y])
    return np.asarray(s)[i]


def across_points(points: np.ndarray, normals: np.ndarray, width: float,
                  spacing: float = 1.0) -> np.ndarray:
    """The points ``(m, k, 2)`` read for each curve point: offsets from
    ``-width`` to ``width`` along its normal, ``spacing`` apart."""
    k = max(round(width / spacing), 0)
    offsets = np.arange(-k, k + 1) * spacing
    return points[:, None, :] + offsets[None, :, None] * normals[:, None, :]


def sample(stack: np.ndarray, where: np.ndarray) -> np.ndarray:
    """The frames ``stack`` (n, h, w) read at ``where`` (m, k, 2) -- x, y in
    frame pixels, a pixel's centre at its integer index -- by bilinear
    interpolation and averaged over ``k``: an image (n, m).  A curve point all
    of whose reads are off the frame is NaN, so the kymograph shows where the
    camera saw nothing rather than the edge pixel smeared."""
    from scipy.ndimage import map_coordinates
    stack = np.asarray(stack, np.float32)
    n, h, w = stack.shape
    m, k, _ = where.shape
    xs, ys = where[..., 0].ravel(), where[..., 1].ravel()
    off = ((xs < -0.5) | (xs > w - 0.5) | (ys < -0.5) | (ys > h - 0.5)).reshape(m, k)
    used = (~off).sum(axis=1)
    out = np.empty((n, m), np.float32)
    for i in range(n):
        v = map_coordinates(stack[i], [ys, xs], order=1, mode="nearest").reshape(m, k)
        v[off] = 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i] = np.where(used > 0, v.sum(axis=1) / used, np.nan)
    return out


def parity(frames) -> int | None:
    """The frame parity (0 even, 1 odd) the frames ``frames`` keep to, when at
    least `ALTERNATING_SHARE` of them do and they are enough to tell
    (`MIN_FOR_PARITY`); else None: every frame."""
    f = np.asarray(frames, np.int64)
    if len(f) < MIN_FOR_PARITY:
        return None
    odd = float(np.mean(f % 2))
    if odd >= ALTERNATING_SHARE:
        return 1
    if odd <= 1 - ALTERNATING_SHARE:
        return 0
    return None


def own_frames(frames, colour, colours, excitation: str = "auto") -> dict:
    """Each colour's own frame parity -- ``{colour: 0, 1 or None}``, None for
    every frame -- from ``frames`` and ``colour`` of the localizations.

    ``excitation``: *every frame* gives None to all; *alternating* and *auto*
    read each colour's parity (`parity`), and of two colours one that tells
    nothing takes the parity the other does not have -- under alternating
    excitation the two share the frames out.  Two colours on one parity are
    no alternation of the two, and get every frame.  *alternating* insists:
    a colour still undecided is an error, since the user said they alternate.
    """
    frames, colour = np.asarray(frames, np.int64), np.asarray(colour)
    colours = list(colours)
    if excitation == "every frame":
        return {c: None for c in colours}
    out = {c: parity(frames[colour == c]) for c in colours}
    if len(colours) == 2:
        known = {p for p in out.values() if p is not None}
        if len(known) == 1 and None in out.values():
            p = next(iter(known))
            out = {c: (1 - p if v is None else v) for c, v in out.items()}
        elif len(known) == 1:
            out = {c: None for c in colours}
    if excitation == "alternating" and None in out.values():
        raise ValueError("the excitation is set to alternating, but the localizations do not "
                         "say which frames are whose: there are too few, or they are in every "
                         "frame; set excitation to every frame")
    return out


def held(window, own: int | None) -> np.ndarray:
    """For each movie frame of ``window`` (increasing, consecutive), the index
    into ``window`` of the frame shown in its row for a colour of parity
    ``own``: itself under every-frame excitation, else the latest own frame
    (the first own one before any is reached)."""
    window = np.asarray(window, np.int64)
    if own is None:
        return np.arange(len(window))
    is_own = window % 2 == own
    if not is_own.any():
        return np.arange(len(window))
    idx = np.maximum.accumulate(np.where(is_own, np.arange(len(window)), -1))
    return np.where(idx < 0, int(np.flatnonzero(is_own)[0]), idx)


def contrast(image: np.ndarray, low: float = 1.0, high: float = 99.5) -> np.ndarray:
    """``image`` scaled to 0..1 between its ``low`` and ``high`` percentiles
    (NaN to 0): each colour on its own, so a dim far-red dye shows beside a
    bright GFP."""
    v = image[np.isfinite(image)]
    if not len(v):
        return np.zeros(image.shape, np.float32)
    a, b = np.percentile(v, [low, high])
    out = (image - a) / (b - a if b > a else 1.0)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype(np.float32)


#: the colours of the two halves in a merged picture: green and magenta, which
#: add to white where both are bright and read for the colour-blind
MERGE = (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0]))


def merged(images) -> np.ndarray:
    """One RGB image (n, m, 3) of up to two kymographs, each scaled by
    `contrast`: the first green, the second magenta; one alone is grey."""
    images = [contrast(im) for im in images]
    if len(images) == 1:
        return np.repeat(images[0][..., None], 3, axis=2)
    rgb = sum(im[..., None] * colour for im, colour in zip(images, MERGE))
    return np.clip(rgb, 0.0, 1.0)


def line_speed(t, along) -> tuple[float, float]:
    """The slope and intercept of a straight line through position against
    time, least squares: the track's mean speed (NaN for fewer than 2 times)."""
    t, along = np.asarray(t, np.float64), np.asarray(along, np.float64)
    if len(t) < 2 or np.ptp(t) == 0:
        return np.nan, float(np.mean(along)) if len(along) else np.nan
    slope, intercept = np.polyfit(t, along, 1)
    return float(slope), float(intercept)
