"""Clathrin-coated structures in TIRF movies: each event's track, its intensity in every frame --
before it appears and after it is gone as well -- and what is measured of it.  The array work of
*CME events* (`plugins/fit_cme.py`) and *CME analysis* (`plugins/cme_analysis.py`); the plan and
what the movies showed are ``docs/cme-plan.md``.

The method is cmeAnalysis' (Aguet et al. 2013, Dev Cell 26:279), re-implemented from the paper --
its code is GPL-3 and none of it is used here -- with these departures:

* **positions from the fit, intensities from a joint fit.**  cmeAnalysis fits each spot alone
  with its width fixed and uses that fit's amplitude.  Here the detection's free-width Gaussian fit
  gives the positions only; each track's positions are smoothed over a few frames (pits barely
  move), and then, frame by frame, every track's position in that frame -- detected, in a gap, or
  in the frames before and after the track -- is measured *together with its neighbours*: the
  positions whose windows overlap are one group, and the group's amplitudes and one background
  plane are fitted at once, the positions and the width held (`joint_fit`).  The amplitudes are
  then each structure's own, not partly its neighbour's: 12-15 % of the structures in Jonas's
  movies have a neighbour within 600 nm (docs/cme-plan.md), where single-spot windows overlap.
  With positions and width held the problem is linear, so it is solved exactly, weighted by the
  photon noise (two passes: unweighted, then weighted by the first pass's model);
* **the significance of a frame's spot** is its amplitude over its standard error from that fit,
  one-sided (``p_spot``), the same test in detected, gap and buffer frames.  The error is the
  photon noise's, scaled up by the fit's reduced chi-square where that exceeds one: a cell's
  background is lumpy -- dim clathrin everywhere -- and against the photon noise alone most
  frames after a track were significant on Jonas's movies (212 of 232 tracks' buffers), while on
  a flat simulated background 4.4 % are at alpha 0.05.  cmeAnalysis' t-test of the amplitude
  against the residuals' scatter asks the same question;
* **the brightness over time.**  In Jonas's movies the structures brighten with the 638 nm dose
  (the persistent ones 2.4-fold in 5 min at 100 %, 1.27-fold in 10 min at 10 %, not at all with
  the 638 nm laser off) while their number stays flat -- likely the light stalling the pits, which
  go on gathering clathrin (Jonas).  So the curve (`gain_curve`, from the structures present
  throughout, not whole frames, whose background rises differently) is measured and shown always,
  and divided out only on request (``gain``), for a rise or fall that is the instrument's or the
  dye's.  cmeAnalysis measures none;
* **merges and splits** are not linked through, as u-track does: a track that starts or ends on
  top of another that goes on is marked *compound* (`compound_tracks`) and kept out of the
  lifetimes, as cmeAnalysis keeps its compound tracks out;
* **the threshold** between pits and abortive structures is cmeAnalysis' idea (the maxima of the
  tracks' first frames, the mode of their distribution and a Gaussian fitted to its left side)
  at the paper's 95th percentile (`ccp_threshold`).

Everything is in pixels of the frames and photons here; the plugins convert.  Frames are the
movie's, counted from 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

__all__ = ["CMEOptions", "MEASURED", "integrated_gaussian", "link", "track_rows", "joint_fit",
           "gain_curve", "compound_tracks", "hotspot_splits", "track_values", "visibility",
           "VISIBILITY", "ccp_threshold", "lifetime_weights", "cohorts", "measure"]

#: what a row of the table is: the frame's spot was detected, the track was not seen in a frame
#: between two that saw it (a gap), a frame before it appeared or after it was gone (a buffer),
#: or a frame next to its first or last detection where it was not detected but the joint fit
#: finds it significant (extended, `extensions`)
MEASURED = {0: "detected", 1: "gap", 2: "before", 3: "after", 4: "extended"}
#: the rows that are the track's own -- its lifetime and its trace -- not its buffers
INSIDE = (0, 1, 4)
#: a track against the movie: complete (its buffers inside the movie), cut by its start or end,
#: or present throughout
VISIBILITY = {0: "complete", 1: "cut", 2: "persistent"}


@dataclass
class CMEOptions:
    """The numbers of the steps, as the fitter's form sets them."""
    max_jump_nm: float = 300.0        # the farthest a structure moves between two frames
    memory: int = 2                   # frames a track survives unseen (a gap)
    min_length: int = 2               # detections in a track; one-frame tracks are noise
    buffer_frames: int = 5            # measured before and after each track
    smooth_frames: int = 5            # each track's positions: a running median this long
    sigma_px: Optional[float] = None  # the PSF's width; None: the bright, isolated fits' median
    window_sigmas: float = 3.0        # a spot's window: this many widths around it
    plane: bool = True                # the background a plane per group; else flat
    alpha: float = 0.05               # a frame's spot is significant below this p
    gain: bool = False                # divide by the brightness over time (`gain_curve`)
    gain_smooth_frames: int = 15
    compound_nm: float = 250.0        # a track starting or ending this near another: compound
    hotspots: bool = True             # split tracks at gaps at background (`hotspot_splits`)
    hotspot_min_frames: int = 5
    extend: bool = True               # the track extended into significant buffer frames
    extend_passes: int = 30           # passes of joining and extending, at most
    quiet_frames: int = 2             # frames in a row at background that end a track's run


# ------------------------------------------------------------------ the PSF
def integrated_gaussian(x0, y0, sigma: float, ix, iy) -> np.ndarray:
    """A Gaussian of unit integral centred at (``x0``, ``y0``) integrated over the pixels
    (``ix``, ``iy``), each pixel's centre at its integer coordinates -- SMAPpy's convention, as
    the simulator draws it (`simulate.camera`).  Broadcasts."""
    from scipy.special import erf
    s = np.sqrt(2.0) * float(sigma)
    gx = 0.5 * (erf((ix + 0.5 - x0) / s) - erf((ix - 0.5 - x0) / s))
    gy = 0.5 * (erf((iy + 0.5 - y0) / s) - erf((iy - 0.5 - y0) / s))
    return gx * gy


def psf_sigma(sigma_px, photons, track=None, low: float = 0.5, high: float = 3.0) -> float:
    """The PSF's width from the fits: the most common width (a kernel density estimate's peak)
    of the tracks -- each track's median fitted width, among the brighter half of the tracks by
    their median photons.  Per track, not per fit: a plaque present throughout is one structure,
    not a hundred and fifty fits (per fit, a sparse simulation gave 2.2 px for 1.3).  Pits are
    hardly larger than the PSF and the most common; a plaque or an unresolved pair is wider.
    ``track`` None: each fit its own."""
    from scipy.stats import gaussian_kde
    s = np.asarray(sigma_px, np.float64)
    ph = np.asarray(photons, np.float64)
    t = np.arange(len(s)) if track is None else np.asarray(track, np.int64)
    ok = np.isfinite(s) & (s > low) & (s < high) & np.isfinite(ph) & (t >= 0)
    if ok.sum() < 5:
        return 1.3
    ids, inv = np.unique(t[ok], return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    s_ok, ph_ok = s[ok], ph[ok]
    sw = np.array([np.median(s_ok[k]) for k in np.split(order, cuts)])
    pw = np.array([np.median(ph_ok[k]) for k in np.split(order, cuts)])
    v = sw[pw >= np.median(pw)] if len(sw) >= 10 else sw
    if len(v) < 3 or np.ptp(v) <= 0:
        return float(np.median(v))
    grid = np.linspace(v.min(), v.max(), 400)
    return float(grid[np.argmax(gaussian_kde(v)(grid))])


# ------------------------------------------------------------------ linking
def link(frame, x_px, y_px, options: CMEOptions, pixel_nm: float) -> np.ndarray:
    """A track id per detection (-1: in no track): *Link tracks*' global linker, gaps of up to
    ``memory`` frames, tracks shorter than ``min_length`` detections dropped."""
    from .tracking.link import link_tracks
    x = np.asarray(x_px, np.float64) * pixel_nm
    y = np.asarray(y_px, np.float64) * pixel_nm
    if not len(x):
        return np.zeros(0, np.int64)
    track, _ = link_tracks(x, y, np.asarray(frame, np.int64), max_jump_nm=options.max_jump_nm,
                           memory=int(options.memory), min_length=int(options.min_length),
                           algorithm="global")
    return track


def _running_median(v: np.ndarray, width: int, segments=None) -> np.ndarray:
    """A running median of ``width`` over ``v``, the window shortened at the ends (as a loop over
    ``v[k-h:k+h+1]`` would), each of ``segments`` -- a label per element, equal labels
    contiguous -- on its own; a segment shorter than three is left as it is.  All segments at
    once: the window gathered with NaN outside the segment, sorted (NaN last) and its middle
    taken.  Per segment and through ``np.nanmedian``, it was a third of *CME events*' time on a
    512 x 512 movie (570 000 calls)."""
    v = np.asarray(v)
    n = len(v)
    if width <= 1 or n == 0:
        return v.copy()
    seg = np.zeros(n, np.int64) if segments is None else np.asarray(segments)
    first = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    length = np.diff(np.r_[first, n])
    lo = np.repeat(first, length)
    hi = lo + np.repeat(length, length)                      # one past the segment's end
    h = width // 2
    k = np.arange(n)[:, None] + np.arange(-h, h + 1)[None]
    win = np.where((k >= lo[:, None]) & (k < hi[:, None]),
                   np.asarray(v, np.float64)[np.clip(k, 0, n - 1)], np.nan)
    win.sort(axis=1)
    c = np.sum(np.isfinite(win), axis=1)
    rows = np.arange(n)
    with np.errstate(invalid="ignore"):
        med = 0.5 * (win[rows, np.maximum((c - 1) // 2, 0)] + win[rows, np.maximum(c // 2, 0)])
    short = np.repeat(length < 3, length)
    med[short] = v[short]
    return med.astype(v.dtype, copy=False)


def _per_track(table: Optional[Dict[int, Tuple[int, int]]], ids: np.ndarray, default: int):
    """``(before, after)`` arrays for ``ids`` from a ``{track: (before, after)}`` table."""
    before = np.full(len(ids), default, np.int64)
    after = np.full(len(ids), default, np.int64)
    if table:
        keys = np.fromiter(table.keys(), np.int64, len(table))
        vals = np.array(list(table.values()), np.int64).reshape(-1, 2)
        at = np.searchsorted(ids, keys)
        ok = (at < len(ids)) & (ids[np.minimum(at, len(ids) - 1)] == keys)
        before[at[ok]], after[at[ok]] = vals[ok, 0], vals[ok, 1]
    return before, after


def track_rows(track, frame, x_px, y_px, n_frames: int, options: CMEOptions,
               extended: Optional[Dict[int, Tuple[int, int]]] = None,
               probe: Optional[Dict[int, Tuple[int, int]]] = None) -> Dict[str, np.ndarray]:
    """One row per track and frame from ``buffer_frames`` before its first detection to as many
    after its last, clipped to the movie: ``track``, ``frame``, ``x``, ``y`` (px) and
    ``measured`` (`MEASURED`), and ``detection`` (the row of the input, -1 where none).
    ``extended``: per track, the frames before its first detection and after its last that are
    its own (`extensions`); its buffers lie beyond them.  ``probe``: per track, buffers longer
    than ``buffer_frames`` before and after it -- where `measure` looks how far a track that is
    still significant at its buffer's end goes on.

    A track's positions are its detections' smoothed by a running median of ``smooth_frames``;
    in a gap they are interpolated, in a buffer or an extension the first or last.  All tracks
    at once: rebuilt in every pass of `measure`, one track at a time it was a third of the run."""
    track = np.asarray(track, np.int64)
    frame = np.asarray(frame, np.int64)
    x_px, y_px = np.asarray(x_px, np.float64), np.asarray(y_px, np.float64)
    idx = np.flatnonzero(track >= 0)
    order = idx[np.lexsort((frame[idx], track[idx]))]
    # a frame twice in one track cannot happen with the linkers; keep the first if it does
    if len(order) > 1:
        again = (track[order][1:] == track[order][:-1]) & (frame[order][1:] == frame[order][:-1])
        order = order[np.r_[True, ~again]]
    if not len(order):
        return {"track": np.zeros(0, np.int64), "frame": np.zeros(0, np.int64),
                "x": np.zeros(0), "y": np.zeros(0), "measured": np.zeros(0, np.int8),
                "detection": np.zeros(0, np.int64)}
    t_d, f_d = track[order], frame[order]
    ids, start = np.unique(t_d, return_index=True)
    stop = np.r_[start[1:], len(order)]
    xs = _running_median(x_px[order], options.smooth_frames, t_d)
    ys = _running_median(y_px[order], options.smooth_frames, t_d)
    b = int(options.buffer_frames)
    eb, ea = _per_track(extended, ids, 0)
    pb, pa = _per_track(probe, ids, b)
    lo, hi = f_d[start], f_d[stop - 1]
    lo_e, hi_e = np.maximum(lo - eb, 0), np.minimum(hi + ea, n_frames - 1)
    first = np.maximum(lo_e - pb, 0)
    last = np.minimum(hi_e + pa, n_frames - 1)
    count = last - first + 1
    which = np.repeat(np.arange(len(ids)), count)            # each row's track, as an index
    frames = np.repeat(first - np.r_[0, np.cumsum(count)[:-1]], count) + np.arange(count.sum())
    # where each row lies among its track's detections: the last at or before it
    key_d = np.repeat(np.arange(len(ids)), stop - start) * (n_frames + 1) + f_d
    key_r = which * (n_frames + 1) + frames
    j = np.clip(np.searchsorted(key_d, key_r, side="right") - 1, start[which], stop[which] - 1)
    j1 = np.minimum(j + 1, stop[which] - 1)
    span = (f_d[j1] - f_d[j]).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(span > 0, np.clip((frames - f_d[j]) / span, 0.0, 1.0), 0.0)
    xi = xs[j] + w * (xs[j1] - xs[j])
    yi = ys[j] + w * (ys[j1] - ys[j])
    lo_r, hi_r, lo_er, hi_er = lo[which], hi[which], lo_e[which], hi_e[which]
    measured = np.where(frames < lo_er, 2, np.where(frames > hi_er, 3, 1)).astype(np.int8)
    measured[((frames >= lo_er) & (frames < lo_r)) | ((frames > hi_r) & (frames <= hi_er))] = 4
    det = np.full(len(frames), -1, np.int64)
    at = np.searchsorted(key_r, key_d)
    measured[at] = 0
    det[at] = order
    return {"track": ids[which], "frame": frames, "x": xi, "y": yi, "measured": measured,
            "detection": det}


# ------------------------------------------------------------------ the joint fit
def _groups(f, x, y, reach: float) -> np.ndarray:
    """Connected components of the positions closer than ``reach`` within one frame ``f``, over
    all frames at once: a label per position.  In C++ (`csrc/cme.cpp`, a grid per frame), else a
    KD tree over the frames laid side by side, 3 to 10 times slower."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(x)
    if n < 2:
        return np.arange(n, dtype=np.int64)
    compiled = _compiled()
    if compiled is not None:
        return compiled.groups(np.asarray(f, np.int64), np.asarray(x, np.float64),
                               np.asarray(y, np.float64), float(reach))
    # the frames laid side by side along x, farther apart than any reach
    step = float(np.ptp(x)) + 4.0 * reach + 1.0
    pairs = cKDTree(np.c_[x + np.asarray(f, np.float64) * step, y]).query_pairs(
        reach, output_type="ndarray")
    if not len(pairs):
        return np.arange(n, dtype=np.int64)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _spots(f, x, y, sigma: float) -> np.ndarray:
    """Which positions are one spot: those closer than one ``sigma`` (chains of them), merged at
    their mean until no two means are that close.  A label per position."""
    label = np.arange(len(x), dtype=np.int64)
    cx, cy, cf = x, y, f
    while len(cx) > 1:
        g = _groups(cf, cx, cy, sigma)
        n = int(g.max()) + 1
        if n == len(cx):
            break
        label = g[label]
        # each merged spot at the mean of all its positions, not of the means
        count = np.bincount(label, None, n)
        cx, cy = np.bincount(label, x, n) / count, np.bincount(label, y, n) / count
        cf = np.zeros(n, np.int64)
        cf[label] = f
    return label


def _workers() -> int:
    """Threads for scipy's neighbour searches: the job's share of the computer
    (`smappy.resources`)."""
    try:
        from .resources import threads
        return max(int(threads()), 1)
    except Exception:              # noqa: BLE001 -- outside SMAPpy's resources, one thread
        return 1


#: matrix cells a batch of blocks may hold (about 200 MB)
_BATCH_CELLS = 25_000_000


def _solve_blocks(H, rhs, block_of, off, size, inverse: bool = False):
    """``H theta = rhs`` for a block-diagonal sparse ``H``: block ``g`` the unknowns
    ``off[g]:off[g] + size[g]``, ``block_of`` each unknown's block.  The blocks of one size are
    solved as one stack (`numpy.linalg.solve`); a block that is singular comes back NaN.  With
    ``inverse``, also the diagonal of the inverse.  ``(theta, diag)``."""
    coo = H.tocoo()
    r, c, v = coo.row, coo.col, coo.data
    g = block_of[r]
    theta = np.full(len(rhs), np.nan)
    diag = np.full(len(rhs), np.nan) if inverse else None
    # the blocks in order of their size; entries sorted by block
    n_b = len(size)
    b_order = np.lexsort((np.arange(n_b), size))
    slot = np.empty(n_b, np.int64)
    slot[b_order] = np.arange(n_b)
    e = np.argsort(slot[g])
    r, c, v, g = r[e], c[e], v[e], g[e]
    cut = np.searchsorted(slot[g], np.arange(n_b + 1))
    sizes = size[b_order]
    bounds = np.r_[np.flatnonzero(np.r_[True, sizes[1:] != sizes[:-1]]), n_b]
    for a0, b0 in zip(bounds[:-1], bounds[1:]):
        n = int(sizes[a0])
        if n == 0:
            continue
        chunk = max(_BATCH_CELLS // (n * n), 1)
        for a in range(a0, b0, chunk):
            b = min(a + chunk, b0)
            blocks = b_order[a:b]
            M = np.zeros((b - a, n, n))
            q = slice(cut[a], cut[b])
            M[slot[g[q]] - a, r[q] - off[g[q]], c[q] - off[g[q]]] = v[q]
            unknowns = off[blocks][:, None] + np.arange(n)[None]
            y = rhs[unknowns]
            try:
                theta[unknowns] = np.linalg.solve(M, y[..., None])[..., 0]
                if inverse:
                    diag[unknowns] = np.diagonal(np.linalg.inv(M), axis1=1, axis2=2)
            except np.linalg.LinAlgError:
                # one singular block (a spot with no pixel of its own) spoils the stack's solve
                for i in range(b - a):
                    try:
                        theta[unknowns[i]] = np.linalg.solve(M[i], y[i])
                        if inverse:
                            diag[unknowns[i]] = np.diag(np.linalg.inv(M[i]))
                    except np.linalg.LinAlgError:
                        pass
    return theta, diag


def _compiled():
    """The joint fit in C++ (`smappy._cme`), or None where it is not built."""
    try:
        from . import _cme
        return _cme
    except ImportError:
        return None


def _joint_numpy(stack, sx, sy, group, g_frame, k_of, s_local, sigma: float, radius: float,
                 options: CMEOptions, excess: float, readvar: float, progress=None):
    """`joint_fit`'s groups in numpy, where `smappy._cme` is not built: one sparse matrix,
    block-diagonal by group, its normal equations formed sparse and their blocks of one size
    solved as one stack (`_solve_blocks`).  About 100 us a row on a 512 x 512 movie, 15 times
    the C++'s; and a group whose normal matrix is near singular -- a spot in a crowd owning too
    few pixels for its background plane -- comes back as numbers (a background of 10^19), where
    the C++ sees the factorisation fail and pins the undetermined backgrounds.
    ``(A, A_err, bg)`` per spot."""
    _, h, w = stack.shape
    n_g, n_s = len(k_of), len(sx)
    # each spot's window: the pixels within ``radius`` of its pixel, inside the frame
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (ox ** 2 + oy ** 2) <= radius * radius
    px = np.rint(sx).astype(np.int64)[:, None] + ox[disc][None]
    py = np.rint(sy).astype(np.int64)[:, None] + oy[disc][None]
    on = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    p_spot = np.broadcast_to(np.arange(n_s)[:, None], px.shape)[on]
    px, py = px[on], py[on]
    flat = py * w + px
    # the group's pixels: each once, however many windows hold it
    hw = h * w
    union, p_union = np.unique(group[p_spot] * hw + flat, return_inverse=True)
    u_group, u_flat = union // hw, union % hw
    n_pix = np.bincount(u_group, None, n_g).astype(np.int64)
    u_x, u_y = (u_flat % w).astype(np.float64), (u_flat // w).astype(np.float64)
    # each pixel's own background is the nearest spot's of its group (the groups laid apart)
    from scipy.spatial import cKDTree
    step = float(max(w, h)) + 4.0 * radius + 1.0
    owner = cKDTree(np.c_[sx + group * step, sy]).query(np.c_[u_x + u_group * step, u_y],
                                                        workers=_workers())[1]
    # the matrix, one for all groups, block-diagonal: a row per pixel (the union's order, so a
    # group's rows are together), a Gaussian per window pixel and a background per pixel (a
    # constant and a plane about its spot); the group's columns its amplitudes, then its
    # constants, then its planes' slopes
    from scipy import sparse
    n_bg = 3 if options.plane else 1
    n_col = k_of * (1 + n_bg)
    off = np.r_[0, np.cumsum(n_col)[:-1]]
    g_val = integrated_gaussian(sx[p_spot], sy[p_spot], sigma, px.astype(np.float64),
                                py.astype(np.float64))
    k_u, o_u = k_of[u_group], off[u_group]
    e_r = [p_union, np.arange(len(union))]
    e_c = [off[group[p_spot]] + s_local[p_spot], o_u + k_u + s_local[owner]]
    e_v = [g_val, np.ones(len(union))]
    if options.plane:
        scale = max(radius, 1.0)
        e_r += [np.arange(len(union))] * 2
        e_c += [o_u + 2 * k_u + s_local[owner], o_u + 3 * k_u + s_local[owner]]
        e_v += [(u_x - sx[owner]) / scale, (u_y - sy[owner]) / scale]
    n_unknown = int(n_col.sum())
    J = sparse.csr_matrix((np.concatenate(e_v), (np.concatenate(e_r), np.concatenate(e_c))),
                          shape=(len(union), n_unknown))
    Jt = J.T.tocsr()
    data = stack.reshape(len(stack), -1)[g_frame[u_group], u_flat].astype(np.float64)
    block_of = np.repeat(np.arange(n_g), n_col)
    if progress is not None:
        progress(0.3)
    theta, _ = _solve_blocks(Jt @ J, Jt @ data, block_of, off, n_col)
    var = np.maximum(J @ np.nan_to_num(theta), 1.0) * excess + readvar
    wgt = 1.0 / var
    if progress is not None:
        progress(0.6)
    theta, diag = _solve_blocks(Jt @ J.multiply(wgt[:, None]).tocsr(), Jt @ (data * wgt),
                                block_of, off, n_col, inverse=True)
    resid = data - J @ np.nan_to_num(theta)
    chi2 = (np.bincount(u_group, wgt * resid ** 2, n_g)
            / np.maximum(n_pix - n_col, 1))
    # too few pixels for the unknowns: no answer
    enough = n_pix >= n_col + 2
    amp = off[group] + s_local                              # each spot's amplitude's column
    sA = np.where(enough[group], theta[amp], np.nan)
    sE = np.where(enough[group], np.sqrt(np.maximum(diag[amp], 0.0)
                                         * np.maximum(chi2[group], 1.0)), np.nan)
    sB = np.where(enough[group], theta[amp + k_of[group]], np.nan)
    return sA, sE, sB


def joint_fit(stack, frame, x, y, sigma: float, options: CMEOptions, excess: float = 1.0,
              readvar: float = 0.0, progress: Optional[Callable[[float], None]] = None,
              measured=None) -> Dict[str, np.ndarray]:
    """Every row's amplitude (photons), its standard error, the background under it (photons per
    pixel), its significance and whether it shares its spot with another row (``overlap``), from
    ``stack`` (n, h, w) in photons.

    Rows of one frame whose windows (``window_sigmas`` widths around them) overlap are one group,
    fitted together: the pixels within the window of any of its positions, the model
    ``sum_k A_k G_k`` plus each position's own background ``b0 (+ b1 dx + b2 dy)`` on the pixels
    nearer to it than to any other of the group (one background for a whole group spanned a
    crowded cell), solved by least squares and again weighted by the variance of the first
    solution's model, ``model * excess + readvar`` -- ``excess`` the camera's excess noise (2
    with EM gain), ``readvar`` the read noise's variance in photons squared.

    Positions closer than one ``sigma`` are one spot, at their mean, its amplitude each one's:
    two Gaussians that close are nearly the same column, and their amplitudes came back as
    +-10^6 photons on Jonas's movies (one track's buffer on top of another's spot).  Which of
    them the light is cannot be told, and ``overlap`` says so where one of the others is a
    track's own frame (``measured`` in `INSIDE`); two buffers at one place, where pits form again
    and again, measure the same background, and that is no doubt.

    Which rows are one spot and which spots one group is found here, for all frames at once;
    each group is solved in C++ over the threads (`csrc/cme.cpp`), or in numpy where that is not
    built (`_joint_numpy`).  A group at a time in Python, 330 000 of them, was 60 % of *CME
    events*' time on a 512 x 512 movie."""
    from scipy.stats import norm
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = len(frame)
    A, err, bg = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    shared = np.zeros(n, bool)
    rows = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if not len(rows):
        return {"photons": A, "photons_err": err, "bg": bg, "p_spot": np.full(n, np.nan),
                "overlap": shared}
    radius = float(options.window_sigmas) * float(sigma)
    _, h, w = stack.shape
    f, xr, yr = frame[rows], x[rows], y[rows]
    # the spots: positions within one sigma merged
    spot = _spots(f, xr, yr, float(sigma))
    n_s = int(spot.max()) + 1
    count = np.bincount(spot, None, n_s)
    sx, sy = np.bincount(spot, xr, n_s) / count, np.bincount(spot, yr, n_s) / count
    sf = np.zeros(n_s, np.int64)
    sf[spot] = f
    own = (np.ones(len(rows)) if measured is None
           else np.isin(np.asarray(measured)[rows], INSIDE).astype(np.float64))
    others = np.bincount(spot, own, n_s)[spot] - own
    shared[rows] = (count[spot] > 1) & (others > 0)
    # the groups: the rows' windows overlapping, the spots in their rows' groups
    group_r = _groups(f, xr, yr, 2.0 * radius)
    group = np.zeros(n_s, np.int64)
    group[spot] = group_r
    _, group = np.unique(group, return_inverse=True)
    n_g = int(group.max()) + 1
    k_of = np.bincount(group, None, n_g).astype(np.int64)
    # each spot's place in its group
    s_order = np.argsort(group, kind="stable")
    s_local = np.empty(n_s, np.int64)
    s_local[s_order] = np.arange(n_s) - np.repeat(np.r_[0, np.cumsum(k_of)[:-1]], k_of)
    g_frame = np.zeros(n_g, np.int64)
    g_frame[group] = sf
    compiled = _compiled()
    if compiled is not None:
        # each group in C++, over the threads (`csrc/cme.cpp`)
        res = compiled.joint_fit(np.ascontiguousarray(stack, np.float32), sx[s_order],
                                 sy[s_order], np.r_[0, np.cumsum(k_of)], g_frame, float(sigma),
                                 radius, bool(options.plane), float(excess), float(readvar))
        sA, sE, sB = (np.empty(n_s) for _ in range(3))
        sA[s_order], sE[s_order], sB[s_order] = res
    else:
        sA, sE, sB = _joint_numpy(stack, sx, sy, group, g_frame, k_of, s_local, float(sigma),
                                  radius, options, excess, readvar, progress)
    A[rows], err[rows], bg[rows] = sA[spot], sE[spot], sB[spot]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = norm.sf(A / err)
    return {"photons": A, "photons_err": err, "bg": bg, "p_spot": p, "overlap": shared}


# ------------------------------------------------------------------ the gain over time
def refit(stack, rows: Dict[str, np.ndarray], old_rows: Dict[str, np.ndarray],
          old: Dict[str, np.ndarray], sigma: float, options: CMEOptions, excess: float = 1.0,
          readvar: float = 0.0) -> Dict[str, np.ndarray]:
    """`joint_fit` of ``rows`` where only some changed since ``old_rows`` were fitted to ``old``:
    the groups whose make-up changed (a row added, removed or moved, or its `INSIDE` changed)
    fitted again, and every other row's result taken over -- the same as fitting all.  The pass loop of
    `measure` changes a few tracks a pass; fitting every row again each pass took 46 s on a
    200 x 200 movie and was not done in 10 minutes on a 512 x 512 one."""
    from scipy.spatial import cKDTree
    radius = float(options.window_sigmas) * float(sigma)

    # a row is the same when its frame, its place (to 10^-6 px) and whether it is a track's own
    # are: one id per such key, by a sort of the keys' columns (np.unique over a structured
    # array compared them one by one, 10 s of a 30 s run)
    n_old = len(old_rows["frame"])
    cols = [np.r_[old_rows[k], rows[k]] for k in ("frame", "x", "y")]
    cols[1:] = [np.round(c * 1e6).astype(np.int64) for c in cols[1:]]
    cols.append(np.isin(np.r_[old_rows["measured"], rows["measured"]], INSIDE))
    order = np.lexsort(cols[::-1])
    step = np.zeros(len(order), bool)
    for c in cols:
        cs = c[order]
        step[1:] |= cs[1:] != cs[:-1]
    inv = np.empty(len(order), np.int64)
    inv[order] = np.cumsum(step)
    old_id, new_id = inv[:n_old], inv[n_old:]
    where_old = np.full(int(inv.max(initial=-1)) + 1, -1, np.int64)
    where_old[old_id] = np.arange(n_old)
    at = where_old[new_id]
    in_new = np.zeros(len(where_old), bool)
    in_new[new_id] = True
    gone = ~in_new[old_id]
    n = len(rows["frame"])
    out = {k: (np.full(n, np.nan) if k != "overlap" else np.zeros(n, bool)) for k in old}
    take = at >= 0
    for k in old:
        out[k][take] = np.asarray(old[k])[at[take]]
    if take.all() and not gone.any():
        return out
    # the groups `joint_fit` makes of the new rows; fitted again, whole, are those that hold a
    # new row or a row within a window's reach of one removed -- the groups whose make-up
    # changed, and nothing else, so the result is a fit of every row's
    reach = 2.0 * radius
    finite = np.isfinite(rows["x"]) & np.isfinite(rows["y"])
    group = np.full(n, -1, np.int64)
    group[finite] = _groups(rows["frame"][finite], rows["x"][finite], rows["y"][finite], reach)
    dirty = ~take
    if gone.any():
        step = float(np.nanmax(np.abs(np.r_[rows["x"], old_rows["x"]]))) * 2 + 4 * reach + 1
        tree = cKDTree(np.c_[old_rows["x"][gone] + old_rows["frame"][gone] * step,
                             old_rows["y"][gone]])
        d, _ = tree.query(np.c_[rows["x"] + rows["frame"] * step, rows["y"]][finite],
                          distance_upper_bound=reach)
        dirty[np.flatnonzero(finite)[np.isfinite(d)]] = True
    hit = np.unique(group[dirty & finite])
    sub = np.flatnonzero(finite & np.isin(group, hit))
    if len(sub):
        fitted = joint_fit(stack, rows["frame"][sub], rows["x"][sub], rows["y"][sub], sigma,
                           options, excess, readvar, measured=rows["measured"][sub])
        for k in out:
            out[k][sub] = fitted[k]
    return out


def _smooth(v: np.ndarray, width: int) -> np.ndarray:
    """A running median of ``width`` and then a running mean of as many, edges held."""
    width = int(width)
    sm = _running_median(v, width)
    if width > 1:
        pad = width // 2
        sm = np.convolve(np.pad(sm, pad, mode="edge"), np.ones(width) / width,
                         mode="valid")[:len(v)]
    return sm


def gain_curve(track, frame, photons, measured, n_frames: int, smooth_frames: int = 15,
               min_tracks: int = 5, min_detections: int = 10, iterations: int = 10
               ) -> Tuple[np.ndarray, str]:
    """``(gain per frame, how)``: the structures' brightness over the movie relative to its
    start, from the tracks detected in most of its frames.

    A model of one level per track and one gain per frame, ``log I_it = a_i + log g(t)``, fitted
    by alternating medians: each track's level the median of its ``log I - log g`` over its
    detections, the gain per frame the median of ``log I - a_i`` over the tracks seen in it,
    smoothed (`_smooth`, ``smooth_frames``) -- the persistent structures carry it over the whole
    movie, the shorter long tracks where they overlap; a track's own rise and fall averages out
    over the many tracks at different ages in a frame.  The gain is 1 over the movie's first
    tenth.  The tracks are those present in 90 % of the frames when there are ``min_tracks`` of
    them, else those in half; fewer still: no gain (all ones)."""
    track = np.asarray(track, np.int64)
    frame = np.asarray(frame, np.int64)
    v = np.asarray(photons, np.float64)
    det = (np.asarray(measured) == 0) & np.isfinite(v) & (v > 0)
    ids, n_det = np.unique(track[det], return_counts=True)
    # the structures present throughout first: a pit that grows and is gone within the movie
    # biases the gain upwards (2.9 for 1.5 on a simulation), a plaque does not
    for share, how in ((0.9, "structures present throughout"), (0.5, "long-lived structures")):
        chosen = ids[n_det >= max(min_detections, share * n_frames)]
        if len(chosen) >= min_tracks:
            break
    else:
        return np.ones(n_frames), "no gain: too few long-lived structures"
    m = det & np.isin(track, chosen)
    lv, t, f = np.log(v[m]), np.searchsorted(chosen, track[m]), frame[m]
    log_g = np.zeros(n_frames)
    by_track = np.argsort(t, kind="stable")
    track_cuts = np.flatnonzero(np.diff(t[by_track])) + 1
    by_frame = np.argsort(f, kind="stable")
    frame_cuts = np.flatnonzero(np.diff(f[by_frame])) + 1
    frames_seen = f[by_frame][np.r_[0, frame_cuts]]
    for _ in range(int(iterations)):
        r = lv - log_g[f]
        a = np.array([np.median(r[k]) for k in np.split(by_track, track_cuts)])
        r = lv - a[t]
        per = np.full(n_frames, np.nan)
        per[frames_seen] = [np.median(r[k]) for k in np.split(by_frame, frame_cuts)]
        good = np.isfinite(per)
        per = np.interp(np.arange(n_frames), np.flatnonzero(good), per[good])
        log_g = _smooth(per, smooth_frames)
        log_g -= log_g[:max(n_frames // 10, 1)].mean()
    return np.exp(log_g), f"{len(chosen)} {how}"


# ------------------------------------------------------------------ compound tracks, hotspots
def compound_tracks(track, frame, x, y, measured, distance_px: float, photons=None,
                    share: float = 0.5) -> np.ndarray:
    """The ids of the tracks that start or end on top of another track that goes on: a track's
    first detection within ``distance_px`` of another track's detection in that frame and the
    frame before (a split from it), or its last within that of one in that frame and the frame
    after (a merge into it) -- both tracks are compound.

    With ``photons`` (every row's, gaps and buffers too) a split or merge must also move light:
    the other track loses at least ``share`` of this one's brightness as it starts (it came out
    of it), or gains that much as it ends (it went into it).  Place alone made 677 of 1912 tracks
    compound on DASC's control cell at 1 s frames, where a quarter of the structures have a
    neighbour within 414 nm (cmeAnalysis: 72 of 2691) -- a pit that starts beside another is no
    split."""
    from scipy.spatial import cKDTree
    track = np.asarray(track, np.int64)
    frame = np.asarray(frame, np.int64)
    det = np.asarray(measured) == 0
    t, f = track[det], frame[det]
    xy = np.c_[np.asarray(x)[det], np.asarray(y)[det]]
    if not len(t):
        return np.zeros(0, np.int64)
    present = set(zip(t.tolist(), f.tolist()))
    level = None
    if photons is not None:
        level = dict(zip(zip(track.tolist(), frame.tolist()), np.asarray(photons, np.float64).tolist()))
    trees = {}
    by_frame = {}
    for k in np.unique(f):
        rows = np.flatnonzero(f == k)
        by_frame[k] = rows
        trees[k] = cKDTree(xy[rows])
    order = np.lexsort((f, t))
    ids, first = np.unique(t[order], return_index=True)
    last = np.r_[first[1:], len(order)] - 1
    out = set()
    for tid, a, e in zip(ids, order[first], order[last]):
        for row, other_frame in ((a, f[a] - 1), (e, f[e] + 1)):
            k = f[row]
            for j in trees[k].query_ball_point(xy[row], distance_px):
                other = int(t[by_frame[k][j]])
                if other == tid or (other, int(other_frame)) not in present:
                    continue
                if level is not None:
                    # a split: the other was brighter the frame before; a merge: brighter after
                    moved = level.get((other, int(other_frame)), np.nan) - level.get((other, int(k)), np.nan)
                    if not moved >= share * level.get((int(tid), int(k)), np.nan):
                        continue
                out.update((int(tid), other))
    return np.array(sorted(out), np.int64)


def _quiet_run(sig: np.ndarray, quiet: int) -> bool:
    """Whether ``sig`` has ``quiet`` frames in a row that are not significant: at background."""
    q = 0
    for s in sig:
        q = 0 if s else q + 1
        if q >= quiet:
            return True
    return False


def _run(sig: np.ndarray, stop: np.ndarray, quiet: int) -> Tuple[int, bool]:
    """Walking outward over a track's frames beside it (``sig``, nearest first): how many are
    its own -- through the last significant frame before ``quiet`` frames in a row that are not,
    or one that ``stop``s it -- and whether the walk ran off the end without either."""
    last, q = -1, 0
    for i in range(len(sig)):
        if stop[i]:
            return last + 1, False
        if sig[i]:
            last, q = i, 0
        else:
            q += 1
            if q >= quiet:
                return last + 1, False
    return last + 1, True


def extensions(rows: Dict[str, np.ndarray], significant: np.ndarray,
               known: Optional[Dict[int, Tuple[int, int]]] = None,
               overlap: Optional[np.ndarray] = None, quiet: int = 2,
               open_ends: Optional[set] = None, n_frames: Optional[int] = None
               ) -> Dict[int, Tuple[int, int]]:
    """Per track, how many frames before its first detection and after its last are its own: the
    significant frames next to it -- the pit's dim start, before the peak finder sees it, and its
    last frames -- up to ``quiet`` frames in a row at background (one dim frame between
    significant ones is kept: a track's ends are the result, and a dim frame lost there shortens
    the lifetime, Jonas 2026-12-20).  Added to ``known`` (the extensions so far); a track that
    grew is to be measured again, its buffers moved out.  cmeAnalysis calls such a track invalid
    instead (its buffer not at background); extending it keeps it and its lifetime counts the
    frames the light was there.  A frame whose spot is shared with another track (``overlap``)
    ends the run: that light may be the other's.

    ``open_ends``, a set, gets ``(track, side)`` (side 0 before, 1 after) of every run that went
    to the end of the frames measured beside the track without ending -- the track goes on
    further than its buffer shows, and `measure` looks further -- unless that end is the movie's
    (``n_frames``)."""
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    sig = np.asarray(significant, bool)
    stop = (np.asarray(overlap, bool) if overlap is not None else np.zeros(len(t), bool))
    out = dict(known or {})
    order = np.lexsort((f, t))
    ids, start = np.unique(t[order], return_index=True)
    ends = np.r_[start[1:], len(order)]
    last_frame = None if n_frames is None else int(n_frames) - 1
    for tid, a, e in zip(ids, start, ends):
        r = order[a:e]
        mm = m[r]
        before = r[mm == 2][::-1]                      # nearest the track first
        after = r[mm == 3]
        nb, open_b = _run(sig[before], stop[before], quiet)
        na, open_a = _run(sig[after], stop[after], quiet)
        if open_ends is not None:
            if open_b and len(before) and f[before[-1]] > 0:
                open_ends.add((int(tid), 0))
            if open_a and len(after) and (last_frame is None or f[after[-1]] < last_frame):
                open_ends.add((int(tid), 1))
        if nb or na:
            b0, a0 = out.get(int(tid), (0, 0))
            out[int(tid)] = (b0 + nb, a0 + na)
    return out


def joins(rows: Dict[str, np.ndarray], significant: np.ndarray, distance_px: float,
          max_gap: int, overlap: int = 5, quiet: int = 2) -> Dict[int, int]:
    """Tracks that are one structure seen in pieces: a track ``b`` that starts within
    ``distance_px`` of where a track ``a`` ended, at most ``max_gap`` frames after it, with ``a``'s
    rows in every frame between significant, but for fewer than ``quiet`` in a row -- the light
    never went to background, the peak finder only missed it for longer than the linker's
    memory.  ``a``'s rows past its last
    detection are its buffer and its extension, so a gap longer than the buffer is bridged once
    ``a`` has been extended into it: on Jonas's third movie a bright pit was missed by the peak
    finder for 6 frames and more again and again, cut into pieces each "not at background".
    Pieces that overlap by up to ``overlap`` frames -- ``b`` found while ``a`` still was, a
    second peak on the same pit -- are joined too, ``b`` going on after ``a``.  ``b`` must be
    significant at its own first detection: a piece the peak finder found in noise near a
    structure, joined, moved the track's end to where there was no light, and the structure's
    last 120 frames were lost (Jonas's 10 % movie).  ``{b: a}``, each ``a`` taking at
    most one ``b`` (the nearest in time) and each ``b`` joining one ``a``.  A second gap closing,
    decided by the signal rather than by the detections."""
    from scipy.spatial import cKDTree
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    x, y = rows["x"], rows["y"]
    sig = np.asarray(significant, bool)
    det = m == 0
    order = np.lexsort((f, t))
    ids, start = np.unique(t[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    first_f, last_f = {}, {}
    first_xy, last_xy = [], []
    after_sig = {}
    real = {}
    for tid, a, e in zip(ids, start, stop):
        r = order[a:e]
        d = r[det[r]]
        if not len(d):
            continue
        real[int(tid)] = bool(sig[d[0]])
        first_f[int(tid)], last_f[int(tid)] = int(f[d[0]]), int(f[d[-1]])
        first_xy.append((int(tid), x[d[0]], y[d[0]]))
        last_xy.append((int(tid), x[d[-1]], y[d[-1]]))
        later = r[f[r] > f[d[-1]]]
        after_sig[int(tid)] = dict(zip(f[later].tolist(), sig[later].tolist()))
    if not first_xy:
        return {}
    starts = np.array([[a, b] for _, a, b in first_xy])
    start_ids = np.array([k for k, _, _ in first_xy])
    tree = cKDTree(starts)
    pairs = []
    for tid, lx, ly in last_xy:
        end = last_f[tid]
        for j in tree.query_ball_point([lx, ly], distance_px):
            b = int(start_ids[j])
            gap = first_f[b] - end - 1
            if b == tid or gap > max_gap or not real[b]:
                continue
            if gap < 1:
                # pieces that overlap by a few frames: b starts while a is still detected there
                # and goes on after it
                if (gap < -overlap or first_f[b] <= first_f[tid] or last_f[b] <= end):
                    continue
                pairs.append((gap, tid, b))
                continue
            seen = after_sig[tid]
            between = [seen.get(k) for k in range(end + 1, first_f[b])]
            if None not in between and not _quiet_run(np.array(between, bool), quiet):
                pairs.append((gap, tid, b))
    out: Dict[int, int] = {}
    used_a = set()
    for gap, a, b in sorted(pairs):
        if a in used_a or b in out:
            continue
        out[b] = a
        used_a.add(a)
    return out


def duplicates(rows: Dict[str, np.ndarray], distance_px: float, share: float = 0.5
               ) -> Dict[int, int]:
    """Tracks that are one structure seen twice: two tracks whose own rows (`INSIDE`) lie within
    ``distance_px`` of each other in at least ``share`` of the shorter one's own frames -- a wide
    or bright structure found as two peaks, or two pieces of one that overlap by a few frames.
    ``{b: a}`` with ``a`` the longer, chains resolved to one.  Joined, the frames both detect keep
    one detection (`track_rows`).  On Jonas's third movie a third of the complete tracks were
    "not at background" because their buffers were another track's own frames at the same place."""
    from scipy.spatial import cKDTree
    own = np.isin(rows["measured"], INSIDE)
    t, f = rows["track"][own], rows["frame"][own]
    if not len(t):
        return {}
    big = 1e6                         # frames apart, never neighbours
    tree = cKDTree(np.c_[rows["x"][own] + f * big, rows["y"][own]])
    pairs = tree.query_pairs(distance_px, output_type="ndarray")
    if not len(pairs):
        return {}
    a, b = t[pairs[:, 0]], t[pairs[:, 1]]
    keep = a != b
    a, b = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
    if not len(a):
        return {}
    ids, n_own = np.unique(t, return_counts=True)
    size = dict(zip(ids.tolist(), n_own.tolist()))
    key, shared = np.unique(np.c_[a, b], axis=0, return_counts=True)
    parent: Dict[int, int] = {}

    def root(k):
        while k in parent:
            k = parent[k]
        return k
    for (i, j), n in sorted(zip(map(tuple, key.tolist()), shared.tolist()),
                            key=lambda q: -q[1]):
        if n < share * min(size[i], size[j]):
            continue
        ri, rj = root(i), root(j)
        if ri == rj:
            continue
        big_, small = (ri, rj) if size[ri] >= size[rj] else (rj, ri)
        parent[small] = big_
        size[big_] += size[small]
    return {k: root(k) for k in parent}


def hotspot_splits(rows: Dict[str, np.ndarray], significant: np.ndarray,
                   min_frames: int) -> Dict[int, list]:
    """Where a track is two events at one place: per track, the gaps (rows ``measured`` 1) whose
    every frame is at background (not ``significant``) with at least ``min_frames`` detections on
    either side -- the frames to cut at, ``{track: [first frame after the gap, ...]}``."""
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    sig = np.asarray(significant, bool)
    out: Dict[int, list] = {}
    order = np.lexsort((f, t))
    ids, start = np.unique(t[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    for tid, a, e in zip(ids, start, stop):
        r = order[a:e]
        mm, ss, ff = m[r], sig[r], f[r]
        gap = mm == 1
        if not gap.any():
            continue
        det_cum = np.cumsum(mm == 0)
        n_det = det_cum[-1]
        k = 0
        while k < len(r):
            if gap[k]:
                j = k
                while j + 1 < len(r) and gap[j + 1]:
                    j += 1
                before = det_cum[k]
                after = n_det - det_cum[j]
                if not ss[k:j + 1].any() and before >= min_frames and after >= min_frames:
                    out.setdefault(int(tid), []).append(int(ff[j] + 1))
                k = j + 1
            else:
                k += 1
    return out


def split_tracks(track, frame, cuts: Dict[int, list]) -> np.ndarray:
    """Detections' track ids with each track in ``cuts`` cut at its frames: the part from a cut
    on takes a new id above every existing one."""
    track = np.asarray(track, np.int64).copy()
    frame = np.asarray(frame, np.int64)
    nxt = int(track.max(initial=0)) + 1
    for tid, at in cuts.items():
        for c in sorted(at, reverse=True):
            m = (track == tid) & (frame >= c)
            if m.any():
                track[m] = nxt
                nxt += 1
    return track


# ------------------------------------------------------------------ per track
def visibility(first, last, n_frames: int, buffer_frames: int) -> np.ndarray:
    """`VISIBILITY` per track: persistent if seen in the first and the last frame; complete if its
    buffers lie inside the movie (first >= buffer, last <= n - 1 - buffer); cut otherwise."""
    first, last = np.asarray(first, np.int64), np.asarray(last, np.int64)
    out = np.ones(len(first), np.int8)
    out[(first >= buffer_frames) & (last <= n_frames - 1 - buffer_frames)] = 0
    out[(first == 0) & (last == n_frames - 1)] = 2
    return out


def _clean(sig: np.ndarray) -> bool:
    """Whether a buffer has two consecutive frames at background."""
    quiet = ~sig
    return bool(len(quiet) >= 2 and np.any(quiet[1:] & quiet[:-1]))


def track_values(rows: Dict[str, np.ndarray], fitted: Dict[str, np.ndarray], n_frames: int,
                 options: CMEOptions, frame_time_s: float, first_seconds: float = 10.0,
                 sigma_fit=None, sigma_psf: float = 1.3, compound=()) -> Tuple[np.ndarray, Dict]:
    """``(ids, values)`` of the region table, one row per track: its first and last detected
    frame, lifetime (s, first to last detection inclusive), detections, gap share, maximum
    photons (over the track, and over its first ``first_seconds``), mean position (px),
    `VISIBILITY`, whether its buffers are clean (two consecutive frames at background before and
    after, no buffer frame brighter than the track's maximum, none sharing its spot with another
    track's own frame), compound, and extended (its
    detections' median fitted width over 1.5 times the PSF's)."""
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    v = np.asarray(fitted["photons"], np.float64)
    sig = np.asarray(fitted["p_spot"], np.float64) < options.alpha
    shared = (np.asarray(fitted["overlap"], bool) if "overlap" in fitted
              else np.zeros(len(t), bool))
    sfit = np.full(len(t), np.nan) if sigma_fit is None else np.asarray(sigma_fit, np.float64)
    order = np.lexsort((f, t))
    ids, start = np.unique(t[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    n_first = max(int(np.ceil(first_seconds / max(frame_time_s, 1e-9))), 1)
    compound = set(int(c) for c in compound)
    keys = ("frame_first", "frame_last", "lifetime_s", "n_detected", "gap_share", "photons_max",
            "photons_max_first", "x_px", "y_px", "visibility", "clean_start", "clean_end",
            "compound", "extended", "significant_share")
    out = {k: np.full(len(ids), np.nan) for k in keys}
    for i, (tid, a, e) in enumerate(zip(ids, start, stop)):
        r = order[a:e]
        mm, ff = m[r], f[r]
        inside = np.isin(mm, INSIDE)
        det = mm == 0
        lo, hi = ff[inside].min(), ff[inside].max()
        vin = v[r][inside]
        out["frame_first"][i], out["frame_last"][i] = lo, hi
        out["lifetime_s"][i] = (hi - lo + 1) * frame_time_s
        out["n_detected"][i] = det.sum()
        out["gap_share"][i] = np.sum(mm == 1) / inside.sum()
        out["photons_max"][i] = np.nanmax(vin) if np.isfinite(vin).any() else np.nan
        early = vin[:n_first]
        out["photons_max_first"][i] = np.nanmax(early) if np.isfinite(early).any() else np.nan
        out["x_px"][i] = np.mean(rows["x"][r][det])
        out["y_px"][i] = np.mean(rows["y"][r][det])
        before, after = mm == 2, mm == 3
        top = out["photons_max"][i]
        out["clean_start"][i] = float(_clean(sig[r][before]) and not np.any(v[r][before] > top)
                                      and not np.any(shared[r][before]))
        out["clean_end"][i] = float(_clean(sig[r][after]) and not np.any(v[r][after] > top)
                                    and not np.any(shared[r][after]))
        out["compound"][i] = float(int(tid) in compound)
        sd = sfit[r][det]
        out["extended"][i] = float(np.isfinite(sd).any() and np.nanmedian(sd) > 1.5 * sigma_psf)
        out["significant_share"][i] = np.mean(sig[r][inside])
    out["visibility"] = visibility(out["frame_first"], out["frame_last"], n_frames,
                                   options.buffer_frames).astype(np.float64)
    return ids, out


# ------------------------------------------------------------------ the whole measurement
def _joined(track: np.ndarray, joined: Dict[int, int]) -> np.ndarray:
    """``track`` with each id of ``joined`` (``{b: a}``) replaced by its ``a``, chains (c joins
    b, b joins a) resolved to the first."""
    def root(k):
        while k in joined:
            k = joined[k]
        return k
    keys = np.fromiter(joined.keys(), np.int64, len(joined))
    roots = np.array([root(int(k)) for k in keys], np.int64)
    order = np.argsort(keys)
    keys, roots = keys[order], roots[order]
    at = np.clip(np.searchsorted(keys, track), 0, len(keys) - 1)
    hit = (keys[at] == track) & (track >= 0)
    return np.where(hit, roots[at], track)


def measure(stack, frame, x_px, y_px, options: CMEOptions, pixel_nm: float, frame_time_s: float,
            sigma_fit=None, photons_fit=None, excess: float = 1.0, readvar: float = 0.0,
            report: Callable[[str], None] = lambda text: None) -> dict:
    """From the detections (``frame``, ``x_px``, ``y_px`` in the frames' pixels, and the fit's
    width ``sigma_fit`` in pixels and ``photons_fit``) and the movie ``stack`` (n, h, w, photons):
    link, the rows of every track, the joint fit, hotspots split (and measured again), the tracks
    extended into the significant frames beside them (and measured again), the
    gain, compound tracks and the values per track.

    Returns ``rows`` (`track_rows`' plus the fit's ``photons``, ``photons_raw``, ``photons_err``,
    ``bg``, ``p_spot``), ``ids`` and ``values`` (`track_values`), ``gain`` (per frame), ``said``
    (how the gain was found), ``sigma`` (the width used), ``hotspots`` (tracks split)."""
    n_frames = stack.shape[0]
    if _compiled() is not None:
        # the compiled fit reads float32 (`to_photons`' own); once here, not in each of its calls
        stack = np.ascontiguousarray(stack, np.float32)
    frame = np.asarray(frame, np.int64)
    report("linking")
    track = link(frame, x_px, y_px, options, pixel_nm)
    sigma = (float(options.sigma_px) if options.sigma_px
             else psf_sigma(sigma_fit if sigma_fit is not None else np.full(len(frame), np.nan),
                            photons_fit if photons_fit is not None else np.ones(len(frame)), track))
    report("measuring every track in every frame")
    rows = track_rows(track, frame, x_px, y_px, n_frames, options)
    fitted = joint_fit(stack, rows["frame"], rows["x"], rows["y"], sigma, options, excess, readvar,
                       measured=rows["measured"])
    n_split = 0
    if options.hotspots and len(rows["track"]):
        cuts = hotspot_splits(rows, fitted["p_spot"] < options.alpha, options.hotspot_min_frames)
        if cuts:
            n_split = len(cuts)
            report(f"{n_split} tracks split at gaps at background; measuring again")
            track = split_tracks(track, frame, cuts)
            rows = track_rows(track, frame, x_px, y_px, n_frames, options)
            fitted = joint_fit(stack, rows["frame"], rows["x"], rows["y"], sigma, options, excess,
                               readvar, measured=rows["measured"])
    n_extended = n_joined = 0
    if options.extend and len(rows["track"]):
        ext: Dict[int, Tuple[int, int]] = {}
        # per track, how far beyond its extension it is measured where that is more than the
        # buffer: a side whose run went to the end of what was measured without falling to
        # background is measured four times as far in the next pass (5, 20, 80, 320 frames),
        # and the run read off there.  Walking it a buffer a pass, the dim structures the peak
        # finder misses for most of a movie (Jonas's 10 % movie: tracks of 2-4 detections and
        # 150-290 frames) were still growing when the passes ran out, their ends cut wherever
        # that fell; measured to the movie's edge at once, most runs, which end a few frames
        # on, cost 150 000 rows for nothing
        probe: Dict[int, Tuple[int, int]] = {}
        b = int(options.buffer_frames)
        quiet = int(options.quiet_frames)
        settled = False
        for _ in range(int(options.extend_passes)):
            # a pass: join the pieces of one structure, then extend every track into the frames
            # where it is significant; until nothing changes
            sig = fitted["p_spot"] < options.alpha
            joined = duplicates(rows, sigma) or joins(rows, sig, options.max_jump_nm / pixel_nm,
                                                      n_frames, quiet=quiet)
            if joined:
                n_joined += len(joined)
                track = _joined(track, joined)
                # the joined tracks' ends are new: look again there, and only there
                touched = set(joined) | set(joined.values())
                ext = {k: v for k, v in ext.items() if k not in touched}
                probe = {k: v for k, v in probe.items() if k not in touched}
                new = track_rows(track, frame, x_px, y_px, n_frames, options, ext, probe)
                fitted = refit(stack, new, rows, fitted, sigma, options, excess, readvar)
                rows = new
                sig = fitted["p_spot"] < options.alpha
            open_ends: set = set()
            grown = extensions(rows, sig, ext, fitted["overlap"], quiet=quiet,
                               open_ends=open_ends, n_frames=n_frames)
            wide: Dict[int, Tuple[int, int]] = {}
            for tid, side in open_ends:
                now = probe.get(tid, (b, b))[side]
                before, after = wide.get(tid, (b, b))
                further = min(max(4 * now, 4 * b, 4), n_frames)
                wide[tid] = (further, after) if side == 0 else (before, further)
            if grown == ext and wide == probe and not joined:
                settled = True
                break
            ext, probe = grown, wide
            new = track_rows(track, frame, x_px, y_px, n_frames, options, ext, probe)
            fitted = refit(stack, new, rows, fitted, sigma, options, excess, readvar)
            rows = new
        if probe:
            # the passes ran out while some tracks were measured far beyond them: their
            # buffers back to ``buffer_frames``, what the categories read
            new = track_rows(track, frame, x_px, y_px, n_frames, options, ext)
            fitted = refit(stack, new, rows, fitted, sigma, options, excess, readvar)
            rows = new
        if not settled:
            report(f"joining and extending stopped after {options.extend_passes} passes with "
                   "tracks still changing")
        n_extended = len(ext)
        if n_joined:
            report(f"{n_joined} tracks joined to another through frames where they are significant")
        if n_extended:
            report(f"{n_extended} tracks extended into frames where they are significant")
    raw = fitted["photons"]
    # the brightness from the detection fit's photons, its width free: the structures present
    # throughout are often plaques, wider than the PSF, which the joint fit's fixed width measures
    # in part, the rest taken by its background plane (1.19 for 1.5 on a simulation)
    level = raw
    if photons_fit is not None:
        det = rows["detection"]
        level = np.full(len(det), np.nan)
        level[det >= 0] = np.asarray(photons_fit, np.float64)[det[det >= 0]]
    gain, said = gain_curve(rows["track"], rows["frame"], level, rows["measured"], n_frames,
                            options.gain_smooth_frames)
    # measured always, divided out on request: a rise may be the structures' own -- pits stalled
    # by the light (Jonas: the rise grows with the 638 nm dose) gather clathrin -- and then it is
    # the result, not an artefact; a fall may be bleaching
    g = gain[rows["frame"]] if options.gain else np.ones(len(rows["frame"]))
    fitted = {**fitted, "photons_raw": raw, "photons": raw / g, "photons_err": fitted["photons_err"] / g}
    compound = compound_tracks(rows["track"], rows["frame"], rows["x"], rows["y"], rows["measured"],
                               options.compound_nm / pixel_nm, photons=fitted["photons"])
    det = rows["detection"]
    sfit = np.full(len(det), np.nan)
    if sigma_fit is not None:
        has = det >= 0
        sfit[has] = np.asarray(sigma_fit, np.float64)[det[has]]
    ids, values = track_values(rows, fitted, n_frames, options, frame_time_s, sigma_fit=sfit,
                               sigma_psf=sigma, compound=compound)
    return {"rows": {**rows, **fitted}, "ids": ids, "values": values, "gain": gain, "said": said,
            "sigma": sigma, "hotspots": n_split, "n_compound": len(compound),
            "n_extended": n_extended, "n_joined": n_joined}


def cell_mask(x_px, y_px, shape, pixel_nm: float, radius_nm: float = 1000.0,
              fraction: float = 0.1) -> np.ndarray:
    """The cell: where the structures appear, from their positions over the movie.

    The detections are counted per pixel and smoothed over ``radius_nm``; the cell is where that
    density is above ``fraction`` of its 95th percentile, holes filled.  The brightness was used
    before (the time median above the middle of its range, `track_summary.cell_mask`) and failed
    both ways: on a crop that lies wholly inside the cell it kept a quarter of it, the bright
    patches of membrane only (densities four times too high on DASC's control cell), and on
    Jonas's movies its edge followed the pits.  Where structures appear needs no camera offset,
    and a field without an edge -- a crop inside the cell -- comes out whole."""
    from scipy.ndimage import binary_fill_holes, gaussian_filter
    h, w = shape
    ix = np.clip(np.round(np.asarray(x_px, np.float64)).astype(np.int64), 0, w - 1)
    iy = np.clip(np.round(np.asarray(y_px, np.float64)).astype(np.int64), 0, h - 1)
    if not len(ix):
        return np.ones(shape, bool)
    count = np.bincount(iy * w + ix, minlength=h * w).reshape(h, w).astype(np.float64)
    density = gaussian_filter(count, radius_nm / pixel_nm)
    return binary_fill_holes(density > fraction * np.percentile(density, 95.0))


# ------------------------------------------------------------------ the analysis' maths
def ccp_threshold(first_maxima, percentile: float = 95.0) -> Tuple[float, float, float]:
    """``(threshold, mode, sigma)``: the tracks' maxima over their first frames, their
    distribution's mode (a kernel density estimate's peak) and the spread of its left side
    (the values below the mode, mirrored: a Gaussian fitted to the left side), the threshold the
    ``percentile`` of that Gaussian.  Pits that go on to mature grow past it; the abortive
    structures, the bulk at the mode, stay below (Aguet et al. 2013)."""
    from scipy.stats import gaussian_kde, norm
    v = np.asarray(first_maxima, np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    if len(v) < 10:
        return float("nan"), float("nan"), float("nan")
    lv = np.log(v)                                   # the maxima are skewed: the mode in log
    grid = np.linspace(lv.min(), lv.max(), 512)
    mode = float(np.exp(grid[np.argmax(gaussian_kde(lv)(grid))]))
    left = v[v <= mode]
    sigma = float(np.sqrt(np.mean((left - mode) ** 2))) if len(left) > 2 else float(np.std(v))
    return float(mode + norm.ppf(percentile / 100.0) * sigma), mode, sigma


def lifetime_weights(lifetime_frames, n_frames: int, buffer_frames: int) -> np.ndarray:
    """Each complete track's weight for the lifetime distribution: a track of L frames, with its
    buffers, fits into a movie of N frames in ``N - 2b - L + 1`` places, so long tracks are seen
    complete less often; weighting by ``(N - 2b) / (N - 2b - L + 1)`` corrects that (Aguet et
    al. 2013's ``N / (N - L + 1)``, with the buffers counted)."""
    span = n_frames - 2 * buffer_frames
    L = np.asarray(lifetime_frames, np.float64)
    with np.errstate(divide="ignore"):
        w = span / (span - L + 1.0)
    return np.where(span - L + 1.0 > 0, w, np.nan)


def cohorts(rows: Dict[str, np.ndarray], ids, lifetime_s, bounds_s, frame_time_s: float,
            buffer_frames: int, value: str = "photons") -> list:
    """Per lifetime cohort ``[a, b)`` of ``bounds_s``: the traces of the tracks ``ids`` whose
    lifetime falls in it, each with its buffers, resampled to the cohort's mean lifetime (in
    frames) plus the buffers and averaged -- ``[{"bounds", "n", "t_s", "mean", "sem"}]``, ``t_s``
    from the first detection.  A trace is stretched, never aligned at one end: that is what makes
    traces of different lifetimes averageable (Aguet et al. 2013)."""
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    v = np.asarray(rows[value], np.float64)
    order = np.lexsort((f, t))
    tids, start = np.unique(t[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    where = {int(k): (a, e) for k, a, e in zip(tids, start, stop)}
    life = dict(zip(np.asarray(ids, np.int64).tolist(), np.asarray(lifetime_s, np.float64)))
    b = int(buffer_frames)
    out = []
    for lo, hi in zip(bounds_s[:-1], bounds_s[1:]):
        chosen = [k for k, L in life.items() if lo <= L < hi and k in where]
        if not chosen:
            out.append({"bounds": (lo, hi), "n": 0, "t_s": np.zeros(0), "mean": np.zeros(0),
                        "sem": np.zeros(0)})
            continue
        mean_frames = max(int(round(np.mean([life[k] for k in chosen]) / frame_time_s)), 2)
        traces = []
        for k in chosen:
            a, e = where[k]
            r = order[a:e]
            mm, vv = m[r], v[r]
            inside = np.isin(mm, INSIDE)
            core = vv[inside]
            pre = vv[mm == 2][-b:] if b else np.zeros(0)
            post = vv[mm == 3][:b] if b else np.zeros(0)
            if len(pre) < b or len(post) < b or len(core) < 2:
                continue
            stretched = np.interp(np.linspace(0, len(core) - 1, mean_frames), np.arange(len(core)), core)
            traces.append(np.r_[pre, stretched, post])
        if not traces:
            out.append({"bounds": (lo, hi), "n": 0, "t_s": np.zeros(0), "mean": np.zeros(0),
                        "sem": np.zeros(0)})
            continue
        tr = np.array(traces)
        tt = np.r_[np.arange(-b, 0), np.linspace(0, mean_frames - 1, mean_frames),
                   mean_frames - 1 + np.arange(1, b + 1)] * frame_time_s
        out.append({"bounds": (lo, hi), "n": len(tr), "t_s": tt, "mean": np.nanmean(tr, 0),
                    "sem": np.nanstd(tr, 0) / np.sqrt(len(tr))})
    return out


#: a track's category for the lifetimes, in order of precedence: only *valid* tracks -- complete,
#: single, at background before and after, few gaps -- have a lifetime one can trust
CATEGORIES = {0: "valid", 1: "not at background", 2: "gaps", 3: "compound", 4: "cut",
              5: "persistent", 6: "short"}
#: a valid track's class
CLASSES = {0: "none", 1: "CCP", 2: "abortive", 3: "visitor"}
#: what a track is, for the ROI manager's keyword: a valid track's class, or a plaque -- a
#: persistent track, there from the movie's start to its end, a flat lattice rather than a pit
STRUCTURES = {0: "none", 1: "CCP", 2: "abortive", 3: "visitor", 4: "plaque"}


def structures(cls: np.ndarray, category: np.ndarray) -> np.ndarray:
    """`STRUCTURES` per track from its class and category: the class where it has one, a plaque
    where it is persistent, else none."""
    cls, category = np.asarray(cls), np.asarray(category)
    out = np.where((cls >= 1) & (cls <= 3), cls, 0).astype(np.int8)
    out[(out == 0) & (category == 5)] = 4
    return out


def categories(values: Dict[str, np.ndarray], frame_time_s: float, min_frames: int = 3,
               max_gap_share: float = 0.5) -> np.ndarray:
    """`CATEGORIES` per track from `track_values`' values: persistent, cut (by the movie's start
    or end), compound (a merge or a split), more than ``max_gap_share`` of its frames gaps, not
    at background before or after, shorter than ``min_frames``, else valid -- cmeAnalysis'
    categories (Aguet et al. 2013), compound ones one category here."""
    n = len(values["lifetime_s"])
    out = np.zeros(n, np.int8)
    frames = np.rint(values["lifetime_s"] / max(frame_time_s, 1e-9))
    clean = (values["clean_start"] > 0) & (values["clean_end"] > 0)
    for code, bad in ((6, frames < min_frames), (1, ~clean), (2, values["gap_share"] > max_gap_share),
                      (3, values["compound"] > 0), (4, values["visibility"] == 1),
                      (5, values["visibility"] == 2)):
        out[bad] = code
    return out


def visitors(values: Dict[str, np.ndarray], first_brightness, valid, frame_time_s: float,
             max_lifetime_s: float = 30.0, percentile: float = 95.0) -> np.ndarray:
    """Which valid tracks are *visitors*: coats that come into the evanescent field already
    bright and leave again -- shorter than ``max_lifetime_s`` and, in their first three frames,
    brighter than the ``percentile`` of the long-lived tracks' first three frames (Aguet et al.
    2013).  A pit starts dim; an endosome passing by does not.  ``first_brightness`` is each
    track's maximum over its first three frames."""
    life = values["lifetime_s"]
    long_ = valid & (life >= max_lifetime_s)
    fb = np.asarray(first_brightness, np.float64)
    if long_.sum() < 5:
        return np.zeros(len(life), bool)
    limit = np.nanpercentile(fb[long_], percentile)
    return valid & (life < max_lifetime_s) & (fb > limit)


def lifetime_mixture(lifetime_s, weights, low: float, high: float) -> Dict[str, float]:
    """The lifetimes as a mixture of a short-lived, exponential population (abortive) and a
    Weibull-distributed one (productive), each truncated to the window ``[low, high]`` that
    lifetimes can be measured in, fitted by weighted maximum likelihood.  Loerke et al. (2009)
    fitted a Rayleigh to the productive pits; on a real movie (Jonas's fourth) the pits' long tail
    -- lifetimes to the movie's end -- went to the exponential then, the Rayleigh taking the
    abortive peak.  A Weibull of shape ``k`` (2: the Rayleigh) holds both the rise and the tail.
    ``{"abortive_share", "abortive_mean_s", "productive_mode_s", "productive_shape", "n"}``."""
    from scipy.optimize import minimize
    t = np.asarray(lifetime_s, np.float64)
    w = np.asarray(weights, np.float64)
    ok = np.isfinite(t) & np.isfinite(w) & (t >= low) & (t <= high)
    t, w = t[ok], w[ok]
    nan = {"abortive_share": np.nan, "abortive_mean_s": np.nan, "productive_mode_s": np.nan,
           "productive_shape": np.nan, "n": int(len(t))}
    if len(t) < 20:
        return nan

    def exp_pdf(x, m):
        z = np.exp(-low / m) - np.exp(-high / m)
        return np.exp(-x / m) / m / max(z, 1e-300)

    def weibull_pdf(x, lam, k):
        z = np.exp(-(low / lam) ** k) - np.exp(-(high / lam) ** k)
        return k / lam * (x / lam) ** (k - 1) * np.exp(-(x / lam) ** k) / max(z, 1e-300)

    def unpack(p):
        # the Weibull's mode beyond the exponential's mean by construction: left free, the two
        # swapped on the fourth movie, the Weibull on the abortive peak, the exponential the tail
        a, m, k = 1 / (1 + np.exp(-p[0])), np.exp(p[1]), 1 + np.exp(p[3])
        mode = m * (1 + np.exp(p[2]))
        return a, m, mode / ((k - 1) / k) ** (1 / k), k

    def nll(p):
        a, m, lam, k = unpack(p)
        f = a * exp_pdf(t, m) + (1 - a) * weibull_pdf(t, lam, k)
        return -np.sum(w * np.log(np.maximum(f, 1e-300)))
    q25, q75 = np.percentile(t, [25, 75])
    best = None
    for k0 in (0.5, 1.5):                     # the Weibull's shape 1.6 and 3.1 to start
        m0 = max(q25 - low, 0.5 * low, 1e-3)
        start = [0.0, np.log(m0), np.log(max(q75 / m0 - 1, 0.1)), k0]
        fit = minimize(nll, start, method="Nelder-Mead",
                       options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-9})
        if best is None or fit.fun < best.fun:
            best = fit
    a, m, lam, k = unpack(best.x)
    mode = lam * ((k - 1) / k) ** (1 / k)
    return {"abortive_share": float(a), "abortive_mean_s": float(m),
            "productive_mode_s": float(mode), "productive_shape": float(k), "n": int(len(t))}
