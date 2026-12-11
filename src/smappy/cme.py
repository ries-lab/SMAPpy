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
    extend_passes: int = 30          # passes of joining and extending, each a buffer further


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
    sw = np.array([np.median(s[ok][k]) for k in np.split(order, cuts)])
    pw = np.array([np.median(ph[ok][k]) for k in np.split(order, cuts)])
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


def _running_median(v: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(v) < 3:
        return v.copy()
    # the window shortened at the ends, as a loop over v[k-h:k+h+1] would: NaN padding, nanmedian
    h = width // 2
    padded = np.concatenate([np.full(h, np.nan), np.asarray(v, np.float64), np.full(h, np.nan)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * h + 1)
    return np.nanmedian(windows, axis=1).astype(v.dtype, copy=False)


def track_rows(track, frame, x_px, y_px, n_frames: int, options: CMEOptions,
               extended: Optional[Dict[int, Tuple[int, int]]] = None) -> Dict[str, np.ndarray]:
    """One row per track and frame from ``buffer_frames`` before its first detection to as many
    after its last, clipped to the movie: ``track``, ``frame``, ``x``, ``y`` (px) and
    ``measured`` (`MEASURED`), and ``detection`` (the row of the input, -1 where none).
    ``extended``: per track, the frames before its first detection and after its last that are
    its own (`extensions`); its buffers lie beyond them.

    A track's positions are its detections' smoothed by a running median of ``smooth_frames``;
    in a gap they are interpolated, in a buffer or an extension the first or last."""
    track = np.asarray(track, np.int64)
    frame = np.asarray(frame, np.int64)
    x_px, y_px = np.asarray(x_px, np.float64), np.asarray(y_px, np.float64)
    keep = track >= 0
    idx = np.flatnonzero(keep)
    order = idx[np.lexsort((frame[idx], track[idx]))]
    ids, start = np.unique(track[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    b = int(options.buffer_frames)
    out = {k: [] for k in ("track", "frame", "x", "y", "measured", "detection")}
    for t, a, e in zip(ids, start, stop):
        rows = order[a:e]
        f = frame[rows]
        # a frame twice in one track cannot happen with the linkers; keep the first if it does
        f, first = np.unique(f, return_index=True)
        rows = rows[first]
        xs = _running_median(x_px[rows], options.smooth_frames)
        ys = _running_median(y_px[rows], options.smooth_frames)
        lo, hi = int(f[0]), int(f[-1])
        eb, ea = (extended or {}).get(int(t), (0, 0))
        lo_e, hi_e = max(lo - eb, 0), min(hi + ea, n_frames - 1)
        frames = np.arange(max(lo_e - b, 0), min(hi_e + b, n_frames - 1) + 1)
        inside = (frames >= lo) & (frames <= hi)
        xi = np.interp(frames, f, xs)
        yi = np.interp(frames, f, ys)
        measured = np.where(frames < lo_e, 2, np.where(frames > hi_e, 3, 1)).astype(np.int8)
        measured[((frames >= lo_e) & (frames < lo)) | ((frames > hi) & (frames <= hi_e))] = 4
        det = np.full(len(frames), -1, np.int64)
        at = np.searchsorted(frames, f)
        measured[at] = 0
        det[at] = rows
        assert inside[at].all()
        out["track"].append(np.full(len(frames), t, np.int64))
        out["frame"].append(frames)
        out["x"].append(xi)
        out["y"].append(yi)
        out["measured"].append(measured)
        out["detection"].append(det)
    if not out["track"]:
        return {"track": np.zeros(0, np.int64), "frame": np.zeros(0, np.int64),
                "x": np.zeros(0), "y": np.zeros(0), "measured": np.zeros(0, np.int8),
                "detection": np.zeros(0, np.int64)}
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------ the joint fit
def _groups(x, y, reach: float) -> np.ndarray:
    """Connected components of the positions closer than ``reach``: a label per position."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(x)
    if n < 2:
        return np.zeros(n, np.int64)
    pairs = cKDTree(np.c_[x, y]).query_pairs(reach, output_type="ndarray")
    if not len(pairs):
        return np.arange(n)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _solve(image, pts_x, pts_y, sigma, radius, plane, excess, readvar, inside=None):
    """One group's joint fit on ``image`` (photons): ``(A, A_err, bg, shared)`` per position.  The
    pixels within ``radius`` of any position, the model ``sum_k A_k G_k`` plus each position's own
    background ``b0 (+ b1 dx + b2 dy)`` on the pixels nearest to it, solved by least squares and
    again weighted by the variance of the first solution's model.

    Positions closer than one ``sigma`` are one spot -- at their mean, its amplitude each one's,
    ``shared`` True: two Gaussians that close are nearly the same column, and their amplitudes
    came back as +-10^6 photons on Jonas's movies (one track's buffer on top of another's spot).
    Which of them the light is cannot be told, and the flag says so -- where one of the others is
    a track's own frame (``inside``, `INSIDE`); two buffers at one place, where pits form again
    and again, measure the same background, and that is no doubt."""
    labels = _groups(pts_x, pts_y, float(sigma))
    if labels.max(initial=0) + 1 < len(pts_x):
        n_c = int(labels.max()) + 1
        cx = np.bincount(labels, pts_x, n_c) / np.bincount(labels, None, n_c)
        cy = np.bincount(labels, pts_y, n_c) / np.bincount(labels, None, n_c)
        A, err, bg, _ = _solve(image, cx, cy, sigma, radius, plane, excess, readvar)
        own = np.ones(len(pts_x)) if inside is None else np.asarray(inside, np.float64)
        others = np.bincount(labels, own, n_c)[labels] - own
        shared = (np.bincount(labels, None, n_c)[labels] > 1) & (others > 0)
        return A[labels], err[labels], bg[labels], shared
    from scipy import sparse
    from scipy.spatial import cKDTree
    h, w = image.shape
    k = len(pts_x)
    nan = (np.full(k, np.nan),) * 3 + (np.zeros(k, bool),)
    # each position's window, its pixels within ``radius``: the Gaussian is ~0 beyond (1 % of its
    # light at three widths), so its column is sparse -- a dense one over the group's pixels made
    # a crowded frame's group of 243 cost seconds (DASC's cell at 1 s frames, 70 % of its rows in
    # groups above 20)
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (ox ** 2 + oy ** 2) <= radius * radius
    ox, oy = ox[disc], oy[disc]
    px = np.rint(pts_x).astype(np.int64)[:, None] + ox[None]
    py = np.rint(pts_y).astype(np.int64)[:, None] + oy[None]
    on = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    col = np.broadcast_to(np.arange(k)[:, None], px.shape)[on]
    px, py = px[on], py[on]
    flat = py * w + px
    pix, at = np.unique(flat, return_inverse=True)
    n_pix = len(pix)
    n_bg = 3 if plane else 1
    if n_pix < k * (1 + n_bg) + 2:
        return nan
    ix, iy = (pix % w).astype(np.float64), (pix // w).astype(np.float64)
    data = image.reshape(-1)[pix].astype(np.float64)
    g = integrated_gaussian(pts_x[col], pts_y[col], sigma, px.astype(np.float64), py.astype(np.float64))
    # each position's own background over the pixels nearer to it than to any other (a constant,
    # and a plane about it): one for the whole group spanned a crowded cell; alone it is the
    # window's, as `_solve_singles`
    owner = cKDTree(np.c_[pts_x, pts_y]).query(np.c_[ix, iy])[1]
    rows = [at, np.arange(n_pix)]
    cols = [col, k + owner]
    vals = [g, np.ones(n_pix)]
    if plane:
        scale = max(radius, 1.0)
        rows += [np.arange(n_pix)] * 2
        cols += [2 * k + owner, 3 * k + owner]
        vals += [(ix - pts_x[owner]) / scale, (iy - pts_y[owner]) / scale]
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    n_col = k * (1 + n_bg)
    if n_pix * n_col <= 200_000:
        # a small group: a dense matrix, sparse bookkeeping costs more than it saves there
        J = np.zeros((n_pix, n_col))
        J[rows, cols] = vals
    else:
        J = sparse.csr_matrix((vals, (rows, cols)), shape=(n_pix, n_col))

    def normal(weight):
        if sparse.issparse(J):
            return (J.T @ J.multiply(weight[:, None]).tocsr()).toarray()
        return J.T @ (J * weight[:, None])
    try:
        H = normal(np.ones(n_pix))
        theta = np.linalg.solve(H, J.T @ data)
        var = np.maximum(J @ theta, 1.0) * excess + readvar
        wgt = 1.0 / var
        H = normal(wgt)
        theta = np.linalg.solve(H, J.T @ (data * wgt))
        cov_diag = np.diag(np.linalg.inv(H))
    except np.linalg.LinAlgError:
        return nan
    A = theta[:k]
    dof = max(n_pix - J.shape[1], 1)
    chi2 = float(np.sum(wgt * (data - J @ theta) ** 2)) / dof
    err = np.sqrt(np.maximum(cov_diag[:k], 0.0) * max(chi2, 1.0))
    return A, err, theta[k:2 * k], np.zeros(k, bool)


def _solve_singles(stack, frame, x, y, sigma, radius, plane, excess, readvar):
    """`_solve` for many lone positions at once, all with a full window inside the frame: the
    normal equations batched.  ``(A, A_err, bg)``."""
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    inside = (ox ** 2 + oy ** 2) <= radius * radius
    ox, oy = ox[inside].astype(np.float64), oy[inside].astype(np.float64)
    cx, cy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    px = cx[:, None] + ox[None].astype(np.int64)
    py = cy[:, None] + oy[None].astype(np.int64)
    data = stack[frame[:, None], py, px].astype(np.float64)              # (n, m)
    g = integrated_gaussian(x[:, None], y[:, None], sigma, px, py)       # (n, m)
    n_bg = 3 if plane else 1
    J = np.empty(data.shape + (1 + n_bg,))
    J[..., 0] = g
    J[..., 1] = 1.0
    if plane:
        J[..., 2] = (px - x[:, None]) / max(radius, 1.0)
        J[..., 3] = (py - y[:, None]) / max(radius, 1.0)
    H = np.einsum("nmi,nmj->nij", J, J)
    theta = np.linalg.solve(H, np.einsum("nmi,nm->ni", J, data)[..., None])[..., 0]
    var = np.maximum(np.einsum("nmi,ni->nm", J, theta), 1.0) * excess + readvar
    wgt = 1.0 / var
    H = np.einsum("nmi,nm,nmj->nij", J, wgt, J)
    theta = np.linalg.solve(H, np.einsum("nmi,nm->ni", J, data * wgt)[..., None])[..., 0]
    cov = np.linalg.inv(H)
    resid = data - np.einsum("nmi,ni->nm", J, theta)
    chi2 = np.sum(wgt * resid ** 2, axis=1) / max(data.shape[1] - J.shape[2], 1)
    return theta[:, 0], np.sqrt(np.maximum(cov[:, 0, 0], 0.0) * np.maximum(chi2, 1.0)), theta[:, 1]


def joint_fit(stack, frame, x, y, sigma: float, options: CMEOptions, excess: float = 1.0,
              readvar: float = 0.0, progress: Optional[Callable[[float], None]] = None,
              measured=None) -> Dict[str, np.ndarray]:
    """Every row's amplitude (photons), its standard error, the background under it (photons per
    pixel), its significance and whether it shares its spot with another row (``overlap``, within
    one sigma), from ``stack`` (n, h, w) in photons.  Rows of one frame whose windows overlap are
    fitted together (`_solve`), lone ones in one batch (`_solve_singles`).

    ``excess`` is the camera's excess noise (2 with EM gain), ``readvar`` the read noise's
    variance in photons squared: the weights' variance is ``model * excess + readvar``.
    ``measured`` (`MEASURED` per row) says which rows are a track's own, for ``overlap``."""
    from scipy.stats import norm
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = len(frame)
    A, err, bg = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    shared = np.zeros(n, bool)
    radius = float(options.window_sigmas) * float(sigma)
    _, h, w = stack.shape
    reach = 2.0 * radius
    r = int(np.ceil(radius))
    single = np.zeros(n, bool)
    groups = np.full(n, -1, np.int64)
    rows_of_frame = np.split(np.argsort(frame, kind="stable"),
                             np.flatnonzero(np.diff(np.sort(frame))) + 1) if n else []
    label = 0
    for rows in rows_of_frame:
        g = _groups(x[rows], y[rows], reach)
        sizes = np.bincount(g)
        groups[rows] = g + label
        label += len(sizes)
        lone = sizes[g] == 1
        ok = ((np.rint(x[rows]) - r >= 0) & (np.rint(x[rows]) + r < w)
              & (np.rint(y[rows]) - r >= 0) & (np.rint(y[rows]) + r < h))
        single[rows[lone & ok]] = True
    s = np.flatnonzero(single)
    for a in range(0, len(s), 20000):
        part = s[a:a + 20000]
        A[part], err[part], bg[part] = _solve_singles(stack, frame[part], x[part], y[part], sigma,
                                                      radius, options.plane, excess, readvar)
    rest = np.flatnonzero(~single & np.isfinite(x) & np.isfinite(y))
    if len(rest):
        order = rest[np.argsort(groups[rest], kind="stable")]
        cuts = np.flatnonzero(np.diff(groups[order])) + 1
        parts = np.split(order, cuts)
        for i, rows in enumerate(parts):
            f = int(frame[rows[0]])
            A[rows], err[rows], bg[rows], shared[rows] = _solve(
                stack[f], x[rows], y[rows], sigma, radius, options.plane, excess, readvar,
                None if measured is None else np.isin(np.asarray(measured)[rows], INSIDE))
            if progress is not None and i % 500 == 0:
                progress(i / len(parts))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = norm.sf(A / err)
    return {"photons": A, "photons_err": err, "bg": bg, "p_spot": p, "overlap": shared}


# ------------------------------------------------------------------ the gain over time
def refit(stack, rows: Dict[str, np.ndarray], old_rows: Dict[str, np.ndarray],
          old: Dict[str, np.ndarray], sigma: float, options: CMEOptions, excess: float = 1.0,
          readvar: float = 0.0) -> Dict[str, np.ndarray]:
    """`joint_fit` of ``rows`` where only some changed since ``old_rows`` were fitted to ``old``:
    the rows near a changed one (a row added, removed or moved, or its `INSIDE` changed) fitted
    again, with their neighbours, and every other row's result taken over.  The pass loop of
    `measure` changes a few tracks a pass; fitting every row again each pass took 46 s on a
    200 x 200 movie and was not done in 10 minutes on a 512 x 512 one."""
    from scipy.spatial import cKDTree
    radius = float(options.window_sigmas) * float(sigma)
    big = 1e6                                     # frames apart, never neighbours

    def keys(r):
        ins = np.isin(r["measured"], INSIDE)
        return list(zip(r["frame"].tolist(), np.round(r["x"], 6).tolist(),
                        np.round(r["y"], 6).tolist(), ins.tolist()))
    new_k, old_k = keys(rows), keys(old_rows)
    index = {k: i for i, k in enumerate(old_k)}
    new_set = set(new_k)
    at = np.array([index.get(k, -1) for k in new_k], np.int64)
    gone = np.array([k not in new_set for k in old_k], bool)
    dirty_f = np.r_[rows["frame"][at < 0], old_rows["frame"][gone]]
    dirty_x = np.r_[rows["x"][at < 0], old_rows["x"][gone]]
    dirty_y = np.r_[rows["y"][at < 0], old_rows["y"][gone]]
    n = len(new_k)
    out = {k: (np.full(n, np.nan) if k != "overlap" else np.zeros(n, bool)) for k in old}
    take = at >= 0
    for k in old:
        out[k][take] = np.asarray(old[k])[at[take]]
    if not len(dirty_f):
        return out
    tree = cKDTree(np.c_[dirty_x + dirty_f * big, dirty_y])
    pts = np.c_[rows["x"] + rows["frame"] * big, rows["y"]]
    d, _ = tree.query(pts, distance_upper_bound=6 * radius)
    inner = d <= 3 * radius                       # whose group may have changed
    outer = np.isfinite(d)                        # and their partners, fitted with them
    sub = np.flatnonzero(outer)
    fitted = joint_fit(stack, rows["frame"][sub], rows["x"][sub], rows["y"][sub], sigma, options,
                       excess, readvar, measured=rows["measured"][sub])
    use = inner[sub]
    for k in out:
        out[k][sub[use]] = fitted[k][use]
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


def extensions(rows: Dict[str, np.ndarray], significant: np.ndarray,
               known: Optional[Dict[int, Tuple[int, int]]] = None,
               overlap: Optional[np.ndarray] = None) -> Dict[int, Tuple[int, int]]:
    """Per track, how many frames before its first detection and after its last are its own: the
    run of significant frames next to it -- the pit's dim start, before the peak finder sees it,
    and its last frames.  Added to ``known`` (the extensions so far); a track that grew is to be
    measured again, its buffers moved out.  cmeAnalysis calls such a track invalid instead
    (its buffer not at background); extending it keeps it and its lifetime counts the frames
    the light was there.  A frame whose spot is shared with another track (``overlap``) ends the
    run: that light may be the other's."""
    t, f, m = rows["track"], rows["frame"], rows["measured"]
    sig = np.asarray(significant, bool)
    if overlap is not None:
        sig = sig & ~np.asarray(overlap, bool)
    out = dict(known or {})
    order = np.lexsort((f, t))
    ids, start = np.unique(t[order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    for tid, a, e in zip(ids, start, stop):
        r = order[a:e]
        mm, ss = m[r], sig[r]
        before = np.flatnonzero(mm == 2)[::-1]           # nearest the track first
        after = np.flatnonzero(mm == 3)
        nb = 0
        while nb < len(before) and ss[before[nb]]:
            nb += 1
        na = 0
        while na < len(after) and ss[after[na]]:
            na += 1
        if nb or na:
            b0, a0 = out.get(int(tid), (0, 0))
            out[int(tid)] = (b0 + nb, a0 + na)
    return out


def joins(rows: Dict[str, np.ndarray], significant: np.ndarray, distance_px: float,
          max_gap: int, overlap: int = 5) -> Dict[int, int]:
    """Tracks that are one structure seen in pieces: a track ``b`` that starts within
    ``distance_px`` of where a track ``a`` ended, at most ``max_gap`` frames after it, with ``a``'s
    rows in every frame between significant -- the light never went to background, the peak
    finder only missed it for longer than the linker's memory.  ``a``'s rows past its last
    detection are its buffer and its extension, so a gap longer than the buffer is bridged once
    ``a`` has been extended into it: on Jonas's third movie a bright pit was missed by the peak
    finder for 6 frames and more again and again, cut into pieces each "not at background".
    Pieces that overlap by up to ``overlap`` frames -- ``b`` found while ``a`` still was, a
    second peak on the same pit -- are joined too, ``b`` going on after ``a``.  ``{b: a}``, each ``a`` taking at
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
    for tid, a, e in zip(ids, start, stop):
        r = order[a:e]
        d = r[det[r]]
        if not len(d):
            continue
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
            if b == tid or gap > max_gap:
                continue
            if gap < 1:
                # pieces that overlap by a few frames: b starts while a is still detected there
                # and goes on after it
                if (gap < -overlap or first_f[b] <= first_f[tid] or last_f[b] <= end):
                    continue
                pairs.append((gap, tid, b))
                continue
            seen = after_sig[tid]
            if all(seen.get(k, False) for k in range(end + 1, first_f[b])):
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
def measure(stack, frame, x_px, y_px, options: CMEOptions, pixel_nm: float, frame_time_s: float,
            sigma_fit=None, photons_fit=None, excess: float = 1.0, readvar: float = 0.0,
            report: Callable[[str], None] = lambda text: None) -> dict:
    """From the detections (``frame``, ``x_px``, ``y_px`` in the frames' pixels, and the fit's
    width ``sigma_fit`` in pixels and ``photons_fit``) and the movie ``stack`` (n, h, w, photons):
    link, the rows of every track, the joint fit, hotspots split (and measured again), the tracks
    extended into their significant buffer frames (and measured again, up to four times), the
    gain, compound tracks and the values per track.

    Returns ``rows`` (`track_rows`' plus the fit's ``photons``, ``photons_raw``, ``photons_err``,
    ``bg``, ``p_spot``), ``ids`` and ``values`` (`track_values`), ``gain`` (per frame), ``said``
    (how the gain was found), ``sigma`` (the width used), ``hotspots`` (tracks split)."""
    n_frames = stack.shape[0]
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
        for _ in range(int(options.extend_passes)):
            # a pass: join the pieces of one structure, then extend every track a buffer
            # further into the frames where it is significant; until nothing changes
            sig = fitted["p_spot"] < options.alpha
            joined = duplicates(rows, sigma) or joins(rows, sig, options.max_jump_nm / pixel_nm,
                                                      n_frames)
            if joined:
                n_joined += len(joined)

                def root(k):                  # chains (c joins b, b joins a) resolve to a
                    while k in joined:
                        k = joined[k]
                    return k
                track = np.array([root(int(k)) if k >= 0 else -1 for k in track], np.int64)
                # the joined tracks' ends are new: look again there, and only there
                touched = set(joined) | set(joined.values())
                ext = {k: v for k, v in ext.items() if k not in touched}
                new = track_rows(track, frame, x_px, y_px, n_frames, options, ext)
                fitted = refit(stack, new, rows, fitted, sigma, options, excess, readvar)
                rows = new
                sig = fitted["p_spot"] < options.alpha
            grown = extensions(rows, sig, ext, fitted["overlap"])
            if grown == ext and not joined:
                break
            ext = grown
            new = track_rows(track, frame, x_px, y_px, n_frames, options, ext)
            fitted = refit(stack, new, rows, fitted, sigma, options, excess, readvar)
            rows = new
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
