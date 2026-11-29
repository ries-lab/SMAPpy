"""The space-time motion filter as seeds for the fit: its paths choose which
fits make a track, scored against the truth as `score_baseline.py` scores
today's linking.

Per half, in its laser's frames: the frames in photons, the haze (smooth in
space, sigma 6 px) and what stays put (each pixel's running median over
+-10 frames) taken away, then the probe's *persistent* filter -- for each of
81 velocities (0.2 to 1 um/s in 16 directions, and still) the frames moved
along it and summed in three parts of the window, the score the weakest
part's z-score.  Its local maxima above a threshold, linked into paths whose
velocities agree with their net motion, are where a walker is in each frame.
Each path then takes, per frame, the nearest fit within `RADIUS_NM` (fitted
at a low cutoff, filtered loosely: the path vouches for it), and those fits
are its track; the walking test and the scoring are the baseline's.

    python benchmarks/kinesin_sim/seeds.py RECIPE.sim.yaml LOCS.hdf5 [THRESHOLD ...]

The filter's output is cached beside the recipe (``<name>.motion<ch>.npz``).
The probe's functions are imported from ``$KINESIN_PROBE`` (default the
assistant's study folder); the motion-filter session is making them a module.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import score_baseline as S  # noqa: E402

sys.path.insert(0, os.environ.get(
    "KINESIN_PROBE", "/Users/ries/Documents/SMAPpy assistant/kinesin_dualcolor/probe"))

PX = compare.PX
SPEEDS_UM_S = (0.2, 0.35, 0.5, 0.75, 1.0)
OWN_FRAME_S = 0.1
RADIUS_NM = 200.0
LOOSE = {"xy_err_nm": 60.0, "logl_rel": -np.inf, "sigma_nm": 350.0}


def half_stack(recipe, ch, parity):
    """The half's own frames, in photons (the simulated camera's offset and
    gain), and the x of its first column on the chip, px."""
    from smappy.io.tiff import open_stack
    from smappy.simulate.source import read_recipe
    cam = read_recipe(recipe).camera
    blocks = [b for _, b in open_stack(recipe).frames(chunk=100)]
    frames = np.concatenate(blocks)[parity::2]
    w = frames.shape[2] // 2
    x0 = 0 if ch == 0 else w
    return (frames[:, :, x0:x0 + w].astype(np.float32) - cam.offset) * cam.conversion, x0


def motion(recipe, ch, parity):
    cache = Path(recipe).parent / (Path(recipe).name.split(".")[0] + f".motion{ch}.npz")
    if cache.exists():
        z = np.load(cache)
        return z["best"], z["arg"], z["vel"], int(z["x0"])
    from motion import persistent, remove_haze, remove_static, velocities
    s, x0 = half_stack(recipe, ch, parity)
    vel = velocities(np.asarray(SPEEDS_UM_S) * 1000 * OWN_FRAME_S / PX, 16)
    t = time.time()
    best, arg = persistent(remove_static(remove_haze(s), 10), vel)
    print(f"   motion filter, half {ch}: {time.time() - t:.0f} s")
    np.savez(cache, best=best, arg=arg, vel=vel, x0=x0)
    return best, arg, vel, x0


def paths(best, arg, vel, thr, min_len=6, min_disp_px=3.0):
    """The filter's maxima above ``thr`` linked into paths that move the way
    their velocities point: a list of (t, x px, y px, score)."""
    from scipy.ndimage import maximum_filter

    from smappy.tracking.link import link_tracks
    m = (best == maximum_filter(best, size=(1, 5, 5))) & (best > thr) & (arg > 0)
    t, y, x = np.nonzero(m)
    v = vel[arg[t, y, x]]
    tid, _ = link_tracks(x * PX, y * PX, t, max_jump_nm=250, memory=1, min_length=min_len)
    out = []
    for k in np.unique(tid[tid > 0]):
        o = np.flatnonzero(tid == k)
        o = o[np.argsort(t[o])]
        d = np.array([x[o[-1]] - x[o[0]], y[o[-1]] - y[o[0]]], float)
        disp = np.hypot(*d)
        if disp < min_disp_px:
            continue
        cos = (v[o] @ d) / (np.hypot(v[o, 0], v[o, 1]) * disp + 1e-9)
        if np.median(cos) < 0.7:
            continue
        out.append(np.c_[t[o], x[o], y[o], best[t[o], y[o], x[o]]])
    return out


def guided_ids(locs, ch, parity, found, x0, filt):
    """One track id per row of ``locs``: each path's nearest fit per frame
    within `RADIUS_NM`, the strongest paths choosing first."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel",
                                          "xy_err_nm", "logl_rel", "sigma_nm")}
    ok = ((g["camera_channel"] == ch) & (g["frame"] % 2 == parity)
          & (g["xy_err_nm"] <= filt["xy_err_nm"]) & (g["logl_rel"] >= filt["logl_rel"])
          & (g["sigma_nm"] <= filt["sigma_nm"]))
    rows = np.flatnonzero(ok)
    k = g["frame"][rows] // 2
    by_k = {kk: rows[k == kk] for kk in np.unique(k)}
    ids = np.full(len(g["x_nm"]), -1)
    order = np.argsort([-np.median(p[:, 3]) for p in found])
    for n, i in enumerate(order, start=1):
        for t, x, y, _ in found[i]:
            cand = by_k.get(int(t))
            if cand is None:
                continue
            cand = cand[ids[cand] < 0]
            if not len(cand):
                continue
            d = np.hypot(g["x_nm"][cand] - (x + x0) * PX, g["y_nm"][cand] - y * PX)
            j = d.argmin()
            if d[j] <= RADIUS_NM:
                ids[cand[j]] = n
    return ids


def offset_check(locs, ch, parity, found, x0):
    """The median offset of the paths' points from their nearest fit (nm):
    whether pixel centres agree between the filter and the fit."""
    from scipy.spatial import cKDTree
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel")}
    dx = []
    for p in found[:200]:
        for t, x, y, _ in p:
            m = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] // 2 == t)
                               & (g["frame"] % 2 == parity))
            if not len(m):
                continue
            d, j = cKDTree(np.c_[g["x_nm"][m], g["y_nm"][m]]).query([(x + x0) * PX, y * PX])
            if d < 300:
                dx.append((g["x_nm"][m[j]] - (x + x0) * PX, g["y_nm"][m[j]] - y * PX))
    return np.median(np.asarray(dx), axis=0) if dx else None


if __name__ == "__main__":
    from smappy.io.formats import load
    recipe = Path(sys.argv[1])
    locs = load(sys.argv[2])
    locs = locs[0] if isinstance(locs, tuple) else locs
    thresholds = [float(a) for a in sys.argv[3:]] or [6.0]
    halves, h = S._half_geometry(recipe)
    from smappy.io.tiff import open_stack
    truth = open_stack(recipe).truth()
    filt = LOOSE
    for thr in thresholds:
        out = {}
        for ch, (parity, centre, radius) in enumerate(halves):
            best, arg, vel, x0 = motion(recipe, ch, parity)
            found = paths(best, arg, vel, thr)
            if thr == thresholds[0]:
                print(f"   half {ch}: {len(found)} paths at {thr}; offset fit - path "
                      f"{offset_check(locs, ch, parity, found, x0)} nm")
            ids = guided_ids(locs, ch, parity, found, x0, filt)
            out[ch] = S.score_half(locs, truth, ch, parity, centre, radius, h,
                                   track_ids=ids, filt=filt)
        print(f"#### threshold {thr}")
        print(S.report(out))
