"""Where walkers break (Jonas, 2026-12-01: a bright stuck molecule hides a walker passing it,
more often than a walker lands on one).

For every own frame an in-focus true walker walks: is it fitted and in the track that holds
most of its walking fits (*kept*), fitted but elsewhere -- another track or none (*split*), or
not fitted at all (*missed*)?  Against the walker's true distance to the nearest *other*
molecule of its colour in state stuck in that frame, and that molecule's photons.  If stuck
molecules break walkers, the missed and split shares rise near them.

    python benchmarks/kinesin_sim/joining_breaks.py base1 [ARM]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

import admit
import combine
import joining as J
import score_baseline as S
from scipy.spatial import cKDTree

BINS = (0, 150, 300, 600, 1e9)


def walker_frames(recipe, g, tid, ch):
    """Per walking frame of an in-focus true walker: distance to the nearest other stuck
    molecule (nm), its photons, and 0 kept / 1 split / 2 missed."""
    from smappy.io.tiff import open_stack
    truth = open_stack(recipe).truth()
    halves, h = S._half_geometry(recipe)
    parity, centre, radius_px = halves[ch]
    cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]
    inside = (lambda x, y: np.hypot(x / S.PX - cm[0] / cm[2], y / S.PX - cm[1] / cm[2]) <= radius_px)
    ts = S.truth_spots(truth, ch, parity, inside)
    own = (g["camera_channel"] == ch) & (g["frame"] % 2 == parity)
    rows = np.flatnonzero(own & combine.passing(g))
    x, y, k = g["x_nm"][rows], g["y_nm"][rows], g["frame"][rows] // 2
    xm, ym = (x, y) if ch == 0 else S._to_main(x, y, h)
    t = tid[rows]
    # each fit's true spot
    match = np.full(len(rows), -1)
    for kk in np.unique(k):
        a = np.flatnonzero(k == kk)
        b = np.flatnonzero(ts["k"] == kk)
        if not len(b):
            continue
        d, j = cKDTree(np.c_[ts["x"][b], ts["y"][b]]).query(np.c_[xm[a], ym[a]])
        ok = d <= S.MATCH_NM
        match[a[ok]] = b[j[ok]]
    spot_track = {}
    for i in np.flatnonzero(match >= 0):
        spot_track[match[i]] = t[i]
    runs = [w for w in S.walking_runs(ts) if w[2] - w[1] + 1 >= S.MIN_RUN
            and w[3] >= S.compare.MIN_DISPLACEMENT_NM]
    stuck = ts["state"] == 1
    out = []
    by_k = {kk: np.flatnonzero(stuck & (ts["k"] == kk)) for kk in np.unique(ts["k"])}
    for mol in {w[0] for w in runs}:
        spots = np.concatenate([w[4] for w in runs if w[0] == mol])
        if np.mean(np.abs(ts["z"][spots]) <= S.FOCUS_NM) < 0.5:
            continue
        tracks = [spot_track[s] for s in spots if s in spot_track and spot_track[s] >= 0]
        main = np.bincount(tracks).argmax() if tracks else -2
        for s in spots:
            st = by_k.get(ts["k"][s], np.zeros(0, int))
            st = st[ts["mol"][st] != mol]
            if len(st):
                d = np.hypot(ts["x"][st] - ts["x"][s], ts["y"][st] - ts["y"][s])
                q = d.argmin()
                dist, ph = d[q], ts["photons"][st[q]]
            else:
                dist, ph = np.inf, 0.0
            status = 2 if s not in spot_track else (0 if spot_track[s] == main else 1)
            out.append((dist, ph, status))
    return np.array(out)


if __name__ == "__main__":
    name = sys.argv[1]
    arm = sys.argv[2] if len(sys.argv) > 2 else "A"
    std = combine._table(str(J.OUT / f"{name}_dyn40_c1.2.locs.hdf5"))
    g = admit.admitted(std, std, None)
    tid = J.by_group(g, J.ARMS[arm])
    recipe = J.OUT / f"{name}.sim.yaml"
    print(f"#### {name}, arm {arm}: walking frames of in-focus true walkers, by the distance to the "
          f"nearest other stuck molecule -- kept / split / missed (frames)")
    for ch in (0, 1):
        a = walker_frames(recipe, g, tid, ch)
        bright = np.median(a[np.isfinite(a[:, 0]) & (a[:, 0] < 300), 1]) if len(a) else 0
        print(f"  {('GFP', 'far-red')[ch]} (stuck molecules within 300 nm: median {bright:.0f} photons)")
        for lo, hi in itertools.pairwise(BINS):
            m = (a[:, 0] >= lo) & (a[:, 0] < hi)
            n = m.sum()
            if not n:
                continue
            sh = [np.mean(a[m, 2] == s) for s in (0, 1, 2)]
            line = f"    {lo:4.0f} - {hi if hi < 1e8 else np.inf:>4} nm: {sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f}  ({n})"
            near = m & (a[:, 1] > bright)
            if lo < 300 and near.sum() > 20:
                line += f"   brighter half: missed {np.mean(a[near, 2] == 2):.2f} ({near.sum()})"
            print(line)
