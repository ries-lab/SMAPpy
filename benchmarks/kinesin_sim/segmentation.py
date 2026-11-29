"""Walking / paused / other segmentation (`smappy.tracking.processive`)
scored on the kinesin simulation's truth, without fitting or linking.

    python benchmarks/kinesin_sim/segmentation.py [OUT_DIR] [seed ...]

The truth spots of the preset *Kinesin tracking (two colours)*, one track per
molecule and colour (`track_id_true`, `channel`: each half is linked on its
own), moved by Gaussian noise at the Mortensen precision of each spot's
photons and background; spots far out of focus or too dim to fit are left
out.  The segmentation sees what a fit and a perfect linker would give it.

Printed: the state per localization against the truth (walking; paused and
stuck; other = diffusing and cytosolic), by component; tracks called walking
by class; the speed error of walking segments (against a line through the
same spots' true positions); the error of a walk's start and end where the
truth changes state inside the track -- all against track length and
precision.  Writes ``segmentation.json`` and ``segmentation_failures.png``.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

FRAME_S = 0.05
MAX_Z_NM = 500.0          # a spot further out of focus is not fitted
MAX_SIGMA_NM = 60.0       # nor one this imprecise
MIN_LOCS = 5              # a track shorter than this is not segmented
TRUTH = {0: 0, 1: 1, 2: 2, 3: 2}     # state_true -> walking, paused, other
COMPONENTS = ["walkers", "stuck", "diffusing", "haze", "aggregates"]


def truth_spots(seed):
    from smappy.plugins import settings_from
    from smappy.plugins.simulate import SimulateSettings, preset_values
    from smappy.simulate import camera, ground_truth, mortensen, source
    s = settings_from(SimulateSettings, preset_values("Kinesin tracking (two colours)"))
    s.seed = seed
    truth = ground_truth(s)
    t = camera.camera_truth(truth, dual=source.dual_of(s))
    c = {k: np.asarray(v) for k, v in t.columns.items()}
    # two dyes of one colour on one molecule: one spot, their photons summed
    key = np.stack([c["track_id_true"], c["channel"], c["frame"]], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    spot = {k: v[first] for k, v in c.items()}
    spot["photons"] = np.bincount(inv, c["photons"].astype(float))
    psf = np.where(spot["channel"] == 1, 120.0, 126.0)
    spot["sigma"] = mortensen(spot["photons"], spot["background"], psf,
                              t.metadata["pixelsize_nm"])
    ok = (np.abs(spot["z_nm"]) < MAX_Z_NM) & (spot["sigma"] < MAX_SIGMA_NM)
    return {k: v[ok] for k, v in spot.items()}


def evaluate(spot, rng):
    from smappy.tracking.processive import segment_tracks
    sid = spot["track_id_true"].astype(np.int64) * 4 + spot["channel"]
    _, track, n = np.unique(sid, return_inverse=True, return_counts=True)
    track = track.ravel()
    use = n[track] >= MIN_LOCS
    sp = {k: v[use] for k, v in spot.items()}
    track = np.unique(track[use], return_inverse=True)[1].ravel()
    t = sp["frame"] * FRAME_S
    x = sp["x_nm"] + rng.normal(0, sp["sigma"])
    y = sp["y_nm"] + rng.normal(0, sp["sigma"])
    t0 = time.time()
    seg = segment_tracks(track, t, x, y, sp["sigma"], exposure=FRAME_S)
    took = time.time() - t0
    truth = np.vectorize(TRUTH.get)(sp["state_true"])
    return sp, track, t, x, y, seg, truth, took


def report(sp, track, t, seg, truth):
    from smappy.tracking.processive import WALK
    out = {}
    pred = seg.state
    comp = sp["component"]
    # per localization, by component
    out["confusion"] = {}
    for c, name in enumerate(COMPONENTS):
        m = comp == c
        if not m.any():
            continue
        tab = np.zeros((3, 3), int)
        np.add.at(tab, (truth[m], pred[m]), 1)
        out["confusion"][name] = tab.tolist()
    out["accuracy"] = float((pred == truth).mean())
    # tracks
    nt = track.max() + 1
    comp_t = np.zeros(nt, int)
    comp_t[track] = comp
    n_true_walk = np.bincount(track, truth == 0, minlength=nt)
    called = seg.tracks["n_walks"] > 0
    out["tracks"] = {}
    for c, name in enumerate(COMPONENTS):
        m = comp_t == c
        if m.any():
            out["tracks"][name] = {"n": int(m.sum()), "called_walking": float(called[m].mean())}
    m = (comp_t == 0) & (n_true_walk >= 4)
    out["tracks"]["walkers_with_4+_walking_locs"] = {
        "n": int(m.sum()), "called_walking": float(called[m].mean())}

    # speed of walking segments against the truth over the same spots
    sg = seg.segments
    walks = np.flatnonzero(sg["kind"] == WALK)
    rel, n_of, sig_of, true_v = [], [], [], []
    by_seg = np.argsort(seg.segment, kind="stable")
    bounds = np.searchsorted(seg.segment[by_seg], np.r_[walks, walks + 1].reshape(2, -1))
    for s, lo, hi in zip(walks, *bounds):
        rows = by_seg[lo:hi]
        tt = t[rows]
        if len(rows) < 3 or np.ptp(tt) == 0:
            continue
        A = np.c_[np.ones(len(tt)), tt - tt.mean()]
        vx = np.linalg.lstsq(A, sp["x_nm"][rows], rcond=None)[0][1]
        vy = np.linalg.lstsq(A, sp["y_nm"][rows], rcond=None)[0][1]
        v = np.hypot(vx, vy)
        if v < 50:      # a segment called walking over a still molecule: counted above
            continue
        rel.append(sg["speed"][s] / v - 1)
        n_of.append(len(rows))
        sig_of.append(np.median(sp["sigma"][rows]))
        true_v.append(v)
    rel, n_of, sig_of = np.array(rel), np.array(n_of), np.array(sig_of)
    out["speed"] = _binned(rel, n_of, sig_of)

    # starts and ends inside a track, in frames
    errs = {"start": [], "end": []}
    lens, sigs = {"start": [], "end": []}, {"start": [], "end": []}
    order = np.lexsort((t, track))
    tk, tt, wk = track[order], t[order], truth[order] == 0
    for side in ("start", "end"):
        if side == "start":
            edge = np.flatnonzero((tk[1:] == tk[:-1]) & ~wk[:-1] & wk[1:]) + 1  # first walking
            nb = edge - 1
        else:
            edge = np.flatnonzero((tk[1:] == tk[:-1]) & wk[:-1] & ~wk[1:])      # last walking
            nb = edge + 1
        for e, b in zip(edge, nb):
            true_t = (tt[e] + tt[b]) / 2
            row = order[e]
            s = seg.segment[row]
            # the predicted walk nearest this localization
            cand = walks[sg["track"][walks] == track[row]]
            if not len(cand):
                errs[side].append(np.nan)
            else:
                pt = sg[side][cand]
                errs[side].append((pt[np.argmin(np.abs(pt - true_t))] - true_t) / FRAME_S)
            lens[side].append(np.bincount(track, minlength=track.max() + 1)[track[row]])
            sigs[side].append(sp["sigma"][row])
    out["edges"] = {}
    for side in errs:
        e = np.array(errs[side])
        found = np.isfinite(e)
        out["edges"][side] = {
            "n": int(len(e)), "walk_found": float(found.mean()) if len(e) else np.nan,
            "median_abs_frames": float(np.median(np.abs(e[found]))) if found.any() else np.nan,
            "within_2_frames": float((np.abs(e[found]) <= 2).mean()) if found.any() else np.nan,
            "within_6_frames": float((np.abs(e[found]) <= 6).mean()) if found.any() else np.nan,
            "by_precision": _edge_bins(e, np.array(sigs[side]))}
    # accuracy against track length and precision (localizations of tracks
    # that hold any walking or pausing)
    n_loc = np.bincount(track)[track]
    out["accuracy_by_length"] = _acc_bins(pred, truth, n_loc, [5, 10, 20, 40, 80, 1e9])
    out["accuracy_by_sigma"] = _acc_bins(pred, truth, sp["sigma"], [0, 15, 25, 35, 45, 60])
    return out


def _binned(rel, n, sig):
    def stats(m):
        r = rel[m]
        return {"n": int(m.sum()), "median": float(np.median(r)) if m.any() else np.nan,
                "iqr": float(np.subtract(*np.percentile(r, [75, 25]))) if m.any() else np.nan}
    out = {"all": stats(np.ones(len(rel), bool))}
    for lo, hi in [(4, 8), (8, 15), (15, 30), (30, 1000)]:
        out[f"n {lo}-{hi}"] = stats((n >= lo) & (n < hi))
    for lo, hi in [(0, 25), (25, 40), (40, 60)]:
        out[f"sigma {lo}-{hi}"] = stats((sig >= lo) & (sig < hi))
    return out


def _edge_bins(e, sig):
    out = {}
    for lo, hi in [(0, 25), (25, 40), (40, 60)]:
        m = (sig >= lo) & (sig < hi) & np.isfinite(e)
        out[f"sigma {lo}-{hi}"] = {"n": int(m.sum()), "median_abs_frames":
                                   float(np.median(np.abs(e[m]))) if m.any() else np.nan}
    return out


def _acc_bins(pred, truth, v, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v < hi)
        if not m.any():
            continue
        out[f"{lo:g}-{hi:g}"] = {"n": int(m.sum()),
                                 "accuracy": float((pred[m] == truth[m]).mean()),
                                 "walking_recall": float((pred[m & (truth == 0)] == 0).mean())
                                 if (m & (truth == 0)).any() else np.nan,
                                 "walking_precision": float((truth[m & (pred == 0)] == 0).mean())
                                 if (m & (pred == 0)).any() else np.nan}
    return out


def failures(path, sp, track, t, x, y, seg, truth, k=6):
    """The walker tracks with the most localizations in the wrong state,
    each along its walking direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nt = track.max() + 1
    wrong = np.bincount(track, seg.state != truth, minlength=nt)
    comp_t = np.zeros(nt, int)
    comp_t[track] = sp["component"]
    has_walk = np.bincount(track, truth == 0, minlength=nt) > 0
    picks = list(np.argsort(-np.where(has_walk, wrong, -1))[:k])
    # and the diffusing / haze tracks called walking the most
    fp = np.bincount(track, (seg.state == 0) & (truth == 2), minlength=nt)
    picks += list(np.argsort(-fp)[:2])
    colours = {0: "tab:red", 1: "tab:blue", 2: "tab:grey"}
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 2.0 * len(picks)))
    for ax, tr in zip(axes, picks):
        m = np.flatnonzero(track == tr)
        m = m[np.argsort(t[m])]
        tt = t[m] / FRAME_S
        dx, dy = x[m] - x[m][0], y[m] - y[m][0]
        tx, ty = sp["x_nm"][m] - x[m][0], sp["y_nm"][m] - y[m][0]
        a = np.arctan2(ty[-1] - ty[0], tx[-1] - tx[0]) if len(m) > 1 else 0.0
        along = np.cos(a) * dx + np.sin(a) * dy
        along_true = np.cos(a) * tx + np.sin(a) * ty
        ax.plot(tt, along_true, "k-", lw=0.8, label="truth")
        for s in (0, 1, 2):
            q = truth[m] == s
            ax.scatter(tt[q], along[q], s=70, facecolors="none", edgecolors=colours[s],
                       linewidths=1.5)
            q = seg.state[m] == s
            ax.scatter(tt[q], along[q], s=12, c=colours[s])
        ax.set_ylabel("along (nm)")
        ax.set_title(f"{COMPONENTS[comp_t[tr]]}, {len(m)} locs, "
                     f"sigma {np.median(sp['sigma'][m]):.0f} nm, "
                     f"score {seg.tracks['walking_score'][tr]:.0f}; "
                     "ring: truth, dot: found (red walk, blue pause, grey other)",
                     fontsize=8)
    axes[-1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    seeds = [int(s) for s in sys.argv[2:]] or [1]
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 100)
        spot = truth_spots(seed)
        sp, track, t, x, y, seg, truth, took = evaluate(spot, rng)
        r = report(sp, track, t, seg, truth)
        r["seed"], r["seconds"], r["n_tracks"] = seed, took, int(track.max() + 1)
        results.append(r)
        print(json.dumps(r, indent=1, default=float))
        if seed == seeds[0]:
            failures(out_dir / "segmentation_failures.png", sp, track, t, x, y, seg, truth)
    with open(out_dir / "segmentation.json", "w") as f:
        json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
