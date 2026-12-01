"""A blind test of movie 6's GFP walkers, netfit against Fit moving spots (docs/decode/tracks-plan.md): walkers as
*Classify tracks* calls them -- netfit KD's offset tracks with the localizations it calls still left out
(`density_compare.relinked`, still <= 0.4), and Fit moving spots' own tracks (`real_own.movie.fms.hdf5`) --
sampled from those only netfit finds, those both find and those only Fit moving spots finds, shuffled and numbered.
Each drawn as two panels: the raw photons along the track's line (0.8 um beyond its ends, 1 s before and after;
time runs down) without the fits, and the track's own localizations' position along that line against time.
The key goes to a JSON file beside the figures.

    python benchmarks/kinesin_sim/blind_netfit.py MOVIE DIR OUT [N_NETFIT N_BOTH N_FMS SEED]

A walker of one method is *found by the other* when one of the other's walkers has localizations in at least
`SHARED_FRAMES` of its frames within `SHARED_NM`.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402
import real_admit as RA  # noqa: E402
import score_baseline as SB  # noqa: E402

PX = compare.PX
SHARED_FRAMES, SHARED_NM = 3, 300.0


def walkers(locs, ch=0):
    """Each walker track of half ``ch`` (own frames, inside its lit disc) as (x_nm, y_nm, frame) arrays."""
    f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
    x, y, tid, err = (np.asarray(locs[k]) for k in ("x_nm", "y_nm", "track_id", "xy_err_nm"))
    left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
    cx, cy, r = compare.CIRCLES[ch]
    parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
    inside = np.hypot(x / PX - compare.ROI[0] - cx, y / PX - compare.ROI[1] - cy) <= r
    sel = np.flatnonzero((c == ch) & (f % 2 == parity) & inside)
    runs, walk = SB.classified_walkers(tid[sel], x[sel], y[sel], f[sel] // 2, err[sel])
    out = []
    for j in walk:
        rows = sel[runs.order[runs.start[j]:runs.start[j] + runs.n[j]]]
        out.append((x[rows], y[rows], f[rows]))
    return out


def shared(a, b):
    """Whether walker ``a`` has a localization of ``b`` within `SHARED_NM` in at least `SHARED_FRAMES` frames."""
    common, ia, ib = np.intersect1d(a[2], b[2], return_indices=True)
    if len(common) < SHARED_FRAMES:
        return False
    d = np.hypot(a[0][ia] - b[0][ib], a[1][ia] - b[1][ib])
    return int((d <= SHARED_NM).sum()) >= SHARED_FRAMES


def found_by(ws, others):
    return np.array([any(shared(w, o) for o in others) for w in ws])


if __name__ == "__main__":
    from smappy.io.formats import load
    movie, d, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n_net, n_both, n_fms, seed = (int(v) for v in (sys.argv[4:8] if len(sys.argv) > 7 else (10, 3, 3, 1)))
    SB.WALK_TEST = "classify"
    net = load(str(d / "real_own.movie.KD0_s0.hdf5")); net = net[0] if isinstance(net, tuple) else net
    net = DC.relinked(net, 0.4)
    fms = load(str(d / "real_own.movie.fms.hdf5")); fms = fms[0] if isinstance(fms, tuple) else fms
    wn, wf = walkers(net), walkers(fms)
    n_in_f, f_in_n = found_by(wn, wf), found_by(wf, wn)
    rng = np.random.default_rng(seed)
    pools = {"netfit only": [w for w, s in zip(wn, n_in_f) if not s], "both": [w for w, s in zip(wn, n_in_f) if s],
             "Fit moving spots only": [w for w, s in zip(wf, f_in_n) if not s]}
    picks = []
    for kind, n in (("netfit only", n_net), ("both", n_both), ("Fit moving spots only", n_fms)):
        pool = pools[kind]
        for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
            picks.append((kind, pool[i]))
    order = rng.permutation(len(picks))
    h = RA.halves(str(movie))
    half = h[1]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for number, j in enumerate(order, start=1):
        kind, (x, y, f) = picks[j]
        xr, yr = x - compare.ROI[0] * PX, y - compare.ROI[1] * PX      # the movie's frame, as `halves` cuts it
        img, s, ks, along, k = RA.kymograph(half["stack"], half["frames"], half["origin"], xr, yr, f)
        lo, hi = np.percentile(img, [1, 99.5])
        ext = (s[0] * PX / 1000, s[-1] * PX / 1000, ks[-1] * 0.1, ks[0] * 0.1)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
        a1.imshow(img, aspect="auto", cmap="gray", vmin=lo, vmax=hi, origin="upper", extent=ext)
        a1.set_title("raw photons along the line")
        a1.set_xlabel("along the line (um)")
        a1.set_ylabel("time (s), runs down")
        a2.plot(along * PX / 1000, k * 0.1, "o-", ms=3, lw=0.8, color="tab:orange")
        a2.set_xlim(ext[0], ext[1])
        a2.set_ylim(ext[2], ext[3])
        a2.set_title("the track's localizations")
        a2.set_xlabel("along the line (um)")
        fig.suptitle(f"{number}: is it a walker?  (movie 6, GFP; {len(f)} localizations)")
        fig.tight_layout()
        fig.savefig(out / f"walker_{number:02d}.png", dpi=110)
        plt.close(fig)
        key[number] = {"found by": kind, "localizations": int(len(f)), "first_frame": int(f.min()),
                       "last_frame": int(f.max()), "x_px": float(np.mean(xr) / PX), "y_px": float(np.mean(yr) / PX)}
    with open(out / "key.json", "w") as fh:
        json.dump(key, fh, indent=1)
    print("panels", len(picks), "pools", {k: len(v) for k, v in pools.items()},
          "walkers", {"netfit": len(wn), "Fit moving spots": len(wf)})
