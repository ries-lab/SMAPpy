"""What the GFP half's passing spots are, movie 6 against a simulation, with
the 7 px box: each passing spot (inside the circle, its laser's frames)
linked into tracks (300 nm, memory 3, no minimum length), and per track its
length, its photons, how far it moves (the spread of its positions) and how
much of it the dynamic layer keeps (its photons there over raw: a static
spot is mostly in the running median and so mostly gone).

    python benchmarks/kinesin_sim/gfp_spots.py real
    python benchmarks/kinesin_sim/gfp_spots.py NAME     # NAME.sim.yaml in $KINESIN_SIM_OUT

Reads the fits `real_dynamic.py` / `gfp_tune.py` wrote (they are fitted
again here when absent) and prints quantiles per class of track length.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import run_sim

PX = compare.PX


def passing(locs, ch, parity, inside):
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "photons", "background",
                                          "sigma_nm", "xy_err_nm", "logl_rel", "camera_channel")}
    keep = ((g["camera_channel"] == ch) & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"])
            & (g["xy_err_nm"] <= compare.FILTER["xy_err_nm"]) & (g["logl_rel"] >= compare.FILTER["logl_rel"])
            & (g["sigma_nm"] <= compare.FILTER["sigma_nm"]))
    return {k: v[keep] for k, v in g.items()}


def describe(p, n_frames, area_um2, label):
    from smappy import traces as T
    from smappy.tracking.link import link_tracks
    f = p["frame"] // 2
    tid, _ = link_tracks(p["x_nm"], p["y_nm"], f, max_jump_nm=300.0, memory=3, min_length=1)
    r = T.runs(tid, f)
    xs, ys, ph = p["x_nm"][r.order], p["y_nm"][r.order], p["photons"][r.order]
    n = r.n
    spread = np.array([np.hypot(xs[a:a + k].std(), ys[a:a + k].std()) for a, k in zip(r.start, n)])
    bright = np.array([np.median(ph[a:a + k]) for a, k in zip(r.start, n)])
    print(f"{label}: {len(p['x_nm'])} passing spots, {len(n)} tracks; "
          f"{len(p['x_nm']) / n_frames / area_um2:.3f} per frame and um^2")
    print(f"   {'length':>10s} {'tracks':>7s} {'spots':>7s} {'/100um2':>8s} {'photons p25/50/75':>22s} {'spread nm p50':>14s}")
    for lo, hi in ((1, 1), (2, 4), (5, 14), (15, 49), (50, 10 ** 6)):
        m = (n >= lo) & (n <= hi)
        if not m.any():
            continue
        q = np.percentile(bright[m], [25, 50, 75])
        print(f"   {lo:>4d}-{min(hi, 9999):<5d} {m.sum():7d} {n[m].sum():7d} {100 * m.sum() / area_um2:8.1f} "
              f"{q[0]:7.0f}{q[1]:7.0f}{q[2]:7.0f}   {np.median(spread[m]):12.0f}")
    print(f"   photons of all spots p10/25/50/75/90: {np.percentile(p['photons'], [10, 25, 50, 75, 90]).round()}"
          f"  background p50 {np.median(p['background']):.0f}")


def real():
    out = run_sim.OUT
    import real_dynamic as R

    from smappy.io.formats import load
    path = out / "real6_raw7.locs.hdf5"
    if path.exists():
        locs = load(str(path))
    else:
        from smappy.io.formats import save
        locs = R.fit(compare.MOVIE, False)
        save(locs, str(path))
    f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
    left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
    for ch, (cx, cy, r) in compare.CIRCLES.items():
        parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
        inside = (lambda x, y, cx=cx, cy=cy, r=r:
                  np.hypot(x / PX - compare.ROI[0] - cx, y / PX - compare.ROI[1] - cy) <= r)
        describe(passing(locs, ch, parity, inside), int(f.max() // 2 + 1),
                 np.pi * (r * PX / 1000) ** 2, f"movie 6 half {ch}")


def sim(name):
    import dynamic

    from smappy.io.formats import load, save
    from smappy.simulate.camera import illumination_discs
    from smappy.simulate.source import read_recipe
    out = run_sim.OUT
    recipe = out / f"{name}.sim.yaml"
    path = out / f"{name}_raw7.locs.hdf5"
    if path.exists():
        locs = load(str(path))
    else:
        locs = dynamic.fit(recipe, recipe, 7, 1.2)
        save(locs, str(path))
    settings = read_recipe(recipe)
    lasers = settings.acquisition.lasers(settings.n_frames)
    for ch, (centre, radius_px) in enumerate(illumination_discs(settings)):
        parity = int(np.flatnonzero(lasers == ch + 1)[0] % 2)
        inside = (lambda x, y, c=centre, r=radius_px: np.hypot(x / PX - c[0], y / PX - c[1]) <= r)
        describe(passing(locs, ch, parity, inside), settings.n_frames // 2,
                 np.pi * (radius_px * PX / 1000) ** 2, f"{name} half {ch}")


if __name__ == "__main__":
    real() if sys.argv[1] == "real" else sim(sys.argv[1])
