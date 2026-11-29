"""The kinesin simulator against M5's movie: the same fit and statistics for
both, inside the illuminated circle only.

Both movies are fitted alike -- Gaussian 2D, the chip read as two channels,
detection cutoff 1.2, nothing after the fit -- and each half is taken in its
own laser's frames, inside its illuminated circle: outside it is excitation
leaking past the field stop, which neither the analysis nor the simulator is
about.  Per half: localizations per frame and um^2 passing a quality filter
(xy_err_nm <= 25, logl_rel >= -2, sigma_nm <= 250), their photons and
background, the share passing, tracks linked at 300 nm with memory 3 and at
least 5 localizations (their median length, the share of localizations in
one), walkers per 100 um^2 (displacement >= 400 nm, eccentricity >= 3,
steadily progressing; with the frames shuffled, the chance count) and the
fading over the movie inside the circle (bleaching).

The walking test is that of the assistant's kinesin_dualcolor study,
copied: `steady`.

    python benchmarks/kinesin_sim/compare.py real [MOVIE]       # fit and measure movie 6
    python benchmarks/kinesin_sim/compare.py sim RECIPE.sim.yaml # fit and measure a simulation
    python benchmarks/kinesin_sim/compare.py table               # both, side by side
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# this tree's smappy, not the one installed from another checkout
sys.path.insert(0, str(HERE.parents[1] / "src"))
MOVIE = Path("/Users/ries/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/smappy test/"
             "Nestor_KinesinTracking_DualColor/261126_NC_hU2OS_674_M5/"
             "hU2OS_674_Alternate_640i10_488i3_6/hU2OS_674_Alternate_640i10_488i3_MMStack_Pos0.ome.tif")
PX = 105.6
#: the real movie's illuminated circles, frame px (crops.json), and its camera ROI's corner
CIRCLES = {0: (139.2, 132.2, 135.9), 1: (833.8, 169.8, 120.0)}
ROI = (572, 992)
FILTER = {"xy_err_nm": 25.0, "logl_rel": -2.0, "sigma_nm": 250.0}
MIN_DISPLACEMENT_NM, MIN_ECCENTRICITY, MIN_PROGRESS, MAX_JUMP_SHARE = 400.0, 3.0, 0.8, 0.5


def fit(path, layout=None, cutoff=1.2):
    from smappy.plugins import Context
    from smappy.plugins.fit import GaussianFit, GaussianFitSettings
    s = GaussianFitSettings()
    s.source.path = str(path)
    s.channels.split = "two channels"
    if layout:
        s.channels.layout, s.channels.main_channel = layout
    s.detection.cutoff = cutoff
    s.output.save = False
    s.finish = type(s.finish)()
    return GaussianFit().run(Context(), s).locs


def steady(x, y, f):
    """A track that progresses: its place along the line from its first to its
    last point rises with time, and no one jump makes most of the way."""
    from scipy.stats import spearmanr
    d = np.array([x[-1] - x[0], y[-1] - y[0]])
    disp = np.hypot(*d)
    along = ((x - x[0]) * d[0] + (y - y[0]) * d[1]) / disp
    return (spearmanr(f, along)[0] >= MIN_PROGRESS
            and np.hypot(np.diff(x), np.diff(y)).max() <= MAX_JUMP_SHARE * disp)


def walkers(x, y, f):
    from smappy import traces as T
    from smappy.tracking.link import link_tracks
    tid, _ = link_tracks(x, y, f, max_jump_nm=300.0, memory=3, min_length=5)
    r = T.runs(tid, f)
    xs, ys, fs = x[r.order], y[r.order], f[r.order].astype(float)
    st = T.statistics(r, xs, ys, fs)
    ok = (st["displacement_nm"] >= MIN_DISPLACEMENT_NM) & (st["eccentricity"] >= MIN_ECCENTRICITY)
    walk = [j for j in np.flatnonzero(ok)
            if steady(*(v[r.start[j]:r.start[j] + r.n[j]] for v in (xs, ys, fs)))]
    return tid, r, walk


def half_stats(locs, ch, parity, inside, area_um2):
    """One half's numbers, in the frames of its laser (``parity``), within
    the circle (``inside(x_nm, y_nm)``, chip coordinates)."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "photons", "background",
                                          "sigma_nm", "xy_err_nm", "logl_rel", "camera_channel")}
    own = (g["camera_channel"] == ch) & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"])
    other = (g["camera_channel"] == ch) & (g["frame"] % 2 != parity) & inside(g["x_nm"], g["y_nm"])
    keep = own & (g["xy_err_nm"] <= FILTER["xy_err_nm"]) & (g["logl_rel"] >= FILTER["logl_rel"]) \
        & (g["sigma_nm"] <= FILTER["sigma_nm"])
    n_frames = int(g["frame"].max() // 2 + 1)
    x, y, f = g["x_nm"][keep], g["y_nm"][keep], g["frame"][keep] // 2
    tid, r, walk = walkers(x, y, f)
    rng = np.random.default_rng(0)
    _, _, walk_shuffled = walkers(x, y, rng.permutation(n_frames)[f])
    # fading inside the circle: the kept spots' photons summed per frame, first tenth against last
    per = np.bincount(f, weights=g["photons"][keep], minlength=n_frames)
    tenth = max(n_frames // 10, 1)
    return {"locs_per_frame_um2": keep.sum() / n_frames / area_um2,
            "photons_median": float(np.median(g["photons"][keep])),
            "background_median": float(np.median(g["background"][keep])),
            "pass_share": keep.sum() / max(own.sum(), 1),
            "track_length_median": float(np.median(r.n)) if len(r.n) else 0.0,
            "linked_share": float((tid > 0).mean()) if len(tid) else 0.0,
            "walkers_per_100um2": 100 * len(walk) / area_um2,
            "walkers_shuffled_per_100um2": 100 * len(walk_shuffled) / area_um2,
            "fits_in_other_frames": int(other.sum()), "fits_in_own_frames": int(own.sum()),
            "fading_last_over_first": float(per[-tenth:].mean() / max(per[:tenth].mean(), 1e-9))}


def real_stats(locs):
    """Movie 6: the GFP frames those in which the left half has more fits."""
    f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
    left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
    out = {}
    for ch, (cx, cy, r) in CIRCLES.items():
        parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
        inside = (lambda x, y, cx=cx, cy=cy, r=r:
                  np.hypot(x / PX - ROI[0] - cx, y / PX - ROI[1] - cy) <= r)
        out[ch] = half_stats(locs, ch, parity, inside, np.pi * (r * PX / 1000) ** 2)
    return out


def sim_stats(locs, recipe):
    """A simulation: each colour's frames from its recipe, its discs from the
    recipe's illumination (the whole half when it has none)."""
    from smappy.simulate.camera import illumination_discs
    from smappy.simulate.source import read_recipe
    settings = read_recipe(recipe)
    lasers = settings.acquisition.lasers(settings.n_frames)
    out = {}
    for ch, (centre, radius_px) in enumerate(illumination_discs(settings)):
        parity = int(np.flatnonzero(lasers == ch + 1)[0] % 2)
        inside = (lambda x, y, c=centre, r=radius_px: np.hypot(x / PX - c[0], y / PX - c[1]) <= r)
        out[ch] = half_stats(locs, ch, parity, inside, np.pi * (radius_px * PX / 1000) ** 2)
        out[ch]["classes"] = truth_breakdown(locs, recipe, ch, parity, inside)
    return out


def truth_breakdown(locs, recipe, ch, parity, inside):
    """Which simulated class each fit of one half came from: the nearest true
    spot drawn in that frame and colour within 200 nm, its component, among the
    fits that pass and those that do not (-1: none near, noise or a smear)."""
    from scipy.spatial import cKDTree

    from smappy.io.tiff import open_stack
    truth = open_stack(recipe).truth()
    t = {k: np.asarray(truth[k]) for k in ("frame", "x_nm", "y_nm", "channel", "component", "photons")}
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "xy_err_nm",
                                          "logl_rel", "sigma_nm")}
    own = (g["camera_channel"] == ch) & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"])
    keep = (g["xy_err_nm"] <= FILTER["xy_err_nm"]) & (g["logl_rel"] >= FILTER["logl_rel"]) \
        & (g["sigma_nm"] <= FILTER["sigma_nm"])
    # the truth is in the main half's coordinates; a second-half fit is put there by the map
    from smappy.simulate.camera import split_layout
    from smappy.simulate.source import read_recipe
    settings = read_recipe(recipe)
    x, y = g["x_nm"].copy(), g["y_nm"].copy()
    if ch == 1:
        h = np.asarray(split_layout(settings)["transformation"], float)
        px = np.c_[x / PX, y / PX, np.ones(len(x))] @ h.T
        x, y = px[:, 0] / px[:, 2] * PX, px[:, 1] / px[:, 2] * PX
    component = np.full(len(x), -1)
    for f in np.unique(g["frame"][own]):
        rows = np.flatnonzero(own & (g["frame"] == f))
        tm = (t["frame"] == f) & (t["channel"] == ch + 1)
        if not tm.any():
            continue
        d, i = cKDTree(np.c_[t["x_nm"][tm], t["y_nm"][tm]]).query(np.c_[x[rows], y[rows]])
        component[rows[d < 200]] = t["component"][tm][i[d < 200]]
    names = truth.metadata.get("components", [])
    out = {}
    for label, sel in (("passing", own & keep), ("rejected", own & ~keep)):
        counts = {(names[c] if 0 <= c < len(names) else "none"): int(np.sum(component[sel] == c))
                  for c in range(-1, len(names))}
        out[label] = counts
    return out


ROWS = ("locs_per_frame_um2", "photons_median", "background_median", "pass_share",
        "track_length_median", "linked_share", "walkers_per_100um2", "fading_last_over_first")


def table(real, sim):
    lines = [f"{'':24s} {'GFP real':>9s} {'sim':>9s} {'ratio':>6s}  {'far-red real':>12s} {'sim':>9s} {'ratio':>6s}"]
    for k in ROWS:
        cells = []
        for ch in ("0", "1"):
            a, b = real[ch][k], sim[ch][k]
            cells.append(f"{a:9.3g} {b:9.3g} {b / a if a else float('nan'):6.2f}")
        lines.append(f"{k:24s} " + "  ".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "real":
        locs = fit(sys.argv[2] if len(sys.argv) > 2 else MOVIE)
        json.dump(real_stats(locs), open(HERE / "real_stats.json", "w"), indent=1, default=float)
    elif what == "sim":
        recipe = Path(sys.argv[2])
        locs = fit(recipe, layout=("right-left mirrored", "left"))
        out = sim_stats(locs, recipe)
        json.dump(out, open(recipe.with_suffix("").with_suffix(".stats.json"), "w"), indent=1,
                  default=float)
        print(json.dumps(out, indent=1, default=float))
    elif what == "table":
        real = json.load(open(HERE / "real_stats.json"))
        sim = json.load(open(sys.argv[2]))
        print(table(real, sim))
