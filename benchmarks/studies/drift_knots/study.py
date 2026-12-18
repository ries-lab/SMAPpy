"""COMET's knot spacing and target sigma, on simulations.

    python benchmarks/studies/drift_knots/study.py knots    # error by spacing, and the choice
    python benchmarks/studies/drift_knots/study.py sigma    # target sigma on filtered tables
    python benchmarks/studies/drift_knots/study.py zwidth   # z width against target sigma
    python benchmarks/studies/drift_knots/study.py zwidth FILE_sml.mat   # the same on a real movie

*knots*: the rms error of the curve against the drift put in, per knot
spacing, for slow drift and for slow drift with a faster wobble, at three
densities -- beside the spacing a split-half cross-validation picks
(`choose`), to see whether it lands where the error is least and never
where the curve is noise.  *sigma*: the error by target sigma on the whole
table and on tables filtered by precision, as a user's filter would leave
them.  The simulation is drift_weights' (its README says how).
"""
import collections
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "drift_weights"))
from study import data, error, truth_curve, with_pinned  # noqa: E402  (drift_weights')

from smappy.drift import DriftSettings, estimate_drift  # noqa: E402

N_FRAMES = 20000
SPACINGS = (250, 500, 1000, 2000, 4000)


def wobble(n_frames, amplitude, period, seed=0):
    """A faster drift on top of the slow one: a sinusoid of ``period``
    frames, its amplitude in nm, x and y out of phase, z half."""
    t = np.arange(n_frames)
    phase = np.random.default_rng(seed + 7).uniform(0, 2 * np.pi)
    s = np.sin(2 * np.pi * t / period + phase)
    c = np.cos(2 * np.pi * t / period + phase)
    return amplitude * np.column_stack([s, c, 0.5 * s])


def moved(locs, extra):
    frame = np.asarray(locs["frame"], int)
    columns = {k: np.asarray(v) for k, v in locs.columns.items()}
    for axis, name in enumerate(("x_nm", "y_nm", "z_nm")):
        columns[name] = columns[name].astype(float) + extra[frame, axis]
    return type(locs)(columns, dict(locs.metadata))


def choose(fits):
    """The spacing a split-half cross-validation picks, from ``fits``:
    spacing -> (whole, half A, half B) curves, each zero mean.

    Each half's curve at a spacing k is the drift plus a bias b(k) that
    both halves share (what k cannot follow) plus its own noise.  Against
    the *other* half at the finest spacing f, |A_k - B_f|^2 is b(k)^2 (less
    the finest's own, small) + n_half(k)^2 + n_half(f)^2: the last term is
    the same for every k, so the k where it is least is where bias and
    noise balance -- for a curve from half the data.  The whole table's
    noise is half that variance, n_half(k)^2 = |A_k - B_k|^2 / 2, so a
    quarter of |A_k - B_k|^2 is taken off to score the whole table's curve.
    """
    finest = min(fits)
    _, af, bf = fits[finest]
    scores = {}
    for k, (_, a, b) in fits.items():
        cross = 0.5 * (np.mean((a - bf) ** 2) + np.mean((b - af) ** 2))
        scores[k] = cross - 0.25 * np.mean((a - b) ** 2)
    return min(scores, key=scores.get), scores


def _zero_mean(curve):
    return curve - curve.mean(0)


def knots(seeds=(1, 2, 3)):
    rows = collections.defaultdict(list)
    chosen = collections.defaultdict(list)
    for seed in seeds:
        for density in (0.01, 0.03, 0.08):
            base, slow = data(seed, n_frames=N_FRAMES, density=density)
            for name, amplitude, period in (("slow", 0, 1), ("wobble 5 nm / 3000 fr", 5, 3000),
                                            ("wobble 15 nm / 1500 fr", 15, 1500)):
                extra = wobble(N_FRAMES, amplitude, period, seed)
                locs, truth = moved(base, extra), slow + extra
                fits = {}
                for k in SPACINGS:
                    d = estimate_drift(locs, DriftSettings(spline_knot_frames=k))
                    fits[k] = (_zero_mean(d.drift), *(_zero_mean(h) for h in d.halves))
                    rows[(f"{name}, density {density}", k)].append(
                        (error(d.drift, truth), d.noise_nm))
                pick, _ = choose(fits)
                chosen[f"{name}, density {density}"].append(pick)
    for case in chosen:
        print(case, " chosen:", chosen[case])
        for k in SPACINGS:
            values = rows[(case, k)]
            e = np.sqrt(np.mean([v[0] ** 2 for v in values], axis=0))
            n = np.sqrt(np.mean([v[1] ** 2 for v in values], axis=0))
            print(f"    knots {k:5d}  error {np.round(e, 2)}  noise {np.round(n, 2)}")


def sigma(seeds=(1, 2, 3)):
    rows = collections.defaultdict(list)
    for seed in seeds:
        for density in (0.02, 0.06):
            locs, truth = data(seed, n_frames=N_FRAMES, density=density)
            err = np.asarray(locs["xy_err_nm"])
            for name, select in (("all", None), ("xy_err < 20", err < 20),
                                 ("xy_err < 10", err < 10), ("xy_err < 6", err < 6)):
                median = float(np.median(err if select is None else err[select]))
                for target in (8, 12, 15, 20, 30):
                    d = estimate_drift(locs, replace(DriftSettings(), target_sigma_nm=float(target)),
                                       select=select)
                    rows[(f"density {density}, {name} (median {median:.1f} nm)",
                          target)].append(error(d.drift, truth))
    for (case, target), values in rows.items():
        e = np.sqrt(np.mean([v ** 2 for v in values], axis=0))
        print(f"{case:42s} target {target:3d}  error {np.round(e, 2)}")


def z_ratio(locs, select=None):
    """The median z precision over the median lateral one: the z width
    that makes the blob as much wider in z as the localizations are."""
    rows = slice(None) if select is None else select
    return float(np.median(np.asarray(locs["z_err_nm"])[rows])
                 / np.median(np.asarray(locs["xy_err_nm"])[rows]))


#: (target sigma, z width); "ratio" is `z_ratio` of the table
Z_OPTIONS = ((30, 1.0), (15, 1.0), (15, 2.0), (15, 3.0), (15, "ratio"))


def _z_rows(rows, name, locs, truth, select, knots):
    ratio = z_ratio(locs, select)
    for target, width in Z_OPTIONS:
        factor = ratio if width == "ratio" else width
        d = estimate_drift(locs, DriftSettings(target_sigma_nm=float(target), sigma_z_factor=factor,
                                               spline_knot_frames=knots, split_half=False),
                           select=select)
        label = f"target {target:2d}, z width {width if width != 'ratio' else f'ratio {ratio:.1f}'}"
        rows[(name, label)].append(error(d.drift, truth))
        print(f"{name:34s} {label:28s} error {np.round(error(d.drift, truth), 2)}", flush=True)


def zwidth(path=None, seeds=(1, 2, 3)):
    rows = collections.defaultdict(list)
    if path is None:
        for seed in seeds:
            for density in (0.02, 0.06):
                locs, truth = data(seed, n_frames=N_FRAMES, density=density)
                err = np.asarray(locs["xy_err_nm"])
                _z_rows(rows, f"sim {density}, all", locs, truth, None, 2000)
                _z_rows(rows, f"sim {density}, xy_err < 10", locs, truth, err < 10, 2000)
            sparse, truth = data(seed, n_frames=N_FRAMES, density=0.02)
            _z_rows(rows, "sim 0.02, 20% pinned in z", with_pinned(sparse, truth, 0.2, seed),
                    truth, None, 2000)
    else:
        from smappy.io.formats import load
        locs = load(path)[0]
        locs = locs[np.flatnonzero(np.asarray(locs["frame"]) < 20000)]
        n = int(np.max(locs["frame"])) + 1
        truth = truth_curve(n, 1.0, 1) + wobble(n, 5, n / 12, 1)
        moved_locs = moved(locs, truth)
        err, photons = np.asarray(locs["xy_err_nm"]), np.asarray(locs["photons"])
        for name, select in (("clathrin, photons > 1000", photons > 1000),
                             ("clathrin, xy_err < 10", err < 10)):
            _z_rows(rows, name, moved_locs, truth, select, 625)
    print()
    for (name, label), values in rows.items():
        e = np.sqrt(np.mean([v ** 2 for v in values], axis=0))
        print(f"{name:34s} {label:28s} error {np.round(e, 2)}")


if __name__ == "__main__":
    {"knots": knots, "sigma": sigma, "zwidth": zwidth}[sys.argv[1]](*sys.argv[2:])
