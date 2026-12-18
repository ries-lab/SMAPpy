"""Drift-correct a saved localization file with COMET.

    smappy-drift OUT.hdf5 [--filter FIELD LO HI]... [--frames-per-window 500]

The drift is estimated from the localizations that pass the filters -- give the
same limits you would use in the viewer -- and then subtracted from *all* of
them.  The result is written next to the input as ``..._driftc.hdf5``, with the
drift curve stored in the file.

COMET is vendored, trimmed, in ``smappy._comet``.
"""
import argparse


import sys

from ..drift import (TRANSFORMATIONS, DriftSettings, correct_drift,
                     drift_corrected_path,
                     estimate_cost, save_drift_corrected)
from ..rcc import RCCSettings, estimate_drift_rcc
from ..filter import LocFilter
from ..io.hdf5 import load_localizations


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", help="localizations saved by smappy-fit")
    p.add_argument("--out", default=None, help="output file (default: ..._driftc.hdf5)")
    p.add_argument("--filter", nargs=3, action="append", default=[],
                   metavar=("FIELD", "MIN", "MAX"),
                   help="estimate only from localizations in this range; "
                        "'-' is unbounded.  Repeatable, e.g. "
                        "--filter xy_err_nm - 20 --filter logl_rel -2 -")

    p.add_argument("--frames-per-window", type=int, default=DriftSettings.segmentation_var,
                   help="time window size in frames, with --per-window "
                        "(default %(default)d)")

    p.add_argument("--max-drift", type=float, default=300.0,
                   help="largest expected drift in nm, also the neighbour "
                        "search radius (default 300)")
    p.add_argument("--target-sigma", type=float, default=DriftSettings.target_sigma_nm,
                   help="length scale the refinement stops at, in nm "
                        "(default %(default)g)")
    p.add_argument("--z-width", type=float, default=DriftSettings.sigma_z_factor,
                   help="that length scale in z, as a multiple of the lateral "
                        "one (default %(default)g)")
    p.add_argument("--no-z", action="store_true",
                   help="estimate lateral drift only, even for a 3D dataset")
    p.add_argument("--pixelsize", type=float, default=None,
                   help="nm per pixel, if the file is in pixels and does not "
                        "record it")
    p.add_argument("--ftol", type=float, default=DriftSettings.optimizer_ftol,
                   help="L-BFGS-B relative tolerance (default %(default)g; "
                        "COMET's own 2e-13 is ~2.7x slower for a sub-nm change)")
    p.add_argument("--rcc", action="store_true",
                   help="estimate by redundant cross-correlation of rendered "
                        "time windows instead of COMET; an independent method, "
                        "useful as a second opinion on a drift curve")
    p.add_argument("--rcc-windows", type=int, default=RCCSettings.n_timepoints,
                   help="time windows for --rcc (default %(default)d)")
    p.add_argument("--per-window", action="store_true",
                   help="fit one free drift vector per time window instead of "
                        "the default spline in time")
    p.add_argument("--ungrouped", action="store_true",
                   help="estimate from every localization instead of one per "
                        "blink (slower, and measurably noisier)")
    p.add_argument("--knot-frames", type=int, default=None,
                   help="spline coefficient spacing in frames (default: chosen "
                        "from the data, where the two halves of the field agree best)")
    p.add_argument("--transformation", default="shift",
                   choices=list(TRANSFORMATIONS),
                   help="what changes over time besides the position, each "
                        "parameter a spline (default %(default)s)")
    p.add_argument("--no-weights", action="store_true",
                   help="count every pair alike instead of by the "
                        "localizations' precisions (COMET as published)")
    p.add_argument("--no-error-bar", action="store_true",
                   help="skip the estimates from each half of the field, "
                        "which double the run and say the curve's noise")
    p.add_argument("--qc", action="store_true",
                   help="discard time windows whose estimate does not beat the "
                        "no-correction overlap, and interpolate across them")
    p.add_argument("--plot", action="store_true", help="show the drift curve")
    p.add_argument("--yes", action="store_true",
                   help="do not ask before a run the cost estimate calls slow")
    a = p.parse_args()

    locs = load_localizations(a.file)
    print(locs)

    ranges = {field: (_bound(lo), _bound(hi)) for field, lo, hi in a.filter}
    keep = LocFilter(locs, **ranges) if ranges else None
    if keep is not None:
        print(f"estimating from {len(keep.indices)} of {len(locs)} localizations "
              + ", ".join(f"{f} in [{lo}, {hi}]" for f, (lo, hi) in ranges.items()))

    settings = DriftSettings(
        segmentation_var=a.frames_per_window,
        max_drift_nm=a.max_drift, target_sigma_nm=a.target_sigma,
        sigma_z_factor=a.z_width, use_z=False if a.no_z else None,
        optimizer_ftol=a.ftol, group=not a.ungrouped, quality_control=a.qc,
        spline=not a.per_window,
        spline_knot_frames=a.knot_frames, transformation=a.transformation,
        precision_weights=not a.no_weights, split_half=not a.no_error_bar)

    if a.rcc:
        drift = estimate_drift_rcc(
            locs, RCCSettings(n_timepoints=a.rcc_windows,
                              use_z=False if a.no_z else None,
                              split_half=not a.no_error_bar),
            select=keep, pixelsize_nm=a.pixelsize, display=True)
        corrected = drift.apply(locs, a.pixelsize)
    else:
        cost = estimate_cost(locs, settings, select=keep, pixelsize_nm=a.pixelsize)
        print(cost)
        question = cost.question()
        if question and not a.yes:
            if not sys.stdin.isatty():
                raise SystemExit(
                    f"{question}\n\nRefusing to start unattended; pass --yes "
                    f"to run it anyway.")
            if input("continue? [y/N] ").strip().lower() not in ("y", "yes"):
                raise SystemExit("not run")
        corrected, drift = correct_drift(locs, settings, select=keep,
                                         pixelsize_nm=a.pixelsize, display=True)
    print(drift)

    out = save_drift_corrected(a.out or drift_corrected_path(a.file), corrected, drift)
    print(f"wrote {out}")

    if a.plot:
        import matplotlib.pyplot as plt
        drift.plot()
        plt.show()


def _bound(value):
    return None if value in ("-", "", "none") else float(value)


if __name__ == "__main__":
    main()
