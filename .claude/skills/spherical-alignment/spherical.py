"""Spherical aberration over a series of bead stacks, and where to set the correction collar.

    spherical.py fit --out series.jsonl --na 1.49 --wavelength 680 [--pixel 102,108] 0.17=a.tif 0.19=b.tif ...
    spherical.py targets series.jsonl --depths 0 300 --medium 1.345 --pdf series.pdf

``fit`` learns a pupil per stack exactly as the PSF calibration window does (`smappy.calibrate.pupil`) and appends a
line of JSON per stack: the Zernikes in nm rms (Noll), the ring balance B and the peak height the window shows.
``targets`` puts straight lines through the series -- how the higher sphericals follow Z11 when the collar is turned
-- and simulates emitters at each depth along them: the Z11 with the brightest PSF, and the Z11 and B that *beads on
the coverslip* show there, which is what one can set.  A label (``0.17=``) is the collar's reading, or left out.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SPHERICAL = (11, 22, 37, 56)            #: Noll: 1st to 4th spherical
#: peaks this close to the best are as good: the bead-to-bead scatter hides a smaller difference
AS_GOOD = 0.99


def learn(path, options: dict):
    """The window's fit of one stack; ``options`` as `fit` writes them."""
    from smappy.calibrate.pupil import (
        BeadSettings,
        OpticsSettings,
        RunSettings,
        run_calibration,
    )
    optics = OpticsSettings(NA=options["na"], wavelength_nm=options["wavelength"], n_immersion=options["immersion"],
                            n_medium=options["medium"], pixel_x_nm=options["pixel"][0], pixel_y_nm=options["pixel"][1])
    beads = BeadSettings(bead_diameter_nm=options["bead"], z_range_nm=options["z_range"])
    return run_calibration([path], False, optics, beads, run=RunSettings(save_model=False)).cal


def measured(cal) -> dict:
    from uipsf.diagnostics.figures import ring_balance, spherical_peak, zernikes
    modes, values, _ = zernikes(cal)
    nm = cal.model.channels[0].psf.grid.optics.wavelength_nm / (2 * math.pi)
    return {"nm": {str(j): round(float(v) * nm, 2) for j, v in zip(modes, values)}, "balance": ring_balance(cal),
            "peak": spherical_peak(cal), "beads": len(cal.beads.used), "stop": cal.result.stop_reason}


def lines(rows: list[dict]) -> dict[int, np.ndarray]:
    """{Noll j: (slope, value at Z11 = 0)} of each higher spherical the fits have, against Z11."""
    z11 = np.array([r["nm"]["11"] for r in rows])
    if len(rows) < 3 or np.ptp(z11) < 15:
        raise SystemExit("three stacks or more, over 15 nm of Z11 at least, are needed for the lines: turn the collar further")
    return {j: np.polyfit(z11, [r["nm"][str(j)] for r in rows], 1)
            for j in SPHERICAL[1:] if all(str(j) in r["nm"] for r in rows)}


def on_line(z11: float, fitted: dict) -> dict[int, float]:
    return {11: z11, **{j: float(np.polyval(c, z11)) for j, c in fitted.items()}}


def best(z11, peak) -> tuple[float, float, float]:
    """(Z11 of the highest peak, and the range about it within `AS_GOOD`), interpolated."""
    from scipy.interpolate import CubicSpline
    fine = np.linspace(z11[0], z11[-1], 1001)
    p = CubicSpline(z11, peak)(fine)
    ok = fine[p >= AS_GOOD * p.max()]
    return float(fine[p.argmax()]), float(ok[0]), float(ok[-1])


def with_phase(cal, nm: dict[int, float], model=None):
    """``cal`` with these spherical aberrations (nm rms) and no others, for `ring_balance` and `sample_psf`."""
    import torch

    from uipsf.diagnostics.figures import _shared
    model = model or cal.model
    pupil = cal.model.channels[0].psf.pupil
    scale = 2 * math.pi / cal.model.channels[0].psf.grid.optics.wavelength_nm
    shared = {k: torch.as_tensor(v).detach() for k, v in _shared(cal).items()}
    phase = torch.zeros_like(shared["pupil.phase"])
    for j, v in nm.items():
        phase[list(pupil.phase_modes).index(j)] = v * scale
    return SimpleNamespace(model=model, shared={**shared, "pupil.phase": phase}, crlb={})


def emitter_peak(source, depth_nm: float) -> float:
    """The brightest pixel, over focus, of a point ``depth_nm`` above the coverslip."""
    from uipsf.export.model_file import sample_psf
    z = np.arange(-1500.0, 1501.0, 50.0)
    at = np.stack([0 * z, 0 * z, z], -1)
    stack = sample_psf(source.model, source.shared, at, 9, depth_nm=np.full(len(z), float(depth_nm))).double().numpy()
    top = stack.reshape(len(z), -1).max(1)
    k = int(np.clip(top.argmax(), 1, len(z) - 2))
    bend, slope, height = np.polyfit([-1, 0, 1], top[k - 1:k + 2], 2)
    return float(height - slope ** 2 / (4 * bend))


def fit(args) -> None:
    options = {"na": args.na, "wavelength": args.wavelength, "immersion": args.immersion, "medium": args.bead_medium,
               "pixel": [args.pixel[0], args.pixel[-1]], "bead": args.bead, "z_range": args.z_range}
    for item in args.stacks:
        label, eq, path = item.partition("=")
        try:
            label = float(label) if eq else None
        except ValueError:                      # an "=" of the path's own
            label = None
        path = path if label is not None else item
        row = dict(path=path, label=label, options=options, **measured(learn(path, options)))
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        n = row["nm"]
        print(f"{label or ''}\t{row['beads']} beads\t" + "  ".join(f"Z{j} {n[str(j)]:.0f}" for j in SPHERICAL if str(j) in n)
              + f"\tB {row['balance']:+.2f}\tpeak {row['peak']:.2f}\tcoma {math.hypot(n['7'], n['8']):.0f}"
              f"\tastigmatism {math.hypot(n['5'], n['6']):.0f}\t{row['stop']}", flush=True)


def targets(args) -> None:
    rows = [json.loads(line) for line in Path(args.results).read_text().splitlines()]
    if any(r["options"] != rows[0]["options"] for r in rows):
        raise SystemExit("the stacks were fitted with different optics: fit the series again with the same")
    fitted = lines(rows)
    for j, (slope, zero) in fitted.items():
        print(f"Z{j} = {zero:.1f} + {slope:.2f} Z11")
    labels = [r["label"] for r in rows]
    collar = (np.polyfit([r["nm"]["11"] for r in rows], labels, 1)
              if None not in labels and len(set(labels)) > 2 else None)
    middle = min(rows, key=lambda r: abs(r["nm"]["11"]))
    cal = learn(middle["path"], middle["options"])
    emitters = learn(middle["path"], {**middle["options"], "medium": args.medium}).model   # its pupil is not used
    low, high = (r["nm"]["11"] for r in (min(rows, key=lambda r: r["nm"]["11"]), max(rows, key=lambda r: r["nm"]["11"])))
    grid = np.linspace(min(low, 0) - 15, high + 15, 13)
    from uipsf.diagnostics.figures import ring_balance
    balance = np.array([ring_balance(with_phase(cal, on_line(z, fitted))) for z in grid])
    curves = {}
    for depth in args.depths:
        perfect = emitter_peak(with_phase(cal, {}, emitters), depth)
        peak = np.array([emitter_peak(with_phase(cal, on_line(z, fitted), emitters), depth) for z in grid]) / perfect
        z, lo, hi = best(grid, peak)
        curves[depth] = (peak, z)
        b = np.interp([z, lo, hi], grid, balance)
        ends = grid[[0, -1]]
        edge = "" if not np.isclose([lo, hi], ends).any() else (
            "  AT THE EDGE of the series, which must go further to find the best"
            if np.abs(z - ends).min() < 0.1 * np.ptp(grid) else "  (the range goes on beyond the series)")
        print(f"{depth:.0f} nm deep: beads at Z11 {z:.0f} ({lo:.0f} to {hi:.0f}), B {b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}), "
              f"peak {peak.max():.2f} of the unaberrated" + (f", collar about {np.polyval(collar, z):.3f}" if collar is not None else "") + edge)
    if args.pdf:
        draw(args.pdf, rows, fitted, grid, balance, curves)


def draw(path, rows, fitted, grid, balance, curves) -> None:
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13, 4.4), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    z11 = [r["nm"]["11"] for r in rows]
    for j, coefficients in fitted.items():
        dots, = a.plot(z11, [r["nm"][str(j)] for r in rows], "o", label=f"Z{j}")
        a.plot(grid, np.polyval(coefficients, grid), "-", color=dots.get_color(), lw=1)
    b.plot(grid, balance, "k-", lw=1)
    b.plot(z11, [r["balance"] for r in rows], "o")
    b.axhline(0, color="0.8", lw=0.8, zorder=0)
    for depth, (peak, z) in curves.items():
        line, = c.plot(grid, peak, "-", label=f"{depth:.0f} nm deep")
        c.axvline(z, color=line.get_color(), lw=0.8, ls=":")
    for axis, title in ((a, "higher sphericals (nm rms)"), (b, "ring balance B of the beads"), (c, "emitter's peak (1 = unaberrated)")):
        axis.set(title=title, xlabel="Z11 of beads on the coverslip (nm rms)")
        axis.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False)
    c.legend(frameon=False)
    fig.savefig(path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("fit")
    p.add_argument("stacks", nargs="+", help="LABEL=PATH, the collar's reading and the stack, or PATH")
    p.add_argument("--out", required=True)
    p.add_argument("--na", type=float, required=True)
    p.add_argument("--wavelength", type=float, required=True, help="the beads' emission, nm")
    p.add_argument("--pixel", type=lambda s: [float(v) for v in s.split(",")], default=[None], help="nm, X or X,Y; default the file's or the database's")
    p.add_argument("--immersion", type=float, default=1.518)
    p.add_argument("--bead-medium", type=float, default=1.333, help="the index the beads lie in")
    p.add_argument("--bead", type=float, default=100.0, help="diameter, nm")
    p.add_argument("--z-range", type=float, default=1000.0, help="the stack used, plus and minus, nm")
    p.set_defaults(run=fit)
    p = sub.add_parser("targets")
    p.add_argument("results")
    p.add_argument("--depths", type=float, nargs="+", default=[0.0, 300.0])
    p.add_argument("--medium", type=float, default=1.345, help="the index the emitters lie in; 1.345: blinking buffer")
    p.add_argument("--pdf")
    p.set_defaults(run=targets)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
