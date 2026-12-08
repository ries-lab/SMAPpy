"""A Gaussian beam's z stack on the lab's scanning microscope, the detector wide open: the beam's NA behind an
iris, its fill, polarisation and aberrations learnt from one bead (C2 of docs/uipsf/scanned-psfs.md §9).

    python benchmarks/uipsf/real/confocal_gauss_stack.py STACK.tif \\
        [--n-med 1.33] [--bead-radius 50] [--flip] [--modes 5-11] [--starts 2] \\
        [--out benchmarks/uipsf/results/confocal_gauss_stack.jsonl] [--figures DIR]

The file (2026-12-02, PhaseFLUX on Micro-Manager, not in git): 41 planes of 67 x 62 scan positions, z from -2 to
+2 µm in 100 nm steps, the SLM bypassed, a 2 mm pinhole (taken as open: `ScannedBeamPSF`, no detection model) and
a 1.1 mm iris in the excitation path.  The scan step is the frames' ``Confocal-StepX/Y`` (0.02 / 0.0141 V) times
the scanner's calibration (1324 / 1907 nm/V, the folder's meta file): 26.5 x 26.9 nm.  Read through SMAPpy's
`open_stack`: tifffile's Micro-Manager reader follows a broken index map in these files and returns planes with
the frames' JSON metadata in their first rows.

The optics are the user's (2026-12-03): 640 nm excitation, an oil objective of NA 1.45.  **The iris cuts the beam**,
so the excitation's NA is learnt (`MinimalPupil` with ``learn_na``, between 0.5 and the objective's).  The iris is
overfilled (the user's): the beam is flat on it, and `MinimalPupil`'s γ (cos θ^γ) is left free to take what
illumination falls off towards the rim; ``--fill gauss`` learns a Gaussian fill and its centre instead.
Unknown and scanned over by the options: the medium,
the bead's size, and the stack's direction (``--flip``: the piezo moves the sample, not the objective).

**What is free**: the pupil phase (Noll ``--modes``, rad at 640 nm), the NA, γ, the polarisation ellipse (angle
and ellipticity: the input's polarisation is not known), the bead's xyz, its photons with a smooth bleaching curve
(``--bleach-order``, the counts fall 4.4x over the stack) and one background.  The first scan column is masked
(the flyback's).  Poisson likelihood by L-BFGS through autograd, as `confocal_bead.py`.

``--line-background`` (2026-12-03, a Gaussian scan with an open pinhole and ~1500 counts of background that
jumps between scan lines): a background per plane and line and a slope along x per plane, added to the beam's
image, the turnaround columns at both ends masked.  How to run and judge these fits for every pattern:
`.claude/skills/scanned-beads/SKILL.md`.

The fit, its numbers and its figures are `uipsf.workflows.scan_beads` and `uipsf.diagnostics.scan_figures`
(December 2026), which SMAPpy's *Scanned beam calibration* runs too; this is their command line, the options and
the result lines as they were.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

#: the scanner's calibration, nm per volt (x, y): the folder's meta file, 2026-11-27
NM_PER_V = (1324.0, 1907.0)


def read(path):
    """The stack (counts), its scan step (nm, x and y: ``Confocal-StepX/Y`` in volts times `NM_PER_V`), each
    plane's z_pos (nm, from the frame's event) and the SLM's label."""
    from smappy.calibrate.scanned import read_scan
    s = read_scan(path, NM_PER_V)
    return s.stack, s.step_nm, s.z_nm, s.slm


def options(args):
    from uipsf.workflows.scan_beads import ScanOptions, parse_modes
    background = "per line" if args.line_background else "line ends" if args.edge_background else "one"
    return ScanOptions(
        na=args.na, n_imm=args.n_imm, n_med=args.n_med, excitation_nm=args.excitation, emission_nm=args.emission,
        bead_radius_nm=args.bead_radius, scale=args.scale, z_scale=args.z_scale, flip=args.flip,
        z_max_um=args.z_max, modes=parse_modes(args.modes), na_start=args.na_start, na_fixed=args.na_fixed,
        fill=args.fill, hold_gamma=args.hold_gamma, iris=args.iris, iris_z_mm=args.iris_z_mm, f_obj_mm=args.f_obj_mm,
        slm_to_bfp=args.slm_to_bfp, polarisation=args.polarisation, angle_start_deg=args.angle_start,
        mask=args.mask, mask_radius=args.mask_radius, mask_rotation_deg=args.mask_rotation, balance=args.balance,
        apd_um=args.apd_um, pinhole_mag=args.pinhole_mag, per_plane=args.per_plane, bleach_order=args.bleach_order,
        background=background, edge_columns=args.edge_background or 5, hold=tuple(args.hold), grid=args.grid,
        iters=args.iters, rounds=args.rounds, starts=args.starts, correlations=args.correlations)


def save_figures(outdir, fit, tag, pupil=True, dpi=None):
    """The PNGs the report reads: ``<tag>_planes``, ``_sections``, ``_tilt`` and ``_pupil``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from uipsf.diagnostics import scan_figures as sf
    os.makedirs(outdir, exist_ok=True)
    K = fit.stack.shape[0]
    n = len(range(0, K, 2))
    drawn = [("planes", lambda f: sf.draw_planes(f, fit, every=2), (1.25 * n, 4.6), 90),
             ("sections", lambda f: sf.draw_sections(f, fit), (15, 3.4), 80),
             ("tilt", lambda f: sf.draw_tilt(f, fit, deviance=False), (12, 4.2), 110)]
    if pupil:
        drawn.append(("pupil", lambda f: sf.draw_pupil(f, fit), (20, 4.4), 80))
    for name, draw, size, default_dpi in drawn:
        fig = plt.figure(figsize=size, layout="tight")
        draw(fig)
        fig.savefig(os.path.join(outdir, f"{tag}_{name}.png"), dpi=dpi or default_dpi)
        plt.close(fig)


def main():
    from uipsf.workflows.scan_beads import PATTERNS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stack")
    ap.add_argument("--n-med", type=float, default=1.33)
    ap.add_argument("--n-imm", type=float, default=1.518)
    ap.add_argument("--na", type=float, default=1.45, help="the objective's: the learnt NA's upper bound")
    ap.add_argument("--na-start", type=float, default=1.2)
    ap.add_argument("--excitation", type=float, default=640.0)
    ap.add_argument("--bead-radius", type=float, default=50.0)
    ap.add_argument("--scale", type=float, default=1.0, help="the scan step times this: its calibration's check")
    ap.add_argument("--z-scale", type=float, default=1.0, help="the stack's step times this")
    ap.add_argument("--na-fixed", type=float, default=0.0, help="hold the (iris's) NA at this value")
    ap.add_argument("--flip", action="store_true", help="z = +z_pos (the sample moved)")
    ap.add_argument("--modes", default="5-11")
    ap.add_argument("--fill", choices=("flat", "gauss"), default="flat",
                    help="flat: the iris overfilled, γ takes what is left; gauss: a Gaussian fill and centre learnt")
    ap.add_argument("--iris", action="store_true",
                    help="learn an iris (NA and centre) inside the objective's 1.45 in place of a centred NA")
    ap.add_argument("--iris-z-mm", type=float, default=0.0,
                    help="the iris this far before the SLM (mm), its Fresnel shadow on the SLM; 0 a hard disc there")
    ap.add_argument("--f-obj-mm", type=float, default=1.8, help="the objective's focal length")
    ap.add_argument("--slm-to-bfp", type=float, default=4.0, help="SLM to back focal plane magnification")
    ap.add_argument("--apd-um", type=float, default=0.0,
                    help="the APD's diameter, µm: the pinhole (with --pinhole-mag); 0 an open detector")
    ap.add_argument("--pinhole-mag", type=float, default=83.3, help="sample to pinhole plane")
    ap.add_argument("--emission", type=float, default=680.0)
    ap.add_argument("--hold", action="append", default=[],
                    help="hold a coordinate for a profile: 'phase:7=0' (Noll 7), 'iris_centre:1=0', 'ph_off:0=0'")
    ap.add_argument("--correlations", action="store_true",
                    help="the shared parameters' correlations from the Hessian at the optimum")
    ap.add_argument("--mask", choices=PATTERNS, default="none",
                    help="the SLM's pattern: half-moon (PhaseFLUX x / y, its offset across the step line), "
                         "top-hat (z), vortex; its placement learnt")
    ap.add_argument("--balance", action="store_true",
                    help="learn the π region's amplitude against the 0 region's (an unbalanced SLM pattern)")
    ap.add_argument("--mask-radius", type=float, default=0.6, help="the top-hat's start, objective pupil radii")
    ap.add_argument("--mask-rotation", type=float, default=0.0, help="the half-moon's start, degrees")
    ap.add_argument("--polarisation", choices=("elliptical", "linear"), default="elliptical")
    ap.add_argument("--angle-start", type=float, default=0.0, help="the polarisation's angle to start from, deg")
    ap.add_argument("--hold-gamma", action="store_true", help="γ = 0: a flat magnitude")
    ap.add_argument("--bleach-order", type=int, default=2)
    ap.add_argument("--per-plane", action="store_true", help="a free photon count per plane (`PerObservation`)")
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--edge-background", type=int, default=0,
                    help="a background per plane and line held from N columns at each end, linear between them")
    ap.add_argument("--z-max", type=float, default=0.0, help="only the planes within this of z_pos 0, µm")
    ap.add_argument("--line-background", action="store_true",
                    help="a background per plane and scan line and a slope along x per plane, the turnarounds masked")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--starts", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", default=None)
    ap.add_argument("--fig-dpi", type=float, default=None, help="the figures' resolution, for print")
    ap.add_argument("--tag", default="fit", help="the figures' file names start with it")
    ap.add_argument("--redraw-pupil", action="store_true",
                    help="no fit: the pupil figure and the lit-disc aberrations again from --figures/<tag>_params.pt")
    ap.add_argument("--redraw-tilt", action="store_true",
                    help="no fit: the tilt figure again from --figures/<tag>_params.pt")
    args = ap.parse_args()
    from uipsf.workflows.scan_beads import ScanData, cropped, fit_scan, model_for
    stack, step, z, slm = read(args.stack)
    data = ScanData(stack, step, z, slm, args.stack)
    opts = options(args)
    if args.redraw_tilt or args.redraw_pupil:
        p = torch.load(os.path.join(args.figures, f"{args.tag}_params.pt"))
        fit = model_for(data, opts, p)
        if args.redraw_tilt:
            save_figures(args.figures, fit, args.tag, pupil=False, dpi=args.fig_dpi)
            print(json.dumps({"tag": args.tag, "tilt_core": fit.row["tilt"], "tilt": fit.row["tilt_whole"],
                              "centroid_err_nm": [[round(float(x), 1) for x in e]
                                                  for e in fit.tilt_curves[3]]}), flush=True)
        else:
            import matplotlib

            from uipsf.diagnostics import scan_figures as sf
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(20, 4.4), layout="tight")
            sf.draw_pupil(fig, fit)
            fig.savefig(os.path.join(args.figures, f"{args.tag}_pupil.png"), dpi=args.fig_dpi or 80)
            print(json.dumps({"tag": args.tag, "lit": fit.row["lit"]}), flush=True)
        return
    import time
    data = cropped(data, opts)
    best = None
    for seed in range(args.starts):
        t0 = time.time()
        fit = fit_scan(data, opts, seed)
        fit.row["seconds"] = round(time.time() - t0, 1)
        if fit.row.get("no_curvature"):
            print(json.dumps({"no curvature": fit.row["no_curvature"]}), flush=True)
        print(json.dumps(fit.row), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(fit.row) + "\n")
        if best is None or fit.row["half_deviance"] < best.row["half_deviance"]:
            best = fit
    if args.figures:
        save_figures(args.figures, best, args.tag, dpi=args.fig_dpi)
        torch.save(best.p, os.path.join(args.figures, f"{args.tag}_params.pt"))


if __name__ == "__main__":
    main()
