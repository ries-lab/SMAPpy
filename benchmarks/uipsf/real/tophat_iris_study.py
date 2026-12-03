"""How the iris spoils the top-hat's zero: a simulation, no data.

The z donut (a π top-hat on the SLM) has a zero at the focus only if the light through the π disc cancels the
light around it.  The iris decides what light there is: its size, its centre against the SLM pattern's, and --
because it sits 40-50 mm before the SLM, not in a pupil plane -- its Fresnel shadow, which is brighter in the
middle than at the edge (Fresnel number ≈ 10).  This draws the excitation of an ideal objective (no aberrations,
circular polarisation, π step, top-hat radius as fitted) for

* the iris a hard disc in the SLM's plane, or its shadow from 45 mm before;
* the iris moved off the SLM pattern's centre by 0 to 0.1 objective pupil radii (the scans' fits put it about
  0.05 off);

and reports the zero's depth: the least intensity within 100 nm of the axis, anywhere within ±600 nm of the
focus in z (a step other than π moves the zero along z), over the donut's peak.  The
top-hat radius that best balances each case is searched too, to tell what retuning the pattern recovers.

    python benchmarks/uipsf/real/tophat_iris_study.py OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import confocal_gauss_stack as cgs  # noqa: E402

NA_IRIS = 1.22          # the iris, 1.1 mm at the SLM, ×4
RADIUS = 0.574          # the top-hat's radius in objective pupil radii, as the zpat29px fit found
SHIFTS = (0.0, 0.02, 0.05, 0.1)
XY = np.arange(-300, 301, 15.0)
Z = np.arange(-800, 801, 40.0)


def beam_for(iris_z_mm, radius):
    from uipsf.model import BeamSpec, ExcitationBeam, MaskSpec, MinimalPupil, make_mask, minimal_grid_optics
    from uipsf.optics import Optics
    from uipsf.optics.grid import PupilGrid
    from uipsf.params import Params
    o = Optics(NA=1.45, wavelength_nm=640.0, n_imm=1.518, n_med=1.33, pixel_size_nm=(15.0, 15.0))
    grid = PupilGrid.build(minimal_grid_optics(o), 96, device="cpu", dtype=torch.float64)
    mask = make_mask(MaskSpec(kind="top-hat", radius=radius, free=("centre", "alpha", "radius")), grid,
                     aperture_na=1.45)
    pupil = MinimalPupil(grid, phase_modes=[], na=1.45, held_gamma=0.0, held_ring_h=0.0, learn_na=False, mask=mask)
    pupil = cgs.FresnelIris(pupil, iris_z_mm, 640.0, 1.8 / 4) if iris_z_mm else cgs.IrisPupil(pupil)
    beam = ExcitationBeam(grid, pupil, BeamSpec(polarisation="circular"))
    p = Params(beam.specs(), n_emitters=1, dtype=torch.float64, device="cpu").physical()
    p["iris.na"] = torch.tensor(NA_IRIS, dtype=torch.float64)
    return beam, p


def stack(beam, p, shift):
    p = dict(p)
    p["iris.centre"] = torch.tensor([0.0, shift], dtype=torch.float64)
    with torch.no_grad():
        return beam.intensity(p, (len(XY), len(XY)), (15.0, 15.0), torch.tensor(Z)).numpy()


XY_FINE = np.arange(-100, 101, 4.0)
Z_FINE = np.arange(-600, 601, 8.0)


def zero_depth(beam, p, shift, peak):
    """The least intensity within 100 nm of the axis and ±600 nm of the focus, on a grid of 4 nm (8 nm in z),
    over the donut's peak.  The z range is wide because a step other than π moves the zero along z -- that is
    how the z donut is scanned -- rather than filling it."""
    p = dict(p)
    p["iris.centre"] = torch.tensor([0.0, shift], dtype=torch.float64)
    with torch.no_grad():
        I = beam.intensity(p, (len(XY_FINE), len(XY_FINE)), (4.0, 4.0), torch.tensor(Z_FINE)).numpy()
    zz, yy, xx = np.meshgrid(Z_FINE, XY_FINE, XY_FINE, indexing="ij")
    near = np.sqrt(xx ** 2 + yy ** 2) <= 100
    k = np.argmin(np.where(near, I, np.inf))
    return float(I.flat[k] / peak), (float(xx.flat[k]), float(yy.flat[k]), float(zz.flat[k]))


def matched_radius():
    """The top-hat radius that balances a hard, centred iris in the SLM's plane: the pattern as it would be tuned
    were the iris there."""
    best = None
    for r in np.arange(0.580, 0.600, 0.0025):
        b, q = beam_for(0.0, float(r))
        d, _ = zero_depth(b, q, 0.0, stack(b, q, 0.0).max())
        best = min(best or (d, r), (d, r))
    return float(best[1])


def draw(rows, sections, radius, path, what):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(SHIFTS), figsize=(3.2 * len(SHIFTS), 6.4))
    for i, name in enumerate(("hard disc at the SLM", "shadow from 45 mm")):
        for j, s in enumerate(SHIFTS):
            I = sections[(name, s)]
            yz = I[:, :, len(XY) // 2]                      # the y-z section: the shift is along y
            ax = axs[i, j]
            ax.imshow(np.sqrt(yz / I.max()), extent=(XY[0], XY[-1], Z[-1], Z[0]), aspect="auto", cmap="magma",
                      vmin=0, vmax=1)
            r = next(r for r in rows if r["iris"] == name and r["shift"] == s and r["radius"] == radius
                     and "best_radius" not in r)
            ax.set_title(f"{name}\niris off by {s:.2f}: zero {100 * r['depth']:.3f} % at z {r['at_nm'][2]:+.0f}",
                         fontsize=8.5)
            ax.set_xlabel("y, nm")
            if j == 0:
                ax.set_ylabel("z, nm")
    fig.suptitle(f"Top-hat (z donut), radius {radius:.3f} ({what}), π step, ideal objective.  y-z section, "
                 "√(I / max).  Zero = least intensity within 100 nm of the axis, ±600 nm in z / peak.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    matched = matched_radius()
    print(f"the radius matched to a hard iris at the SLM: {matched:.4f}", flush=True)
    for radius, what, png in ((RADIUS, "as fitted to zpat29px", "tophat_iris.png"),
                              (matched, "matched to a hard iris at the SLM", "tophat_iris_matched.png")):
        sections = {}
        for name, zmm in (("hard disc at the SLM", 0.0), ("shadow from 45 mm", 45.0)):
            beam, p = beam_for(zmm, radius)
            for s in SHIFTS:
                I = stack(beam, p, s)
                d, where = zero_depth(beam, p, s, I.max())
                rows.append(dict(iris=name, shift=s, radius=round(radius, 4), depth=d, at_nm=where, case=what))
                sections[(name, s)] = I
                print(f"{what:34s} {name:22s} off {s:.2f}: zero {100 * d:.3f} % at {where}", flush=True)
        draw(rows, sections, round(radius, 4), out / png, what)
    for name, zmm in (("hard disc at the SLM", 0.0), ("shadow from 45 mm", 45.0)):
        for s in (0.0, 0.05):                     # the top-hat radius that balances each case best
            best = None
            for r in np.arange(0.55, 0.63, 0.005):
                b, q = beam_for(zmm, float(r))
                d, _ = zero_depth(b, q, s, stack(b, q, s).max())
                best = min(best or (d, r), (d, r))
            rows.append(dict(iris=name, shift=s, radius=round(float(best[1]), 3), depth=best[0], best_radius=True))
            print(f"{name:22s} off {s:.2f}: best radius {best[1]:.3f}, zero {100 * best[0]:.3f} %", flush=True)
    (out / "tophat_iris.json").write_text(json.dumps(rows, indent=1))
    best_radius_table(out, matched)
    distance_study(out, matched)
    camera_study(out)


def best_radius_table(out, matched):
    """The top-hat radius that balances the zero best, against the iris's shift and its distance from the SLM:
    what fine balancing would retune to, and the zero left at the matched radius (no retuning)."""
    import matplotlib.pyplot as plt
    dists, radii = (0.0, 25.0, 45.0, 70.0), np.arange(0.570, 0.6151, 0.0025)
    table = []
    for zmm in dists:
        for s in SHIFTS:
            depths = []
            for r in radii:
                b, q = beam_for(zmm, float(r))
                depths.append(zero_depth(b, q, s, stack(b, q, s).max())[0])
            depths = np.array(depths)
            k = int(np.argmin(depths))
            at_matched = float(np.interp(matched, radii, depths))
            table.append(dict(iris_mm=zmm, shift=s, best_radius=float(radii[k]), best_depth=float(depths[k]),
                              depth_at_matched=at_matched, depths=depths.tolist()))
            print(f"iris {zmm:4.0f} mm, off {s:.2f}: best radius {radii[k]:.4f} (zero {100 * depths[k]:.3f} %), "
                  f"at the matched {matched:.4f}: {100 * at_matched:.3f} %", flush=True)
    (out / "tophat_best_radius.json").write_text(json.dumps(dict(radii=radii.tolist(), matched=matched,
                                                                 table=table), indent=1))
    fig, axs = plt.subplots(1, len(dists), figsize=(3.4 * len(dists), 3.4), sharey=True)
    for ax, zmm in zip(axs, dists, strict=True):
        for t in (t for t in table if t["iris_mm"] == zmm):
            ax.semilogy(radii, 100 * np.maximum(t["depths"], 1e-7), label=f"off {t['shift']:.2f}")
        ax.axvline(matched, color="0.5", ls=":", lw=1)
        ax.set_title("iris at the SLM (hard disc)" if zmm == 0 else f"iris {zmm:.0f} mm before the SLM", fontsize=9)
        ax.set_xlabel("top-hat radius, objective pupil radii")
    axs[0].set_ylabel("zero, % of the peak")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"The zero against the top-hat's radius (π step, ideal objective, iris NA {NA_IRIS}).  Dotted: "
                 f"the radius matched to a hard centred iris at the SLM, {matched:.4f}.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "tophat_best_radius.png", dpi=130)


DISTANCES = (0.0, 45.0, 100.0, 200.0, 400.0, 800.0)


def distance_study(out, matched, distances=DISTANCES):
    """Can the iris sit far from the SLM?  For each distance: the shadow on the SLM, the share of the iris's light
    inside the objective's aperture, the top-hat radius that balances the zero (iris centred) and the zero
    at the radius matched to a hard iris at the SLM -- the cost of not retuning."""
    import matplotlib.pyplot as plt
    radii = np.arange(0.50, 0.7001, 0.005)
    mm_na = 1.8 / 4
    obj_mm = 1.45 * mm_na                              # the objective's aperture at the SLM, radius
    rows, profiles = [], {}
    for zmm in distances:
        fi = beam_for(zmm or 1e-3, RADIUS)[0].pupil  # a tiny z: the propagation grid, for the profile
        with torch.no_grad():
            r = torch.sqrt(fi.xx ** 2 + fi.yy ** 2)
            disc = torch.sigmoid((NA_IRIS * mm_na - r) / fi.DX).to(torch.complex128)
            field = torch.fft.ifft2(torch.fft.fft2(disc) * fi.H) if zmm else disc
            power = field.abs() ** 2
        inside = float(power[r <= obj_mm].sum() / (disc.abs() ** 2).sum())
        mid = fi.N // 2
        profiles[zmm] = (fi.xx[mid].numpy(), field.abs()[mid].numpy())
        for s in (0.0,):
            depths = []
            for rad in radii:
                bb, qq = beam_for(zmm, float(rad))
                depths.append(zero_depth(bb, qq, s, stack(bb, qq, s).max())[0])
            depths = np.array(depths)
            k = int(np.argmin(depths))
            row = dict(iris_mm=zmm, shift=s, fresnel_number=(NA_IRIS * mm_na) ** 2 / (640e-6 * zmm) if zmm else None,
                       in_aperture=inside, best_radius=float(radii[k]), best_depth=float(depths[k]),
                       depth_at_matched=float(np.interp(matched, radii, depths)), depths=depths.tolist())
            rows.append(row)
            print(f"iris {zmm:4.0f} mm (N_F {row['fresnel_number'] or float('inf'):5.1f}), off {s:.2f}: "
                  f"{100 * inside:.0f} % in the aperture; best radius {radii[k]:.3f} (zero {100 * depths[k]:.3f} %); "
                  f"at the matched {matched:.4f}: {100 * row['depth_at_matched']:.3f} %", flush=True)
    (out / "tophat_distance.json").write_text(json.dumps(dict(radii=radii.tolist(), matched=matched, rows=rows),
                                                         indent=1))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axs[0]
    for zmm, (x, a) in profiles.items():
        ax.plot(x, a, label="at the SLM" if zmm == 0 else f"{zmm:.0f} mm")
    ax.axvline(obj_mm, color="0.4", ls="--", lw=1)
    ax.axvline(-obj_mm, color="0.4", ls="--", lw=1)
    ax.axvline(NA_IRIS * mm_na, color="0.7", ls=":", lw=1)
    ax.axvline(-NA_IRIS * mm_na, color="0.7", ls=":", lw=1)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("position on the SLM, mm")
    ax.set_ylabel("field amplitude (the beam's = 1)")
    ax.set_title("The iris's shadow on the SLM (dashed: the objective's aperture,\ndotted: the iris's own edge)",
                 fontsize=9)
    ax.legend(fontsize=8)
    ax = axs[1]
    for i, zmm in enumerate(distances):
        for t in (t for t in rows if t["iris_mm"] == zmm):
            ax.semilogy(radii, 100 * np.maximum(t["depths"], 1e-7), color=f"C{i}",
                        label="at the SLM" if zmm == 0 else f"{zmm:.0f} mm")
    ax.axvline(matched, color="0.5", ls=":", lw=1)
    ax.set_xlabel("top-hat radius, objective pupil radii")
    ax.set_ylabel("zero, % of the peak")
    ax.set_title("The zero against the top-hat radius\n(dotted: the radius matched to a hard iris at the SLM)",
                 fontsize=9)
    ax.legend(fontsize=8)
    ax = axs[2]
    d = [max(t["iris_mm"], 10) for t in rows]
    ax.semilogx(d, [t["best_radius"] for t in rows], "o-", color="C0", label="best radius")
    ax.axhline(matched, color="0.5", ls=":", lw=1)
    ax.set_xlabel("iris before the SLM, mm (0 drawn at 10)")
    ax.set_ylabel("best top-hat radius", color="C0")
    ax2 = ax.twinx()
    ax2.semilogy(d, [100 * t["depth_at_matched"] for t in rows], "s-", color="C3",
                 label="zero at the matched radius")
    ax2.set_ylabel("zero at the matched radius, %", color="C3")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    ax.set_title("What moving the iris away costs, unless the pattern is retuned", fontsize=9)
    fig.suptitle(f"The iris (NA {NA_IRIS}, Ø 1.1 mm) moved away from the SLM: π top-hat, ideal objective.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tophat_distance.png", dpi=130)


CAMERA_DEFOCUS = np.linspace(-3.0, 3.0, 121)     # rad of defocus at the lit pupil's edge: the camera refocused


def camera_zero(beam, p):
    """The zero a camera in the first image plane sees (behind f250: low NA, paraxial, scalar): the SLM's field --
    the iris's shadow times the top-hat -- Fourier transformed.  The least intensity on the axis as the camera is
    refocused (a defocus d ρ^2 over the lit pupil), over the brightest the image gets at any of those planes: the
    zero moves along the camera's axis as it moves along the objective's.  No apodisation, no polarisation, no
    glass-water interface: those are the objective's."""
    p = dict(p, **{"iris.centre": torch.zeros(2, dtype=torch.float64)})
    with torch.no_grad():
        field = beam.objective(p) * beam.amplitude(p)
        rho2 = (beam.pupil.u ** 2 + beam.pupil.v ** 2) / NA_IRIS ** 2
        d = torch.as_tensor(CAMERA_DEFOCUS, dtype=torch.float64)[:, None, None]
        fields = field[None] * torch.exp(1j * d * rho2[None])
        axis = fields.sum((-2, -1)).abs() ** 2               # the image's centre at each focus
        n = 2 * field.shape[-1]
        peak = (torch.fft.fft2(fields, s=(n, n)).abs() ** 2).amax()
    return float(axis.min() / peak)


def camera_study(out, distances=DISTANCES):
    """Is the camera's balance the objective's?  The top-hat radius that zeroes the camera image's centre against
    the one that gives the best zero in 3D after the objective, for the iris at each distance (centred)."""
    import matplotlib.pyplot as plt
    radii = np.arange(0.50, 0.7001, 0.0025)
    rows = []
    for zmm in distances:
        cam, obj = [], []
        for rad in radii:
            b, q = beam_for(zmm, float(rad))
            cam.append(camera_zero(b, q))
            obj.append(zero_depth(b, q, 0.0, stack(b, q, 0.0).max())[0])
        cam, obj = np.array(cam), np.array(obj)
        kc, ko = int(np.argmin(cam)), int(np.argmin(obj))
        row = dict(iris_mm=zmm, camera_radius=float(radii[kc]), objective_radius=float(radii[ko]),
                   objective_zero=float(obj[ko]), objective_zero_at_camera_radius=float(obj[kc]),
                   camera_zero_at_objective_radius=float(cam[ko]), camera=cam.tolist(), objective=obj.tolist())
        rows.append(row)
        print(f"iris {zmm:4.0f} mm: camera's best radius {radii[kc]:.4f}, objective's {radii[ko]:.4f} "
              f"(zero {100 * obj[ko]:.3f} %); the objective's zero at the camera's radius {100 * obj[kc]:.3f} %; "
              f"the camera's centre at the objective's radius {100 * cam[ko]:.3f} %", flush=True)
    (out / "tophat_camera.json").write_text(json.dumps(dict(radii=radii.tolist(), rows=rows), indent=1))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, t in enumerate(rows):
        name = "at the SLM" if t["iris_mm"] == 0 else f"{t['iris_mm']:.0f} mm"
        axs[0].semilogy(radii, 100 * np.maximum(t["camera"], 1e-7), color=f"C{i}", ls="--")
        axs[0].semilogy(radii, 100 * np.maximum(t["objective"], 1e-7), color=f"C{i}", label=name)
    axs[0].set_xlabel("top-hat radius, objective pupil radii")
    axs[0].set_ylabel("zero, % of the peak")
    axs[0].set_title("Solid: the zero after the objective (3D).  Dashed: the camera's (refocused)",
                     fontsize=9)
    axs[0].legend(fontsize=8)
    d = [max(t["iris_mm"], 10) for t in rows]
    axs[1].semilogx(d, [t["camera_radius"] for t in rows], "s--", label="best for the camera")
    axs[1].semilogx(d, [t["objective_radius"] for t in rows], "o-", label="best after the objective")
    axs[1].set_xlabel("iris before the SLM, mm (0 drawn at 10)")
    axs[1].set_ylabel("best top-hat radius, objective pupil radii")
    ax2 = axs[1].twinx()
    ax2.semilogx(d, [100 * t["objective_zero_at_camera_radius"] for t in rows], "^:", color="C3",
                 label="zero after the objective, tuned on the camera")
    ax2.set_ylabel("zero after the objective at the camera's radius, %", color="C3")
    h1, l1 = axs[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axs[1].legend(h1 + h2, l1 + l2, fontsize=8)
    axs[1].set_title("Tuning the top-hat on the camera image", fontsize=9)
    fig.suptitle("A low-NA camera in the first image plane against the objective's focus (π top-hat, iris centred, "
                 "ideal objective, beads in water)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tophat_camera.png", dpi=130)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
