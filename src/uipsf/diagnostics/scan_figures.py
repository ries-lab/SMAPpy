"""The figures of a scanned bead's fit (`workflows.scan_beads`): the planes, the side views, the focus's tilt, the
pupil and where the beam sits in it.

As `figures`, every function draws on a matplotlib figure it is given and returns nothing: SMAPpy's result window
passes a tab's figure (a `SubFigure` on its *All* page), the benchmark script a figure it saves as a PNG.  Nothing
here imports pyplot, sets a figure's size or its layout engine.  Moved from `confocal_gauss_stack.py` and
`confocal_report.py`, the pictures unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from ..workflows.scan_beads import NOLL, ScanFit, lit_disc, offset, overfilled, pupil_um


def wave_factor(wavelength_nm: float, units: str = "nm") -> tuple[float, str]:
    """(factor, label) that turn waves (what `lit_disc` gives) into ``units`` (`figures.PHASE_UNITS`) at the
    excitation's ``wavelength_nm``."""
    from .figures import phase_factor
    factor, label = phase_factor(wavelength_nm, units)
    return factor * 2 * np.pi, label


def residuals(fit: ScanFit) -> np.ndarray:
    """(data − μ)/√μ, 0 where the fit did not look."""
    return np.where(fit.keep, (fit.stack - fit.mu) / np.sqrt(np.maximum(fit.mu, 1)), 0.0)


def plane_deviance(fit: ScanFit) -> np.ndarray:
    """½ deviance per scan position in each plane: 0.5-1 is Poisson noise; where it rises the model misses."""
    n, mu = fit.stack, np.maximum(fit.mu, 1e-9)
    d = mu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0)
    return (d * fit.keep).sum((1, 2)) / np.maximum(fit.keep.sum((1, 2)), 1)


def draw_planes(figure, fit: ScanFit, every: int = 0, same_contrast: bool = False) -> None:
    """Data, model and residual of every ``every``-th plane (0: as many as about 12 columns), data and model of
    a plane on one scale: each plane its own, so that its shape shows, or with ``same_contrast`` one for every
    plane, the brightest's, so that how the light falls off away from focus shows."""
    K = fit.stack.shape[0]
    every = every or max(1, int(np.ceil(K / 12)))
    planes = list(range(0, K, every))
    res = residuals(fit)
    axes = figure.subplots(3, len(planes), squeeze=False)
    whole = max(float(fit.stack[planes].max()), float(fit.mu[planes].max()))
    for j, k in enumerate(planes):
        vmax = whole if same_contrast else max(fit.stack[k].max(), fit.mu[k].max())
        axes[0, j].imshow(fit.stack[k], cmap="magma", vmin=0, vmax=vmax)
        axes[1, j].imshow(fit.mu[k], cmap="magma", vmin=0, vmax=vmax)
        axes[2, j].imshow(res[k], cmap="RdBu_r", vmin=-6, vmax=6)
        axes[0, j].set_title(f"{fit.z_nm[k] / 1000:+.1f}", fontsize=7)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    for a, t in zip(axes[:, 0], ("data", "model", "(d − μ)/√μ"), strict=True):
        a.set_ylabel(t, fontsize=8)
    scale = "one scale for every plane" if same_contrast else "each plane its own scale"
    figure.suptitle(f"columns: stage z in µm; data and model on {scale}; residuals ±6", fontsize=8)


def draw_sections(figure, fit: ScanFit, same_contrast: bool = False) -> None:
    """The xz and yz sections through the model's peak in the middle plane: data, model, residual.  Data and
    model of a section on one scale, √ of the counts: the section's data peak, or with ``same_contrast`` the
    brighter section's for both."""
    K, Y, X = fit.stack.shape
    res = residuals(fit)
    cy, cx = np.unravel_index(np.argmax(fit.mu[K // 2]), (Y, X))
    axes = figure.subplots(1, 6)
    z0, z1 = fit.z_nm[0] / 1000, fit.z_nm[-1] / 1000
    sections = (("xz", fit.stack[:, cy, :], fit.mu[:, cy, :], res[:, cy, :], fit.step_nm[0], X),
                ("yz", fit.stack[:, :, cx], fit.mu[:, :, cx], res[:, :, cx], fit.step_nm[1], Y))
    whole = max(float(s[1].max()) for s in sections)
    for r, (name, d, m, e, step, n) in enumerate(sections):
        half = n * step / 2000
        ext = [-half, half, z1, z0]
        vmax = max(whole if same_contrast else float(d.max()), 1e-9) ** 0.5
        a3 = axes[3 * r: 3 * r + 3]
        a3[0].imshow(np.sqrt(np.maximum(d, 0)), cmap="magma", extent=ext, vmax=vmax, interpolation="nearest")
        a3[1].imshow(np.sqrt(np.maximum(m, 0)), cmap="magma", extent=ext, vmax=vmax, interpolation="nearest")
        a3[2].imshow(e, cmap="RdBu_r", extent=ext, vmin=-6, vmax=6, interpolation="nearest")
        for a, t in zip(a3, ("data", "model", "residual"), strict=True):
            a.set_title(f"{name}: {t}", fontsize=9)
            a.set_xlabel(f"{name[0]}, µm", fontsize=8)
            a.tick_params(labelsize=7)
        a3[0].set_ylabel("stage z, µm", fontsize=8)


def draw_tilt(figure, fit: ScanFit, deviance: bool = True) -> None:
    """The beam's centre of light against z, data (with Poisson error bars) against the model and the model with
    the beam on the objective's axis: the two lines that say what tilts the focus.  Below, the deviance per scan
    position in each plane, which says where the model fits and where it does not."""
    slopes, z, curves, err, whole = fit.tilt_curves
    rows = 2 if deviance else 1
    axes = figure.subplots(rows, 2, squeeze=False, gridspec_kw=dict(height_ratios=[2, 1][:rows]), sharex=True)
    zz = np.asarray(z) / 1000
    dev = plane_deviance(fit) if deviance else None
    for i, axis in enumerate(("x", "y")):
        a = axes[0, i]
        a.axvspan(-0.8, 0.8, color="0.95", zorder=-2)
        if whole is not None:
            a.plot(zz, whole["data"][:, i], "o", mfc="none", mec="0.6", ms=5,
                   label=f"data, whole field  ({whole['slopes']['data'][i]:+.0f})")
            a.plot(zz, whole["model"][:, i], c="0.6", lw=1,
                   label=f"model, whole field  ({whole['slopes']['model'][i]:+.0f})")
        a.errorbar(zz, curves["data"][:, i], yerr=err[:, i], fmt="o", ms=4, c="k", capsize=2, lw=1,
                   label=f"data  ({slopes['data'][i]:+.0f} nm/µm)")
        a.plot(zz, curves["model"][:, i], c="C0", lw=2.2, label=f"model  ({slopes['model'][i]:+.0f})")
        if "beam on axis" in curves:
            a.plot(zz, curves["beam on axis"][:, i], c="C1", lw=1.6, ls="--",
                   label=f"model, beam on axis  ({slopes['beam on axis'][i]:+.0f})")
        a.set_ylabel(f"centre of light {axis}, nm")
        a.set_title(f"{axis}", fontsize=11, weight="bold", loc="left")
        a.legend(fontsize=8, loc="best", framealpha=0.9)
        a.grid(alpha=0.3)
        if deviance:
            d = axes[1, i]
            width = 0.8 * (zz[1] - zz[0]) if len(zz) > 1 else 0.08
            d.bar(zz, dev, width=width, color="0.55")
            d.axhline(1, c="C3", lw=1, ls=":")
            d.set_ylabel("½ deviance\nper position")
            d.set_yscale("log")
            d.grid(alpha=0.3)
        axes[-1, i].set_xlabel("stage z, µm")


def draw_pupil(figure, fit: ScanFit, units: str = "nm") -> None:
    """The excitation pupil's magnitude without the mask, its phase with it (shadow included), in units of π,
    and the aberration over the lit disc without the shadow's phase, with its Zernikes, in ``units``
    (`figures.PHASE_UNITS`: nm of wavefront at the excitation wavelength, waves or rad).  A phase step is read
    in π (a half-moon's 1 π), an aberration in nm, as the PSF calibration window gives it (Jonas, 2026-12-18).

    The magnitude leaves the mask out because the mask's magnitude is not the beam's: a pupil pixel its step
    crosses holds the mean of exp(iαΦ) over the pixel (`model.mask`, ``supersample``), near 0 where the step
    halves it -- the exact integral of a sharp step over the pixel, which keeps a donut's zero as dark as a fine
    grid's, but drawn as a magnitude it read as a dark ring of light lost (2026-12-09, Jonas).  The phase shows
    the mask; its step pixels, real, read as 0 or π."""
    from matplotlib.ticker import MaxNLocator
    psf, p = fit.psf, fit.p
    beam = psf.beam
    with torch.no_grad():
        field = (beam.objective(p) * beam.amplitude(p)).numpy()
        magnitude, _ = beam.pupil(p)                 # the iris (its shadow), γ: no mask
        mag = (magnitude * beam.amplitude(p)).abs().numpy()
    lit_shown = "iris.na" in p
    axes = figure.subplots(1, 4 if lit_shown else 2)
    im = axes[0].imshow(mag / mag.max(), cmap="gray")
    axes[0].set_title("excitation pupil magnitude:\niris × fill × γ", fontsize=9)
    figure.colorbar(im, ax=axes[0])
    lit_any = mag > 0.05 * mag.max()
    im = axes[1].imshow(np.where(lit_any, np.angle(field) / np.pi, np.nan), cmap="twilight", vmin=-1, vmax=1)
    axes[1].set_title("excitation pupil phase, mask included\n(π, wrapped)", fontsize=9)
    figure.colorbar(im, ax=axes[1])
    if lit_shown:
        coef, res, lit = lit_disc(psf, p)                # in waves
        k, label = wave_factor(fit.row.get("excitation_nm", 640.0), units)
        rows, cols = np.where(lit.any(1))[0], np.where(lit.any(0))[0]
        sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        lim = np.nanmax(np.abs(res)) * k
        im = axes[2].imshow(res[sl] * k, cmap="RdBu_r", vmin=-lim, vmax=lim)
        lz = fit.row.get("lit", {})
        digits = 0 if label == "nm" else 3
        axes[2].set_title(f"aberration over the lit disc, {label} (tilt, defocus removed)\n"
                          f"RMS {lz.get('rms_waves', np.nan) * k:.{digits}f} {label}, "
                          f"P-V {lz.get('pv_waves', np.nan) * k:.{max(digits - 1, 0)}f},"
                          f" Strehl ≈ {lz.get('strehl', np.nan):.2f}", fontsize=9)
        figure.colorbar(im, ax=axes[2])
        names = [NOLL[j] for j in range(5, 12)]
        axes[3].barh(names, [coef[j] * k for j in range(5, 12)], color="C0")
        axes[3].axvline(0, color="k", lw=0.5)
        axes[3].invert_yaxis()
        axes[3].set_xlabel(f"{label} RMS (Noll over the lit disc)")
        axes[3].xaxis.set_major_locator(MaxNLocator(4))
        axes[3].set_title("Zernike coefficients over the lit disc", fontsize=9)
    for a in axes[:3]:
        a.set_xticks([])
        a.set_yticks([])


def draw_alignment(figure, row: dict) -> None:
    """Where the beam sits.  Left, to scale: the objective's back aperture (grey), the iris that sets the beam
    (orange), the SLM pattern (blue) and a vortex retarder's centre (green), in objective pupil radii.  Right:
    their centres alone, zoomed, in µm at the back aperture (bottom, left axes) and at the SLM (top, right axes),
    with their Poisson errors.  The
    orange dot's distance from the cross is how far off axis the beam enters the objective."""
    from matplotlib.patches import Circle
    axes = figure.subplots(1, 2)
    over = overfilled(row)
    has_iris = row.get("iris_centre") is not None
    ic = np.array(row["fill_centre"] if over and row.get("fill_centre") else
                  row["iris_centre"] if has_iris else (0.0, 0.0))
    mc = np.array(row["mask_params"]["centre"]) if row.get("mask", "none") != "none" else None
    obj_na = row.get("objective_na", 1.45)

    ax = axes[0]
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec="0.5", lw=2))
    ax.plot([-1.1, 1.1], [0, 0], c="0.8", lw=0.8)
    ax.plot([0, 0], [-1.1, 1.1], c="0.8", lw=0.8)
    if over:                                     # the beam's 1/e field radius about its centre, the aperture cuts it
        ax.add_patch(Circle((0, 0), 1.0, fill=True, fc=(1, 0.6, 0.2, 0.15), ec="none"))
        if row.get("fill"):
            ax.add_patch(Circle(tuple(ic), row["fill"], fill=False, ec="C1", lw=2, ls=":"))
    elif has_iris:
        ax.add_patch(Circle(tuple(ic), row["na"] / obj_na, fill=True, fc=(1, 0.6, 0.2, 0.15), ec="C1", lw=2))
    if mc is not None:
        m = row["mask_params"]
        if row["mask"] == "top-hat":
            ax.add_patch(Circle(tuple(mc), m["radius"], fill=False, ec="C0", lw=2, ls="--"))
        elif row["mask"] == "vortex":
            ax.plot(*mc, "x", c="C0", ms=12, mew=2)
        else:
            d = np.array([np.cos(m.get("rotation", 0.0)), np.sin(m.get("rotation", 0.0))])
            ax.plot(*(np.stack([mc - 1.2 * d, mc + 1.2 * d]).T), c="C0", lw=2, ls="--")
    rc = np.array(row["retarder"]["centre"]) if row.get("retarder") else None
    if rc is not None:
        ax.plot(*rc, "x", c="C2", ms=12, mew=2)
    ax.plot(0, 0, "+", c="0.4", ms=14, mew=2)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel("pupil x (objective pupil radii)")
    ax.set_ylabel("pupil y")
    ax.set_title("to scale", fontsize=10)

    ax = axes[1]
    um = pupil_um(row)
    pts = [("objective axis", np.zeros(2), (0.0, 0.0), "0.4", "+")]
    if has_iris or over:
        which = "fill_centre" if over else "iris_centre"
        if not over or row.get("fill_centre"):
            pts.append(("Gaussian beam's centre" if over else "iris centre", ic * um,
                        tuple(s * um for _, s in offset(row, which)), "C1", "o"))
    if mc is not None and row["mask"] == "half-moon":    # only across its step line: the point nearest the axis
        th = row["mask_params"].get("rotation", 0.0)
        s_off = row.get("std", {}).get("m_offset", 0.0)
        pts.append(("SLM step line (across it)", mc * um,
                    (abs(np.sin(th)) * s_off * um, abs(np.cos(th)) * s_off * um), "C0", "s"))
    elif mc is not None:
        name = "SLM vortex centre" if row["mask"] == "vortex" else "SLM pattern centre"
        pts.append((name, mc * um, tuple(s * um for _, s in offset(row, "m_centre")), "C0", "s"))
    if rc is not None:                           # the vortex retarder: not at the SLM, its top/right axes do not hold
        pts.append(("vortex retarder's centre", rc * um, tuple(s * um for _, s in offset(row, "r_centre")), "C2",
                    "D"))
    for name, c, e, col, mk in pts:
        if mk == "+":
            ax.plot(*c, mk, c=col, ms=16, mew=2, label=name)
        else:
            ax.errorbar(c[0], c[1], xerr=e[0], yerr=e[1], fmt=mk, c=col, ms=9, capsize=3, label=name)
    span = max(60.0, 1.35 * max(np.abs(np.concatenate([q[1] for q in pts])).max(), 1))
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal")
    ax.axhline(0, c="0.85", lw=0.8)
    ax.axvline(0, c="0.85", lw=0.8)
    ax.set_xlabel("x at the back aperture, µm")
    ax.set_ylabel("y at the back aperture, µm")
    ax.set_title("the centres, zoomed", fontsize=10, pad=28)
    k = row.get("slm_to_bfp", 4.0)
    sx = ax.secondary_xaxis("top", functions=(lambda x: x / k, lambda x: x * k))
    sx.set_xlabel("x at the SLM, µm", fontsize=9)
    sy = ax.secondary_yaxis("right", functions=(lambda y: y / k, lambda y: y * k))
    sy.set_ylabel("y at the SLM, µm", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
