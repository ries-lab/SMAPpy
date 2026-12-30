"""*4Pi z*: z from the interference phase, unwrapped by the envelope's z.

The thin plugin around `smappy.fourpi_phase.fit_phase` (the cavity's phase:
a smooth curve in time and a map over the field) and `smappy.fourpi`'s
`unwrap` and `refine_period`, whose comments have the method and its
reasons.  It reads what the 4Pi fit writes -- `phase_rad`, `phase_err_rad`,
the envelope's `z_env_nm` and `z_env_err_nm` -- and writes, for every
localization, `phase_corrected_rad` (the phase with the cavity's taken off,
wrapped), `fringe` and from the two z,

    z_nm = (phase_corrected_rad / k + fringe * period) * z_scale

with `z_err_nm`, `fringe_probability` (that the fringe is the right one) and
`cavity_phase_rad` (what was taken off: at its frame and its place).  It
reads `phase_rad` and `z_env_nm` and never the columns it writes, so running
it again with other settings starts from the fit, not from its own answer.

The phase's slope in z, `phase_per_nm`, is the calibration's: the 4Pi fit
keeps it in the table's metadata (``metadata["fourpi"]``), or the model file
is named here.  Each file of the table has its own cavity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..locs import Localizations
from . import Cite, Context, FormState, Notice, Plot, Plugin, Result, param, register

NEEDS = ("phase_rad", "phase_err_rad")
SOURCES = (("fit", "as fitted"), ("file", "from a model file"))
FIELDS = (("auto", "auto"), ("flat", "flat: one phase"), ("plane", "plane"), ("quadratic", "quadratic"),
          ("cubic", "cubic"))
BIASES = (("map", "for the map"), ("fringe", "for map and fringe"), ("off", "off"))
#: *refine period* compares the phases within windows of this many frames
REFINE_WINDOW = 1000
CALIBRATION_FILTER = "4Pi models (*.h5)"


@dataclass
class FourPiZSettings:
    slope: str = param("fit", label="calibration", choices=SOURCES,
                       help="the phase's slope in z: kept with the table by the 4Pi fit, "
                            "or read from a 4Pi model file")
    path: str = param("", label="model", kind="open_file", file_filter=CALIBRATION_FILTER,
                      help="a 4Pi model (.h5): this program's or uiPSF v1's")
    time_scale: float = param(0.0, label="time scale", unit="frames", min=0.0, auto_value=0.0,
                              help="how smooth the cavity's phase is in time: changes faster than this are "
                                   "averaged away; auto (0): what the localizations show best")
    field: str = param("auto", label="field map", choices=FIELDS,
                       help="how the cavity's phase may differ over the field of view; auto: the simplest "
                            "map the data ask for")
    envelope_bias: str = param("map", label="envelope bias", choices=BIASES, advanced=True,
                               help="allow for an envelope z that is off in the same way at each height over "
                                    "the whole field; never part of z")
    refine_period: bool = param(False, label="refine period",
                                help="find the fringe period that the data agree with best")
    z_scale: float = param(1.0, label="z scale", min=0.01, advanced=True,
                           help="true z per apparent z: 1 when sample and immersion "
                                "index match")


def slope_of(locs: Localizations, settings: FourPiZSettings) -> float:
    """phase_per_nm, from the table's metadata or the named model file."""
    if settings.slope == "file":
        if not settings.path:
            raise ValueError("4Pi z needs a 4Pi model file, or the slope the fit kept with "
                             "the table (calibration: as fitted)")
        from ..fourpi import load_fourpi_calibration
        return float(load_fourpi_calibration(settings.path).phase_per_nm)
    kept = (locs.metadata or {}).get("fourpi") or {}
    if "phase_per_nm" not in kept:
        raise ValueError("this table does not say the phase's slope in z (it was not fitted "
                         "by the 4Pi fit): name the 4Pi model file instead")
    return float(kept["phase_per_nm"])


def envelope_of(locs: Localizations):
    """The envelope's z and error: `z_env_nm`, or `z_nm` for a table that
    has not been through this plugin yet."""
    name = "z_env_nm" if "z_env_nm" in locs else "z_nm"
    err = "z_env_err_nm" if "z_env_err_nm" in locs else "z_err_nm"
    if name not in locs or err not in locs:
        raise ValueError("4Pi z needs the envelope's z and its error (z_env_nm, z_env_err_nm, "
                         "or z_nm, z_err_nm); the table has " + ", ".join(sorted(locs.keys())))
    return np.asarray(locs[name], float), np.asarray(locs[err], float)


def _wrapped_line(ax, grid, values, **style):
    """A line of phases wrapped to (-pi, pi], broken where it wraps."""
    line = np.angle(np.exp(1j * values))
    line[np.abs(np.diff(line, prepend=line[0])) > np.pi] = np.nan
    ax.plot(grid, line, **style)


def draw_fringes(ax, phase, z_env_nm, phase0, phase_per_nm, limit: int = 50000):
    """The phase with the cavity's taken off against the envelope's z: the
    localizations lie on stripes of slope k, one per fringe, and the stripe
    each one is put on is the one its z_env is nearest -- the dashed lines,
    half a period from the stripe on either side, are where that choice flips."""
    rel = np.angle(np.exp(1j * (np.asarray(phase, float) - np.asarray(phase0, float))))
    z = np.asarray(z_env_nm, float)
    keep = np.flatnonzero(np.isfinite(rel) & np.isfinite(z))
    if len(keep) > limit:
        keep = np.random.default_rng(0).choice(keep, limit, replace=False)
    lo, hi = np.percentile(z[keep], [1, 99]) if len(keep) else (-500, 500)
    counts, xe, ye = np.histogram2d(z[keep], rel[keep], bins=[120, 60],
                                    range=[[lo, hi], [-np.pi, np.pi]])
    # the grey scale from the bins' 99.5th percentile: fits clamped at an end of the model's z grid
    # pile into a few bins (on the Nup96 movie a hundred times the stripes'), which set the scale
    # otherwise and leave the stripes white
    top = np.percentile(counts[counts > 0], 99.5) if (counts > 0).any() else 1.0
    ax.pcolormesh(xe, ye, counts.T, cmap="Greys", vmin=0, vmax=max(top, 1.0), rasterized=True)
    grid = np.linspace(lo, hi, 800)
    _wrapped_line(ax, grid, phase_per_nm * grid, color="C3", lw=1)
    # a localization above the dashed line is put on the next fringe: the line is the stripe's
    # half a period on, where the stripes of the two fringes are equally far
    _wrapped_line(ax, grid, phase_per_nm * grid + np.pi, color="C3", lw=1, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("envelope z (nm)")
    ax.set_ylabel("phase − cavity phase")
    from ..fourpi import pi_axis
    pi_axis(ax)


def draw_risk(ax, z_env_nm, probability):
    """The wrong-fringe risk along the envelope's z: the expected share of
    wrong fringes and the share below 90 % sure, per bin of z_env
    (`fourpi.fringe_risk`)."""
    from ..fourpi import fringe_risk
    centres, expected, unsure, _ = fringe_risk(z_env_nm, probability)
    ax.plot(centres, 100 * unsure, color="C1", label="below 90 % sure")
    ax.plot(centres, 100 * expected, color="C0", label="expected wrong")
    ax.set_xlabel("envelope z (nm)")
    ax.set_ylabel("localizations (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize="small")


def draw_z_by_fringe(ax, z_nm, fringe, bins: int = 200, most: int = 6):
    """The final z, each fringe's localizations in a colour of their own: a
    ghost -- a molecule put a fringe off -- is a copy of a structure one
    period away, in the neighbouring fringe's colour.  The ``most`` fringes
    with the most localizations are drawn; on a log scale, so a copy of a
    few per cent shows."""
    z = np.asarray(z_nm, float)
    n = np.asarray(fringe)
    ok = np.isfinite(z)
    z, n = z[ok], n[ok]
    if not len(z):
        return
    lo, hi = np.percentile(z, [0.5, 99.5])
    edges = np.linspace(lo, hi, bins + 1)
    ax.hist(z, edges, histtype="stepfilled", color="0.5", alpha=0.35, label="all")
    values, counts = np.unique(n, return_counts=True)
    for k in np.sort(values[np.argsort(counts)[::-1][:most]]):
        ax.hist(z[n == k], edges, histtype="step", lw=1.2, color=f"C{int(k) % 10}",
                label=f"fringe {int(k):+d}")
    ax.set_yscale("log")
    ax.set_xlabel("z (nm)")
    ax.set_ylabel("localizations")
    ax.legend(frameon=False, fontsize="small", ncol=2)


def draw_channel_shares(ax, binned, labels=None):
    """Each channel's share of the ROIs' photons against the phase
    (`fourpi.channel_shares`): the data's median as dots with their
    quartiles, and the model's prediction for the same localizations as a
    line in the channel's colour.  Four sinusoids, a quarter turn apart in
    a good 4Pi; the model's line through the dots says its phase offsets
    and modulation are the data's."""
    centres = binned["centres"]
    C = binned["median"].shape[1]
    for c in range(C):
        colour = f"C{c}"
        name = labels[c] if labels else f"channel {c + 1}"
        ax.fill_between(centres, binned["lower"][:, c], binned["upper"][:, c], color=colour,
                        alpha=0.15, lw=0)
        ax.plot(centres, binned["median"][:, c], "o", ms=3, color=colour, label=name)
        if binned.get("model") is not None:
            ax.plot(centres, binned["model"][:, c], "-", lw=1.2, color=colour)
    ax.set_xlabel("phase")
    ax.set_ylabel("share of the photons")
    ax.set_xlim(-np.pi, np.pi)
    from ..fourpi import pi_axis
    pi_axis(ax, "x")
    ax.legend(frameon=False, fontsize="small", ncol=2)


def model_for(locs: Localizations, settings: FourPiZSettings):
    """The 4Pi model the table was fitted with -- the file named here, or the
    one the fit recorded -- or None where neither can be read."""
    from ..fourpi import load_fourpi_calibration
    path = settings.path if settings.slope == "file" and settings.path else \
        ((locs.metadata or {}).get("fourpi") or {}).get("calibration")
    if not path:
        return None
    try:
        return load_fourpi_calibration(path)
    except (OSError, ValueError, KeyError):
        return None                # moved or gone: the split is drawn without the model's line


def shares_of(locs: Localizations, settings: FourPiZSettings, z_env_nm):
    """The channels' split against the phase (`fourpi.channel_shares`), with
    the model's where the model can be read, or None for a table without
    the ROIs' photons per channel (`roi_photons_ch*`, which the 4Pi fit
    writes; a table fitted before it wrote them has none)."""
    from ..fourpi import channel_shares, model_shares
    names = sorted((c for c in locs.keys() if c.startswith("roi_photons_ch")),
                   key=lambda c: int(c[len("roi_photons_ch"):]))
    if not names:
        return None
    sums = np.stack([np.asarray(locs[c], float) for c in names], 1)
    phase = np.asarray(locs["phase_rad"], float)
    cal = model_for(locs, settings)
    roisize = ((locs.metadata or {}).get("fourpi") or {}).get("roisize")
    predicted = None
    if cal is not None and roisize and cal.n_channels == len(names):
        # fits clamped at an end of the model's z grid are left out: their z is not where the
        # molecule is, and the model's split there is the grid's end's (`Global4PiPSF.unpack`)
        ends = np.sort(cal.z_index_to_nm(np.array([1.0, cal.shape[0] - 2.0])))
        inside = (z_env_nm > ends[0]) & (z_env_nm < ends[1])
        sums, phase, z_env_nm = sums[inside], phase[inside], np.asarray(z_env_nm)[inside]
        predicted = model_shares(cal, z_env_nm, phase, int(roisize))
    return channel_shares(sums, phase, model=predicted)


def draw_cavity(ax, model, frame=None, truth=None):
    """The cavity's phase over time: the curve with its error, through the
    phase in windows of time as a check; ``truth`` (per frame) drawn under
    it where it is known."""
    from ..fourpi import pi_axis
    if truth is not None and frame is not None:
        order = np.argsort(frame)
        ax.plot(np.asarray(frame)[order], np.asarray(truth)[order], color="0.6", lw=3, label="true")
    w = model.windows
    ax.errorbar(w["frame"], w["phase_rad"], yerr=w["error_rad"], fmt="o", ms=3, color="C0", alpha=0.6,
                label="in windows")
    grid = np.linspace(model.curve.first, model.curve.last, 1000)
    at, err = model.curve(grid), model.curve.error(grid)
    ax.fill_between(grid, at - err, at + err, color="C3", alpha=0.25, lw=0)
    ax.plot(grid, at, color="C3", lw=1.2, label="curve")
    ax.set_xlabel("frame")
    ax.set_ylabel("cavity phase")
    pi_axis(ax)
    ax.legend(frameon=False, fontsize="small")


def draw_field(figure, model):
    """The cavity's phase over the field: as the localizations show it in
    tiles, as the map fitted to them has it, and what the envelope's z is
    off by at each height."""
    left, middle, right = figure.subplots(1, 3)
    tiles = model.tiles
    x0, x1, y0, y1 = (v / 1000 for v in tiles["extent_nm"])
    extent = [x0, x1, y1, y0]                                # y downwards, as the picture has it
    seen = tiles["phase_rad"][np.isfinite(tiles["phase_rad"])]
    top = max(float(np.percentile(np.abs(seen), 98)) if len(seen) else 0.0, 0.2)
    for ax, values, title in ((left, tiles["phase_rad"], "measured in tiles"),
                              (middle, np.where(np.isfinite(tiles["phase_rad"]), tiles["fitted_rad"], np.nan),
                               "map")):
        image = ax.imshow(values, origin="upper", extent=extent, cmap="RdBu_r", vmin=-top, vmax=top)
        ax.set_title(title, fontsize="medium")
        ax.set_xlabel("x (µm)")
    left.set_ylabel("y (µm)")
    figure.colorbar(image, ax=middle, label="phase (rad)", fraction=0.046)
    points = model.bias_points
    if points is None:
        right.text(0.5, 0.5, "no envelope bias", ha="center", va="center", transform=right.transAxes)
        right.set_axis_off()
        return
    right.axhline(0, color="0.7", lw=0.8)
    right.plot(points["z_nm"], points["bias_nm"], "o", ms=3, color="C0", label="measured")
    right.plot(points["z_nm"], points["fitted_nm"], color="C3", lw=1.2, label="fitted")
    right.set_title("envelope bias", fontsize="medium")
    right.set_xlabel("z (nm)")
    right.set_ylabel("envelope z − z (nm)")
    right.legend(frameon=False, fontsize="small")


def model_data(model) -> dict:
    """A cavity's phase as plain numbers: the curve at 200 frames, the map's
    tiles and the envelope's bias, for `Result.data`."""
    grid = np.linspace(model.curve.first, model.curve.last, 200)

    def plain(d):
        return None if d is None else {n: v.tolist() if isinstance(v, np.ndarray) else v for n, v in d.items()}
    return {"frame": grid.tolist(), "phase_rad": model.curve(grid).tolist(),
            "error_rad": model.curve.error(grid).tolist(), "time_scale_frames": model.curve.time_scale,
            "field_order": model.map.order, "field": plain(model.tiles), "bias": plain(model.bias_points)}


@register("Analysis/After fit/4Pi z")
class FourPiZ(Plugin):
    """z from a 4Pi fit's interference phase: the cavity's phase followed in time and over the field, and each phase put on the fringe its envelope z makes most probable."""

    Settings = FourPiZSettings
    changes_locs = True
    cites = (Cite("10.1016/j.cell.2016.06.016", "the phase unwrapped by the astigmatic z"),
             Cite("10.1364/OL.397754", "the IAB model, phase and envelope apart"),
             Cite("10.1038/s41592-022-01465-8", "following the cavity's phase over time"))
    grouping = "ungrouped"
    version = "2"

    def describe(self, ctx: Optional[Context], settings: FourPiZSettings) -> FormState:
        state = FormState(shown={"path": settings.slope == "file"})
        locs = getattr(ctx, "locs", None) if ctx is not None else None
        if locs is not None and len(locs) and not all(c in locs for c in NEEDS):
            state.notice = Notice("4Pi z needs the interference phase of a 4Pi fit, "
                                  "phase_rad and phase_err_rad")
        return state

    def run(self, ctx: Context, settings: FourPiZSettings) -> Result:
        from ..fourpi import refine_period, unwrap
        from ..fourpi_phase import ORDERS, fit_phase
        locs = ctx.locs
        missing = [c for c in NEEDS if c not in locs]
        if missing:
            raise ValueError("4Pi z needs the interference phase of a 4Pi fit (phase_rad, "
                             "phase_err_rad); the table has " + ", ".join(sorted(locs.keys())))
        k = slope_of(locs, settings)
        z_env, z_env_err = envelope_of(locs)
        phase = np.asarray(locs["phase_rad"], float)
        phase_err = np.asarray(locs["phase_err_rad"], float)
        frame = np.asarray(locs["frame"], float)
        files = (np.asarray(locs["filenumber"]) if "filenumber" in locs
                 else np.zeros(len(locs), int))

        if settings.refine_period:
            ctx.report("refining the fringe period")
            k_found = refine_period(phase, phase_err, z_env, z_env_err, frame, k,
                                    REFINE_WINDOW)
        else:
            k_found = k
        placed = "x_nm" in locs and "y_nm" in locs
        x, y = ((np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)) if placed
                else (None, None))
        phase0 = np.full(len(locs), np.nan)
        z_out, probability = np.full(len(locs), np.nan), np.full(len(locs), np.nan)
        z_err, fringe = np.full(len(locs), np.nan), np.zeros(len(locs), int)
        models, scatter = {}, []
        for f in np.unique(files):
            rows = files == f
            model = fit_phase(phase[rows], phase_err[rows], z_env[rows], z_env_err[rows], frame[rows],
                              k_found, x[rows] if placed else None, y[rows] if placed else None,
                              time_scale=settings.time_scale,
                              order=None if settings.field == "auto" else ORDERS[settings.field],
                              envelope_bias=settings.envelope_bias != "off",
                              report=lambda text, f=f: ctx.report(f"{text} (file {f})"))
            phase0[rows] = model.at(frame[rows], x[rows] if placed else None, y[rows] if placed else None)
            found = unwrap(phase[rows], phase_err[rows], z_env[rows], z_env_err[rows], phase0[rows], k_found,
                           envelope_bias=model.bias if settings.envelope_bias == "fringe" else None)
            z_out[rows], z_err[rows] = found.z_nm, found.z_err_nm
            fringe[rows], probability[rows] = found.fringe, found.probability
            models[int(f)] = model
            scatter.append(found.envelope_scale)
        scale = float(settings.z_scale)

        columns = dict(locs.columns)
        columns["z_env_nm"] = z_env.astype(np.float32)
        columns["z_env_err_nm"] = z_env_err.astype(np.float32)
        columns["z_nm"] = (z_out * scale).astype(np.float32)
        columns["z_err_nm"] = (z_err * scale).astype(np.float32)
        columns["fringe_probability"] = probability.astype(np.float32)
        columns["cavity_phase_rad"] = np.angle(np.exp(1j * phase0)).astype(np.float32)
        columns["phase_corrected_rad"] = np.angle(np.exp(1j * (phase - phase0))).astype(np.float32)
        columns["fringe"] = fringe.astype(np.int32)
        metadata = dict(locs.metadata)
        metadata["fourpi"] = {**(metadata.get("fourpi") or {}), "phase_per_nm": k,
                              "phase_per_nm_used": k_found}
        out = Localizations(columns, metadata)

        ok = np.isfinite(probability)
        ghosts = float(np.mean(1 - probability[ok])) if ok.any() else float("nan")
        unsure = int(np.sum(probability[ok] < 0.9))
        period = 2 * np.pi / abs(k_found)
        envelope_scale = float(np.max(scatter))
        text = (f"z from the phase of {int(ok.sum()):,} localizations, fringe period "
                f"{period:.1f} nm" + (f" (refined from {2 * np.pi / abs(k):.1f})"
                                       if k_found != k else "")
                + f"; median z error {np.nanmedian(z_err) * scale:.1f} nm; "
                f"expected wrong fringes {100 * ghosts:.2f} %, {unsure:,} localizations "
                f"below 90 % sure; the envelope's z scatters {envelope_scale:.2f}x "
                "its error")
        names = {v: n for n, v in ORDERS.items()}
        for f, m in models.items():
            range_rad = float(np.ptp(np.percentile(m.map(x[files == f], y[files == f]), [1, 99]))) \
                if m.map.order else 0.0
            text += (f"; cavity phase{f' in file {f}' if len(models) > 1 else ''}: time scale "
                     f"{m.curve.time_scale:.0f} frames, {names[m.map.order]} over the field"
                     + (f" ({range_rad:.2f} rad, {range_rad / abs(k_found):.0f} nm)" if m.map.order else ""))
        data = {"localizations": int(ok.sum()), "period_nm": period,
                "expected_wrong_fringe": ghosts, "below_90_percent": unsure,
                "envelope_scale": envelope_scale,
                "cavity": {f: model_data(m) for f, m in models.items()}}
        first = models[min(models)]
        z_out = z_out * scale
        shares = shares_of(locs, settings, z_env)

        def draw(figure):
            panels = figure.subplots(2, 2).ravel()
            draw_fringes(panels[0], phase, z_env, phase0, k_found)
            draw_risk(panels[1], z_env, probability)
            draw_cavity(panels[2], first)
            draw_z_by_fringe(panels[3], z_out, fringe)
        plots = {}
        if first.tiles is not None:
            plots["field"] = Plot(lambda figure: draw_field(figure, first), panels=3, size=(10, 3.2))
        if shares is not None:
            data["channel_shares"] = {k: (v.tolist() if v is not None else None)
                                      for k, v in shares.items()}
            plots["channels"] = Plot(lambda ax: draw_channel_shares(ax, shares), size=(6, 3.6))
        return Result(locs=out, text=text, data=data, settings=settings,
                      plot=Plot(draw, panels=4, size=(9, 6.4)), plots=plots)
