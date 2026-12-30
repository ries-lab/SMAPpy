"""Measuring the transformation between two channels from a table of localizations.

(The obvious name for this file is ``register.py``, and it must not be: every
plugin module does ``from . import register`` for the decorator, and importing
a submodule binds it on the package under its own name.  A sibling called
``register`` therefore replaces the decorator with a module the moment this
file is imported, and the next ``@register(...)`` anywhere raises "module
object is not callable" -- in whichever module happens to be imported second,
which is nowhere near the cause.)

The calibration step of the 2D two-colour workflow.  Fit a split-frame movie
with a plain Gaussian as two channels (*channels* > *read*: *two channels*),
and every molecule appears twice in the same frame, once per channel;
`smappy.calibrate.transform` turns that into the map the paired fit needs, and
this plugin is the place to look at what it found before trusting it.

What the three panels answer, in the order one asks them:

* **Did it find the channels at all?**  The vote: a sharp peak means one
  constant offset explains thousands of pairs, and a smear means it did not.
* **Is the map right, and right everywhere?**  The residual scatter, which is
  SMAP's ``dxy`` panel, with its spread in pixels.
* **Is it right everywhere I care about?**  Where the pairs are.  A
  transformation fitted in one corner is extrapolation in the other three, and
  no residual will say so -- only the coverage map will.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..calibrate.transform import ArrangementSettings, RegisterSettings, register_channels
from ..locs import frames_apart, in_pixels
from . import Cite, layer_param, Context, FormState, ParamInfo, Plot, Plugin, Result, param, register

TRANSFORM_FILTER = "Channel transformation (*_2ct.h5 *.h5 *.hdf5)"


@dataclass
class RegisterLocsSettings:
    """Where the channels lie, how the registration is measured, and where to put it."""
    use_layer: str = layer_param("together")
    # where the channels lie only where the table does not record it: a two-channel fit does
    channels: ArrangementSettings = param(default_factory=ArrangementSettings, label="channels")
    registration: RegisterSettings = param(default_factory=RegisterSettings, collapsed=True)
    save: bool = param(True, label="save transformation",
                       help="write it to a file a two-colour fit can read")
    path: str = param("", label="file", kind="save_file",
                      file_filter=TRANSFORM_FILTER,
                      help="auto: <name>_2ct.h5 beside the movie the table "
                           "was fitted from (or the file it was read from)")
    overwrite: bool = param(False, help="replace a file that is already there",
                            advanced=True)


def chip_pixels(locs, report=None):
    """The table's positions as chip pixels.

    A transformation is a statement about the camera, so it lives in chip
    pixels -- the channel layout (`ChannelTransform.layout`) reads it that way.  A fit writes nm only, so they are recovered from the pixel size the
    conversion recorded (`locs.in_pixels`) rather than demanded back from the
    user; a file saved in pixels gives its own.
    """
    if "x_nm" not in locs and "x_pix" not in locs:
        raise ValueError("the table has no positions to register")
    if report is not None and "x_pix" not in locs:
        sizes = locs.metadata.get("pixelsize_nm")
        if sizes:
            report(f"converting nm to chip pixels at {float(sizes):g} nm/px")
    return in_pixels(locs, "x_pix", "y_pix")


def source_geometry(locs):
    """The frame shape and camera ROI the table was fitted from, if recorded."""
    camera = (locs.metadata.get("camera") or {})
    roi = camera.get("roi")
    shape = locs.metadata.get("image_shape")
    if shape is None and roi is not None:
        shape = (int(roi[3]), int(roi[2]))
    return shape, (tuple(roi) if roi is not None else None)


def table_channels(locs, settings, shape, roi):
    """The two channels the table was fitted as, on the chip: the layout the fit recorded
    (``metadata["channels"]``), else the arrangement -- the microscope's or chosen -- cut from the
    frame (`calibrate.dual.chip_channels`)."""
    from ..calibrate.dual import chip_channels, resolve_arrangement
    from ..channels import ChannelLayout
    microscope = (locs.metadata.get("camera") or {}).get("microscope")
    recorded = locs.metadata.get("channels")
    if recorded:
        return resolve_arrangement(settings, microscope), ChannelLayout.from_dict(recorded)
    height, width = shape
    return chip_channels(settings, roi if roi is not None else (0, 0, width, height), microscope)


def register_table(locs, channels: ArrangementSettings, registration: RegisterSettings,
                   report=None):
    """The registration of a two-channel fit's table (`calibrate.transform.register_channels`):
    the plugin's work as a function, which *Overlay channels* calls on fitted beads too.

    ``channels`` says where the channels lie only where the table does not record it."""
    if not len(locs):
        raise ValueError("no localizations selected")
    x, y = chip_pixels(locs, report)
    shape, roi = source_geometry(locs)
    if shape is None:
        # nothing recorded the frame; the localizations bound it well
        # enough for a geometry that is only ever compared against itself
        shape = (int(np.ceil(y.max())) + 1, int(np.ceil(x.max())) + 1)
    if "frame" not in locs:
        raise ValueError("registration pairs within a frame, and the table "
                         "has no frame attribute")
    # the fit's own error bars, so a dim pair counts for what it knows --
    # in pixels, as the positions are
    precision = None
    if "xy_err_nm" in locs or "xy_err_pix" in locs:
        precision = in_pixels(locs, "xy_err_pix")
    if "camera_channel" not in locs:
        raise ValueError("the table was not fitted as two channels: fit the movie with "
                         "channels > read: two channels, so that each localization keeps "
                         "the channel it was found in (camera_channel)")
    # the channels the fit read, on the chip; the arrangement's words for the record
    told, layout = table_channels(locs, channels, shape, roi)
    # a pair is two channels of one frame of one file: files opened
    # together share frame numbers, and beads from several files pool
    return register_channels(x, y, frames_apart(locs), np.asarray(locs["camera_channel"]),
                             layout, shape, roi, settings=registration,
                             progress=report, precision=precision, arrangement=told)


def default_transform_path(locs, fallback: Path) -> Path:
    source = (locs.metadata.get("source")
              or (locs.metadata.get("provenance") or {}).get("source"))
    if source:
        stem = Path(source).name.split(".")[0]
        return Path(source).parent / f"{stem}_2ct.h5"
    return fallback


@register("Analysis/Register/Calibrate transform")
class CalibrateChannelTransform(Plugin):
    """Register the two channels of a two-channel fit."""

    description = ("Measure the transformation between the two channels of a "
                   "split camera from localizations fitted as two channels: "
                   "the layout from the microscope or chosen, no initial "
                   "shift and no magnification needed.")
    changes_locs = False
    cites = (Cite("10.1145/358669.358692", "RANSAC, the robust first fit"),)
    # bead pairs are matched frame by frame
    grouping = "ungrouped"
    # 2: a table in nm is weighted by its xy_err_nm too (it was unweighted)
    # 3: pairs within one frame of one file, never across two files
    # 4: the layout the microscope's or chosen, not detected; the vote over the pairs across the
    #    seam only
    # 5: a two-channel table, the channel the fit's (`camera_channel`), no seam; the geometry
    #    keeps the channels' rectangles
    version = "6"
    # 6: from all visible layers together, or the one *layer* names, where it read layer 1
    Settings = RegisterLocsSettings
    preview_help = ("run the registration and draw it -- the vote, the "
                    "residual scatter and where the pairs are -- without "
                    "writing a file")

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        """The main channel's choices: the microscope's, saying which half, and the layout's two."""
        from ..calibrate.dual import main_channel_choices
        locs = getattr(ctx, "locs", None) if ctx is not None else None
        scope = (locs.metadata.get("camera") or {}).get("microscope") if locs is not None else None
        return FormState(choices={"channels.main_channel":
                                  main_channel_choices(settings.channels, scope)})

    # ------------------------------------------------------------ the work
    def _register(self, ctx: Context, settings):
        locs = ctx.locs[ctx.selection.mask] if ctx.selection is not None else ctx.locs
        return register_table(locs, settings.channels, settings.registration, ctx.report), locs

    def run(self, ctx: Context, settings) -> Result:
        result, locs = self._register(ctx, settings)
        out = None
        if settings.save:
            out = (Path(settings.path) if settings.path
                   else default_transform_path(locs, Path.cwd() / "channels_2ct.h5"))
            result.save(out, overwrite=settings.overwrite)
        return Result(text=self._summary(result, out), plot=registration_plot(result),
                      data={"transform": result.transform, "result": result},
                      written=None if out is None else str(out), settings=settings)

    def preview(self, ctx: Context, settings) -> Result:
        result, _ = self._register(ctx, settings)
        return Result(text=self._summary(result, None), plot=registration_plot(result),
                      data={"transform": result.transform, "result": result},
                      settings=settings)

    # ------------------------------------------------------------- showing
    @staticmethod
    def _summary(result, path) -> str:
        p = result.transform.parameters
        g = result.geometry
        lines = [f"{g['layout']}, main channel {g['main_channel']}",
                 f"{p['n_inliers']:,} of {p['n_pairs']:,} pairs kept from "
                 f"{p['n_localizations']:,} localizations in {p['n_frames']:,} frames",
                 f"residual dx {p['residual_dx_px']:.3f} px, "
                 f"dy {p['residual_dy_px']:.3f} px "
                 f"({p['residual_centre_px']:.3f} in the middle of the paired "
                 f"region, {p['residual_edge_px']:.3f} at its edge)"]
        if path is not None:
            lines.append(f"saved to {path}")
        return "; ".join(lines)

def registration_plot(result):
    """The three panels a registration is judged by -- the vote, the residuals,
    where the pairs are -- for a `RegistrationResult`; also what the two-channel
    fitters show of a transformation they measured from the movie."""
    # three panels in a figure the window lays out: setting the figure's
    # size and layout engine here broke on the All page, whose SubFigure
    # has neither
    def draw(figure) -> None:
        vote_ax, residual_ax, cover_ax = figure.subplots(1, 3)
        _draw_vote(vote_ax, result)
        _draw_residuals(residual_ax, result)
        _draw_coverage(cover_ax, result)
        for panel in (vote_ax, residual_ax, cover_ax):
            panel.title.set_fontsize(9)
            panel.tick_params(labelsize=8)
            panel.xaxis.label.set_fontsize(8)
            panel.yaxis.label.set_fontsize(8)
    return Plot(draw, panels=3, size=(12, 4))


def _draw_vote(ax, result) -> None:
    """The pair-difference histogram, with the winner marked.

    Drawn on a square-root scale: the peak is orders of magnitude above the
    background by design, and on a linear scale the background -- which is
    what one is judging the peak against -- would be invisible.
    """
    vote = result.vote
    ex, ey = vote.edges
    if vote.histogram.size <= 1:
        ax.set_title("no vote")
        return
    ax.imshow(np.sqrt(vote.histogram.T), origin="lower", aspect="auto",
              extent=(ex[0], ex[-1], ey[0], ey[-1]), cmap="magma")
    ax.plot(vote.peak[0], vote.peak[1], "o", mfc="none", mec="cyan", ms=14, mew=1.5)
    ax.set(title=f"pair vote: contrast {vote.score:.0f} from {vote.n_vectors:,} pairs",
           xlabel="dx beyond the layout (px)", ylabel="dy beyond the layout (px)")


def _draw_residuals(ax, result) -> None:
    """Where each kept pair lands after the fit -- SMAP's ``dxy`` panel."""
    inliers = result.accepted
    dx, dy = result.residuals[inliers, 0], result.residuals[inliers, 1]
    out = result.residuals[~inliers]
    span = max(float(np.percentile(np.abs(np.r_[dx, dy]), 99.5)) * 3, 0.05)
    ax.hexbin(dx, dy, gridsize=45, extent=(-span, span, -span, span),
              cmap="viridis", mincnt=1, linewidths=0)
    if len(out):
        ax.plot(out[:, 0], out[:, 1], ".", color="crimson", ms=2, alpha=.5,
                label=f"{len(out):,} rejected")
        ax.legend(fontsize=7, loc="upper right")
    ax.axhline(0, color="w", lw=.6, alpha=.5)
    ax.axvline(0, color="w", lw=.6, alpha=.5)
    ax.set(xlim=(-span, span), ylim=(-span, span),
           title=f"residual: dx {np.std(dx):.3f}, dy {np.std(dy):.3f} px "
                 f"({inliers.sum():,} pairs)",
           xlabel="x reference - x mapped (px)",
           ylabel="y reference - y mapped (px)")


def _draw_coverage(ax, result) -> None:
    """Which parts of the reference channel actually constrained the fit.

    A projective map is only measured where there are pairs; everywhere else
    it is an extrapolation, however small the residual looks.
    """
    points = result.reference_points
    inliers = result.accepted
    step = max(len(points) // 4000, 1)
    ax.plot(points[~inliers][:, 0], points[~inliers][:, 1], ".", ms=2,
            color="crimson", alpha=.6, label="rejected")
    kept = points[inliers][::step]
    ax.plot(kept[:, 0], kept[:, 1], ".", ms=2, color="#1f77b4", label="kept")
    from ..calibrate.dual import geometry_layout
    x0, y0, width, height = geometry_layout(result.geometry).regions[0]
    ax.set(xlim=(x0 - 0.5, x0 + width - 0.5), ylim=(y0 - 0.5, y0 + height - 0.5),
           title="pairs used, in the main channel",
           xlabel="x (chip px)", ylabel="y (chip px)")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.legend(fontsize=7, loc="upper right", markerscale=3)
