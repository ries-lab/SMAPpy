"""COMET drift correction as a plugin.  The work is in :mod:`smappy.drift`.

The estimate reads the blinks the Render tab shows: with *merge blinks* on
(the default) it takes the session's merged table under each layer's
filter (`merged_blinks`), linked once with the session's merge settings and
shared with the renderer, rather than linking again with settings of its
own -- which used to be a *within* and *dark frames* here that said the
same as the Render tab's, or nearly (a merge by precision was read as its
largest distance).  The correction is applied to every localization.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

from ..drift import (DriftSettings, estimate_cost, estimate_drift, is_fourpi,
                     merge_from_session, z_knot_frames)
from . import (Cite, layer_param, Context, FormState, ParamInfo, Plugin, PreflightChoice,
               PreflightQuestion, Result, register)
from .drift_result import KeepsDrift, drift_result, estimate_per_file, merged_blinks


@dataclass
class CometLayerSettings(DriftSettings):
    """DriftSettings with the layers it is measured from: all visible ones joined by
    default -- a drift is the sample's, so every channel shown measures it --
    or one, a layer of beads, say.  Here and not in `DriftSettings`, which scripts
    and the command line use without a session."""
    use_layer: str = layer_param("together", help="which layers the drift is "
                                 "measured from: all visible ones, or one; it is "
                                 "applied to every localization either way")


@register("Analysis/Drift/COMET")
class CometDrift(KeepsDrift, Plugin):
    description = ("Estimate drift from the selected localizations with COMET "
                   "and subtract it from all of them.")
    changes_locs = True
    cites = (Cite("10.64898/2026.03.27.714864", "COMET, the method and its code"),
             Cite("10.1364/OE.426620", "the precision weighting and the error from split halves (DME)"),
             Cite("10.1364/OE.22.015982", "the RCC run first", when={"rcc_prepass": True}))
    # the correction moves every localization, and the estimate reads frames
    grouping = "ungrouped"
    Settings = CometLayerSettings
    name = "COMET drift correction"
    # 2: "RCC first" and "two stage" run under the spline fit (the default)
    # rather than being skipped by it.  3: a transformation besides the shift
    # (off by default: the shift alone gives the numbers it gave).  4: each
    # file of the selection corrected by a curve of its own.  5: precision
    # weights, an error bar from halves of the field, a width of z of its own.
    # 6: a 4Pi table's z on knots of its own and estimated from its sure
    # fringes; its envelope z moved with z
    version = "8"
    # 7: from all visible layers together, or the one *layer* names, where it read layer 1.
    # 8: the knot spacing on auto, chosen per run between the halves of the
    # field; estimated from the Render tab's merged blinks (a merge by
    # precision is now that, not its largest distance); "two stage" and the
    # time-window fit's knobs but the window size gone

    # Longer than this and the run is worth agreeing to first.  Five minutes
    # is where waiting stops being waiting and starts being a decision.
    slow_seconds = 300.0

    # What COMET is left to find once RCC has been over the data.  RCC lands
    # within a pixel of its rendering grid, which is 15 nm by default; 50 nm is
    # comfortably more than that and small enough that the pair count -- which
    # is what the wait is made of -- falls by more than an order of magnitude.
    prepass_max_drift_nm = 50.0

    def preflight(self, ctx: Context, settings: DriftSettings):
        """What this is going to cost, and a question if that is a lot.

        Time and memory both follow from the neighbour-pair count, which grows
        with the square of the localization count and steeply with the search
        radius -- so a dataset twice the size of the one the defaults were
        chosen on is not twice the wait, and the difference between a minute
        and an afternoon is not visible in the settings.

        When it is a lot, "no" is not the only useful answer, so the offer is
        made here rather than left to be found in the settings: RCC first over
        a few windows, which costs seconds and does not care how far it looks,
        and then COMET over the tens of nanometres it leaves behind.
        """
        settings = merge_from_session(settings, ctx.session)
        blinks = merged_blinks(ctx, settings)
        table, mask = blinks if blinks is not None else (ctx.locs, ctx.selection.mask)
        used = settings if blinks is None else replace(settings, group=False)
        cost = estimate_cost(table, used, select=mask)
        ctx.report(str(cost))
        question = cost.question(self.slow_seconds)
        if not question or settings.rcc_prepass:
            return question
        cheap = replace(settings, rcc_prepass=True,
                        rcc_prepass_max_drift_nm=settings.max_drift_nm,
                        max_drift_nm=self.prepass_max_drift_nm,
                        initial_sigma_nm=None)
        after = estimate_cost(table, cheap if blinks is None
                              else replace(cheap, group=False), select=mask)
        return PreflightQuestion(
            text=question,
            choices=[PreflightChoice(
                label=f"RCC first, then COMET within "
                      f"{self.prepass_max_drift_nm:g} nm",
                settings=cheap,
                help=f"RCC over {cheap.rcc_prepass_windows} time windows takes "
                     f"out the bulk of the drift in seconds; COMET then refines "
                     f"what is left, which is a search radius of "
                     f"{self.prepass_max_drift_nm:g} nm instead of "
                     f"{settings.max_drift_nm:g}.  Then: {after}")])

    def describe(self, ctx, settings) -> FormState:
        """Which settings are shown (`shown`) and what the transformation's
        and z's knots on auto take."""
        locs = getattr(ctx, "locs", None) if ctx is not None else None
        return FormState(
            hints={"transformation_knot_frames": settings.spline_knot_frames,
                   "axial_max_drift_nm": settings.max_drift_nm,
                   "z_knot_frames": z_knot_frames(settings, locs)},
            shown=shown(settings, None if locs is None else is_fourpi(locs)))

    def run(self, ctx: Context, settings: DriftSettings) -> Result:
        settings = merge_from_session(settings, ctx.session)
        ctx.selection.require(5000, ctx.warn, "a drift estimate")
        ctx.report(f"estimating drift from {ctx.selection}")
        # each file of the selection gets a curve of its own, from the
        # blinks the layers show (`estimate_per_file`)
        corrected, drifts = estimate_per_file(
            ctx, settings, lambda table, used, select: estimate_drift(
                table, used, select=select, progress=ctx.report, stop=ctx.stop))
        return drift_result(corrected, drifts, settings, lambda d: d.figure(), warn=ctx.warn)


def shown(settings: DriftSettings, fourpi: Optional[bool] = None) -> Dict[str, bool]:
    """The settings the form shows: what the chosen method reads, the
    transformation's only with one, a 4Pi table's only for one (``fourpi``
    None: no table to ask, shown).  A hidden setting keeps its value and
    does nothing (`FormState.shown`).  *After the fit*'s COMET part shows
    the same."""
    spline = bool(settings.spline)
    shift = settings.transformation == "shift"
    fourpi = fourpi is None or fourpi
    return {"spline_knot_frames": spline,
            "segmentation_var": not spline,
            "precision_weights": spline and shift,
            "spline_penalty": spline,
            "transformation": spline,
            "transformation_knot_frames": spline and not shift,
            "transformation_penalty": spline and not shift,
            "split_half": shift or not spline,
            "rcc_prepass_windows": settings.rcc_prepass,
            "rcc_prepass_max_drift_nm": settings.rcc_prepass,
            "quality_control": not spline,
            "min_lift": not spline and settings.quality_control,
            "sure_fringe": fourpi,
            "z_knot_frames": fourpi and spline and shift}
