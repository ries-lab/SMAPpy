"""Redundant cross-correlation drift correction, the classic alternative to COMET."""
from __future__ import annotations

from dataclasses import dataclass

from ..drift import merge_from_session
from ..rcc import RCCSettings, estimate_drift_rcc
from . import Cite, layer_param, Context, Plugin, Result, register
from .drift_result import KeepsDrift, drift_result, estimate_per_file


@dataclass
class RCCLayerSettings(RCCSettings):
    """RCCSettings with the layers it is measured from: all visible ones joined by
    default -- a drift is the sample's, so every channel shown measures it --
    or one, a layer of beads, say.  Here and not in `RCCSettings`, which scripts
    and the command line use without a session."""
    use_layer: str = layer_param("together", help="which layers the drift is "
                                 "measured from: all visible ones, or one; it is "
                                 "applied to every localization either way")


@register("Analysis/Drift/RCC")
class RCCDrift(KeepsDrift, Plugin):
    description = ("Estimate drift by cross-correlating rendered time windows "
                   "(RCC) and subtract it from all localizations.")
    changes_locs = True
    cites = (Cite("10.1364/OE.22.015982", "redundant cross-correlation"),
             Cite("10.1364/OE.19.015009", "drift in z by cross-correlation"))
    # the correction moves every localization, and the estimate reads frames
    grouping = "ungrouped"
    Settings = RCCLayerSettings
    name = "RCC drift correction"
    # 2: each file of the selection corrected by a curve of its own.  3: a
    # 4Pi table estimated from its sure fringes, its envelope z moved with z
    version = "5"
    # 4: from all visible layers together, or the one *layer* names, where it read layer 1.
    # 5: from the Render tab's merged blinks (a merge by precision is now
    # that, not its largest distance)

    def run(self, ctx: Context, settings: RCCSettings) -> Result:
        settings = merge_from_session(settings, ctx.session)
        ctx.selection.require(5000, ctx.warn, "a drift estimate")
        ctx.report(f"correlating {ctx.selection}")
        # Stop ends it between time windows with `Stopped`: half the pairs
        # make no drift curve, so the table is left as it was.  Each file of
        # the selection gets a curve of its own, from the blinks the layers
        # show (`estimate_per_file`)
        corrected, drifts = estimate_per_file(
            ctx, settings, lambda table, used, select: estimate_drift_rcc(
                table, used, select=select, stop=ctx.stop))
        return drift_result(corrected, drifts, settings, lambda d: d.plot, warn=ctx.warn)
