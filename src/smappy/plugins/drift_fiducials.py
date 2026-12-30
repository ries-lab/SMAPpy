"""Fiducial drift correction: the tracks of beads, or DNA origami, one spline.

The work is in :mod:`smappy.fiducials` (its docstring has the decisions,
and where *markers* = structures departs from Picasso's *Undrift from
picked*, `postprocess.undrift_from_fiducials`, MIT licensed).
Ported from SMAP's ``driftcorrection_beads``, which took the beads from
SMAP's grouping (``numberInGroup`` above a count), subtracted each bead's
mean and averaged them in a running window of frames.  Here:

* beads are tracks of *Link tracks*' simple linker over the localizations
  brighter than *min photons*, with a memory of 50 frames, and a bead must
  be seen in a fraction of the frames rather than a count;
* each bead's offset is fitted with the curve, not its mean subtracted, so
  a bead that starts late or is interrupted lands where it belongs;
* the curve is a cubic B-spline (COMET's representation), not a running
  mean, and is zero at the first frame;
* the beads are those of the layer's filter and the ROI, not a choice of
  "View/Roi" or the ROI manager's sites; one file at a time, as in SMAP;
* a bead that disagrees with the others is left out (`beads.select_beads`,
  as MBM's), and any bead can be chosen by hand in the bead selector
  (`gui.bead_window`), where SMAP took them all;
* DNA origami and their binding sites are markers too (*markers* =
  structures, from the ROI manager or an id column), which SMAP's plugin
  did not take -- Picasso's *Undrift from picked* does.
"""
from __future__ import annotations

from dataclasses import dataclass

from typing import Dict, Optional

import numpy as np

from ..beads import BeadView, draw_bead_tracks, format_overrides, parse_overrides
from ..fiducials import (BEAD_KNOT, MARKERS, SOURCES, STRUCTURE_KNOT, FiducialSettings,
                         describe, estimate_drift_fiducials, find_and_choose)
from . import Cite, layer_param, Context, FormState, Notice, Plot, Plugin, Result, register, settings_values
from .drift_result import KeepsDrift


def _rois(ctx: Context):
    """The ROI manager's project, or None."""
    project = getattr(ctx, "rois", None)
    if project is None and ctx.session is not None:
        project = getattr(ctx.session, "rois", None)
    return project


def roi_regions(ctx: Context, file: Optional[int] = None):
    """Each used ROI of file ``file`` (None: any) as ``("ROI n", rows)``,
    rows of ``ctx.locs`` -- the session's localizations, which is what the
    ROI manager's rows index."""
    project = _rois(ctx)
    if project is None or not project.rois:
        raise ValueError("markers from the ROI manager, and it has no ROIs: draw "
                         "one round each marker there, or let the plugin find beads")
    if ctx.session is None or len(ctx.session.locs) != len(ctx.locs):
        raise ValueError("markers from the ROI manager need the session's table")
    out = []
    for i in project.ordered_ids():
        roi = project.rois[i]
        if not roi.use:
            continue
        if file is not None and project.sources[roi.file_id].number != file:
            continue
        out.append((f"ROI {roi.number}", np.asarray(project.session_rows(roi))))
    if not out:
        raise ValueError("no used ROI in this file: tick the marker ROIs' use, or "
                         "let the plugin find beads")
    return out


def _file(ctx: Context, mask) -> Optional[int]:
    if "filenumber" not in ctx.locs:
        return None
    files = np.unique(np.asarray(ctx.locs["filenumber"])[mask])
    return int(files[0]) if len(files) == 1 else None


@dataclass
class FiducialLayerSettings(FiducialSettings):
    """FiducialSettings with the layers it is measured from: all visible ones joined by
    default -- a drift is the sample's, so every channel shown measures it --
    or one, a layer of beads, say.  Here and not in `FiducialSettings`, which scripts
    and the command line use without a session."""
    use_layer: str = layer_param("together", help="which layers the drift is "
                                 "measured from: all visible ones, or one; it is "
                                 "applied to every localization either way")


@register("Analysis/Drift/Fiducials")
class FiducialDrift(KeepsDrift, Plugin):
    description = ("Estimate drift from fiducial markers -- beads, or DNA origami "
                   "and their binding sites -- and subtract it from all "
                   "localizations.")
    changes_locs = True
    cites = (Cite("10.1038/nprot.2017.024", "drift from picked structures (Picasso)",
                  when={"markers": "structures"}),)
    # beads are tracks of localizations, and the correction moves every one
    grouping = "ungrouped"
    Settings = FiducialLayerSettings
    name = "Fiducials drift correction"
    # 2: the other files of the table keep their positions; 3: a bead that
    # disagrees with the others is left out, and beads can be chosen by hand
    # 5: a 4Pi table's envelope z (z_env_nm) moved with z
    version = "6"
    # 6: from all visible layers together, or the one *layer* names, where it read layer 1

    def run(self, ctx: Context, settings: FiducialSettings) -> Result:
        locs = ctx.locs
        mask = np.asarray(ctx.selection.mask, bool)
        rows = None
        if "filenumber" in locs:
            numbers = np.asarray(locs["filenumber"])
            files = np.unique(numbers[mask])
            if len(files) > 1:
                raise ValueError(
                    f"the selection holds {len(files)} files; drift is of one "
                    f"acquisition: show one file in the layer and run it per file")
            # the curve is that file's: the others keep their positions
            if len(files) and numbers.min() != numbers.max():
                rows = numbers == files[0]
        regions = None
        if settings.source == SOURCES[1]:
            regions = roi_regions(ctx, _file(ctx, mask))
            ctx.report(f"markers in {len(regions)} ROIs")
        elif settings.source == SOURCES[2]:
            ctx.report(f"a marker per {settings.id_column} in {ctx.selection}")
        else:
            ctx.report(f"finding beads in {ctx.selection}")
        drift, beads, fit = estimate_drift_fiducials(locs, settings, select=mask,
                                                     regions=regions)
        if fit.empty:
            names = ", ".join(fit.empty[:5]) + (f" and {len(fit.empty) - 5} more"
                                                if len(fit.empty) > 5 else "")
            ctx.warn(f"no marker in {names}: fewer than two localizations"
                     + ("" if settings.markers == MARKERS[1] else
                        f" brighter than {settings.min_photons:g} photons"))
        chosen = fit.chosen
        axes = ("x", "y", "z")[:fit.residuals_nm.shape[1]]
        out = drift.apply(locs, rows=rows)
        # each bead's localizations named (`bead_id`), and what the selector
        # shows of each kept as a region table of them
        from ..beads import BEAD_ID, bead_values, with_bead_ids
        from ..region_runs import column_table
        mine = np.ones(len(locs), bool) if rows is None else np.asarray(rows, bool)
        from ..fiducials import _bead_ids
        out, offset = with_bead_ids(out, mine, _bead_ids(beads.bead[mine]))
        values, groups = bead_values(chosen, axes)
        step = {"label": self.name, "plugin": self.path, "version": self.version,
                "parameters": settings_values(settings)}
        table = column_table(out, BEAD_ID, self.name, np.asarray(chosen.ids) + offset,
                             values, step, layer=ctx.layer, session=ctx.session,
                             groups=groups)
        return Result(locs=out, id_regions={BEAD_ID: {self.name: table}},
                      text=describe(drift, beads, fit, settings.markers)
                      + f"\nkept per bead as 'per {BEAD_ID}: {self.name}'",
                      plot=drift.plot, settings=settings,
                      plots={"beads": Plot(
                          lambda figure: draw_bead_tracks(figure, chosen, axes,
                                                          time_unit="frame"),
                          name="beads", panels=2 * len(axes),
                          size=(9, 2.0 * len(axes) + 0.8))},
                      data={"drift": drift, "beads": len(beads),
                            "rms_nm": fit.rms_nm.tolist()})

    def react(self, changed: str, settings: FiducialSettings):
        """*markers* sets what suits them: a knot spacing for sparse markers
        (`fiducials.STRUCTURE_KNOT`) where it was the beads' default and
        back, and a source structures can come from -- they are named, never
        found."""
        if changed != "markers":
            return None
        out = {}
        if settings.markers == MARKERS[1]:
            if settings.spline_knot_frames == BEAD_KNOT:
                out["spline_knot_frames"] = STRUCTURE_KNOT
            if settings.source == SOURCES[0]:
                out["source"] = SOURCES[1]
        elif settings.spline_knot_frames == STRUCTURE_KNOT:
            out["spline_knot_frames"] = BEAD_KNOT
        return out or None

    def describe(self, ctx: Optional[Context], settings: FiducialSettings) -> FormState:
        """The button to the bead selector.  The beads are not counted here:
        finding them links every bright localization, too slow for each
        keystroke in the form."""
        structures = settings.markers == MARKERS[1]
        linked = settings.source == SOURCES[0]
        # nothing is linked from ROIs or ids: the linker's settings do not
        # apply; a structure keeps every localization, whatever its photons
        active = {"min_fraction": linked, "max_jump_nm": linked, "memory": linked,
                  "min_photons": not structures}
        shown = {"id_column": settings.source == SOURCES[2]}
        if structures and linked:
            return FormState(active=active, shown=shown, notice=Notice(
                "structures are not found: take them from the ROI manager or an "
                "id attribute (markers from)", kind="warning"))
        if ctx is None or ctx.locs is None or not len(ctx.locs):
            return FormState(active=active, shown=shown)
        from ..tracking.columns import integer_columns
        choices = {"id_column": [(c, c) for c in integer_columns(ctx.locs)]}
        hand = parse_overrides(settings.beads) if settings.beads else {}
        noun = "structure" if structures else "bead"
        if settings.source == SOURCES[1]:
            project = _rois(ctx)
            n = sum(1 for r in project.rois.values() if r.use) if project else 0
            text = f"a {noun} in each of the {n} used ROIs" if n else \
                "the ROI manager has no used ROI"
        elif settings.source == SOURCES[2]:
            text = (f"a {noun} per id of {settings.id_column}"
                    if settings.id_column in ctx.locs else
                    f"the table has no {settings.id_column}")
        else:
            text = "the beads are found and judged when run"
        if hand:
            text += f"; {len(hand)} chosen by hand"
        return FormState(active=active, shown=shown, choices=choices,
                         notice=Notice(text, "Select beads...", "bead selector",
                                       kind="info"))

    # -- the bead window's interface (`gui.bead_window`)
    def bead_view(self, ctx: Context, settings: FiducialSettings, source: int = 0):
        mask = np.asarray(ctx.selection.mask, bool)
        regions = (roi_regions(ctx, _file(ctx, mask)) if settings.source == SOURCES[1]
                   else None)
        found = find_and_choose(ctx.locs, settings, select=mask, regions=regions)
        beads = found.beads
        return BeadView(found.chosen, found.axes, [str(ctx.selection)], 0,
                        {"frames": [f"{a}-{b}" for a, b in zip(beads.first, beads.last)]},
                        found.where_nm, title="fiducials", time_unit="frame")

    def with_overrides(self, settings: FiducialSettings, view,
                       overrides: Dict[str, bool]) -> FiducialSettings:
        from dataclasses import replace
        every = {k: v for k, v in parse_overrides(settings.beads).items()
                 if k not in view.beads.names}
        every.update(overrides)
        return replace(settings, beads=format_overrides(every))
