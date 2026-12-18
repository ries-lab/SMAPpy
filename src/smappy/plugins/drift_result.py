"""What the drift plugins keep in the file, and how they draw it again.

COMET, RCC and the fiducial fit differ in how they find the curve and in nothing else afterwards,
so what is worth saving -- the curve itself -- and how it is drawn belong to
neither of them.  The mixin is what a plugin adds to say "my result is a
drift", and is the model for any other tool with a figure worth keeping.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..drift import Drift, limit_warning, widened
from ..locs import Localizations
from . import Context, Plot, PreflightChoice, Result, RunAgain, Stopped


def per_file(ctx: Context, estimate: Callable[[np.ndarray], Drift]
             ) -> Tuple[Localizations, List[Tuple[str, Drift]]]:
    """Estimate and correct each file of the selection on its own.

    Drift is of one acquisition: files opened together share frame numbers,
    so one curve over two of them averages frame 100 of the one with frame
    100 of the other, and applying it to the whole table moved files the
    selection never held by another file's curve.  So ``estimate(select)`` is
    called once per file the selection holds, with the selection cut to that
    file, and its curve moves that file's rows only; files outside the
    selection are left as they were.  A table of one file is corrected
    whole, as before, which also writes its ``drift_correction`` record.
    """
    locs = ctx.locs
    mask = np.asarray(ctx.selection.mask, bool)
    files = (np.asarray(locs["filenumber"]) if "filenumber" in locs
             else np.zeros(len(locs), np.int64))
    # bincount and min/max rather than np.unique: a sort of every row
    numbers = [int(k) for k in np.flatnonzero(np.bincount(files[mask]))]
    if not len(files) or files.min() == files.max():
        drift = estimate(mask)
        return drift.apply(locs), [("", drift)]
    names = list(getattr(ctx.session, "file_names", lambda: [])() or [])
    out, drifts = locs, []
    for k in numbers:
        name = names[k] if 0 <= k < len(names) else f"file {k + 1}"
        rows = files == k
        if ctx.stopped:
            raise Stopped("stopped between files: the table is left as it was")
        ctx.report(f"{name}: {int((mask & rows).sum()):,} localizations")
        drift = estimate(mask & rows)
        # the estimate reads the table as it came: other files' rows are all
        # that has changed in `out`, and a file is estimated from its own
        out = drift.apply(out, rows=rows)
        drifts.append((name, drift))
    return out, drifts


def estimate_per_file(ctx: Context, settings, estimate: Callable[..., Drift]
                      ) -> Tuple[Localizations, List[Tuple[str, Drift]]]:
    """`per_file` with the estimate made from the blinks the layers show.

    ``estimate(table, settings, select)`` makes a curve -- COMET's or RCC's
    -- from the rows ``select`` of ``table``.  With *merge blinks* on and a
    session to hand out its merged table (`merged_blinks`), that table is
    the session's merged one, each file's blinks of it, and the settings
    say not to merge again; the curve is then held to the localizations'
    last frame (`Drift.covering`) and records the settings as asked.
    Otherwise it is the localizations and the estimator merges them itself.
    """
    blinks = merged_blinks(ctx, settings)
    if blinks is None:
        return per_file(ctx, lambda select: estimate(ctx.locs, settings, select))
    table, mask = blinks
    n_frames = int(np.max(ctx.locs["frame"])) + 1 if len(ctx.locs) else 0
    unmerged = replace(settings, group=False)

    def from_blinks(select):
        rows = mask
        if "filenumber" in table and "filenumber" in ctx.locs:
            # the blinks of the files this part of the selection holds
            files = np.unique(np.asarray(ctx.locs["filenumber"])[select])
            rows = mask & np.isin(np.asarray(table["filenumber"]), files)
        ctx.report(f"estimating from {int(rows.sum()):,} merged blinks")
        drift = estimate(table, unmerged, rows).covering(n_frames)
        drift.settings = settings
        return drift
    return per_file(ctx, from_blinks)


def merged_blinks(ctx: Context, settings
                  ) -> Optional[Tuple[Localizations, np.ndarray]]:
    """The session's merged table and, as a mask over it, the blinks the
    estimate reads: ``(table, mask)``, or None to merge here
    (`drift._grouped`).

    The blinks are those the layers *layer* chose show -- every visible one
    for "together", each one's filter, ROI and slab over the merged table,
    or'ed -- and of them those holding a localization of the run's own
    selection (through `group_id`), so a script's or a chain's selection
    still decides.  None -- merge here -- with *merge blinks* off, without
    a session, in one region of a run over many (its own rows, not the
    session's table), where the settings ask a merge other than the
    session's (a script's *within*), or where the session has no merged
    table to hand out (a fit still adding to it).
    """
    from ..drift import merge_values
    session = ctx.session
    if not settings.group or session is None or ctx.per_region:
        return None
    if (settings.group_dx_nm, settings.group_dt) != merge_values(session):
        return None
    from ..layer_tables import TOGETHER
    layers = session.layers
    if str(getattr(settings, "use_layer", "")).strip() == TOGETHER:
        indices = [i for i, l in enumerate(layers) if not l.is_image and l.visible]
    else:
        indices = [ctx.layer]
    if not indices:
        return None
    asking = copy.copy(ctx)
    asking.grouping = "grouped"
    table, mask = None, None
    try:
        for i in indices:
            locs, selection = asking.table(i)
            if table is None:
                table, mask = locs, np.zeros(len(locs), bool)
            elif locs is not table:
                return None
            mask |= np.asarray(selection.mask, bool)
    except ValueError:
        return None
    if table is None or table is ctx.locs or "group_id" not in ctx.locs:
        return None
    # the blinks of the selected localizations; group_id - 1 is the row
    gid = np.asarray(ctx.locs["group_id"], np.int64)
    chosen = np.asarray(ctx.selection.mask, bool)
    if len(gid) != len(chosen):
        return None
    # SMAPpy's own ids start at 1 (`ids`): >= 1 rather than `assigned`
    rows = gid[chosen & (gid >= 1)] - 1
    if len(rows) and rows.max() >= len(table):
        return None                       # linked before rows were added
    held = np.zeros(len(table), bool)
    held[rows] = True
    return table, mask & held


def drift_result(corrected: Localizations, drifts: List[Tuple[str, Drift]],
                 settings, figure: Callable[[Drift], Any], warn=None, **extra) -> Result:
    """The result of `per_file`: one file's as it always was, several side
    by side -- a curve each, under its file's name.

    A curve that ran into its limit (`Drift.limited`) is warned about through
    ``warn`` (`Context.warn`: the log of a script, a chain, a batch), and the
    result offers to run again with that limit doubled (`run_again`)."""
    if len(drifts) == 1:
        drift = drifts[0][1]
        result = Result(locs=corrected, text=str(drift), plot=figure(drift),
                        data={"drift": drift, **extra}, settings=settings)
    else:
        result = Result(locs=corrected,
                        text="\n".join(f"{name}: {drift}" for name, drift in drifts),
                        plot=_side_by_side(drifts), settings=settings,
                        data={"drifts": dict(drifts), **extra})
    if corrected is not None:          # a restored curve is not run again
        for name, drift in drifts:
            said = limit_warning(drift)
            if said and warn is not None:
                warn(f"{name}: {said}" if name else said)
        result.again = run_again(drifts, settings)
    return result


def run_again(drifts: List[Tuple[str, Drift]], settings, plugin: str = "") -> Optional[RunAgain]:
    """The offer to run again with the limits the curves ran into doubled;
    None when none did.  ``plugin`` as `RunAgain` has it: empty, the plugin
    that ran, undone first; a path, that plugin run on what is there now --
    the drift step of a fitter's *after the fit*, whose fit stays."""
    limited: Dict[str, float] = {}
    for _, drift in drifts:
        limited.update(drift.limited)
    if not limited or settings is None:
        return None
    wider, changes = widened(settings, limited)
    if not changes:
        return None
    from ..drift import LIMIT_LABELS
    what = ", ".join(f"{LIMIT_LABELS[name]} {value:g} nm" for name, value in changes.items())
    said = "\n".join(limit_warning(d) for _, d in drifts if d.limited)
    after = ("It runs on the table as it is now, and finds the drift this "
             "correction left." if plugin else
             "This correction is undone first.")
    return RunAgain(text=f"{said[:1].upper()}{said[1:]}.\n\nRun again with {what}?  {after}  "
                         "Cancel keeps this correction.",
                    choices=[PreflightChoice(label=f"Run again with {what}", settings=wider)],
                    plugin=plugin, changes=changes)


def _side_by_side(drifts: List[Tuple[str, Drift]]) -> Plot:
    def draw(figure):
        axes = np.atleast_1d(figure.subplots(len(drifts), 1, sharex=True))
        for ax, (name, drift) in zip(axes, drifts):
            drift.plot(ax)
            ax.set_title(name, fontsize="medium")
    return Plot(draw, panels=len(drifts), size=(6, 2.2 * len(drifts) + 0.6))


class KeepsDrift:
    """`keep` / `restore` for a plugin whose result carries a `Drift`."""

    def keep(self, result: Result) -> Optional[Dict[str, Any]]:
        data = result.data or {}
        if data.get("drifts"):            # several files, a curve each
            return {"drifts": {name: d.to_dict() for name, d in data["drifts"].items()}}
        drift = data.get("drift")
        return None if drift is None else {"drift": drift.to_dict()}

    def restore(self, saved: Dict[str, Any]) -> Optional[Result]:
        # the settings as the plugin's own class: COMET's, or the fiducial
        # fit's; RCC keeps none
        cls = getattr(self, "Settings", None)
        try:
            if saved.get("drifts"):
                drifts = [(name, Drift.from_dict(d, cls))
                          for name, d in saved["drifts"].items()]
            else:
                drifts = [("", Drift.from_dict(saved.get("drift") or {}, cls))]
        except (TypeError, ValueError, AttributeError):
            return None
        drifts = [(name, d) for name, d in drifts if len(d)]
        if not drifts:
            return None
        return drift_result(None, drifts, drifts[0][1].settings,
                            lambda d: d.figure())
