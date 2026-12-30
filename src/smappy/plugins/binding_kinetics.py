"""Binding kinetics: a site's time trace, its binding events and qPAINT.

*Time Course* is the acquisition's: medians over a hundred windows of the
whole field, a window of fewer than ten localizations dropped.  A DNA-PAINT
site has a few hundred localizations in a few dozen events, and the
question is about it alone: did it bind at a steady rate all through, how
long were its bindings and the gaps between them, how many docking strands
does it carry.  This answers that, once per ROI or cluster or on a drawn
ROI, as Picasso's pick kinetics and qPAINT do (Jungmann et al. 2016); the
array functions and what was ported and changed are in
`smappy/binding_kinetics.py`.

The figure is the trace: each event a stem at its start, as high as its
localizations, over the cumulative count against the diagonal of a
constant rate -- what the ROI manager shows while Up and Down step through
the ROIs and Space un-ticks the bad ones.  A row keeps the events (a few
hundred numbers) so that figure comes back without measuring again.

*qPAINT* (`Analysis/DNA-PAINT/qPAINT`) reads the regions' results:
the bright and dark times pooled over them, the qPAINT index per region,
and the influx calibrated on regions of known site number (an ROI keyword),
which turns every index into sites.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import Cite, NO_FRAME_TIME, Context, FormState, Plot, Plugin, Result, param, register
from .. import binding_kinetics as bk
from .blinking import _localizations
from .roi import EVALUATION_HELP, SiteAnalysisPlugin, auto_only

PATH = "Analysis/DNA-PAINT/Binding kinetics"
TIME_AXES = (("frames", "frames"), ("seconds", "seconds"))


# ------------------------------------------------------------ the acquisition

# each table's per-file frame span, by the identity of its frame column: a
# block over 10^4 clusters asks once per cluster, and a min and max over a
# table of 10^7 frames each time would be minutes
_SPANS: Dict[int, Tuple[Any, Dict[int, Tuple[int, int]]]] = {}


def table_spans(locs) -> Dict[int, Tuple[int, int]]:
    """Each file's first and last frame in a whole table, remembered while
    its frame column lives."""
    if "frame" not in locs or not len(locs):
        return {}
    frame = locs["frame"]
    key = id(frame)
    found = _SPANS.get(key)
    if found is not None and found[0]() is frame:
        return found[1]
    file = locs["filenumber"] if "filenumber" in locs else None
    spans = bk.spans_of(frame, file)
    try:
        _SPANS[key] = (weakref.ref(frame, lambda _, key=key: _SPANS.pop(key, None)),
                       spans)
    except TypeError:                     # a column that takes no weak reference
        pass
    return spans


def acquisition(ctx: Context, locs, files, frames: Optional[int]
                ) -> Optional[Dict[int, Tuple[int, int]]]:
    """Each file's first and last frame of the acquisition: ``frames`` when
    set; else the file's ``n_frames`` (a simulation records it); else the
    file's first and last localization in the session's table.  None when
    none of these says -- a script's table of one region -- and the dark
    times at the ends are then not counted."""
    from ..metadata import file_metadata
    if frames:
        return {int(f): (0, int(frames) - 1) for f in files}
    out = {}
    for f in files:
        n = file_metadata(locs.metadata, int(f)).get("n_frames")
        if n:
            out[int(f)] = (0, int(n) - 1)
    missing = [int(f) for f in files if int(f) not in out]
    if missing and ctx.session is not None:
        whole = table_spans(ctx.session.locs)
        for f in missing:
            if f in whole:
                out[f] = whole[f]
    if any(int(f) not in out for f in files):
        return None
    return out


# --------------------------------------------------------------------- drawing

def draw_trace(figure, first, last, n, span, seconds: float = 1.0,
               unit: str = "frames", title: str = "") -> None:
    """Two panels on one time axis: each event a stem at its first frame as
    high as its localizations, and the cumulative events against the
    diagonal a constant rate would climb."""
    draw_traces(figure, [{"first": first, "last": last, "n": n}], span, seconds,
                unit, title)


def draw_traces(figure, traces, span, seconds: float = 1.0, unit: str = "frames",
                title: str = "") -> None:
    """`draw_trace` for several layers on one time axis, each in its colour
    (``traces``: dicts of ``first``, ``last``, ``n`` and, for several,
    ``name`` and ``colour``)."""
    top, bottom = figure.subplots(2, 1, sharex=True, squeeze=True)
    lo, hi = span
    several = len(traces) > 1
    for trace in traces:
        first, last, n = (np.asarray(trace[k], float) for k in ("first", "last", "n"))
        dots = trace.get("colour") or "0.25"
        line = trace.get("colour") or "#1f77b4"
        t = first * seconds
        if len(t):
            top.vlines(t, 0, n, color=dots, lw=1)
            top.plot(t, n, "o", ms=2.5, color=dots)
            top.hlines(n, t, (last + 1) * seconds, color=dots, lw=1)
        k = len(first)
        name = trace.get("name", "") if several else ""
        bottom.step(np.r_[lo, first, hi + 1] * seconds, np.r_[0, np.arange(1, k + 1), k],
                    where="post", color=line, lw=1.2,
                    label=f"{name}: events" if name else "events")
        bottom.plot(np.array([lo, hi + 1]) * seconds, [0, k], "--",
                    color=trace.get("colour") or "0.5", lw=0.9,
                    alpha=0.6 if several else 1,
                    label=None if several else "constant rate")
    top.set_ylabel("localizations\nper event", fontsize=8)
    top.set_ylim(bottom=0)
    bottom.set_ylabel("events so far", fontsize=8)
    bottom.set_xlabel(f"time ({unit})")
    bottom.set_xlim(lo * seconds, (hi + 1) * seconds)
    bottom.legend(fontsize=7, frameon=False, loc="upper left")
    if title:
        top.set_title(title, fontsize=7.5, color="0.25")


def summary_line(values: Dict[str, float]) -> str:
    """One line of what a region measured, for the text and the title."""
    parts = [f"{values['n_events']} events, {values['n_locs']} localizations"]
    if np.isfinite(values.get("tau_bright_frames", np.nan)):
        parts.append(f"bright {values['tau_bright_frames']:.3g} frames")
    if np.isfinite(values.get("tau_dark_frames", np.nan)):
        parts.append(f"dark {values['tau_dark_frames']:.4g} frames")
    if np.isfinite(values.get("qpaint_index", np.nan)):
        parts.append(f"qPAINT index {values['qpaint_index']:.3g} "
                     f"± {values['qpaint_index_err']:.2g} /frame")
    if np.isfinite(values.get("n_sites", np.nan)):
        parts.append(f"{values['n_sites']:.2f} ± {values['n_sites_err']:.2f} sites")
    return "; ".join(parts)


# ---------------------------------------------------------------- the plugin

@dataclass
class BindingKineticsSettings:
    link_gap: int = param(bk.LINK_GAP, label="link gap", unit="frames", min=0,
                          help="frames without a localization inside one binding "
                               "event; a longer gap is a dark time")
    estimator: str = param("ml", label="estimator", choices=bk.ESTIMATORS,
                           help="how the mean bright and dark times are found")
    influx: Optional[float] = param(None, label="influx", unit="1/frame", min=0.0,
                                    help="bindings per frame of one site, from qPAINT's "
                                         "calibration; empty: no site count")
    time_axis: str = param("frames", label="time in", choices=TIME_AXES,
                           help="the unit of the trace's time axis")
    windows: int = param(bk.WINDOWS, label="windows", min=2, advanced=True,
                         help="windows of the trace kept for Curves")
    frames: Optional[int] = param(None, label="acquisition", unit="frames", min=1,
                                  advanced=True,
                                  help="auto: the file's frames, else its first to "
                                       "last localization")
    frame_time_ms: Optional[float] = param(None, label="frame time", unit="ms",
                                           min=0.001, advanced=True,
                                           help="auto: the file's, else its exposure")




def _seconds(settings: BindingKineticsSettings, locs) -> Optional[float]:
    from ..metadata import table_frame_time
    return settings.frame_time_ms or table_frame_time(locs)


@register("Analysis/DNA-PAINT/Binding kinetics")
class BindingKinetics(Plugin):
    """A site's time trace and binding events: bright and dark times, the
    qPAINT index and, with an influx, its binding sites; values to curate
    sticky or partial sites by.  On the view, the selection is one site."""

    Settings = BindingKineticsSettings
    changes_locs = False
    cites = (Cite("10.1038/nmeth.3804", "qPAINT, sites from the binding rate"),
             Cite("10.1038/nprot.2017.024", "the kinetics of a pick (Picasso)"))
    per_region = True
    follow_roi = True
    version = "3"        # 3: each visible layer, its values ending _L2, _L3

    def describe(self, ctx, settings: BindingKineticsSettings) -> FormState:
        state = FormState()
        if ctx is not None and settings.time_axis == "seconds" and \
                not settings.frame_time_ms:
            from ..metadata import table_frame_time
            from . import frame_time_notice
            try:
                if not table_frame_time(ctx.locs):
                    state.notice = frame_time_notice()
            except Exception:                              # noqa: BLE001
                pass
        return state

    def run(self, ctx: Context, settings: BindingKineticsSettings) -> Result:
        # each visible layer on its own: two imager strands bind with their
        # own rates; the first layer's numbers keep their names, the others'
        # end in _L2, _L3 (version 3)
        layers = ctx.layers()
        values: Dict[str, Any] = {}
        arrays: Dict[str, Any] = {}
        texts, traces, events_by = [], [], {}
        span, unit, scale = (0, 0), "frames", 1.0
        for layer in layers:
            v, a, events, spans, ft = self._kinetics(ctx, layer, settings)
            values.update({f"{k}{layer.suffix}": x for k, x in v.items()})
            arrays.update({f"{k}{layer.suffix}": x for k, x in a.items()})
            events_by[layer.name] = events
            text = summary_line(v)
            if spans and len(spans) == 1 and v["n_events"]:
                text += (f"; frames {v['first_frame']}-{v['last_frame']}, "
                         f"mean at {v['mean_frame_rel']:.2f} of the acquisition, "
                         f"{100 * v['peak_window_fraction']:.0f} % in its busiest "
                         f"twentieth")
            if not ctx.per_region and v["n_events"] > 1000:
                text += ("; the selection is taken as one site: draw an ROI round one, "
                         "or run per region")
            texts.append((f"{layer.name}: " if len(layers) > 1 else "") + text)
            if spans:
                here = (min(lo for lo, _ in spans.values()),
                        max(hi for _, hi in spans.values()))
                span = here if not traces else (min(span[0], here[0]),
                                                max(span[1], here[1]))
            seconds = settings.time_axis == "seconds"
            scale = ft / 1000.0 if seconds else 1.0
            unit = "s" if seconds else "frames"
            traces.append({"first": events.first.tolist(), "last": events.last.tolist(),
                           "n": events.n.tolist(), "name": layer.name,
                           "colour": layer.colour if len(layers) > 1 else ""})
        title = (summary_line(values)
                 if len(layers) == 1 else
                 " / ".join(f"{t['name']}: {len(t['first'])} events" for t in traces))
        trace = {"traces": traces, "span": list(span), "seconds": scale,
                 "unit": unit, "title": title}
        if len(traces) == 1:
            # one layer: saved as before, so a region's figure reads either way
            trace = {**{k: traces[0][k] for k in ("first", "last", "n")},
                     "span": list(span), "seconds": scale, "unit": unit, "title": title}

        def plot(figure) -> None:
            draw_traces(figure, traces, span, seconds=scale, unit=unit, title=title)

        return Result(text="\n".join(texts), values=values, arrays=arrays,
                      settings=settings,
                      data={"events": next(iter(events_by.values())),
                            "events_by_layer": events_by, "trace": trace},
                      plot=Plot(draw=plot, panels=2, size=(6.0, 4.4)),
                      title="binding kinetics")

    @staticmethod
    def _kinetics(ctx: Context, layer, settings: BindingKineticsSettings):
        """One layer's events and numbers: ``(values, arrays, events, spans,
        frame time)``."""
        locs, blink = _localizations(ctx, layer)
        if "frame" not in locs:
            raise ValueError("the table has no frame attribute: "
                             f"it has {', '.join(sorted(locs.keys()))}")
        if not len(locs) and not ctx.per_region:
            raise ValueError(f"no localizations to measure in {layer.name}: draw an "
                             "ROI round a site")
        frame = np.asarray(locs["frame"])
        file = (np.asarray(locs["filenumber"], np.int64) if "filenumber" in locs
                else np.zeros(len(locs), np.int64))
        spans = acquisition(ctx, locs, np.unique(file), settings.frames)
        ft = _seconds(settings, locs)
        if settings.time_axis == "seconds" and not ft:
            raise ValueError(NO_FRAME_TIME)
        values, arrays, events = bk.region_kinetics(
            frame, blink, file, settings.link_gap, spans, settings.estimator,
            settings.influx, ft, settings.windows)
        if spans is None:
            spans = bk.spans_of(frame, file)
        return values, arrays, events, spans, ft

    def keep(self, result: Result):
        """The events (three numbers each) and the span: what the trace is
        drawn from, a few hundred numbers for a site, never its
        localizations (`docs/regions.md`, "Figures")."""
        trace = (result.data or {}).get("trace")
        return dict(trace) if trace else None

    def restore(self, saved):
        try:
            if "traces" in saved:
                traces = [{"first": t["first"], "last": t["last"], "n": t["n"],
                           "name": str(t.get("name", "")),
                           "colour": str(t.get("colour", ""))} for t in saved["traces"]]
            else:
                traces = [{"first": saved["first"], "last": saved["last"],
                           "n": saved["n"]}]
            span = tuple(int(v) for v in saved["span"])
            scale, unit = float(saved.get("seconds", 1.0)), str(saved.get("unit", "frames"))
            title = str(saved.get("title", ""))
        except (KeyError, TypeError, ValueError):
            return None
        return Result(plot=Plot(draw=lambda figure: draw_traces(
            figure, traces, span, seconds=scale, unit=unit, title=title),
            panels=2, size=(6.0, 4.4)), title="binding kinetics")


# ------------------------------------------------------------- qPAINT summary

def pooled_kinetics(totals, periods, bright, influx: Optional[float] = None,
                    known_sites: float = 1.0) -> Dict[str, float]:
    """Pooled over regions: the qPAINT index from their dark frames and
    periods (`binding_kinetics.pooled_index`), the mean bright time of
    their events, and the influx it gives for ``known_sites`` sites each."""
    index, err = bk.pooled_index(totals, periods)
    bright = np.asarray(bright, float)
    bright = bright[np.isfinite(bright)]
    out = {"index": index, "index_err": err,
           "tau_bright_frames": float(bright.mean()) if len(bright) else float("nan"),
           "influx": index / known_sites, "influx_err": err / known_sites}
    if influx:
        out["influx"], out["influx_err"] = float(influx), 0.0
    return out


def draw_qpaint(figure, bright, dark, index, sites, calibration, pooled,
                influx: float) -> None:
    """Four panels: the bright and dark times of every region's events with
    the pooled means, the qPAINT index per region and the sites it gives,
    the calibration regions drawn apart."""
    from .blinking import integer_edges
    axes = figure.subplots(2, 2, squeeze=False).ravel()
    dark_tau = 1.0 / pooled["index"] if pooled["index"] else np.nan
    for ax, values, label, tau, name, start in (
            (axes[0], bright, "bright time (frames)", pooled["tau_bright_frames"],
             "mean", 1),
            (axes[1], dark, "dark time (frames)", dark_tau, "calibration", 0)):
        values = np.asarray(values, float)
        values = values[np.isfinite(values)]
        if len(values):
            edges = integer_edges(values, start=start)
            ax.stairs(np.histogram(values, edges)[0], edges, color="0.3")
            ax.set_yscale("log")
        if np.isfinite(tau):
            ax.axvline(tau, color="#d62728", lw=1, ls="--", label=f"{name} {tau:.4g}")
            ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel(label)
        ax.set_ylabel("events")
    index, sites = np.asarray(index, float), np.asarray(sites, float)
    calibration = np.asarray(calibration, bool)
    for ax, values, label in ((axes[2], index, "qPAINT index (1/frame)"),
                              (axes[3], sites, "binding sites")):
        ok = np.isfinite(values)
        if ok.any():
            edges = np.histogram_bin_edges(values[ok],
                                           bins=int(min(30, max(5, ok.sum() // 3))))
            ax.hist([values[ok & ~calibration], values[ok & calibration]], edges,
                    stacked=True, color=["0.6", "#1f77b4"],
                    label=["regions", "calibration"])
            if calibration.any() and (~calibration).any():
                ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel(label)
        ax.set_ylabel("regions")
    axes[3].set_title(f"influx {influx:.3g} /frame per site", fontsize=8)


def _no_lists():
    return [("", "every region")]


@dataclass
class QpaintSettings:
    evaluation: str = param("", label="results from", choices=auto_only,
                            help=EVALUATION_HELP)
    known_sites: float = param(1.0, label="known sites", min=0.001,
                               help="binding sites in each calibration region")
    keyword_list: str = param("", label="calibrate on", choices=_no_lists,
                              help="an ROI keyword list naming the calibration "
                                   "regions; every region: all of them")
    keyword: str = param("", label="keyword",
                         help="the keyword of the calibration regions")
    influx: Optional[float] = param(None, label="influx", unit="1/frame", min=0.0,
                                    advanced=True,
                                    help="auto: calibrated here; set to use a known one")


@register("Analysis/DNA-PAINT/qPAINT")
class Qpaint(SiteAnalysisPlugin):
    """qPAINT over the regions: their bright and dark times pooled, the
    influx calibrated on regions of known site number, and the sites of
    every region from its qPAINT index (Binding kinetics)."""

    Settings = QpaintSettings
    name = "qPAINT"
    changes_locs = False
    cites = (Cite("10.1038/nmeth.3804", "qPAINT"),
             Cite("10.1038/nprot.2017.024", "the influx calibration (Picasso)"))
    version = "2"        # 2: a qPAINT per layer Binding kinetics measured
    evaluator = PATH

    def describe(self, ctx, settings: QpaintSettings) -> FormState:
        state = super().describe(ctx, settings)
        if ctx is None:
            return state
        lists = list(getattr(ctx.rois, "annotation_lists", {}) or {})
        state.choices["keyword_list"] = [("", "every region")] + [(n, n) for n in lists]
        # the calibration is typed in, or found on a keyword's regions
        calibrating = not settings.influx
        state.active = {"known_sites": calibrating, "keyword_list": calibrating,
                        "keyword": calibrating and bool(settings.keyword_list)}
        return state

    def run(self, ctx: Context, settings: QpaintSettings) -> Result:
        from .npc import column
        rows, ev = self.rows(ctx, settings)
        if not rows:
            raise ValueError("no binding kinetics in the regions yet: add Binding "
                             "kinetics to the per-region steps and run them")
        label = None if ev is None else ev.label
        # Binding kinetics measured each visible layer, the first under its
        # plain names and the others' ending _L2, _L3: one qPAINT per layer
        suffixes = [""] + [f"_L{k}" for k in range(2, 10)
                           if column(rows, f"qpaint_index_L{k}", label) is not None]
        names = _layer_names(ctx, len(suffixes))
        parts = [self._one(ctx, rows, ev, label, settings, suffix)
                 for suffix in suffixes]
        if len(parts) == 1:
            lines, data, drawn = parts[0]
        else:
            lines, data = [], {"layers": {}}
            for name, (part_lines, part_data, _) in zip(names, parts):
                lines.append(f"{name}:")
                lines += [f"  {line}" for line in part_lines]
                data["layers"][name] = part_data
            data.update({k: v for k, v in parts[0][1].items()})   # the first, as before

        def plot(figure) -> None:
            if len(parts) == 1:
                draw_qpaint(figure, *parts[0][2])
                return
            for sub, name, (_, _, drawn) in zip(
                    figure.subfigures(len(parts), 1, squeeze=False).ravel(), names, parts):
                draw_qpaint(sub, *drawn)
                sub.suptitle(name, fontsize=9)

        return Result(text="\n".join(lines), data=data, settings=settings,
                      plot=Plot(draw=plot, panels=4 * len(parts),
                                size=(7.5, 5.6 * len(parts))), title="qPAINT")

    def _one(self, ctx: Context, rows, ev, label, settings: QpaintSettings, suffix: str):
        """One layer's qPAINT from the region results ending ``suffix``:
        ``(lines, data, what draw_qpaint draws)``."""
        from .curves import Curves
        from .npc import column

        def values(name):
            key = column(rows, name + suffix, label)
            if key is None:
                raise ValueError(f"the region results have no {name + suffix}: run "
                                 "Binding kinetics again")
            return np.array([np.nan if r.get(key) is None else r.get(key) for r in rows],
                            float)

        index = values("qpaint_index")
        totals, periods = values("dark_total_frames"), values("dark_periods")
        if settings.keyword_list:
            key = column(rows, settings.keyword_list, None) or settings.keyword_list
            calibration = np.array([str(r.get(key, "")) == settings.keyword for r in rows])
            if not calibration.any() and not settings.influx:
                raise ValueError(f"no region has the keyword {settings.keyword!r} in "
                                 f"{settings.keyword_list!r} to calibrate on")
        else:
            calibration = np.ones(len(rows), bool)
        bright, dark = [], []
        if ev is not None:
            wanted = {str(r["roi_id"]) for r in rows}
            for region in Curves().regions(ctx, ev):
                if region.id in wanted:
                    bright.append(region.arrays.get("bright_frames" + suffix, np.zeros(0)))
                    dark.append(region.arrays.get("dark_frames" + suffix, np.zeros(0)))
        bright = np.concatenate(bright) if bright else np.zeros(0)
        dark = np.concatenate(dark) if dark else np.zeros(0)
        pooled = pooled_kinetics(totals[calibration], periods[calibration], bright,
                                 settings.influx, settings.known_sites)
        influx = pooled["influx"]
        if not (np.isfinite(influx) and influx > 0):
            raise ValueError("the calibration regions have too few events for an influx"
                             + (f" in the results ending {suffix}" if suffix else ""))
        sites = index / influx
        what = "ROIs" if ev is None or ev.on_rois else "regions"
        lines = [f"{len(rows)} {what}; influx {influx:.4g}"
                 + (f" ± {pooled['influx_err']:.2g}" if pooled["influx_err"] else "")
                 + " /frame per site"
                 + ("" if settings.influx else
                    f", from {int(calibration.sum())} {what} of {settings.known_sites:g} "
                    "sites"),
                 f"binding sites: mean {np.nanmean(sites):.2f}, median "
                 f"{np.nanmedian(sites):.2f}, sd {np.nanstd(sites):.2f}",
                 f"pooled bright time {pooled['tau_bright_frames']:.3g} frames"]
        ids = [r["roi_id"] for r in rows]
        data = {"influx": influx, "influx_err": pooled["influx_err"],
                "pooled": pooled, "sites": dict(zip(map(str, ids), sites.tolist())),
                "calibration": [str(i) for i, c in zip(ids, calibration) if c]}
        return lines, data, (bright, dark, index, sites, calibration, pooled, influx)


def _layer_names(ctx: Context, n: int):
    """What to call the layers of the results: the visible layers' names
    where as many are shown as were measured, else by their place."""
    try:
        shown = [f.name for f in ctx.layers() if f.index is not None]
    except Exception:
        shown = []
    if len(shown) == n:
        return shown
    return ["first layer"] + [f"layer {k} shown" for k in range(2, n + 1)]
