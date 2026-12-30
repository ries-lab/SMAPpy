"""*Classify tracks*: what each track of a walker movie is -- walker, stopped, diffusing,
unclear, too short, or a stuck molecule -- the two colours' tracks paired into molecules, and
the classes counted per area.  It runs after *Fit moving spots* (`plugins/fit_tracks.py`), whose
table it reads: ``track_id``, a ``channel`` per colour, the static layer's spots (``layer`` 1),
whether a fit is in the lit part (``lit``) and the fit's record (`track_fit.RECORD`: each
colour's own frames, the lit area).  Any linked table works without that record, with the own
frames found from the localizations and no stuck class.

One plugin for classes and pairing (Jonas, 2026-11-29): the pairing part is shown only for two
colours.  The stuck molecules are fitted by *Fit moving spots*, which has the static layer in
hand, and counted here.  The array work is `smappy.track_classes`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from . import (Cite, layer_param, 
    Context,
    FormState,
    Notice,
    Plot,
    Plugin,
    Result,
    param,
    register,
    settings_values,
)

LABEL = "Classify tracks"
#: the localizations' column of each track's class (a `track_classes.CLASSES` code; -1 none),
#: and the metadata key naming the codes
CLASS_COLUMN = "track_class"
CLASS_NAMES = "track_classes"
#: the metadata key of the pair counts and their chance control, two colours only
PAIRS = "track_pairs"
EXCITATION = (("auto", "auto"), ("every frame", "every frame"), ("alternating", "alternating"))
#: the classes' colours in the figures: walker, stopped, diffusing, unclear, short, stuck
HUES = {"walker": "#1f77b4", "stopped": "#ff7f0e", "diffusing": "#2ca02c",
        "unclear": "#9467bd", "short": "#b0b0b0", "stuck": "#d62728"}


@dataclass
class TimingSettings:
    """The clock: the camera's frame and each colour's own frames."""
    frame_time_ms: float = param(0.0, label="frame time", unit="ms", min=0.0,
                                 help="the camera's frame time; 0: the fit's record or the file's")
    exposure_ms: float = param(0.0, label="exposure", unit="ms", min=0.0,
                               help="each frame's exposure, the blur of a diffusing spot; 0: "
                                    "the frame time")
    excitation: str = param("auto", label="excitation", choices=EXCITATION,
                            help="which frames are a colour's own; auto: the fit's record, else "
                                 "alternating when each colour keeps to every other frame")


@dataclass
class ClassSettings:
    """What makes a track each class."""
    min_locs: int = param(8, label="at least", unit="localizations", min=2,
                          help="fewer: short")
    min_span_s: float = param(0.8, label="lasting", unit="s", min=0.0,
                              help="a track shorter in time: short")
    min_walk_nm: float = param(400.0, label="walks", unit="nm", min=0.0,
                               help="a walker: one walk at least this long")
    majority: float = param(0.5, label="mostly", min=0.0, max=1.0, advanced=True,
                            help="stopped or diffusing: more than this share of the "
                                 "localizations paused or diffusing")
    min_score: float = param(6.0, label="walking score", min=0.0, advanced=True,
                             help="a track's walks stand where walking explains it this much "
                                  "better (-2 log L) than any segmentation without walks")
    min_pause: int = param(5, label="pauses from", unit="localizations", min=2, advanced=True,
                           help="a pause needs this many localizations; fewer go with the "
                                "walk or diffusion beside them")
    stuck_s: float = param(2.0, label="stuck from", unit="s", min=0.0,
                           help="a static-layer spot lasting at least this long is stuck")


@dataclass
class NetworkStateSettings:
    """A tracking network's motion state per localization (*Fit moving spots (network)*'s ``p_walk``): its
    mean over a track checks the walkers and adds those the segmentation missed."""
    on: bool = param(True, label="use the network's state",
                     help="check the walkers and promote tracks by the network's walking probability")
    gate: float = param(0.3, label="walkers from", min=0.0, max=1.0,
                        help="a walker whose mean walking probability is below this: unclear")
    promote: float = param(0.6, label="promoted from", min=0.0, max=1.0,
                           help="a moving track whose mean walking probability reaches this: a walker, if "
                                "long enough and it moves far enough")
    moving_only: bool = param(True, label="gate on moving rows", advanced=True,
                              help="the walkers' mean walking probability over the rows the network does not "
                                   "call still, so that pauses do not pull a walker under the gate")
    promote_min_locs: int = param(8, label="promoted with", unit="localizations", min=2, advanced=True,
                                  help="a promoted track's fewest localizations")
    promote_min_nm: float = param(400.0, label="promoted moving", unit="nm", min=0.0, advanced=True,
                                  help="a promoted track's least distance from start to end")


@dataclass
class PairSettings:
    """The two colours' tracks joined into molecules, and whether they move as one."""
    on: bool = param(True, label="pair the colours",
                     help="join each track to the other colour's track it goes with")
    max_dt_ms: float = param(60.0, label="matched within", unit="ms", min=0.0,
                             help="localizations of the two colours this close in time are "
                                  "compared; alternating excitation puts them a frame apart")
    max_distance_nm: float = param(200.0, label="together within", unit="nm", min=1.0,
                                   help="matched localizations this close are together")
    min_matched: int = param(5, label="matches", min=1,
                             help="at least this many matched localizations")
    min_fraction: float = param(0.5, label="share together", min=0.0, max=1.0, advanced=True,
                                help="of the matches, the share that must be together")
    window_s: float = param(1.0, label="co-moving windows", unit="s", min=0.0,
                            help="each colour fitted with a line in windows of this")
    min_speed_nm_s: float = param(100.0, label="moving from", unit="nm/s", min=0.0,
                                  help="a window where neither moves this fast says nothing")
    max_angle_deg: float = param(30.0, label="directions within", unit="deg", min=0.0,
                                 max=180.0, advanced=True, help="a matching window's directions")
    max_ratio: float = param(1.5, label="speeds within", min=1.0, advanced=True,
                             help="a matching window's speeds, the faster over the slower")
    comove_distance_nm: float = param(200.0, label="lines within", unit="nm", min=1.0,
                                      advanced=True,
                                      help="a matching window's two lines at its centre")
    min_travel_nm: float = param(100.0, label="travel", unit="nm", min=0.0, advanced=True,
                                 help="a window is judged when each colour covers this much")
    min_points: int = param(4, label="points", min=2, advanced=True,
                            help="each colour's fewest localizations in a window")
    comoving_share: float = param(0.5, label="co-moving share", min=0.0, max=1.0,
                                  help="co-moving: at least this share of the judged windows match")
    chance_shift_nm: float = param(3000.0, label="chance shift", unit="nm", min=0.0,
                                   advanced=True,
                                   help="the chance pairs: colour 2 shifted this far in x and y")


@dataclass
class ClassifyTracksSettings:
    use_layer: str = layer_param("together")
    id_column: str = param("", label="track id",
                           help="the column naming the tracks; auto: track_id, else the first "
                                "track column the table has")
    timing: TimingSettings = param(default_factory=TimingSettings, label="timing",
                                   collapsed=True)
    classes: ClassSettings = param(default_factory=ClassSettings, label="classes")
    network: NetworkStateSettings = param(default_factory=NetworkStateSettings, label="network state")
    pairing: PairSettings = param(default_factory=PairSettings, label="two colours")
    time_bin_s: float = param(10.0, label="in time per", unit="s", min=0.1,
                              help="the classes counted in windows of this, for the figure "
                                   "of the classes against time")


def options_of(settings: ClassifyTracksSettings):
    from ..track_classes import ClassOptions, PairOptions
    c, p = settings.classes, settings.pairing
    return (ClassOptions(min_locs=int(c.min_locs), min_span_s=c.min_span_s,
                         min_walk_nm=c.min_walk_nm, majority=c.majority, min_score=c.min_score,
                         min_pause=int(c.min_pause), stuck_s=c.stuck_s,
                         state_gate=settings.network.gate if settings.network.on else None,
                         state_promote=settings.network.promote if settings.network.on else None,
                         state_moving=0.5 if settings.network.on and settings.network.moving_only else None,
                         promote_min_locs=int(settings.network.promote_min_locs),
                         promote_min_nm=float(settings.network.promote_min_nm)),
            PairOptions(max_dt_s=p.max_dt_ms / 1000.0, max_distance_nm=p.max_distance_nm,
                        min_matched=int(p.min_matched), min_fraction=p.min_fraction,
                        window_s=p.window_s, min_speed_nm_s=p.min_speed_nm_s,
                        max_angle_deg=p.max_angle_deg, max_ratio=p.max_ratio,
                        comove_distance_nm=p.comove_distance_nm, min_travel_nm=p.min_travel_nm,
                        min_points=int(p.min_points), comoving_share=p.comoving_share,
                        chance_shift_nm=p.chance_shift_nm))


def colours_of(locs) -> np.ndarray:
    """Each row's colour, 0 or 1: ``channel`` -- *Fit moving spots* writes the half there --
    else all 0."""
    if "channel" in locs:
        c = np.asarray(locs["channel"], np.int64)
        return c - c.min() if len(c) else c
    return np.zeros(len(locs), np.int64)


def own_frames_of(locs, colour, record: Optional[dict], excitation: str):
    """``({colour: first}, {colour: step}, how)``: each colour's own frames -- the fit's record,
    else every other frame where a colour keeps to one parity (`kymograph.own_frames`)."""
    colours = sorted(int(c) for c in np.unique(colour))
    halves = (record or {}).get("halves") or []
    if excitation == "auto" and halves and all(c < len(halves) for c in colours):
        return ({c: int(halves[c]["first"]) for c in colours},
                {c: int(halves[c]["step"]) for c in colours}, "the fit's record")
    from ..kymograph import own_frames
    par = own_frames(np.asarray(locs["frame"], np.int64), colour, colours,
                     "every frame" if excitation == "every frame" else
                     "alternating" if excitation == "alternating" else "auto")
    first = {c: (0 if p is None else int(p)) for c, p in par.items()}
    step = {c: (1 if p is None else 2) for c, p in par.items()}
    how = ("every frame" if all(p is None for p in par.values())
           else "every other frame, from the localizations")
    return first, step, how


@register("Analysis/Tracking/Classify tracks")
class ClassifyTracks(Plugin):
    """Each track a class -- walker, stopped, diffusing, unclear, short or stuck -- from its
    walks, pauses and diffusion measured with its own precision; with two colours the tracks
    paired into molecules, together or co-moving, beside the pairs found by chance; the classes
    counted per area."""

    name = LABEL
    description = ("Each track a class -- walker, stopped, diffusing, unclear, short, stuck -- "
                   "with two colours paired into molecules (together, co-moving) against "
                   "chance, and counted per lit area.")
    Settings = ClassifyTracksSettings
    changes_locs = True
    cites = (Cite("10.1103/PhysRevE.82.011917", "the motion blur of diffusing tracks"),)
    grouping = "ungrouped"
    version = "6"
    # 4: from all visible layers together, or the one *layer* names, where it read layer 1
    # 5: a tracking network's state as gate and promotion (*network state*), where the table has it
    # 6: the gate over each track's moving rows (*gate on moving rows* on): the state linker keeps pauses in walks

    def describe(self, ctx: Optional[Context], settings: ClassifyTracksSettings) -> FormState:
        state = FormState()
        on = settings.pairing.on
        for name in ("max_dt_ms", "max_distance_nm", "min_matched", "min_fraction", "window_s",
                     "min_speed_nm_s", "max_angle_deg", "max_ratio", "comove_distance_nm",
                     "min_travel_nm", "min_points", "comoving_share", "chance_shift_nm"):
            state.active[f"pairing.{name}"] = on
        for name in ("gate", "promote", "promote_min_locs", "promote_min_nm"):
            state.active[f"network.{name}"] = settings.network.on
        state.shown["network"] = False
        if ctx is None or ctx.session is None or not len(ctx.locs):
            return state
        state.shown["network"] = "p_walk" in ctx.locs
        from ..tracking.columns import track_column_choices
        state.choices["id_column"] = track_column_choices(ctx.locs)
        two = len(np.unique(colours_of(ctx.locs))) > 1
        state.shown["pairing"] = two
        from ..tracking.columns import auto_track_column
        if not (settings.id_column or auto_track_column(ctx.locs)):
            state.notice = Notice("no tracks: fit with Fit moving spots or link them first")
        return state

    def run(self, ctx: Context, settings: ClassifyTracksSettings) -> Result:
        from .. import track_classes as TC
        from ..locs import Localizations
        from ..mathparse import remember
        from ..metadata import table_frame_time
        from ..region_runs import column_table
        from ..track_fit import RECORD
        from ..tracking.columns import track_column
        locs = ctx.locs
        for c in ("x_nm", "y_nm", "frame"):
            if c not in locs:
                raise ValueError(f"needs {c}: the table has " + ", ".join(sorted(locs.keys())))
        column = track_column(locs, settings.id_column)
        record = (locs.metadata or {}).get(RECORD)
        n = len(locs)
        mask = np.asarray(ctx.selection.mask, bool)
        tid = np.where(mask, np.asarray(locs[column], np.int64), -1)
        colour = colours_of(locs)
        frame = np.asarray(locs["frame"], np.int64)
        tm = settings.timing
        frame_s = (tm.frame_time_ms / 1000.0 if tm.frame_time_ms > 0
                   else (record or {}).get("frame_time_s") or
                   ((table_frame_time(locs) or 0.0) / 1000.0))
        if not frame_s:
            raise ValueError("the frame time is not known: type it under timing (frame time)")
        exposure_s = tm.exposure_ms / 1000.0 if tm.exposure_ms > 0 else frame_s
        first, step, how = own_frames_of(locs, colour, record, tm.excitation)
        own = TC.own_index(frame, colour, first, step)
        steps = set(step.values())
        own_s = frame_s * (steps.pop() if len(steps) == 1 else 1)
        if len(set(step.values())) > 1:
            raise ValueError("the colours' own frames are spaced differently: type the "
                             "excitation under timing")
        static = (np.asarray(locs["layer"], np.int64) == 1) if "layer" in locs else np.zeros(n, bool)
        static_step = int((record or {}).get("static_every", 5))
        err = (np.asarray(locs["xy_err_nm"], np.float64) if "xy_err_nm" in locs
               else np.full(n, np.nan))
        x = np.asarray(locs["x_nm"], np.float64)
        y = np.asarray(locs["y_nm"], np.float64)
        copts, popts = options_of(settings)
        ctx.report("classifying")
        p_walk = (np.asarray(locs["p_walk"], np.float64) if settings.network.on and "p_walk" in locs
                  else None)
        p_still = (np.asarray(locs["p_still"], np.float64) if p_walk is not None and "p_still" in locs
                   else None)
        table = TC.classify(tid, own, x, y, err, own_s, exposure_s, copts, static, static_step, p_walk,
                            p_still)
        ids, cls = table["id"], table["class"]

        # per track: its colour, whether it is lit, static
        from ..traces import runs
        r = runs(tid, own)
        values = {k: v.astype(np.float64) for k, v in table.items() if k != "id"}
        values["class"] = cls.astype(np.float64)
        # a name a condition can read (`class` is Python's): Segment regions'
        # *keep* takes the walkers as ``walker == 1``
        values["walker"] = (cls == TC.WALKER).astype(np.float64)
        two = len(np.unique(colour[tid >= 0])) > 1
        track_colour = r.first(colour.astype(np.float64)[r.order]) if len(ids) else np.zeros(0)
        if two:
            values["channel"] = track_colour
        lit = None
        if "lit" in locs:
            lit = r.first(np.asarray(locs["lit"], np.float64)[r.order]) > 0 if len(ids) else np.zeros(0, bool)
            values["lit"] = lit.astype(np.float64)
        values["static"] = (r.first(static.astype(np.float64)[r.order]) if len(ids)
                            else np.zeros(0))

        out_cols = dict(locs.columns)
        lookup = np.full(n, -1, np.int64)
        if len(ids):
            pos = np.searchsorted(ids, tid)
            pos = np.clip(pos, 0, len(ids) - 1)
            hit = (tid >= 0) & (ids[pos] == tid)
            lookup[hit] = cls[pos[hit]]
        out_cols[CLASS_COLUMN] = lookup.astype(np.int8)

        # the pairs
        pairs = chance = None
        pair_table = None
        lines = []
        if two and settings.pairing.on:
            ctx.report("pairing")
            moving = np.where(static, -1, tid)
            t = frame * frame_s
            pairs = TC.pair_tracks(moving, colour, t, x, y, popts)
            ctx.report("chance pairs")
            chance = TC.chance_pairs(moving, colour, t, x, y, popts)
            # every moving track a molecule, as MINFLUX dual colour's pair_id: those
            # together in both colours one, so an ROI of pair_id is a molecule
            out_cols["pair_id"] = pairs.pair_id
            pid = np.array([pairs.track_pair.get(int(i), -1) for i in ids], np.float64)
            both, comoving = pairs.both, pairs.comoving

            def of_molecule(flags):
                return np.array([float(flags[int(p) - 1]) if p > 0 else 0.0 for p in pid])
            values["pair"] = pid
            values["together"] = of_molecule(both)
            values["comoving"] = of_molecule(comoving)
            values["dual"] = values["comoving"]
            pv = dict(pairs.values)
            cls_of = dict(zip(ids.tolist(), cls.tolist()))
            for c in (0, 1):
                pv[f"class_{c}"] = np.array([cls_of.get(int(k), -1) if np.isfinite(k) else -1
                                             for k in pv[f"track_{c}"]], np.float64)
            # a molecule walks when any of its tracks does: Segment regions'
            # *keep* takes the walking molecules as ``walker == 1``
            walking = np.zeros(len(pairs.ids))
            for track, molecule in pairs.track_pair.items():
                if cls_of.get(track) == TC.WALKER:
                    walking[molecule - 1] = 1.0
            pv["walker"] = walking
            pv["dual"] = pv["comoving"]
            pair_table = pv
        out = Localizations(out_cols, dict(locs.metadata))
        out.metadata[CLASS_NAMES] = list(TC.CLASSES)
        if pairs is not None:
            # kept with the table, so a later step or a saved file has the chance beside the
            # pairs (the tracking summary's dual share)
            out.metadata[PAIRS] = {"together": pairs.n_pairs,
                                   "comoving": pairs.n_comoving,
                                   "chance_together": chance.n_pairs,
                                   "chance_comoving": chance.n_comoving,
                                   "chance_shift_nm": float(popts.chance_shift_nm)}
        else:
            out.metadata.pop(PAIRS, None)
        remember(out, CLASS_COLUMN, "", grouped="max")
        if "pair_id" in out_cols:
            remember(out, "pair_id", "", grouped="max")

        step_record = {"label": LABEL, "plugin": self.path, "version": self.version,
                       "parameters": settings_values(settings)}
        id_regions = {column: {LABEL: column_table(out, column, LABEL, ids, values, step_record,
                                                   layer=ctx.layer, session=ctx.session)}}
        if pair_table is not None:
            id_regions["pair_id"] = {LABEL: column_table(out, "pair_id", LABEL, pairs.ids,
                                                         pair_table, step_record,
                                                         layer=ctx.layer, session=ctx.session)}

        # the counts, per colour, and per area
        area, area_how = self._areas(ctx, record, sorted(np.unique(track_colour).astype(int)))
        counts = {}
        names = ("GFP", "far-red") if two else ("",)
        lines.append(f"{len(ids)} tracks of {column}; own frames {how}, {own_s * 1000:.0f} ms apart")
        if p_walk is not None:
            nw = settings.network
            lines.append(f"the network's state: walkers from a mean walking probability of {nw.gate:g}, "
                         f"tracks promoted from {nw.promote:g}")
        for c in sorted(np.unique(track_colour).astype(int)):
            m = track_colour == c
            if lit is not None and area_how == "lit":
                m = m & lit
            per = {name: int(np.sum(m & (cls == k))) for k, name in enumerate(TC.CLASSES)}
            counts[c] = per
            a = area.get(c)
            text = ", ".join(f"{name} {v}" for name, v in per.items() if v)
            head = f"colour {c + 1}: " if two else ""
            lines.append(head + (text or "no tracks"))
            if a:
                lines.append("  " + ("per 100 um^2 " + ("lit" if area_how == "lit" else "of the ROI")
                                     + f" ({a:.0f} um^2): ")
                             + f"walkers {100 * per['walker'] / a:.1f}, stuck {100 * per['stuck'] / a:.1f}")
        if area_how == "none":
            lines.append("no area: draw an ROI, or fit with Fit moving spots' static layer on, "
                         "for densities")
        if pairs is not None:
            n_t, n_c = pairs.n_pairs, pairs.n_comoving
            c_t, c_c = chance.n_pairs, chance.n_comoving
            n_w = int(np.sum(pairs.both & (pair_table["walker"] > 0)))
            lines.append(f"molecules: {len(pairs.ids)}, {n_t} in both colours together, {n_c} co-moving (dual); by chance (colour 2 "
                         f"shifted {popts.chance_shift_nm:g} nm) {c_t} together, {c_c} co-moving; "
                         f"{n_w} pairs hold a walker")
        lines.append(f"{CLASS_COLUMN} written ({', '.join(f'{k} {n}' for k, n in enumerate(TC.CLASSES))})"
                     + ("; pair_id written" if pairs is not None else "")
                     + f"; the tracks kept as 'per {column}: {LABEL}'")

        t_all = frame * frame_s
        span = (float(t_all.min()), float(t_all.max())) if n else (0.0, 1.0)
        timeline = {int(c): TC.classes_in_time(np.where(colour == c, tid, -1), t_all, ids, cls,
                                               settings.time_bin_s, span)
                    for c in np.unique(track_colour).astype(int)}
        summary = {"counts": counts, "areas_um2": area, "area_from": area_how,
                   "pairs": None if pairs is None else
                   {k: v for k, v in out.metadata[PAIRS].items() if k != "chance_shift_nm"},
                   "timeline": timeline}

        def draw(figure):
            draw_classes(figure, counts, timeline, summary["pairs"], two, names)

        return Result(locs=out, text="\n".join(lines), settings=settings,
                      plot=Plot(draw, panels=3 if pairs is not None else 2,
                                size=(13 if pairs is not None else 9, 3.8)),
                      id_regions=id_regions, title=LABEL,
                      data={**summary, "classes": table, "region_values": values,
                            "pair_values": pair_table})

    def _areas(self, ctx: Context, record, colours):
        """``({colour: area um^2}, how)``: a drawn ROI's area for every colour, else each half's
        lit area from the fit's record, else none."""
        from ..regions import Region
        roi = ctx.region if isinstance(ctx.region, Region) else None
        if roi is None and not ctx.per_region:
            drawn = getattr(ctx.session, "roi", None)
            if isinstance(drawn, Region) and getattr(ctx.selection, "roi", None) is not None:
                roi = drawn
        if roi is not None:
            from .spatial_statistics import window_of_region
            a = window_of_region(roi).area / 1e6
            return {c: a for c in colours}, "roi"
        halves = (record or {}).get("halves") or []
        areas = {c: halves[c].get("lit_area_um2") for c in colours if c < len(halves)}
        if areas and all(areas.values()):
            return areas, "lit"
        return {}, "none"


def draw_classes(figure, counts: Dict[int, Dict[str, int]], timeline, pairs, two: bool,
                 names) -> None:
    """The classes per colour; the share of each class among the tracks present over time; and
    the pairs against chance."""
    from ..track_classes import CLASSES
    axes = figure.subplots(1, 3 if pairs is not None else 2)
    a, b = axes[0], axes[1]
    colours = sorted(counts)
    width = 0.8 / max(len(colours), 1)
    xs = np.arange(len(CLASSES))
    for i, c in enumerate(colours):
        a.bar(xs + i * width, [counts[c][k] for k in CLASSES], width,
              color=("#1fa31f", "#c03cc0")[c % 2] if two else "#555555",
              label=names[c] if two else None)
    a.set_xticks(xs + width * (len(colours) - 1) / 2)
    a.set_xticklabels(CLASSES, rotation=30, fontsize=8)
    a.set(ylabel="tracks", title="classes")
    if two:
        a.legend(fontsize=8)
    for i, c in enumerate(colours):
        edges, cnt = timeline[c]
        centre = 0.5 * (edges[1:] + edges[:-1])
        total = np.maximum(cnt.sum(axis=1), 1)
        for k, name in enumerate(CLASSES):
            if name == "short" or not cnt[:, k].any():
                continue
            b.plot(centre, cnt[:, k] / total, "-" if i == 0 else "--", color=HUES[name],
                   label=f"{name}" if i == 0 else None)
    b.set(xlabel="time (s)", ylabel="share of tracks present",
          title="classes over time" + (" (colour 2 dashed)" if two else ""))
    b.legend(fontsize=7)
    if pairs is not None:
        p = axes[2]
        labels = ("together", "co-moving")
        real = [pairs["together"], pairs["comoving"]]
        chance = [pairs["chance_together"], pairs["chance_comoving"]]
        xs = np.arange(2)
        p.bar(xs - 0.2, real, 0.4, color="#444444", label="pairs")
        p.bar(xs + 0.2, chance, 0.4, color="#bbbbbb", label="by chance")
        p.set_xticks(xs)
        p.set_xticklabels(labels)
        p.set(ylabel="pairs", title="two colours")
        p.legend(fontsize=8)
