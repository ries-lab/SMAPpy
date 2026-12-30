"""*CME analysis*: what each clathrin-coated structure of a *CME events* fit is, and what the
biologists report of them -- the lifetime distributions of pits and abortive structures, the
initiation density, the cohorts' intensity over time.  After *CME events* (`plugins/fit_cme.py`),
whose table it reads (one row per track and frame, ``measured``, ``p_spot``, ``overlap``, and the
fit's record, `fit_cme.RECORD`), as *Classify tracks* comes after *Fit moving spots*.

Everything per track is computed again from the table (`smappy.cme.track_values`), not taken from
the fitter's region table, so a saved fit is analysed as a fresh one is.  The categories, the
threshold between pits and abortive structures, the visitors, the finite-movie weighting and the
cohorts are cmeAnalysis' (Aguet et al. 2013), re-implemented from the paper; the lifetime mixture
is Loerke et al.'s (2009) two main populations.  Where it departs: `smappy.cme`'s docstring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import (Cite, 
    Context,
    FormState,
    Notice,
    Plot,
    Plugin,
    Result,
    layer_param,
    param,
    register,
    settings_values,
)

LABEL = "CME analysis"
#: the columns written on the localizations, and the table's metadata keys naming their codes
CLASS_COLUMN = "cme_class"
CATEGORY_COLUMN = "cme_category"
#: CCP, abortive, visitor or plaque (`cme.STRUCTURES`): the ROIs' keyword in the chain
STRUCTURE_COLUMN = "structure"
#: what a movie's summary is, in a batch's results (`smappy.cme.pool_batch`)
KIND = "cme summary"


@dataclass
class CMEClassSettings:
    """Which valid tracks are pits (CCPs) and which abortive: a threshold on their brightness."""
    threshold_photons: float = param(0.0, label="threshold", unit="photons", min=0.0,
                                     help="a valid track whose maximum reaches this is a pit "
                                          "(CCP), else abortive; 0: auto, from this movie's "
                                          "tracks; type a control's to compare conditions")
    percentile: float = param(95.0, label="percentile", min=50.0, max=99.9,
                              help="auto: the threshold is this percentile of the bulk of the "
                                   "tracks' early maxima")
    first_s: float = param(10.0, label="early maxima over", unit="s", min=0.0,
                           help="auto: each track's maximum over its first this many seconds")


@dataclass
class CMEValidSettings:
    """Which tracks have a lifetime one can trust."""
    min_frames: int = param(3, label="shortest", unit="frames", min=1,
                            help="a track shorter than this is short, not valid: at a frame or "
                                 "two its start and end are guesses")
    max_gap_share: float = param(0.5, label="gaps at most", min=0.0, max=1.0,
                                 help="the share of a track's frames it was not detected in")
    visitors: bool = param(True, label="visitors apart",
                           help="valid tracks shorter than the limit and bright from their "
                                "first frames are coats passing through, not pits")
    visitor_max_s: float = param(30.0, label="visitors shorter than", unit="s", min=0.0,
                                 help="the lifetime below which a track bright from its start "
                                      "is a visitor")


@dataclass
class CMEOutputsSettings:
    """What is drawn and fitted."""
    cohorts_s: str = param("10, 20, 40, 60, 80, 100, 120", label="cohorts", unit="s",
                           help="the lifetime bins whose traces are averaged, their edges")
    mixture: bool = param(False, label="fit the lifetimes",
                          help="the lifetimes as an exponential (abortive) and a Weibull "
                               "(productive) population")


@dataclass
class CMEAnalysisSettings:
    use_layer: str = layer_param("together")
    classes: CMEClassSettings = param(default_factory=CMEClassSettings, label="pits and abortive")
    valid: CMEValidSettings = param(default_factory=CMEValidSettings, label="valid tracks")
    outputs: CMEOutputsSettings = param(default_factory=CMEOutputsSettings, label="outputs")
    frame_time_ms: float = param(0.0, label="frame time", unit="ms", min=0.0, advanced=True,
                                 help="0: the fit's")


def _bounds(text: str) -> list:
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(float(part))
    return sorted(out)


def analyse(locs, settings: CMEAnalysisSettings, record: dict, frame_time_s: float) -> dict:
    """Everything, from the table: per track its values, category, class and visitor flag, the
    threshold, the lifetimes' weights and mixture, the densities and the cohorts.  A function of
    arrays and the record, so a script gets the same numbers without a session."""
    from .. import cme
    n_frames = int(record.get("n_frames") or (int(np.max(locs["frame"])) + 1))
    first = int(record.get("first_frame") or 0)
    buffer = int(record.get("buffer_frames", 5))
    alpha = float(record.get("alpha", 0.05))
    pixel_nm = float(record.get("pixel_nm") or 100.0)
    rows = {"track": np.asarray(locs["track_id"], np.int64),
            "frame": np.asarray(locs["frame"], np.int64) - first,
            "x": np.asarray(locs["x_nm"], np.float64), "y": np.asarray(locs["y_nm"], np.float64),
            "measured": np.asarray(locs["measured"], np.int8),
            "photons": np.asarray(locs["photons"], np.float64)}
    keep = rows["track"] >= 0
    rows = {k: v[keep] for k, v in rows.items()}
    fitted = {"photons": rows["photons"], "p_spot": np.asarray(locs["p_spot"], np.float64)[keep],
              "overlap": (np.asarray(locs["overlap"], bool)[keep] if "overlap" in locs
                          else np.zeros(int(keep.sum()), bool))}
    sigma_fit = (np.asarray(locs["sigma_nm"], np.float64)[keep] / pixel_nm if "sigma_nm" in locs
                 else None)
    options = cme.CMEOptions(buffer_frames=buffer, alpha=alpha)
    # as the fit found them: the same distance, and light moving between the two (positions in nm)
    compound = cme.compound_tracks(rows["track"], rows["frame"], rows["x"], rows["y"],
                                   rows["measured"], float(record.get("compound_nm", 250.0)),
                                   photons=rows["photons"])
    ids, v = cme.track_values(rows, fitted, n_frames, options, frame_time_s,
                              first_seconds=settings.classes.first_s, sigma_fit=sigma_fit,
                              sigma_psf=float(record.get("sigma_px") or 1.3), compound=compound)
    v["x_nm"], v["y_nm"] = v.pop("x_px"), v.pop("y_px")
    v["frame_first"] = v["frame_first"] + first
    v["frame_last"] = v["frame_last"] + first
    cat = cme.categories(v, frame_time_s, settings.valid.min_frames, settings.valid.max_gap_share)
    valid = cat == 0
    # each track's maximum over its first three frames, for the visitors
    order = np.lexsort((rows["frame"], rows["track"]))
    tids, start = np.unique(rows["track"][order], return_index=True)
    stop = np.r_[start[1:], len(order)]
    first3 = np.full(len(ids), np.nan)
    inside = np.isin(rows["measured"], cme.INSIDE)
    for i, (a, e) in enumerate(zip(start, stop)):
        r = order[a:e]
        own = r[inside[r]][:3]
        if len(own):
            first3[i] = np.nanmax(rows["photons"][own])
    visitor = (cme.visitors(v, first3, valid, frame_time_s, settings.valid.visitor_max_s)
               if settings.valid.visitors else np.zeros(len(ids), bool))
    c = settings.classes
    if c.threshold_photons > 0:
        threshold, mode, spread, how = float(c.threshold_photons), np.nan, np.nan, "typed"
    else:
        threshold, mode, spread = cme.ccp_threshold(v["photons_max_first"][valid & ~visitor],
                                                    c.percentile)
        how = f"the {c.percentile:g}th percentile of the early maxima's bulk"
    cls = np.zeros(len(ids), np.int8)
    if np.isfinite(threshold):
        cls[valid & ~visitor & (v["photons_max"] >= threshold)] = 1
        cls[valid & ~visitor & (v["photons_max"] < threshold)] = 2
    cls[visitor] = 3
    life_frames = np.rint(v["lifetime_s"] / frame_time_s)
    weights = cme.lifetime_weights(life_frames, n_frames, buffer)
    low = settings.valid.min_frames * frame_time_s
    high = (n_frames - 2 * buffer) * frame_time_s
    mixture = (cme.lifetime_mixture(v["lifetime_s"][cls > 0][cls[cls > 0] < 3],
                                    weights[cls > 0][cls[cls > 0] < 3], low, high)
               if settings.outputs.mixture else None)
    # initiations: the tracks whose start lies where a complete track can start, per area and time
    area = record.get("cell_area_um2")
    window = (n_frames - 2 * buffer) * frame_time_s / 60.0
    starts = ((v["frame_first"] - first) >= buffer) & ((v["frame_first"] - first) < n_frames - buffer)
    density = {}
    if area and window > 0:
        for name, m in (("all", starts & (cat != 5)), ("valid", starts & valid & ~visitor),
                        ("ccp", starts & (cls == 1)), ("abortive", starts & (cls == 2))):
            density[name] = float(m.sum() / area / window)
        density["persistent_per_um2"] = float(np.sum(cat == 5) / area)
    bounds = _bounds(settings.outputs.cohorts_s)
    coh = {name: cme.cohorts({**rows, "photons": rows["photons"]}, ids[cls == k],
                             v["lifetime_s"][cls == k], bounds, frame_time_s, buffer)
           for k, name in ((1, "CCP"), (2, "abortive"))} if len(bounds) > 1 else {}
    return {"ids": ids, "values": v, "category": cat, "class": cls, "visitor": visitor,
            "threshold": threshold, "mode": mode, "spread": spread, "threshold_how": how,
            "weights": weights, "mixture": mixture, "density": density, "cohorts": coh,
            "n_frames": n_frames, "frame_time_s": frame_time_s, "area_um2": area, "low": low,
            "high": high}


def weighted_median(x, w) -> float:
    x, w = np.asarray(x, np.float64), np.asarray(w, np.float64)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    o = np.argsort(x[ok])
    c = np.cumsum(w[ok][o])
    return float(x[ok][o][np.searchsorted(c, 0.5 * c[-1])])


def summary(out: dict) -> dict:
    """One movie's numbers, the row a batch pools (`smappy.cme.pool`): counts, the threshold,
    the lifetimes of pits and abortive structures with their weights, their weighted medians,
    the densities and the mixture."""
    v, cls, cat, w = out["values"], out["class"], out["category"], out["weights"]
    life = v["lifetime_s"]
    row = {"kind": KIND, "tracks": int(len(cls)), "valid": int(np.sum(cat == 0)),
           "ccp": int(np.sum(cls == 1)), "abortive": int(np.sum(cls == 2)),
           "visitors": int(np.sum(cls == 3)), "persistent": int(np.sum(cat == 5)),
           "threshold_photons": float(out["threshold"]),
           "ccp_share": float(np.sum(cls == 1) / max(np.sum((cls == 1) | (cls == 2)), 1)),
           "frame_time_s": float(out["frame_time_s"]),
           "cell_area_um2": float(out["area_um2"]) if out["area_um2"] else float("nan")}
    for k, name in ((1, "ccp"), (2, "abortive")):
        m = cls == k
        row[f"{name}_lifetime_median_s"] = weighted_median(life[m], w[m])
        row[f"{name}_lifetimes_s"] = [float(x) for x in life[m]]
        row[f"{name}_weights"] = [float(x) for x in w[m]]
        row[f"{name}_photons_max"] = [float(x) for x in v["photons_max"][m]]
    for name, d in out["density"].items():
        row[f"initiation_{name}_per_um2_min" if name != "persistent_per_um2" else name] = d
    if out["mixture"]:
        for name, x in out["mixture"].items():
            row[f"mixture_{name}"] = x
    return row


@register("Analysis/Tracking/CME analysis")
class CMEAnalysis(Plugin):
    """What each track of a *CME events* fit is -- valid or why not, a pit (CCP), abortive or a
    visitor -- and the lifetime distributions, the initiation density and the cohorts."""

    name = LABEL
    description = ("Each CME event's category and class -- pit (CCP), abortive, visitor -- from a "
                   "CME events fit; lifetime distributions, initiation density and cohort-averaged "
                   "intensity traces.")
    Settings = CMEAnalysisSettings
    changes_locs = True
    cites = (Cite("10.1016/j.devcel.2013.06.019", "categories, cohorts and lifetimes of clathrin-coated structures (cmeAnalysis)"),
             Cite("10.1371/journal.pbio.1000057", "the lifetime populations"))
    grouping = "ungrouped"
    version = "2"

    def describe(self, ctx: Optional[Context], settings: CMEAnalysisSettings) -> FormState:
        state = FormState()
        auto = settings.classes.threshold_photons <= 0
        state.active["classes.percentile"] = auto
        state.active["classes.first_s"] = auto
        state.active["valid.visitor_max_s"] = settings.valid.visitors
        if ctx is not None and ctx.session is not None and len(ctx.locs):
            if not all(c in ctx.locs for c in ("track_id", "measured", "p_spot")):
                state.notice = Notice("needs a CME events fit: its table has every track's rows "
                                      "(measured, p_spot)")
        return state

    def run(self, ctx: Context, settings: CMEAnalysisSettings) -> Result:
        from .. import cme
        from ..locs import Localizations
        from ..mathparse import remember
        from ..metadata import table_frame_time
        from ..region_runs import column_table
        from .fit_cme import RECORD
        locs = ctx.locs
        missing = [c for c in ("track_id", "measured", "p_spot", "photons", "frame", "x_nm", "y_nm")
                   if c not in locs]
        if missing:
            raise ValueError("needs a CME events fit; the table lacks " + ", ".join(missing))
        record = dict((locs.metadata or {}).get(RECORD) or {})
        frame_s = (settings.frame_time_ms / 1000.0 if settings.frame_time_ms > 0
                   else record.get("frame_time_s") or ((table_frame_time(locs) or 0.0) / 1000.0))
        if not frame_s:
            raise ValueError("the frame time is not known: type it (frame time, under more)")
        ctx.report("classifying the tracks")
        out = analyse(locs, settings, record, float(frame_s))
        ids, v, cls, cat = out["ids"], out["values"], out["class"], out["category"]
        kind = cme.structures(cls, cat)
        # no "structure" here: the ROIs' keyword list has that name, and a results column of it
        # would make *Filter ROIs*' structure == "abortive" ambiguous
        values = {**v, "category": cat.astype(np.float64), "class": cls.astype(np.float64),
                  "plaque": (kind == 4).astype(np.float64),
                  "ccp": (cls == 1).astype(np.float64), "abortive": (cls == 2).astype(np.float64),
                  "visitor": (cls == 3).astype(np.float64), "lifetime_weight": out["weights"]}
        tid = np.asarray(locs["track_id"], np.int64)
        pos = np.clip(np.searchsorted(ids, tid), 0, max(len(ids) - 1, 0))
        hit = (tid >= 0) & (len(ids) > 0) & (ids[pos] == tid) if len(ids) else np.zeros(len(tid), bool)
        col_cls = np.full(len(tid), -1, np.int8)
        col_cat = np.full(len(tid), -1, np.int8)
        col_kind = np.zeros(len(tid), np.int8)
        col_cls[hit], col_cat[hit] = cls[pos[hit]], cat[pos[hit]]
        col_kind[hit] = kind[pos[hit]]
        table = Localizations({**locs.columns, CLASS_COLUMN: col_cls, CATEGORY_COLUMN: col_cat,
                               STRUCTURE_COLUMN: col_kind}, dict(locs.metadata))
        table.metadata[CLASS_COLUMN] = {str(k): n for k, n in cme.CLASSES.items()}
        table.metadata[CATEGORY_COLUMN] = {str(k): n for k, n in cme.CATEGORIES.items()}
        table.metadata[STRUCTURE_COLUMN] = {str(k): n for k, n in cme.STRUCTURES.items()}
        for name in (CLASS_COLUMN, CATEGORY_COLUMN, STRUCTURE_COLUMN):
            remember(table, name, "", grouped="max")
        step = {"label": LABEL, "plugin": self.path, "version": self.version,
                "parameters": settings_values(settings)}
        region = column_table(table, "track_id", LABEL, ids, values, step, layer=ctx.layer,
                              session=ctx.session)
        lines = self._lines(out)
        row = summary(out)
        plots = {"lifetimes": Plot(lambda figure: draw_lifetimes(figure, out), panels=2, size=(11, 4)),
                 "cohorts": Plot(lambda figure: draw_cohorts(figure, out), panels=2, size=(11, 4)),
                 "categories": Plot(lambda figure: draw_categories(figure, out), panels=2,
                                    size=(11, 4))}
        return Result(locs=table, text="\n".join(lines), plots=plots, settings=settings,
                      id_regions={"track_id": {LABEL: region}}, data=row)

    @staticmethod
    def _lines(out: dict) -> list:
        from .. import cme
        cls, cat = out["class"], out["category"]
        counts = ", ".join(f"{name} {int(np.sum(cat == k))}" for k, name in cme.CATEGORIES.items()
                           if np.any(cat == k))
        lines = [f"{len(cls)} tracks: {counts}"]
        t = out["threshold"]
        lines.append(f"valid tracks: {int(np.sum(cls == 1))} pits (CCPs), {int(np.sum(cls == 2))} "
                     f"abortive, {int(np.sum(cls == 3))} visitors; threshold {t:.0f} photons "
                     f"({out['threshold_how']})" if np.isfinite(t) else
                     "too few valid tracks for a threshold: type one")
        v, w = out["values"], out["weights"]
        for k, name in ((1, "pits"), (2, "abortive")):
            m = cls == k
            if m.any():
                lines.append(f"{name}: lifetime median {weighted_median(v['lifetime_s'][m], w[m]):.0f} s "
                             f"(weighted for the movie's length), maximum "
                             f"{np.median(v['photons_max'][m]):.0f} photons")
        mx = out["mixture"]
        if mx and np.isfinite(mx.get("abortive_share", np.nan)):
            lines.append(f"lifetimes as two populations: {100 * mx['abortive_share']:.0f} % "
                         f"short-lived (mean {mx['abortive_mean_s']:.0f} s), the rest productive "
                         f"(mode {mx['productive_mode_s']:.0f} s, Weibull shape "
                         f"{mx['productive_shape']:.1f})")
        d = out["density"]
        if d:
            lines.append(f"initiations per um^2 per min over {out['area_um2']:.0f} um^2 of cell: all "
                         f"{d['all']:.3f}, pits {d['ccp']:.3f}, abortive {d['abortive']:.3f}; "
                         f"persistent structures {d['persistent_per_um2']:.3f} per um^2")
        lines.append(f"{CLASS_COLUMN}, {CATEGORY_COLUMN} and {STRUCTURE_COLUMN} written; the tracks kept as "
                     f"'per track_id: {LABEL}'")
        return lines


# ---------------------------------------------------------------------- figures
COLOURS = {1: "#3b8fd9", 2: "#e0453a", 3: "#7f7f7f"}


def draw_lifetimes(figure, out) -> None:
    """The lifetime distributions of pits and abortive structures, weighted for the movie's
    length, with the mixture's populations; and the early maxima with the threshold."""
    a, b = figure.subplots(1, 2)
    v, cls, w = out["values"], out["class"], out["weights"]
    dt = out["frame_time_s"]
    life = v["lifetime_s"]
    top = max(np.nanmax(life[cls > 0]) if np.any(cls > 0) else 10 * dt, 10 * dt)
    bins = np.arange(0, top + 2 * dt, dt) - dt / 2
    total = np.nansum(w[(cls == 1) | (cls == 2)])
    for k, name in ((1, "pits (CCPs)"), (2, "abortive")):
        m = cls == k
        if m.any():
            h, e = np.histogram(life[m], bins=bins, weights=w[m])
            a.step(e[:-1], h / max(total, 1e-9) / dt, where="post", color=COLOURS[k], label=name)
    mx = out["mixture"]
    if mx and np.isfinite(mx.get("abortive_share", np.nan)):
        t = np.linspace(out["low"], min(top, out["high"]), 300)
        s, m_ = mx["abortive_share"], mx["abortive_mean_s"]
        k = mx["productive_shape"]
        lam = mx["productive_mode_s"] / ((k - 1) / k) ** (1 / k)
        lo, hi = out["low"], out["high"]
        ze = np.exp(-lo / m_) - np.exp(-hi / m_)
        zw = np.exp(-(lo / lam) ** k) - np.exp(-(hi / lam) ** k)
        a.plot(t, s * np.exp(-t / m_) / m_ / ze, "--", color="0.4", lw=1, label="short-lived")
        a.plot(t, (1 - s) * k / lam * (t / lam) ** (k - 1) * np.exp(-(t / lam) ** k) / zw, ":",
               color="0.2", lw=1.2, label="productive (Weibull)")
    a.set(xlabel="lifetime (s)", ylabel="density (1/s)", title="lifetimes of valid tracks")
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8)
    valid = out["category"] == 0
    early = v["photons_max_first"][valid & (cls != 3)]
    early = early[np.isfinite(early) & (early > 0)]
    if len(early) > 1:
        b.hist(early, bins=np.geomspace(early.min(), early.max(), 40), color="0.6")
        b.set_xscale("log")
    if np.isfinite(out["threshold"]):
        b.axvline(out["threshold"], color="#e0453a", label=f"threshold {out['threshold']:.0f}")
    if np.isfinite(out.get("mode", np.nan)):
        b.axvline(out["mode"], color="0.3", ls="--", lw=0.8, label="mode")
    b.set(xlabel="maximum over the first seconds (photons)", ylabel="valid tracks",
          title="early brightness")
    if b.get_legend_handles_labels()[0]:
        b.legend(fontsize=8)


def draw_cohorts(figure, out) -> None:
    """The cohorts: each lifetime bin's traces, stretched to its mean lifetime with the frames
    before and after them, averaged -- pits and abortive structures."""
    axes = figure.subplots(1, 2)
    import matplotlib.pyplot as plt
    for ax, name in zip(axes, ("CCP", "abortive")):
        coh = out["cohorts"].get(name, [])
        colours = plt.cm.viridis(np.linspace(0, 0.9, max(len(coh), 1)))
        for c, col in zip(coh, colours):
            if not c["n"]:
                continue
            lo, hi = c["bounds"]
            ax.fill_between(c["t_s"], c["mean"] - c["sem"], c["mean"] + c["sem"], color=col, alpha=0.25,
                            lw=0)
            ax.plot(c["t_s"], c["mean"], color=col, lw=1.2, label=f"{lo:g}-{hi:g} s ({c['n']})")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set(xlabel="time from appearance (s)", ylabel="photons",
               title="pits (CCPs)" if name == "CCP" else "abortive")
        if any(c["n"] for c in coh):
            ax.legend(fontsize=7)


def draw_categories(figure, out) -> None:
    """How many tracks of each category and class; and the valid tracks' brightness against
    their lifetime, coloured by class."""
    from .. import cme
    a, b = figure.subplots(1, 2)
    cat, cls, v = out["category"], out["class"], out["values"]
    names = list(cme.CATEGORIES.values())
    a.barh(names, [int(np.sum(cat == k)) for k in cme.CATEGORIES], color="0.6")
    a.invert_yaxis()
    a.set(xlabel="tracks", title="categories")
    for k, name in ((1, "pits"), (2, "abortive"), (3, "visitors")):
        m = cls == k
        b.scatter(v["lifetime_s"][m], v["photons_max"][m], s=5, alpha=0.5, color=COLOURS[k], label=name)
    if np.isfinite(out["threshold"]):
        b.axhline(out["threshold"], color="#e0453a", lw=0.8)
    m = cls > 0
    if np.any(m & (v["lifetime_s"] > 0) & (v["photons_max"] > 0)):
        b.set(xscale="log", yscale="log")
        b.legend(fontsize=8)
    b.set(xlabel="lifetime (s)", ylabel="maximum photons", title="valid tracks")


def pooled(rows) -> dict:
    """Many movies' summaries (`summary`) pooled: every movie's lifetimes together, with their
    weights, and each number of a movie as its median over the movies -- the cells of one
    condition (cmeAnalysis normalises the cells' intensities first; not done here)."""
    out = {"movies": len(rows)}
    for name in ("ccp", "abortive"):
        life = np.concatenate([np.asarray(r.get(f"{name}_lifetimes_s") or [], np.float64) for r in rows]
                              or [np.zeros(0)])
        w = np.concatenate([np.asarray(r.get(f"{name}_weights") or [], np.float64) for r in rows]
                           or [np.zeros(0)])
        out[f"{name}_n"] = int(len(life))
        out[f"{name}_lifetime_median_s"] = weighted_median(life, w)
    scalars = sorted({k for r in rows for k, x in r.items()
                      if isinstance(x, (int, float)) and not isinstance(x, bool)})
    for name in scalars:
        x = np.array([r.get(name, np.nan) for r in rows], np.float64)
        out[f"{name}_median"] = float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")
    return out


def pool_batch(folder) -> dict:
    """The *CME analysis* steps of a batch's output folder pooled (`pooled`): every file's
    ``results.json`` read for the steps whose data is a movie's summary (`KIND`)."""
    import json
    from pathlib import Path
    rows = []
    for path in sorted(Path(folder).glob("*/results.json")):
        for step in json.loads(path.read_text(encoding="utf-8")).get("steps") or []:
            data = step.get("data") if isinstance(step, dict) else None
            if isinstance(data, dict) and data.get("kind") == KIND:
                rows.append(data)
    return pooled(rows)
