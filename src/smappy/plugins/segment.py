"""Segment regions: ROIs for the ROI manager, by one of several methods.

`docs/smap_porting/wave2_design.md`, step 11, made three plugins that each
made ROIs into one, with a *method* choice and a settings part per method,
only the chosen one shown; `wave6_design.md` (decided with Jonas,
2026-10-25) made it simpler and gave it more structures.  A method is a
model of the structure:

* **circle template** -- a ring or a disc, at one radius or over a range of
  radii (`segmentation.find_circles`): nuclear pores, clathrin-coated pits,
  any round structure.  It replaced the ring template and density peaks; a
  disc at a small radius does density peaks' job, losing only its Gaussian
  blur's tolerance for blobs of no shape in particular, which was accepted;
* **beads** -- the bright, long-lived tracks of `fiducials.find_beads`
  (`segmentation.measure_beads`), for stability and drift: *Fiducials*
  takes each used ROI as a bead, and *Stability* runs per ROI;
* **from an id column** -- an ROI per id of `cluster_id` or any whole-number
  column, the cluster's hull or the project's shape
  (`region_column.column_regions`);
* **positions from a file** -- an ROI at each x, y of a csv
  (`segmentation.read_positions`), such as *Export table* writes;
* **like examples** -- Picasso's *pick similar*: the ROIs the user put on
  a few good structures are the examples, each measured on everything it
  holds, whatever its shape (`segmentation.measure_rows`); an ROI of the
  manager's shape and size settles on every structure of the field
  (`segmentation.similar_candidates`), and those whose values lie within
  the examples' mean plus or minus a few standard deviations are kept
  (`segmentation.similarity_window`).  Which ROIs are examples is
  *examples*: the used ones (by default), all, or those with a keyword --
  never the ones this method made, so a second run with *replace* learns
  from the same examples (decided with Jonas, 2026-11-08: place a few ROIs
  and go, with no keyword to give first).  The window is written as a
  *keep* condition and joined to the user's own, so the histograms show it
  and the run's text says it; Picasso keeps it out of sight.  The examples
  stay as they are and keep the candidates off them.

Every candidate of the circle template, beads and like examples is measured -- the shared values and its
model's own, `segmentation.VALUES` -- and **keep**, one condition in *Filter
ROIs*' syntax, decides which become ROIs (`segmentation.judge`): one field
in place of the ring template's five checks, and the structure's knowledge
in the preset rather than in the plugin.  The values go with each ROI
(``origin["values"]``) and are columns of the results table
(`roi_manager.core.segment_columns`), so *Filter ROIs*, *Sort regions* and the
summaries read them like anything measured.  They are kept in the origin
rather than as a "segment" evaluation because they describe the candidate
as it was found, not the ROI as it is now: an evaluation would go stale --
and its values vanish from the table -- the moment the ROI is moved or the
filter changed, and it would need a step, a signature and a table for
numbers that are never computed again.  No aliases for the old settings,
as in wave 2: chains and presets name the new ones.

A **preset** is a small YAML file of values (``NPC``: a ring of 55 nm with
the pore's checks as *keep*; ``CME``: discs of 30 to 150 nm; ``Circles``:
rings of 100 to 500 nm), shipped in ``smappy/data/segment_presets`` and the
user's under the config directory, which win over a shipped one of the same
name, as `io/conversions.py` keeps csv conversions.  Choosing one fills the
settings (`SegmentRegions.react`); the settings, not the preset's name, are
what a run uses and what the ROIs record.  A preset is fixed text and cannot
know the table, so ``NPC`` leaves SMAP's in-focus check (``psf_nm <= 150``)
for the user to add where the table has ``sigma_nm``.

Each ROI's origin names the method that made it (``origin["segment"]``)
beside the plugin, so *replace* removes the ROIs the same method made before
and leaves another method's: beads found after the pores do not delete them.

The circle template and beads search the file the ROI manager shows, as the
manager filters it -- a z or frame filter there limits the search, so
neither has a setting for it; from an id column reads the localizations of
every file, each ROI going to its own file, and positions from a file puts
each position on the file it names.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (Cite, layer_param, Context, FormState, Notice, Plot, Result, param, register,
               settings_values)
from .. import segmentation
from .region_column import (TRACE_VALUES, ColumnROIsSettings, column_regions, region_values,
                            trace_values)
from .roi import SegmenterPlugin, current_file, replace_param

PATH = "Analysis/Regions/Segment regions"

METHODS = (("circle", "circle template"), ("beads", "beads"),
           ("ids", "from an id attribute"), ("file", "positions from a file"),
           ("similar", "like examples"))
#: the methods that measure each candidate and judge it by *keep*
MEASURED = ("circle", "beads", "similar")

SHIPPED = Path(__file__).resolve().parent.parent / "data" / "segment_presets"
SUFFIX = ".yaml"


# ------------------------------------------------------------------ presets

def directories() -> List[Path]:
    """Where presets are looked for: the user's first, then the shipped ones."""
    from ..config import config_dir
    return [config_dir() / "segment_presets", SHIPPED]


def _flat(values: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def presets() -> Dict[str, Dict[str, Any]]:
    """Every preset by name, as dotted setting names and values; the user's
    win over a shipped one of the same name.  A file that cannot be read is
    left out, costing only itself."""
    import yaml
    out: Dict[str, Dict[str, Any]] = {}
    for d in directories():
        for path in sorted(d.glob(f"*{SUFFIX}")) if d.is_dir() else ():
            name = path.name[:-len(SUFFIX)]
            if name in out:
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(data, dict):
                out[name] = _flat(data)
    return out


def preset_values(name: str) -> Dict[str, Any]:
    """A preset's values, only those that are settings of this plugin (a
    preset written for a later version may name more)."""
    found = presets().get(name)
    if found is None:
        raise ValueError(f"no segmentation preset {name!r}: there are "
                         + (", ".join(sorted(presets())) or "none"))
    known = {k for k in settings_values(SegmentSettings())}
    return {k: v for k, v in found.items() if k in known and k != "preset"}


def preset_choices() -> List[tuple]:
    return [("", "-")] + [(name, name) for name in sorted(presets())]


# ------------------------------------------------------------------ settings

@dataclass
class CircleSettings:
    shape: str = param("disc", label="shape", choices=(("ring", "ring"), ("disc", "disc")),
                       help="a ring of localizations, or a filled disc")
    min_radius_nm: float = param(30.0, label="min radius", unit="nm", min=1.0,
                                 help="the smallest radius looked for; equal to the "
                                      "max for one radius")
    max_radius_nm: float = param(150.0, label="max radius", unit="nm", min=1.0,
                                 help="the largest radius looked for")
    ring_width_nm: float = param(15.0, label="ring width", unit="nm", min=1.0,
                                 help="half the width of the ring's band, and the "
                                      "width of the filter's ring")
    precision_nm: float = param(20.0, label="judge on precision", unit="nm", min=0.1,
                                advanced=True,
                                help="the fits and the far test use only "
                                     "localizations more precise than this")
    bin_nm: float = param(10.0, label="bin", unit="nm", min=0.1, advanced=True,
                          help="pixel size of the density image that is filtered")


@dataclass
class BeadSegmentSettings:
    min_photons: float = param(5000.0, label="min photons", min=0,
                               help="localizations dimmer than this are not beads")
    min_fraction: float = param(0.25, label="min length", min=0.0, max=1.0,
                                help="a bead is seen in at least this fraction "
                                     "of the frames")
    max_jump_nm: float = param(150.0, label="maximum jump", unit="nm", min=1.0,
                               advanced=True,
                               help="the farthest a bead moves between the frames "
                                    "it is seen in")
    memory: int = param(50, label="memory", unit="frames", min=0, advanced=True,
                        help="frames a bead may be missing from its track")


def _keyword_lists():
    return [("", "-")]


EXAMPLES = (("used", "used ROIs"), ("all", "all ROIs"), ("keyword", "a keyword"))


@dataclass
class SimilarSettings:
    examples: str = param("used", label="examples", choices=EXAMPLES,
                          help="which ROIs are the examples; never those this "
                               "method made")
    keyword_list: str = param("", label="keyword list", choices=_keyword_lists,
                              help="the ROI keyword list that marks the examples")
    keyword: str = param("", label="keyword",
                         help="the keyword the examples have in that list")
    compare: str = param("n_locs, rmsd_nm", label="compare",
                         help="the values a candidate must share with the "
                              "examples, comma separated")
    spread: float = param(2.0, label="spread", unit="SD", min=0.1,
                          help="a candidate's values lie within the examples' "
                               "mean plus or minus this many standard deviations")


@dataclass
class PositionsSettings:
    path: str = param("", label="file", kind="open_file",
                      file_filter="Text (*.csv *.tsv *.txt);;All files (*)",
                      help="a table with x_nm and y_nm, and optionally the file "
                           "each position belongs to")


@dataclass
class SegmentSettings:
    use_layer: str = layer_param("together")
    preset: str = param("", label="preset", choices=preset_choices,
                        help="a structure's values, which fill the settings; "
                             "-: the settings as they stand")
    method: str = param("circle", label="method", choices=METHODS,
                        help="how the regions are found")
    circle: CircleSettings = param(default_factory=CircleSettings,
                                   label="circle template")
    beads: BeadSegmentSettings = param(default_factory=BeadSegmentSettings,
                                       label="beads")
    ids: ColumnROIsSettings = param(default_factory=ColumnROIsSettings,
                                    label="from an id attribute")
    file: PositionsSettings = param(default_factory=PositionsSettings,
                                    label="positions from a file")
    similar: SimilarSettings = param(default_factory=SimilarSettings,
                                     label="like examples")
    keep: str = param("n_locs >= 10", label="keep", kind="text",
                      help='which candidates become ROIs, e.g. n_ring >= 4 and '
                           '40 <= radius_nm <= 70; empty: all')
    keep_rejected: bool = param(False, label="keep rejected",
                                help="add the candidates keep rejects as ROIs "
                                     "that are not used, to look at them")
    replace: bool = replace_param()


#: the keyword list an ROI of a two-colour table is annotated in, and its
#: three words: one colour, both, and both but not moving as one (*Find
#: steps*' proposal) -- one list, so the ROI manager filters by one choice
COLOURS_LIST = "colours"
SINGLE = "single"
DUAL = "dual"
APART = "apart"
COLOUR_WORDS = (SINGLE, DUAL, APART)


def draw_as(column: str) -> str:
    """How an ROI of this id column alone is drawn on *auto*: a track for a
    column that names tracks, an outline for any other (a cluster)."""
    from ..tracking.columns import TRACK_COLUMNS
    return "track" if column in TRACK_COLUMNS or "track" in column else "outline"


def made_by(roi, method: str) -> bool:
    """Whether Segment regions made this ROI with this method."""
    origin = roi.origin or {}
    return origin.get("method") == PATH and origin.get("segment") == method


def provided(settings: SegmentSettings) -> tuple:
    """The values the chosen method measures on each candidate."""
    key = settings.circle.shape if settings.method == "circle" else settings.method
    return segmentation.VALUES.get(key, ())


unavailable = segmentation.unavailable


# ------------------------------------------------------------------ like examples

def compared(settings: SegmentSettings) -> List[str]:
    """The values *compare* names, each one the method measures."""
    names = [n.strip() for n in settings.similar.compare.split(",") if n.strip()]
    if not names:
        raise ValueError("compare names no value: name at least one of "
                         + ", ".join(segmentation.VALUES["similar"]))
    known = segmentation.VALUES["similar"]
    unknown = [n for n in names if n not in known or n == "touching"]
    if unknown:
        raise ValueError(f"compare names {', '.join(unknown)}; it can name "
                         + ", ".join(n for n in known if n != "touching"))
    return names


def similar_shape(project) -> Tuple[str, float]:
    """``(shape, half-width)`` of a candidate: the ROI manager's own shape
    and size, the ROIs the user puts down -- Picasso's picks are its pick
    size too."""
    return project.shape, float(project.size_nm) / 2


def examples_of(project, settings: SegmentSettings) -> List[Any]:
    """The example ROIs of every file: the used ones, all, or those with
    the keyword -- never one this method made, whose numbers came from the
    examples in the first place.  An ROI of an id alone is a track or a
    cluster, not a structure's place, and is left out."""
    s = settings.similar
    if s.examples not in dict(EXAMPLES):
        raise ValueError(f"examples are {', '.join(dict(EXAMPLES))}, not {s.examples!r}")
    if s.examples == "keyword":
        if not s.keyword_list:
            raise ValueError("choose the keyword list that marks the examples, and "
                             "give them a keyword in the ROI manager")
        if s.keyword_list not in (project.annotation_lists or {}):
            raise ValueError(f"the ROI manager has no keyword list {s.keyword_list!r}")
        if not s.keyword:
            raise ValueError(f"give the examples' keyword in {s.keyword_list!r}")
    return [roi for roi in project.rois.values()
            if roi.spatial and roi.file_id in project.sources
            and not made_by(roi, "similar") and is_example(roi, settings)]


def is_example(roi, settings: SegmentSettings) -> bool:
    """Whether the ROI is one *examples* names, made by this method or not."""
    s = settings.similar
    if s.examples == "keyword":
        return bool(s.keyword_list) and roi.annotations.get(s.keyword_list) == s.keyword
    return s.examples == "all" or roi.use


def learn(project, settings: SegmentSettings
          ) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[float, float]], Tuple[str, float]]:
    """``(examples, window, (shape, half-width))``: each example ROI
    measured on everything it holds, of the table the manager shows and as
    it filters it (`ROIProject.indices`), and the window of values a
    candidate must fall in."""
    shape = similar_shape(project)
    rois = examples_of(project, settings)
    if len(rois) < 2:
        what = {"used": "used ROIs", "all": "ROIs",
                "keyword": f"ROIs with the keyword {settings.similar.keyword!r}"}
        raise ValueError(f"{len(rois)} {what[settings.similar.examples]} as "
                         "examples: put ROIs on at least 2 good structures, better "
                         "five or more")
    measured = [segmentation.measure_rows(project.state(roi.file_id).locs,
                                          project.indices(roi))
                for roi in rois]
    window = segmentation.similarity_window(measured, compared(settings),
                                            settings.similar.spread)
    return measured, window, shape


def joined_keep(window: Dict[str, Tuple[float, float]], keep: str) -> str:
    """The window's condition and the user's *keep*, both to hold."""
    learned = segmentation.window_condition(window)
    keep = keep.strip()
    if not keep:
        return learned
    return f"{learned} and ({keep})" if " or " in f" {keep} " else f"{learned} and {keep}"


def candidates(locs, settings: SegmentSettings, existing: Sequence = (),
               similar=None) -> List[Dict[str, Any]]:
    """Every candidate of the circle template, beads or like examples on a
    table, measured and judged by *keep* (each with ``use`` and
    ``failed``), strongest -- or most like the examples -- first.  *keep* is
    checked before the search, which can take a while.  ``similar`` is
    like examples' ``(window, radius)`` (`learn`), whose window joins
    *keep*."""
    keep = settings.keep
    if settings.method == "similar":
        if similar is None:
            raise ValueError("like examples learns from ROIs marked as examples: "
                             "run the plugin, which reads them")
        window, (shape, radius) = similar
        keep = joined_keep(window, settings.keep)
    if settings.method in MEASURED:
        segmentation.keep_test(keep, provided(settings), unavailable(locs))
    if settings.method == "circle":
        c = settings.circle
        if c.shape not in segmentation.SHAPES:
            raise ValueError(f"no shape {c.shape!r}: one of "
                             + ", ".join(segmentation.SHAPES))
        sites = segmentation.find_circles(locs, c.shape, c.min_radius_nm,
                                          c.max_radius_nm, c.ring_width_nm,
                                          c.bin_nm, c.precision_nm, existing)
    elif settings.method == "beads":
        b = settings.beads
        n_frames = (locs.metadata or {}).get("n_frames") if hasattr(locs, "metadata") \
            else None
        sites = segmentation.measure_beads(locs, b.min_photons, b.min_fraction,
                                           b.max_jump_nm, b.memory,
                                           n_frames=int(n_frames) if n_frames else None)
        if existing:
            # a bead within its spread of an ROI already there is that ROI's
            ex = np.asarray(existing, dtype=float).reshape(-1, 2)
            sites = [s for s in sites if not np.any(
                np.hypot(*(ex - np.asarray(s["center"])).T)
                < max(3 * s["values"]["spread_nm"], 1.0))]
    elif settings.method == "similar":
        sites = segmentation.similar_candidates(locs, radius, window, existing,
                                                shape=shape)
    else:
        raise ValueError(f"{settings.method} has no candidates to measure")
    segmentation.judge(sites, keep, provided(settings), unavailable(locs))
    return sites


# ------------------------------------------------------------------ the plugin

# a literal: discovery reads the path from the file without importing it
@register("Analysis/Regions/Segment regions")
class SegmentRegions(SegmenterPlugin):
    """Finds regions and makes ROIs of them: rings or discs by a circle
    template, beads, an id column such as cluster_id, positions from a
    file, or structures like a few examples marked by hand."""

    Settings = SegmentSettings
    changes_locs = False
    cites = (Cite("10.1038/nprot.2017.024", "pick similar (Picasso)", when={"method": "similar"}),
             Cite("10.1038/s41592-019-0574-9", "the ring template for nuclear pores",
                  when={"method": "circle"}))
    # from an id column reads the localizations, whose ids they are (the
    # circle template and beads read the ROI manager's own table)
    grouping = "ungrouped"
    # 2: the circle template (ring or disc, over a range of radii) and keep
    # replace the ring template and density peaks; beads; positions
    version = "5"
    # 5: from all visible layers together, or the one *layer* names, where it read layer 1

    def describe(self, ctx: Optional[Context], settings: SegmentSettings) -> FormState:
        """Only the chosen method's part; the presets there are; the values
        *keep* can name, or what is wrong with it."""
        state = FormState(shown={key: settings.method == key for key, _ in METHODS})
        state.choices["preset"] = preset_choices()
        by_id = settings.ids.membership == "id"
        state.active["ids.outline"] = not by_id
        state.active["ids.draw"] = by_id
        column = settings.ids.column.strip()
        if settings.method == "ids" and ctx is not None and ctx.session is not None:
            # the table's id attributes to choose from, rather than a name typed
            from .region_column import auto_column, id_attributes
            found = id_attributes(ctx.locs)
            column = auto_column(ctx.locs, column)
            if found:
                state.choices["ids.column"] = ([("", f"auto ({column})" if column else "auto")]
                                               + [(c, c) for c in found])
            # *keyword from*: the attributes whose codes the table names
            from .region_column import code_names
            named = [c for c in ctx.locs.columns if code_names(ctx.locs, c)]
            if named:
                state.choices["ids.keywords"] = [("", "none")] + [(c, c) for c in named]
        if by_id and settings.ids.draw == "auto":
            state.hints["ids.draw"] = draw_as(column)
        if settings.method == "ids":
            readable = id_values(ctx, column)[1] if column else TRACE_VALUES
            try:
                segmentation.keep_test(settings.ids.keep, readable)
            except ValueError as error:
                state.notice = keep_notice(settings.ids.keep, readable, column, error)
            else:
                more = [n for n in readable if n not in TRACE_VALUES]
                state.notice = Notice("keep can name " + ", ".join(TRACE_VALUES)
                                      + " (each id as a trace)"
                                      + (", and from its region tables " + ", ".join(more)
                                         if more else ""), kind="info")
        measured = settings.method in MEASURED
        state.shown["keep"] = measured
        state.shown["keep_rejected"] = measured or settings.method == "ids"
        state.active["circle.ring_width_nm"] = settings.circle.shape == "ring"
        project = getattr(ctx, "rois", None) if ctx is not None else None
        lists = list(getattr(project, "annotation_lists", {}) or {})
        state.choices["similar.keyword_list"] = [("", "-")] + [(n, n) for n in lists]
        by_keyword = settings.similar.examples == "keyword"
        state.active["similar.keyword_list"] = by_keyword
        state.active["similar.keyword"] = by_keyword
        if measured:
            names = provided(settings)
            locs = None
            if project is not None:
                file_id = current_file(project)
                if file_id is not None:
                    try:
                        locs = project.state(file_id).locs
                    except Exception:
                        locs = None
            try:
                segmentation.keep_test(settings.keep, names, unavailable(locs))
                if settings.method == "similar":
                    compared(settings)
            except ValueError as error:
                state.notice = Notice(str(error))
            else:
                text = "keep can name " + ", ".join(names)
                if settings.method == "similar" and project is not None:
                    try:
                        n = len(examples_of(project, settings))
                    except ValueError as error:
                        text = str(error)
                    else:
                        shape, half = similar_shape(project)
                        text = (f"{n} example{'s' * (n != 1)}; candidates are "
                                f"{shape}s of {2 * half:g} nm, the ROI size; the "
                                "window learned from the examples joins keep, "
                                "which can name " + ", ".join(names))
                state.notice = Notice(text, kind="info")
        return state

    def react(self, changed: str, settings: SegmentSettings) -> Optional[Dict[str, Any]]:
        """Choosing a preset fills the settings with its values."""
        if changed == "preset" and settings.preset:
            return preset_values(settings.preset)
        return None

    def replaced(self, project, file_id, settings: SegmentSettings) -> List[str]:
        """With *replace*: the ROIs the same method made on the file before."""
        if not settings.replace:
            return []
        # an ROI an earlier run made and the user then gave the examples'
        # keyword is an example now, and keeps its place
        keeps = settings.method == "similar" and settings.similar.examples == "keyword"
        return [roi.id for roi in project.rois.values()
                if roi.file_id == file_id and made_by(roi, settings.method)
                and not (keeps and is_example(roi, settings))]

    def propose(self, locs, settings: SegmentSettings, existing: Sequence = ()
                ) -> List[Dict[str, Any]]:
        """The sites for `ROIProject.find`, each naming its method in the
        origin the ROI keeps, with the values measured on it."""
        if settings.method not in MEASURED:
            raise ValueError(f"{dict(METHODS).get(settings.method, settings.method)} "
                             "makes its ROIs of the whole table, not one file's: "
                             "run the plugin")
        sites = candidates(locs, settings, existing, getattr(self, "_similar", None))
        # every candidate, for the run's text and figures: `find` keeps only
        # the ROIs it made, and the rejected ones are what *keep* is tuned on
        self.last = sites
        kept = [s for s in sites if s["use"] or settings.keep_rejected]
        return [{"center": s["center"], "use": s["use"],
                 "origin": {"segment": settings.method, "values": s["values"],
                            "failed": s["failed"]}}
                for s in kept]

    def segment(self, ctx: Context, settings: SegmentSettings, commit: bool) -> Result:
        if settings.method not in dict(METHODS):
            raise ValueError(f"no method {settings.method!r}: one of "
                             + ", ".join(k for k, _ in METHODS))
        if settings.method in MEASURED:
            return self._measured(ctx, settings, commit)
        if settings.method == "file":
            return self._file(ctx, settings, commit)
        return self._ids(ctx, settings, commit)

    # -- circle template and beads: candidates measured, judged by keep

    def _measured(self, ctx: Context, settings: SegmentSettings, commit: bool) -> Result:
        project = ctx.rois
        effect: Dict[str, Any] = {}
        keep, learned = settings.keep, ""
        self._similar = None
        if settings.method == "similar":
            if project is None:
                raise ValueError("like examples learns from ROIs marked as examples "
                                 "in the ROI manager; there is none")
            examples, window, shape = learn(project, settings)
            # read by `propose`, which `ROIProject.find` calls with the table alone
            self._similar = (window, shape)
            keep = joined_keep(window, settings.keep)
            learned = (f"; learned from {len(examples)} examples: "
                       + segmentation.window_condition(window))
        if project is None:
            locs = ctx.locs
            sites = candidates(locs, settings)
            data = {"sites": sites,
                    "centers": [s["center"] for s in sites if s["use"]]}
        else:
            file_id = current_file(project)
            if file_id is None:
                raise ValueError("no file to search: load localizations first")
            if settings.method == "beads" and project.grouped:
                raise ValueError("beads are tracks of single localizations: show "
                                 "the localizations, not merged blinks, in the "
                                 "layer the ROI manager follows")
            state = project.state(file_id)
            locs = state.locs[state.filter.indices]
            self.last = []
            proposed, effect = self.found(project, file_id, settings, commit)
            sites = self.last
            data = {"sites": sites,
                    "centers": [p["center"] for p in proposed if p["use"]]}
        kept = sum(s["use"] for s in sites)
        what = "beads" if settings.method == "beads" else "structures"
        text = f"{kept} {what} of {len(sites)} candidates"
        if sites and kept < len(sites):
            reasons: Dict[str, int] = {}
            for s in sites:
                for f in s["failed"]:
                    reasons[f] = reasons.get(f, 0) + 1
            text += "; failing " + ", ".join(f"{k} ({v})" for k, v in
                                             sorted(reasons.items()))
        text += learned
        if not commit:
            text = "preview: " + text
        xy = np.column_stack((np.asarray(locs["x_nm"], dtype=float),
                              np.asarray(locs["y_nm"], dtype=float)))
        names = segmentation.keep_test(keep, provided(settings),
                                       unavailable(locs))[1] or ["radius_nm", "n_locs"]
        limits = segmentation.bounds(keep)
        plots = {}
        if sites:
            plots["keep"] = Plot(lambda f: draw_values(f, sites, names, limits),
                                 panels=len(names), size=(2.7 * min(len(names), 4),
                                                          2.6 * -(-len(names) // 4)))
        if self._similar is not None:
            data["window"] = {k: list(v) for k, v in self._similar[0].items()}
        return Result(text=text, settings=settings, data=data, **effect,
                      plot=(lambda ax: draw_sites(ax, xy, sites)) if sites else None,
                      plots=plots)

    # -- positions from a file

    def _file(self, ctx: Context, settings: SegmentSettings, commit: bool) -> Result:
        if ctx.per_region:
            raise ValueError("ROIs cannot be made inside a block")
        project = ctx.rois
        if project is None:
            raise ValueError("there is no ROI manager project to add ROIs to")
        if not project.sources:
            raise ValueError("the ROI manager has no file to add ROIs to")
        if not settings.file.path:
            raise ValueError("choose the file of positions")
        read = segmentation.read_positions(settings.file.path)
        current = current_file(project)
        file_ids, unknown = place_positions(project, read, current)
        placed = [(fid, (float(x), float(y))) for fid, x, y in
                  zip(file_ids, read["x_nm"], read["y_nm"]) if fid is not None]

        def ours(r) -> bool:
            return made_by(r, "file")

        targets = {fid for fid, _ in placed}
        note = f"; {unknown} name a file the ROI manager does not have" if unknown else ""
        origin = {"method": self.path, "segment": "file",
                  "parameters": settings_values(settings),
                  "source": str(settings.file.path)}
        if not commit:
            replaced = ([r.id for r in project.rois.values()
                         if r.file_id == current and ours(r)] if settings.replace else [])
            sites = [{"center": list(c), "use": True, "origin": dict(origin)}
                     for fid, c in placed if fid == current]
            return Result(text=f"preview: {len(sites)} ROIs on this file of "
                               f"{len(read['x_nm'])} positions" + note,
                          settings=settings, data={"centers": [s["center"] for s in sites]},
                          roi_preview={"file_id": current, "method": self.path,
                                       "sites": sites, "replaces": replaced})
        made = []
        with project.edit(f"{self.name}: ROIs") as step:
            replaced = []
            if settings.replace:
                replaced = [r.id for r in project.rois.values()
                            if ours(r) and r.file_id in targets]
                for roi_id in replaced:
                    project.rois.pop(roi_id, None)
            for fid, centre in placed:
                made.append(project.add_roi(fid, centre, origin=origin))
            step.label = f"{self.name}: {len(made)} ROIs" + (
                f" for {len(replaced)}" if replaced else "")
        text = f"{len(made)} ROIs from {Path(settings.file.path).name}"
        if replaced:
            text += f", replacing {len(replaced)}"
        return Result(text=text + note, settings=settings, rois=made,
                      values={"rois": len(made)})

    # -- from an id column (was Analysis/Regions/Column to ROIs)

    def _ids(self, ctx: Context, settings: SegmentSettings, commit: bool) -> Result:
        if ctx.per_region:
            raise ValueError("ROIs cannot be made inside a block: make them of "
                             "the attribute after it")
        project = ctx.rois
        if project is None:
            raise ValueError("there is no ROI manager project to add ROIs to")
        sources = {getattr(s, "number", 0): s.id for s in project.sources.values()}
        if not sources:
            raise ValueError("the ROI manager has no file to add ROIs to")
        ids = settings.ids
        from .region_column import AUTO_COLUMNS, auto_column
        column = auto_column(ctx.locs, ids.column)
        if not column:
            raise ValueError("no id attribute: choose one, or open a table with "
                             + ", ".join(AUTO_COLUMNS))
        by_id = ids.membership == "id"
        if ids.membership not in ("shape", "id"):
            raise ValueError(f"an ROI holds 'shape' or 'id', not {ids.membership!r}")
        draw = (ids.draw if ids.draw in ("track", "outline") else draw_as(column))
        # an ROI of its id alone is drawn from its own localizations, so it
        # needs no hull of its own
        outline = ids.outline and not by_id
        found = column_regions(ctx.locs, column, ids.min_size, outline)
        if ids.angle not in ("none", "axis", "ends"):
            raise ValueError(f"angle is none, axis or ends, not {ids.angle!r}")
        # each id measured as a trace only when keep or the angle reads it:
        # most id columns (clusters, diffusing tracks) want neither
        measured = bool(ids.keep.strip()) or ids.angle != "none" or ids.both_colours
        # what region tables hold per id (Classify tracks' class and pairing):
        # *keep* may name it, and it says each ROI's colours keyword
        tabled, provided = id_values(ctx, column)
        values: Dict[int, Dict[str, float]] = {}
        rejected = 0
        reasons: Dict[str, int] = {}
        left_out: List[Dict[str, Any]] = []
        if measured:
            test, _ = segmentation.keep_test(ids.keep, provided)
            parts = segmentation.clauses(ids.keep) if ids.keep.strip() else []
            from ..roi_manager.order import condition
            tests = [(part, condition(part)[0]) for part in parts] if len(parts) > 1 else []
            values = trace_values(ctx.locs, column)
            for key, more in tabled.items():
                values[key] = {**more, **values.get(key, {})}
            kept = []
            for region in found:
                v = values.get(region["id"], {})
                failed = [p for p, t in tests if not t(v)] or (
                    [] if test(v) else [ids.keep.strip()])
                if ids.both_colours and v.get("n_colours", 1) < 2:
                    failed.append("in both colours")
                if not failed:
                    kept.append(region)
                    continue
                rejected += 1
                left_out.append(region)
                for part in failed:
                    reasons[part] = reasons.get(part, 0) + 1
            found = kept
        # a table of two colours: each ROI says which it holds, as a keyword
        from ..dual_colour import colour_column
        colour_col = colour_column(ctx.locs)
        colours = (np.asarray(ctx.locs[colour_col], np.int64) if colour_col in ctx.locs
                   else None)
        two = colours is not None and len(np.unique(colours)) > 1

        def colour_word(region) -> str:
            # a track of one colour whose pairing was measured (Classify
            # tracks): dual when it moves with its partner, apart when it is
            # only near it
            paired = tabled.get(region["id"], {})
            if "comoving" in paired or "together" in paired:
                return (DUAL if paired.get("comoving", 0) > 0
                        else APART if paired.get("together", 0) > 0 else SINGLE)
            return DUAL if len(np.unique(colours[region["rows"]])) > 1 else SINGLE
        angle_key = {"axis": "angle_deg", "ends": "ends_angle_deg"}.get(ids.angle)
        # *keyword from*: an attribute that names what each id is (CME analysis' structure),
        # its name the ROI's keyword in a list of the attribute's name
        word_list = getattr(ids, "keywords", "") or ""
        names: Dict[int, str] = {}
        if word_list:
            from .region_column import code_names
            if word_list not in ctx.locs:
                raise ValueError(f"keyword from: the table has no {word_list!r}")
            names = code_names(ctx.locs, word_list)
            if not names:
                raise ValueError(f"keyword from: {word_list!r} names none of its values "
                                 "(its table's metadata has no names for them)")
            coded = np.asarray(ctx.locs[word_list], np.float64)

        def code_word(region) -> Optional[str]:
            values_here = coded[region["rows"]]
            values_here = values_here[np.isfinite(values_here)].astype(np.int64)
            if not len(values_here):
                return None
            found_codes, counts = np.unique(values_here, return_counts=True)
            word = names.get(int(found_codes[np.argmax(counts)]))
            return None if word in (None, "none") else word

        def ours(r) -> bool:
            return made_by(r, "ids") and (r.origin or {}).get("column") == column

        def site(region, use: bool = True) -> Dict[str, Any]:
            """The ROI of a region, as `ROIProject.add_roi` takes it: what a
            run adds and a preview proposes; ``use`` False for one *keep*
            rejected that *keep rejected* adds."""
            origin = {"method": self.path, "segment": "ids",
                      "parameters": settings_values(settings), "column": column,
                      "cluster": region["id"], "localizations": int(len(region["rows"]))}
            measured_here = values.get(region["id"])
            if measured_here:
                # shown as results columns, as the other methods' values are
                origin["values"] = {k: v for k, v in measured_here.items()
                                    if np.isfinite(v)}
            if by_id:
                origin["draw"] = draw
                out = {"center": region["center"], "use": use, "origin": origin,
                       "ids": {column: region["id"]}, "spatial": False}
            else:
                out = {"center": region["center"], "use": use, "origin": origin,
                       "polygon": region["polygon"]}
            if angle_key and measured_here and np.isfinite(measured_here[angle_key]):
                out["angle"] = measured_here[angle_key]
                out["angle_by"] = self.name
            if two:
                out["annotations"] = {COLOURS_LIST: colour_word(region)}
            if word_list:
                word = code_word(region)
                if word:
                    out["annotations"] = {**out.get("annotations", {}), word_list: word}
            return out

        regions = [(r, True) for r in found] + (
            [(r, False) for r in left_out] if settings.keep_rejected else [])

        note = ""
        if rejected:
            note = f"; {rejected} failing keep: " + ", ".join(
                f"{k} ({v})" for k, v in sorted(reasons.items()))

        first = next(iter(sources.values()))
        if not commit:
            # the preview, as the other methods': the ROIs on the file shown
            file_id = current_file(project)
            replaced = ([r.id for r in project.rois.values()
                         if r.file_id == file_id and ours(r)] if settings.replace else [])
            sites = [site(r, use) for r, use in regions
                     if sources.get(r["file"], first) == file_id]
            return Result(text=f"preview: {len(sites)} ROIs of {column} on this file" + note,
                          settings=settings, data={"centers": [s["center"] for s in sites]},
                          roi_preview={"file_id": file_id, "method": self.path,
                                       "sites": sites, "replaces": replaced})
        made, flat = [], 0
        if two:
            # the list in a fixed order; apart is Find steps' to propose
            have = list(project.annotation_lists.get(COLOURS_LIST, []))
            words = list(COLOUR_WORDS)
            project.set_annotation_lists({**project.annotation_lists, COLOURS_LIST:
                                          words + [w for w in have if w not in words]})
        if word_list:
            # the list in the attribute's own order, words the project already has after it
            have = list(project.annotation_lists.get(word_list, []))
            words = [w for _, w in sorted(names.items()) if w != "none"]
            project.set_annotation_lists({**project.annotation_lists, word_list:
                                          words + [w for w in have if w not in words]})
        with project.edit(f"{self.name}: ROIs") as step:
            replaced = []
            if settings.replace:
                replaced = [r.id for r in project.rois.values() if ours(r)]
                for roi_id in replaced:
                    project.rois.pop(roi_id, None)
            for region, use in regions:
                if outline and region["polygon"] is None:
                    flat += 1                   # no hull: the centre, as without
                made.append(project.add_site(sources.get(region["file"], first),
                                             site(region, use)))
            step.label = f"{self.name}: {len(made)} ROIs" + (
                f" for {len(replaced)}" if replaced else "")
        text = f"{len(made)} ROIs of {column}, from {ids.min_size} localizations"
        if settings.keep_rejected and left_out:
            text += f" ({len(found)} used, {len(left_out)} that keep rejects not used)"
        if two:
            words = [site_annotation for site_annotation in
                     (made_roi.annotations.get(COLOURS_LIST) for made_roi in made)]
            counts = {w: words.count(w) for w in dict.fromkeys(words)}
            text += "; colours: " + ", ".join(f"{w} {n}" for w, n in counts.items())
        if word_list:
            words = [made_roi.annotations.get(word_list) for made_roi in made]
            counts = {w: words.count(w) for w in dict.fromkeys(words) if w}
            text += f"; {word_list}: " + ", ".join(f"{w} {n}" for w, n in counts.items())
        if replaced:
            text += f", replacing {len(replaced)}"
        if flat:
            text += f"; {flat} with no outline (on a line) got the ROI manager's shape"
        text += note
        return Result(text=text, settings=settings, rois=made,
                      values={"rois": len(made)})


def keep_notice(keep: str, readable: Sequence[str], column: str, error: ValueError) -> Notice:
    """What the form says about an id column's *keep* that names a value
    nothing measures yet.

    Before the run the region tables a step makes (*Classify tracks*'
    ``walker``) may not exist: in a chain the form is described before any
    step has run, and a warning that lists every trace value then reads as
    a fault where there is none (2026-11-30, the *Kinesin tracking* chain).
    So a name is a fault only while the column already has region tables
    and none holds it -- a typo; otherwise the line says where it must come
    from, in grey.  The run refuses it either way (`segmentation.keep_test`)."""
    from ..roi_manager.order import condition
    try:
        names = list(dict.fromkeys(condition(keep)[1]))
    except Exception:
        return Notice(str(error))           # it does not parse: say so as it is
    unknown = [n for n in names if n not in readable]
    if not unknown:
        return Notice(str(error))           # e.g. a value this table cannot have
    tabled = [n for n in readable if n not in TRACE_VALUES]
    listed = ", ".join(unknown)
    if tabled:
        return Notice(f"keep reads {listed}, which no region table of {column} "
                      f"holds; they hold {', '.join(tabled)}")
    where = f"a region table of {column}" if column else "a region table of the id column"
    return Notice(f"keep reads {listed}, which comes from {where} -- not made yet: "
                  "a step before this one (Classify tracks, say) makes it",
                  kind="info")


def id_values(ctx: Context | None, column: str) -> tuple[dict[int, dict[str, float]], tuple]:
    """``(values, names)``: what the id column's region tables hold per id
    (`region_column.region_values`), and every name *keep* may read -- the
    trace's own (`TRACE_VALUES`) and those."""
    tabled = region_values(ctx, column) if column else {}
    import keyword
    more = sorted(n for n in {n for v in tabled.values() for n in v} - set(TRACE_VALUES)
                  if n.isidentifier() and not keyword.iskeyword(n))
    return tabled, tuple(TRACE_VALUES) + tuple(more)


def place_positions(project, read: Dict[str, Any], current) -> tuple:
    """``(file ids, unknown)``: the file each position goes to -- the one its
    ``file_id`` names (an *Export table* of this project), else its
    ``file`` (a file's name) or ``filenumber``, else the file shown -- and
    how many named a file the project does not have (None in their place)."""
    by_name = {s.name: s.id for s in project.sources.values()}
    by_number = {int(s.number): s.id for s in project.sources.values()}
    out, unknown = [], 0
    for k in range(len(read["x_nm"])):
        fid = current
        given = [(read.get("file_id"), lambda v: v if v in project.sources else None),
                 (read.get("file"), by_name.get),
                 (read.get("filenumber"), lambda v: by_number.get(int(v)))]
        named = False
        for column, look in given:
            if column is None or column[k] in ("", None):
                continue
            named = True
            found = look(column[k])
            if found is not None:
                fid = found
                break
        else:
            if named:
                fid = None
                unknown += 1
        out.append(fid)
    return out, unknown


# ------------------------------------------------------------------ figures

def draw_values(figure, sites: Sequence[Dict[str, Any]], names: Sequence[str],
                limits: Dict[str, List[float]]) -> None:
    """A histogram of each value *keep* reads, kept and rejected stacked,
    the numbers the condition compares it with drawn in: where the cut falls
    against the distribution."""
    used = np.array([s["use"] for s in sites], dtype=bool)
    across = min(len(names), 4)
    rows = -(-len(names) // across)
    axes = np.ravel(figure.subplots(rows, across, squeeze=False,
                                    gridspec_kw={"wspace": 0.45, "hspace": 0.6}))
    for ax, key in zip(axes, names):
        values = np.array([s["values"].get(key, np.nan) for s in sites], dtype=float)
        finite = np.isfinite(values)
        if finite.any():
            edges = np.histogram_bin_edges(values[finite], bins=20)
            ax.hist([values[finite & used], values[finite & ~used]], bins=edges,
                    stacked=True, color=["#2f7fd0", "0.75"], label=["kept", "rejected"])
        for limit in limits.get(key, []):
            ax.axvline(limit, color="#d62728", lw=1)
        ax.set_xlabel(key, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    axes[0].set_ylabel("candidates", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)


def draw_sites(ax, xy: np.ndarray, sites: Sequence[Dict[str, Any]]) -> None:
    """The localizations with each candidate's circle -- its measured radius,
    else the template's: kept in blue, rejected in grey."""
    from matplotlib.patches import Circle
    ax.scatter(xy[:, 0], xy[:, 1], s=0.3, c="k", linewidths=0, alpha=0.5)
    for site in sites:
        radius = site["values"].get("radius_nm", np.nan)
        if not np.isfinite(radius) or radius <= 0:
            radius = site.get("template_nm", 50.0)
        ax.add_patch(Circle(site["center"], radius, fill=False, lw=0.8,
                            color="#2f7fd0" if site["use"] else "0.6"))
    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
