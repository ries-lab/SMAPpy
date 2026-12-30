"""What was done to a data set, in the words of a methods section, and what to cite.

The session's log (`Session.history`) says every run that changed the
localizations, with every setting: it is there to repeat an analysis.  This is
the short form of it, for the moment of writing up -- which plugins, in which
order, and the papers they rest on (`citations.Cite`), each paper with the
plugins that used it, so an author who drops an analysis sees which paper goes
with it.

Three things make the summary more than the log's lines:

* **What was undone is left out.**  The log keeps an undone run and gains a
  line saying so, because it is a record; a methods section that names a drift
  correction the data does not have is wrong.  So the log is replayed
  (`replay`), with the same stack an undo has.
* **Each file has its own past.**  A file added to an open one brings its own
  log, kept inside the *load* line that added it (`Session.add_file`), and what
  was run before it came was not done to it.  `replay` follows the files
  through adding, removing and combining, and files that went the same way are
  written once.
* **Measurements count too.**  They change nothing, so the log leaves them out;
  `Session.analyses` keeps which were run -- one line per plugin and set of
  papers, however often it ran, without its settings (`record`).  The
  per-region steps are found in the results they left.

Qt-free, so that a script, a batch and *History* write the same text as
*File > File properties > Methods*.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import citations

#: programs whose files are read with the localizations already made in them:
#: the paper of the program that made them, by the reader's name
MADE_BY = {
    "SMAP": (citations.SMAPPY, "the localizations (SMAP)"),
    "Picasso": ("10.1038/nprot.2017.024", "the localizations (Picasso)"),
    "ThunderSTORM": ("10.1093/bioinformatics/btu202", "the localizations (ThunderSTORM)"),
    "DECODE": ("10.1038/s41592-021-01236-x", "the localizations (DECODE)"),
    "MINFLUX": ("10.1126/science.aak9913", "MINFLUX"),
    "Abberior MSR": ("10.1126/science.aak9913", "MINFLUX"),
}
#: a fitted file written before it said which plugin made it, told by what
#: only that fitter records (`_FitPlugin.provenance`), the most telling first
_FITTED_BY = (("network_tracks", "Localize/Track fit network"), ("cme_events", "Localize/CME events"),
              ("track_fit", "Localize/Track fit"), ("decode", "Localize/DECODE"))
#: and the others by their PSF model's name (`psf`), which a fit has always recorded
_FITTED_WITH = {"GaussianPSF": "Localize/Gaussian 2D", "SplinePSF": "Localize/Spline 3D",
                "GlobalGaussianPSF": "Localize/Gaussian 2D 2C",
                "GlobalSplinePSF": "Localize/Spline 3D 2C", "Global4PiPSF": "Localize/Spline 4Pi"}


@dataclass(frozen=True)
class Step:
    """One plugin that ran: its path, name and version, and its papers."""
    plugin: str
    name: str
    version: str = ""
    cites: Tuple[Tuple[Tuple[str, str], ...], ...] = ()     # each a dict's items
    runs: int = 1

    @property
    def papers(self) -> List[Dict[str, str]]:
        return [dict(c) for c in self.cites]


@dataclass(frozen=True)
class Origin:
    """One file: where it came from, and what was done to it since."""
    name: str = ""
    path: str = ""
    format: str = ""
    fit: Optional[Step] = None
    steps: Tuple[Step, ...] = ()
    analyses: Tuple[Step, ...] = ()        # run on it before it was added here


@dataclass
class Summary:
    files: List[Origin] = field(default_factory=list)
    analyses: List[Step] = field(default_factory=list)
    version: str = ""

    def papers(self) -> List[Tuple[Dict[str, str], List[Tuple[str, str]]]]:
        """``[(paper, [(plugin's name, what it is cited for)])]``, SMAPpy's
        own first and the rest in the order the work was done."""
        order: Dict[str, Tuple[Dict[str, str], List[Tuple[str, str]]]] = {}

        def add(paper, name):
            entry = order.setdefault(paper["key"], (paper, []))
            use = (name, paper.get("what", ""))
            if use not in entry[1]:
                entry[1].append(use)
        add({"key": citations.SMAPPY}, "SMAPpy")
        for origin in self.files:
            made = MADE_BY.get(origin.format)
            if made and origin.fit is None:
                add({"key": made[0], "what": made[1]}, f"files read from {origin.format}")
            for step in (*([origin.fit] if origin.fit else []), *origin.steps, *origin.analyses):
                for paper in step.papers:
                    add(paper, step.name)
        for step in self.analyses:
            for paper in step.papers:
                add(paper, step.name)
        return list(order.values())


# ----------------------------------------------------------------- one step
def step_of(path: str, values: Any = None, version: str = "",
            cites: Optional[Sequence[Dict[str, str]]] = None) -> Step:
    """The `Step` of a run recorded as ``path`` with ``values``.

    ``cites`` is what the run itself recorded, which wins; else the papers are
    read off the plugin as it is now, for the settings it had.  A plugin that
    is not installed here is still named: it was used.
    """
    from . import plugins
    name = path.rsplit("/", 1)[-1]
    try:
        path, values = plugins.moved(path, values if isinstance(values, dict) else None)
        cls = plugins.get(path)
        name = cls.name or path.rsplit("/", 1)[-1]
        if cites is None:
            cites = citations.cited(cls, plugins.settings_from(cls.Settings, values))
    except Exception:       # noqa: BLE001 -- a user's plugin that is gone or does not import
        pass
    return Step(path, name, str(version or ""),
                tuple(tuple(sorted(c.items())) for c in cites or ()))


def _is_method(path: str) -> bool:
    """Whether a run belongs in a methods section: reading, writing and
    looking at files, and the chain block that only carries steps, do not."""
    return "/" in path and not path.startswith(("File/Load/", "File/Save/", "File/Export/", "Chain/"))


def _parts(entry: Dict[str, Any]) -> Tuple[List[Step], List[Step]]:
    """``(changed, measured)`` of one log entry: a chain's and *After the
    fit*'s are their steps', each of its own kind."""
    changed, measured = [], []
    steps = entry.get("steps")
    if isinstance(steps, list) and steps:
        for s in steps:
            if not isinstance(s, dict):
                continue
            more_changed, more_measured = _parts(s)
            changed += more_changed
            measured += more_measured
        if not _path(entry).startswith("Localize/"):
            return changed, measured
        # a fitter's steps are what ran *after* it
        return [_step(entry), *changed], measured
    if _is_method(_path(entry)):
        (changed if entry.get("changed") else measured).append(_step(entry))
    return changed, measured


def _path(entry: Dict[str, Any]) -> str:
    """The plugin of a log entry, or of a chain's step in one."""
    return str(entry.get("plugin") or entry.get("what") or "")


def _step(entry: Dict[str, Any]) -> Step:
    return step_of(_path(entry), entry.get("values", entry.get("settings")),
                   entry.get("version", ""), entry.get("cites"))


# --------------------------------------------------------------- the replay
_Slots = Tuple[Tuple[Origin, ...], ...]       # per open file: what it is made of


def _origins(entry: Dict[str, Any]) -> List[Origin]:
    """The files a *load* line opened; one, named by its path, for a line
    written before it said so."""
    out = []
    for o in entry.get("origin") or []:
        if isinstance(o, dict):
            out.append(Origin(str(o.get("name") or ""), str(o.get("path") or ""),
                              str(o.get("format") or ""), _fit_step(o.get("fitter"))))
    text = str(entry.get("text") or "")
    return out or [Origin(Path(text).name, text)]


def _fit_step(record) -> Optional[Step]:
    if not isinstance(record, dict) or not record.get("plugin"):
        return None
    return step_of(str(record["plugin"]), None, record.get("version", ""), record.get("cites") or ())


def _fill(origin: Origin, known: Origin) -> Origin:
    """``origin`` with what it lacks from ``known``.  The format stays the
    first one: a SMAP file saved and opened again is still SMAP's fit."""
    return replace(origin, name=known.name or origin.name, path=known.path or origin.path,
                   format=origin.format or known.format,
                   fit=origin.fit or known.fit)


def replay(history: Iterable[Dict[str, Any]], analyses: Iterable[Dict[str, Any]] = ()
           ) -> Tuple[List[Tuple[Origin, ...]], List[Step]]:
    """``(files, measured)``: per file open at the end of ``history`` what it
    is made of (several `Origin` once files were combined), and the
    measurements the log itself holds, a chain's."""
    slots: _Slots = ((Origin(),),)
    measured: List[Step] = []
    undo: List[Tuple[str, _Slots]] = []
    redo: List[Tuple[str, _Slots]] = []

    def travel(entry, back: bool, now: _Slots) -> _Slots:
        names = entry.get("labels") or str(entry.get("text") or "").split(", ")
        source, other = (undo, redo) if back else (redo, undo)
        for name in names:
            at = next((i for i in range(len(source) - 1, -1, -1) if source[i][0] == name), None)
            if at is None:          # a step the log has no line for: a hand edit
                continue
            label, before = source.pop(at)
            other.append((label, now))
            now = before
        return now

    for entry in history:
        what = str(entry.get("what") or "")
        if what in ("undo", "redo"):
            slots = travel(entry, what == "undo", slots)
            continue
        if what == "load":
            found = _origins(entry)
            if entry.get("joined", entry.get("append") and "origin" not in entry):
                own, more = replay(entry.get("history") or [], entry.get("analyses") or [])
                if len(own) != len(found):
                    own = [own[0]] + [(Origin(),)] * (len(found) - 1)
                old = tuple(step_from(a) for a in entry.get("analyses") or [])
                new = tuple(tuple(replace(_fill(o, known) if len(parts) == 1 else o,
                                          analyses=_merged([*o.analyses, *more, *old]))
                                  for o in parts)
                            for parts, known in zip(own, found))
                undo.append((str(entry.get("label") or f"add {found[0].name}"), slots))
                redo.clear()
                slots = slots + new
            else:
                # the file opened: everything before is its own past, and the
                # undo starts again with it
                undo.clear()
                redo.clear()
                if len(found) == len(slots):
                    slots = tuple((_fill(s[0], known),) if len(s) == 1 else s
                                  for s, known in zip(slots, found))
                elif len(slots) == 1:       # several files, saved before they were logged
                    slots = tuple((_fill(slots[0][0], known),) for known in found)
            continue
        if what == "remove file":
            number = entry.get("number")
            name = str(entry.get("text") or "")
            if number is None:
                number = next((i for i, s in enumerate(slots) if s[0].name == name), None)
            if number is not None and 0 <= number < len(slots) > 1:
                undo.append((f"remove {name}", slots))
                redo.clear()
                slots = slots[:number] + slots[number + 1:]
            continue
        changed, looked = _parts(entry)
        measured += looked
        if not entry.get("changed"):
            continue
        undo.append((what.rsplit("/", 1)[-1], slots))
        redo.clear()
        fit = next((s for s in changed if s.plugin.startswith("Localize/")), None)
        if fit is not None:
            # a new table, from frames: nothing done before is in it.  A live
            # fit's undo step is named for what it was while it ran
            undo[-1] = ("live acquisition", slots)
            after = changed[changed.index(fit) + 1:]
            slots = ((Origin(fit=fit, steps=tuple(after)),),)
            continue
        if what == "Analysis/Process/Combine files":
            slots = (tuple(o for s in slots for o in s),)
            continue
        slots = tuple(tuple(replace(o, steps=o.steps + tuple(changed)) for o in s)
                      for s in slots)
    return list(slots), measured


# ------------------------------------------------------------ measurements
def record(analyses: List[Dict[str, Any]], plugin, settings) -> None:
    """Note in ``analyses`` that ``plugin`` ran with ``settings``: the papers
    those settings mean, not the settings -- they go with the result where a
    tool keeps one, and a list to write a paper from needs which methods were
    used, once each, however often they were tried."""
    path = plugin.path
    if not _is_method(path) or plugin.logged is False:
        return
    cites = citations.cited(plugin, settings)
    now = datetime.now().isoformat(timespec="seconds")
    for entry in analyses:
        if (entry.get("plugin"), entry.get("version"), entry.get("cites")) == \
                (path, plugin.version, cites):
            entry["last"], entry["runs"] = now, int(entry.get("runs") or 1) + 1
            return
    analyses.append({"plugin": path, "version": plugin.version, "cites": cites,
                     "first": now, "last": now, "runs": 1})


def read_analyses(found) -> List[Dict[str, Any]]:
    """The list a file carries, tolerantly, as `session.file_history`."""
    return [dict(e) for e in found if isinstance(e, dict) and e.get("plugin")] \
        if isinstance(found, list) else []


def step_from(entry: Dict[str, Any]) -> Step:
    return replace(step_of(str(entry.get("plugin") or ""), None, entry.get("version", ""),
                           entry.get("cites") or ()), runs=int(entry.get("runs") or 1))


def _region_steps(session) -> List[Step]:
    """The steps whose per-region results the session holds: the ROIs' and
    the id columns'.  Read off the tables, so measuring again or dropping a
    result needs nothing kept in step."""
    tables = []
    try:
        if session._rois is not None or session.locs.metadata.get("roi_project"):
            tables += list(session.rois.tables.values())
        for per_label in (session.id_regions or {}).values():
            tables += list(per_label.values())
    except Exception:       # noqa: BLE001 -- a project that cannot be read costs its lines
        pass
    out = []
    for table in tables:
        for made in table.steps:
            path = str(made.get("plugin") or "")
            if _is_method(path):
                out.append(step_of(path, made.get("parameters"), made.get("version", "")))
    return out


def _merged(steps: Iterable[Step]) -> Tuple[Step, ...]:
    """Each plugin, version and set of papers once, in order, runs summed."""
    out: Dict[tuple, Step] = {}
    for s in steps:
        key = (s.plugin, s.version, s.cites)
        out[key] = replace(s, runs=out[key].runs + s.runs) if key in out else s
    return tuple(out.values())


# -------------------------------------------------------------- the summary
def fitter_record(plugin, cites: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """What a fitted file says about the plugin that made it."""
    return {"plugin": plugin.path, "version": plugin.version, "cites": list(cites)}


def fitter_of(metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A file's `fitter_record`; worked out from what the fit recorded for a
    file fitted before there was one, None for a table no fitter made."""
    metadata = metadata or {}
    found = metadata.get("fitter")
    if isinstance(found, dict) and found.get("plugin"):
        return found
    path = next((p for key, p in _FITTED_BY if metadata.get(key)), None)
    model = str(metadata.get("psf_model") or "")
    if path is None:
        path = _FITTED_WITH.get(model.partition("(")[0])
    if path is None:
        return None
    step = step_of(path)
    return {"plugin": path, "version": "", "cites": step.papers}


def origin_of(info, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What a *load* line keeps of a file (`FileInfo`), for `replay`."""
    out = {"name": info.name, "path": str(info.path or ""), "format": info.format}
    fitter = fitter_of(info.metadata or metadata)
    return {**out, "fitter": fitter} if fitter else out


def summary(session) -> Summary:
    """What was done to the open files, and measured on them."""
    from .pipeline import _version
    slots, measured = replay(session.history)
    files = session.files
    if len(files) == len(slots):
        # the open files know their own names and fit, whatever the log lost
        slots = [tuple(_fill(o, _origins({"origin": [origin_of(f)]})[0]) for o in s)
                 if len(s) == 1 else s for s, f in zip(slots, files)]
    origins = [o for s in slots for o in s] if files or session.history else []
    analyses = _merged([*(step_from(e) for e in session.analyses), *measured,
                        *_merged(_region_steps(session))])
    return Summary(origins, list(analyses), _version())


def _line(step: Step) -> str:
    papers = "; ".join(citations.short(p) for p in step.papers)
    version = f", version {step.version}" if step.version else ""
    return f"{step.name}{version}" + (f" ({papers})" if papers else "")


def _source(origin: Origin) -> str:
    if origin.fit is not None:
        return f"Localization: {_line(origin.fit)}"
    if origin.format and origin.format not in ("smappy", "smappy HDF5", "fit", "snapshot"):
        if origin.format in MADE_BY:
            key, _ = MADE_BY[origin.format]
            return f"Localizations read from a {origin.format} file ({citations.short({'key': key})})"
        return f"Localizations read from a {origin.format} file"
    return "Localizations: how they were made is not recorded"


def as_text(found: Summary) -> str:
    """The summary as it is shown and copied."""
    lines = [f"Analysed with SMAPpy {found.version} ({citations.short({'key': citations.SMAPPY})})", ""]
    groups: Dict[tuple, List[str]] = {}
    for o in found.files:
        body = (_source(o), *(f"  {_line(s)}" for s in o.steps),
                *(["  measured before it was added here:"] if o.analyses else []),
                *(f"    {_line(s)}" for s in o.analyses))
        groups.setdefault(body, []).append(o.name or "the open table")
    lines.append("Processing")
    for body, names in groups.items():
        lines += [f"  {', '.join(names)}"] + [f"    {line}" for line in body]
    if not groups:
        lines.append("  no file is open")
    if found.analyses:
        lines += ["", "Analyses"] + [f"  {_line(s)}" for s in found.analyses]
    lines += ["", "References, and what used them"]
    for paper, uses in found.papers():
        lines += [f"  {citations.reference(paper)}"]
        lines += [f"      {name}" + (f": {what}" if what else "") for name, what in uses]
    return "\n".join(lines)


def as_bibtex(found: Summary) -> str:
    papers = found.papers()
    return citations.bibtex(
        [p for p, _ in papers],
        {p["key"]: "; ".join(f"{name}: {what}" if what else name for name, what in uses)
         for p, uses in papers})


def write(found: Summary, path) -> Path:
    """``.bib`` for the references alone, anything else the text."""
    path = Path(path)
    text = as_bibtex(found) if path.suffix.lower() == ".bib" else as_text(found) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
