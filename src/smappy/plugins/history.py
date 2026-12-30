"""What has been done to these localizations, and with which numbers.

Every run that changes the localizations is logged -- `Session.apply`
records the plugin, the line it reported and the settings it actually used;
a run that only measures is not, unless the plugin says so (`Plugin.logged`)
-- and the log is written into the localization file and read back when the
file is reopened.  It is the answer
to the question that comes up months later in front of a figure: *is this the
drift-corrected table, and what was the segmentation set to?*

This shows it.  Nothing here changes anything; it reads `session.history` and
prints it, and writes it to a file when asked.  Two things it is deliberately
not: it is not the undo (that goes one step, through the session), and it is
not the saved *result* of a tool (`Plugin.keep`, which is a figure and its
numbers).  This is the plain record of what happened, in order.

The export exists because the record is most useful outside the program -- in
a methods section, a lab notebook, an issue about a file that looks wrong.  A
``.csv`` opens in anything, and a ``.yaml`` keeps the settings as the nested
values they are rather than flattening them into a cell.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .. import methods
from . import Context, FormState, Plugin, Result, param, register


def entries(session, changes_only: bool = False) -> List[Dict]:
    """The log, oldest first.  ``changes_only`` keeps what moved the numbers.

    A session is not required to have one: a script builds a `Context` around
    a table and there is nothing to read, which is an empty log and not an
    error.
    """
    found = list(getattr(session, "history", None) or []) if session else []
    if changes_only:
        found = [e for e in found if e.get("changed")]
    return found


def _settings_text(settings) -> str:
    """The settings on one line, in the order the plugin declared them.

    Nested parts (`fit.roisize`) are flattened with dots, because the point of
    the line is to be read and searched, not to be parsed back.
    """
    if not isinstance(settings, dict):
        return "" if settings is None else str(settings)
    flat = []
    for key, value in settings.items():
        if isinstance(value, dict):
            flat += [f"{key}.{k} = {v}" for k, v in value.items()]
        else:
            flat.append(f"{key} = {value}")
    return ", ".join(flat)


def as_text(found: Sequence[Dict], settings: bool = True) -> str:
    """The log as it is read on screen: one run per block, in order."""
    if not found:
        return "nothing has been done to this table in this session, and the "\
               "file carries no record of anything done to it before"
    lines = []
    for entry in found:
        mark = "*" if entry.get("changed") else " "
        lines.append(f"{mark} {entry.get('time', '')}  {entry.get('what', '')}")
        if entry.get("text"):
            for line in str(entry["text"]).splitlines():
                lines.append(f"      {line}")
        own = entry.get("history")
        if isinstance(own, list) and own:
            # a file added to the table: what was done to it before
            lines.append("      done to it before:")
            lines += [f"        {line}" for line in as_text(own, settings).splitlines()[:-2]]
        steps = entry.get("steps")
        if isinstance(steps, list):
            # a chain: its steps are the record, each with its own settings,
            # rather than the chain's settings as one very long line
            for step in steps:
                if not isinstance(step, dict):
                    continue
                mark = "*" if step.get("changed") else " "
                first = str(step.get("text") or "").splitlines()[:1]
                lines.append(f"    {mark} {step.get('label') or step.get('what', '')}"
                             + (f" ({step['plugin']})" if step.get("plugin") else "")
                             + (f": {first[0]}" if first else ""))
                if settings:
                    written = _settings_text(step.get("values", step.get("settings")))
                    if written:
                        lines.append(f"          [{written}]")
        elif settings:
            written = _settings_text(entry.get("settings"))
            if written:
                lines.append(f"      [{written}]")
    lines.append("")
    lines.append(f"{sum(1 for e in found if e.get('changed'))} of {len(found)} "
                 "entries changed the localizations (*)")
    return "\n".join(lines)


def as_csv(found: Sequence[Dict]) -> str:
    """One row per entry, the settings as one JSON cell.

    JSON rather than a column per setting: the settings of a fit and of a
    drift correction have nothing in common, and a table with sixty mostly
    empty columns is not readable by a person or by a script.
    """
    import csv
    import io
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["time", "what", "changed", "text", "settings"])
    for entry in found:
        writer.writerow([entry.get("time", ""), entry.get("what", ""),
                         int(bool(entry.get("changed"))),
                         str(entry.get("text", "")).replace("\n", " "),
                         json.dumps(entry.get("settings"), default=str)])
        for own in entry.get("history") or ():      # an added file's own past
            writer.writerow([own.get("time", ""), f"{entry.get('label', 'added')}: {own.get('what', '')}",
                             int(bool(own.get("changed"))),
                             str(own.get("text", "")).replace("\n", " "),
                             json.dumps(own.get("settings"), default=str)])
    return out.getvalue()


def write(found: Sequence[Dict], path) -> Path:
    """Write the log; the extension chooses the form.

    ``.csv`` for a spreadsheet, ``.yaml`` or ``.json`` to keep the settings as
    values, anything else as the text that is on screen.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        text = as_csv(found)
    elif suffix in (".yaml", ".yml"):
        import yaml
        text = yaml.safe_dump([dict(e) for e in found], sort_keys=False,
                              default_flow_style=False)
    elif suffix == ".json":
        text = json.dumps([dict(e) for e in found], indent=1, default=str)
    else:
        text = as_text(found)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="": csv ends its rows in \r\n, which text mode on Windows wrote
    # as \r\r\n -- an empty row after every entry in Excel
    path.write_text(text, encoding="utf-8", newline="")
    return path


@dataclass
class HistorySettings:
    show: str = param("log", label="show",
                      choices=(("log", "the log"), ("methods", "methods and papers")),
                      help="every run with its settings, or what was used, in "
                           "short, with the papers to cite")
    changes_only: bool = param(
        False, label="only what changed the localizations",
        help="keep only the entries marked *, the runs the numbers in this "
             "table depend on; leave out saves, exports and the plain load "
             "lines")
    show_settings: bool = param(True, label="with the settings",
                                help="the parameters each run was given")
    path: str = param("", label="export to", kind="save_file",
                      file_filter="CSV (*.csv);;YAML (*.yaml);;JSON (*.json);;"
                                  "Text (*.txt);;BibTeX (*.bib)",
                      help="optional: also write it to a file, in the form "
                           "the extension asks for; .bib: the papers")


@register("Analysis/Process/History")
class History(Plugin):
    """What has been done to these localizations, with the settings used."""

    Settings = HistorySettings
    changes_locs = False
    text_window = True        # the log is the result, and it is long
    logged = False            # reading the record is no part of it

    def describe(self, ctx: Optional[Context], settings: HistorySettings) -> FormState:
        log = settings.show == "log"
        return FormState(active={"changes_only": log, "show_settings": log})

    def run(self, ctx: Context, settings: HistorySettings) -> Result:
        # a .bib is the papers whatever is shown: the log has no such form
        bib = Path(settings.path).suffix.lower() == ".bib" if settings.path else False
        if settings.show == "methods" or bib:
            if ctx.session is None:
                raise ValueError("the methods are the session's, and there is none")
            found = methods.summary(ctx.session)
            text = methods.as_text(found)
            written = methods.write(found, settings.path) if settings.path else None
            if written:
                text = f"{text}\n\nwritten to {written}"
            return Result(text=text, settings=settings,
                          data={"papers": [{**p, "used_by": sorted({n for n, _ in uses})}
                                           for p, uses in found.papers()]},
                          written=str(written) if written else None)
        found = entries(ctx.session, settings.changes_only)
        text = as_text(found, settings.show_settings)
        written: Optional[Path] = None
        if settings.path:
            written = write(found, settings.path)
            text = f"{text}\n\nwritten to {written}"
        # `data` and not `locs`: nothing here changes the table, and the log
        # is worth handing to a script that wants to check what a file has
        # been through before it trusts it
        return Result(text=text, settings=settings, data={"history": found},
                      written=str(written) if written else None)
