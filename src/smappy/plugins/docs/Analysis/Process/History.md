---
version: "1"
covers: [smappy.plugins.history.entries, smappy.plugins.history.as_text, smappy.plugins.history.as_csv, smappy.plugins.history.write, smappy.session.file_history, smappy.session.capped, smappy.methods.replay, smappy.methods.record, smappy.methods.summary, smappy.methods.as_text, smappy.methods.as_bibtex]
---

## What it does

Months after an analysis, in front of a figure, the question is always the
same: *is this the drift-corrected table, and what were the filters set to?*
The program keeps the answer as it goes.  Every run that changes the
localizations -- a drift correction, a filter that removes localizations, a
colour assignment, a fit that makes a new table -- is written into a log,
together with the line of text the plugin reported and the settings it
actually used.  The log is saved inside the localization file and read back
when the file is opened again, so it follows the table from session to
session.

This plugin shows that log, oldest entry first.  It changes nothing.  With
*export to* set, it also writes the log to a file, for a methods section, a
lab notebook or a report about a file that looks wrong.

With *show* set to *methods and papers* it writes the short form instead:
which plugins the data went through, which measurements were run on it, and
the papers behind them.  The same text is on the *Methods* page of *File >
File properties*, where it can be copied or its papers saved as BibTeX.

It is not the undo (*File > Undo* goes back through the session's own undo
steps), and it is not the saved result of a measurement: what a measurement
such as *Localization Statistics* worked out is stored with its figure, not
in the log.

## How it works

**What is logged.**  A run is logged when it hands back a new table or opens
files.  A run that only measures is not: it can be repeated on the file at
any time, so logging it would only record that somebody looked.  That it was
used is kept apart, for *methods and papers* (below).  A few
plugins are logged although they change no localization, because what they
did is not visible in the table: saving a file and exporting a picture.  The
session adds its own lines -- a file being loaded or removed, new *merge
settings* (how the localizations of one blink are merged into one), an undo
or a redo -- and a [chain](plugin:Panels/Glossary) (also called a pipeline or
workflow: plugins run one after another as one) is logged as one entry with
each of its steps under it.

**What an entry holds.**  The time, the plugin's path in the menus
(`Analysis/Drift/RCC`), its report, its settings, and whether it changed the
localizations.  The changes are marked with a `*`, and the last line counts
them.

**Methods and papers.**  The short form is worked out from the log, and leaves
out what was undone: a correction that was tried and taken back is in the
log, with the undo after it, but not in the methods.  It has three parts:

* *Processing*: for each file, the fitter that made it and the plugins that
  changed it since, in order.  Files that went the same way share an entry.
* *Analyses*: the measurements run on the table, each once however often it
  was run, and the steps run on every ROI or cluster.
* *References*: each paper with the plugins that used it and what for.  A
  plugin with several methods names the papers of the method that was chosen:
  *Find clusters* cites SR-Tesseler for *Voronoi*, not for *DBSCAN*.

It is a list to start from.  A measurement that was tried and not used is in
it, so go through it and delete what is not in the paper; a plugin's name
beside each reference says which one goes with it.  Not every plugin has a
paper, and a plugin without one is listed by its name alone.

**Several files in one table.**  A file added to an open one brings its own
log along, kept in the line that says it was added, and shown under it as
*done to it before*.  The methods list each file with what was done to it
before and after it joined.

**Where it lives.**  The log is part of the session.  Saving the table writes
it into the file; opening the file reads it back, and the log goes on from
there.  A file that was saved, reopened and corrected again therefore carries
the whole story, not only the last session's.

```figure-setup
import tempfile
from pathlib import Path
from smappy import plugins
from smappy.session import Session
from smappy.io.formats import FileInfo
from smappy.simulate import simulate
from smappy.plugins.history import entries, as_text

def run(session, where, **values):
    plugin = plugins.get(where)()
    return session.run(plugin, plugin.Settings(**values))

# a session: open a table, filter it, measure it, save it
first = Session()
locs = simulate(n_frames=500, seed=1)
first.add_file(locs, FileInfo(name="cell1.h5", path="cell1.h5",
                              format="simulated", n=len(locs)))
run(first, "Analysis/Process/Layers", layers=[{"grouped": False, "start": "defaults",
    "bounds": [{"field": "photons", "lo": 200}]}], remove=True)
run(first, "Analysis/Measure/Localization Statistics")
saved = Path(tempfile.mkdtemp()) / "cell1_filtered.h5"
run(first, "File/Save/smappy HDF5", path=str(saved), gui_state=False)
# a later session opens the saved file
later = Session()
run(later, "File/Load/Auto", path=str(saved))
```

```figure The log of a later session that opened a saved file.  The first two entries were written in the session that made the file and came back with it; the measurement run in between is not there, and neither is the save, which was logged only after the file had been written.  The two starred entries are what the numbers in this table depend on.
text = as_text(entries(later), settings=False).replace(str(saved.parent) + "/", "")
fig.set_size_inches(7.5, 2.4)
fig.text(0.01, 0.97, text, family="monospace", fontsize=8, va="top")
```

## In detail

**The cap.**  A file carries at most the last 500 entries: of a log of
$n$ entries, the newest $\min(n, 500)$ are written.  The whole
metadata block is written as a single attribute of the HDF5 file, so the
oldest entries are dropped rather than risking a file that cannot be written.
The same cap applies when a file is read.  The lines that added a file with
its own log are kept beyond the cap, since nothing else says what was done to
that file.

**Measurements.**  Kept beside the log, in the file too: the plugin, its
version, the papers its settings called for, when it first and last ran and
how often -- not its settings.  Previews and a measurement that follows the
ROI are not counted, and neither are loading, saving and exporting.  A
measurement does not mark the file as changed, so it is kept only if the file
is saved afterwards.  Those of the per-region steps are read from the results
they left, and go when the results do.

**What the methods cannot know.**  A file from another program is named with
that program, not with what was done in it.  A file fitted by an older
version, before the fitter was recorded, has its fitter worked out from what
was recorded, and is said to be *not recorded* where that is not possible.
Measurements run before the list existed are not in it.

**When an entry is written.**  After the run has finished and its table has
been set.  A save is therefore logged after the file was written, and the
saved file holds the log up to, but not including, its own save; the next
save of the same session carries it.

**Opening a file.**  Loading a table replaces the session's log with the
file's own, then logs the load as a plain `load` line with the file's path.
*File > Open* gives only that line.  A loader plugin of the *File* tab
(*File/Load/...*) adds a second, starred one with its report and settings --
which reader was used and how its blinks were merged.

**Reading an old file.**  A log written by another version of the program is
read tolerantly: an entry that is not a record of the expected kind is
dropped rather than being allowed to stop the file from opening.

**The export.**  The extension of *export to* chooses the form:

* `.bib` -- the papers, whatever *show* says, each with a note naming the
  plugins that used it, for a reference manager or LaTeX;
* `.csv` -- one row per entry with the columns `time`, `what`, `changed`,
  `text` and `settings`; the settings are one JSON cell, because the
  settings of a fit and of a drift correction have nothing in common and a
  column per setting would make a table of mostly empty cells.  The entries
  of an added file follow the line that added it, marked with its name;
* `.yaml` or `.json` -- the entries as they are, the settings kept as nested
  values, for a script;
* anything else -- the text shown in the window.

## Parameters

### show
*the log* to repeat an analysis or check a setting; *methods and papers* when
writing it up.

### changes_only
What is left is the chain of runs that produced these numbers, with every
setting: for a supplement, or to repeat it.

### show_settings
Nested settings are written as `part.name = value`.  Off, the log is a list
of what was done and what each run reported.

### path
The export always has every setting, whatever *with the settings* says, and
leaves out what *only what changed the localizations* leaves out.

## Output

* **The text**, in its own window: one block per entry, `*` before the ones
  that changed the localizations, the report indented under the plugin's
  path, the settings in brackets, and for a chain one line per step.  The
  last line says how many of the entries changed the table.
* **The file**, when *export to* is set; its path is added below the log.
* For a script, the entries themselves are in the result's `data["history"]`,
  and with *methods and papers* the papers in `data["papers"]`.

A log that says *nothing has been done to this table* is normal for a table
fitted or loaded in this session from a file that carried no log -- a file
from another program, for example.

## Differences from SMAP

SMAP's counterpart is `Analyze/other/ShowHistory`.  There, a plugin that
declares itself part of the history appends its whole parameter structure
after every run, whatever the run did; the list is saved in the `_sml.mat`
file, and *Show History* lists each module with its parameters in a dialog
and copies them to the clipboard.

* What goes in is decided by what the run did rather than by the plugin: a
  run that changed the table is logged, a measurement is not.
* An entry carries the time and the plugin's own report (how far the drift
  went, how many localizations were removed) besides its settings, and says
  whether it changed the localizations.
* The methods and papers, and each added file's own log, have no counterpart
  in SMAP.
* The log can be cut down to the changes, and written to a file in a form a
  spreadsheet or a script reads, instead of the clipboard.
