# The plugin architecture

Where plugins come from, how they reach the GUI, and what a plugin has to
declare.  Decisions taken 2026-09-12; this extends `docs/GUI.md`, which fixed the
toolkit and the "a plugin is a settings dataclass plus a `run`" contract.  The
goal is that SMAPpy ships with many plugins and that a user adds one by copying
a file into a folder.

## What is wrong with what we have

Three unrelated plugin systems, and only one of them is a plugin system:

* `smappy.plugins` has the real contract -- `Plugin`, a `Settings` dataclass,
  `ParamInfo`, `Result`, `Selection` -- but its registry is filled by importing
  a hardcoded three-module tuple, `_BUILTIN`.  A file dropped anywhere does
  nothing.
* `smappy.roi_manager.plugins` is a parallel, duck-typed system: a `defaults`
  dict instead of a dataclass, `find` / `evaluate` / `analyze` instead of `run`,
  no registry, wired into the ROI window by name.
* `smappy.io.formats` is a third registry of `Reader`s, invisible to the GUI.

And the tree is not a tree.  `PluginTab.rebuild` does one `rpartition("/")`, so
`Analysis/Drift/COMET` groups but `Analysis/Cluster/DBSCAN/2D` would not; groups
are built expanded; and every panel is constructed when the tab is, which is
fine for six plugins and not for sixty.

## Decisions

### The folder tree is the plugin tree

A plugin's path comes from where its file sits, as in SMAP's
`plugins/+Analyze/+cluster/Foo.m`:

    <root>/Analysis/Drift/comet.py   ->  "Analysis/Drift/COMET"
    <root>/MyLab/Cluster/dbscan.py   ->  "MyLab/Cluster/DBSCAN"

Arbitrary depth.  The file stem gives the default name (`my_drift.py` -> "My
Drift"); a `name` attribute on the class overrides it.  `@register("A/B/C")`
still works and wins over the folder, because one file may declare several
plugins and because the built-ins should not have to rearrange themselves to
keep their paths.

The path decides *where a plugin sits in the tree* and nothing else.  It does
not decide which tab shows it -- see below -- so there is no such thing as a
plugin that is installed but unreachable.

Roots scanned, in order, later winning on a collision:

1. `smappy/plugins/**`, the shipped ones -- discovered the same way as the rest,
   not listed in code.
2. The user's own folder, `<config dir>/plugins` (`config.user_plugin_dir`),
   whether or not it is named anywhere.  A file at its top level lands under
   `User/` (`User/Cluster Sizes`); one in subfolders takes its path from
   them, as in any root.
3. Every folder in the user's preferences.

The second root is a reversal (2026-10-18).  There was deliberately no
implicit folder, so that what is loaded is always something the user wrote
down.  But the step that stopped people writing a plugin was the first one --
where does the file go -- and the plugin people most need is the small one,
written for one dataset by describing it to an AI assistant and deleted
afterwards.  A folder inside the user's own configuration, not made until
something asks for it, loads nothing the user did not put there.
`smappy.user_plugins` makes it ready (*Plugins > Show my plugin folder*,
`smappy-plugins`): an `AGENTS.md` that tells an assistant how a plugin is
written, kept to the installed version, a `CLAUDE.md` that reads it and is
otherwise the user's, and `_template.py`, a working plugin to copy (*Plugins >
New plugin...*).

**The rules differ by where a plugin lives.**  A shipped plugin has a page,
tests and the house style (`CLAUDE.md`, the tests that enumerate the
`builtin` root).  A plugin in a user's folder needs only to load: its page
and tests are recommended, not required, and nothing enumerates them.  It
meets the shipped rules when it is proposed for the distribution, by a pull
request that moves it under `smappy/plugins`.  The one rule both share is the
contract itself -- `changes_locs` is still refused when missing, because a
wrong answer changes what a chain and a live fit do, not only what a page
says.

A standalone plugin file is imported again when it has changed since it was
imported (`discovery.load_module`), and the Plugins menu and the chooser scan
again each time they open, so a plugin being written is tried without a
restart.

**A package installs a root.**  An analysis maintained in a package of its
own, with dependencies SMAPpy should not carry (LocMoFit: JAX), declares
its folder of plugin files in the entry point group `smappy.plugin_roots`
-- `locmofit = "locmofitpy.smappy_plugin"`, a dotted path to a folder
inside the package, no `__init__.py` needed -- and `plugins.package_roots`
makes it one more root, not a new mechanism.  The group names folders, as
`config.plugin_roots` does, never plugin objects: discovery still parses
the files.  The folder is found by `find_spec` of the package's top-level
name, which locates it without running it, so a package that imports JAX
costs nothing until its plugin is opened; an entry point whose package is
gone is a diagnostic.  The package roots come after `builtin` and before
the user's folder and the preferences' folders, so a user's file or a
developer's checkout named in the preferences shadows a package's plugin;
a folder listed twice -- a package's that its own setup script also wrote
into the preferences -- is kept at its first place only.

A few such packages are offered before they are installed
(`smappy/optional_plugins.py`): the Plugins menu shows each at its
plugin's place, *(not installed)*, and a window installs it with this
Python's pip (`gui/optional_install.py`), as the PSF window installs
PyTorch.  The list is curated -- installing a package runs its code -- and
each entry is also an extra of SMAPpy, so the command line can ask for it
and an update keeps it (`updater.extras_present`).

### Discovery reads the files; import waits until first use

At startup the scanner walks the roots and *parses* each `.py` with `ast`
without executing it, reading the class name, its `@register` argument, and any
literal `name`, `description` and `per_region` assignments -- falling
back to the first line of the docstring for the description.  The result is a
`PluginRef`:

```python
@dataclass(frozen=True)
class PluginRef:
    path: str            # "Analysis/Drift/COMET"
    name: str
    description: str
    per_region: bool     # hands back Result.values: can run per region
    origin: Path         # the file
    attr: str            # the class in it
    root: str            # which root it came from, for the UI and for errors
    def load(self) -> type[Plugin]: ...   # imports, caches, then returns
```

So the whole tree is populated instantly and correctly, a plugin that imports
torch costs nothing until someone opens it, and there is no cache file to go
stale -- the two things SMAP has to pay for with the generated `plugin.m`.

Anything else the parser cannot make sense of becomes a `Diagnostic` -- a file
and a sentence -- collected rather than raised, and shown in the GUI.  The scan
does *not* fall back to importing such a file: importing what we failed to parse
is the riskiest thing available, and it would give back the startup cost the
scanner exists to avoid.  A diagnostic already achieves what matters, which is
that a broken plugin complains instead of silently missing.  There are four:
the file will not parse, several plugin classes share a file with no `@register`
to tell them apart, every candidate class is private or is used as a base, and
a root that does not exist.  A path claimed by two roots is not an error --
the later root wins, which is how a user shadows a shipped plugin -- but it is
reported, because a shadow you did not intend is hard to see otherwise.

### One `run`, with a context

`run(self, locs, selection, settings, progress, stream)` cannot express a
loader (no input localizations), a simulator (no input at all) or an ROI
evaluation (one site at a time).  Everything takes a context instead:

```python
def run(self, ctx: Context, settings) -> Result
```

`Context` carries `session` (None in a script), `locs`, `selection`, `rois`,
`site`, `site_table`, and the two callbacks as `ctx.report(text)` and
`ctx.emit(event, payload)`; `ctx.for_site(site, ...)` derives the per-ROI one.
When a session is given, the table and the selection are read *at construction*,
because the GUI builds the context on its thread and hands it to a worker --
reading them later would race a live fit rebinding them.  A processor still returns `Result(locs=...)`; a
loader calls `ctx.session.add_file(...)`; an ROI finder returns
`Result(data={"rois": [...]})`.  One base class, one panel widget, one tree --
so loaders, savers, the simulator and the ROI plugins all get a place in
the tabs, parameter forms, validation and state saving for free.

Plugins that can be called once per ROI say so with a class attribute rather
than a different base class:

```python
per_region = True   # hands back Result.values: can run per region as well
```

It replaced `scope = "site"` on 2026-10-11 (`docs/regions.md`): such a plugin
is no longer a kind apart -- it runs on the view like any other, and per ROI
in `ROIProject.region_context`, with `ctx.region` set and `Result.values` that
ROI's row.  It is a property of the plugin, not of its folder -- which is what
lets the evaluation window filter correctly under one global tree.

`Plugin.__call__` keeps the scripting shape: `plugin(locs, sel, radius_nm=30)`
builds the context itself, and `locs` may be left out entirely for a plugin that
makes its own.

### A tab is a named list of instances

There is **one** plugin tree, shared by everything.  A tab does not own a path
prefix; it is a curated, ordered list over the whole tree:

```python
@dataclass
class Instance:
    id: str          # stable, so a rename does not lose the values
    plugin: str      # "Localize/Spline 3D"
    label: str       # "Spline 3D (beads)" -- renameable
    values: dict     # this instance's parameters
    enabled: bool = True
```

A pin is an `Instance`, not a plugin path, so the same plugin can be pinned
twice with different parameters -- `Spline 3D (beads)` beside
`Spline 3D (data)`.  This is SMAP's `addmodule`, which renames on collision
(`modulename_2`) for exactly this reason, generalised from the evaluation list
to every tab.  The ROI pipeline below then uses the identical type instead of
being a special case.

Tabs are free: add, rename, reorder, remove.  A tab the user creates starts
empty.  A "special" tab is an ordinary tab with a header widget above the list
-- the Regions tab's *open ROI manager* button and site count, the Localize tab's
calibration buttons -- so File and Analysis are nothing but ordinary tabs, and a
special one costs a header, not a class.

Because a fresh install would otherwise be a blank window, SMAPpy ships a
default workspace: `data/default.gui.yaml`, a GUI file like any the user
saves, read whenever there is no GUI file to open and by *Reset tabs to
defaults*, less the plugins that are not installed.  It used to be *seeded* --
each shipped tab a path prefix, filled with the installed plugins that asked
to be pinned (`Plugin.favorite`) -- and that was dropped (2026-10): which
plugins a lab sees first is a choice about the lab, not a property a plugin
declares, and a list is the one thing anybody can read and change.  A new
plugin is in the tree at once and in the shipped tabs when the file names
it.  *Empty by default* applies to tabs the user adds.

### The tab shows the pinned plugins; a chooser shows the tree

The tab widget has one mode: the curated list, as collapsible sections in the
user's order, one open at a time, showing only the plugin's main parameters
(`Plugin.main`, `ParamInfo.advanced`) with the rest behind "more".  A context
menu gives move up / move down / rename / duplicate / unpin / detach.

A `+` button opens the **plugin chooser**: the full tree, collapsed, with search
and a description pane, built from `PluginRef`s so that opening it imports
nothing.  Picking a leaf pins a new instance to the current tab.  One tree
widget exists, built once, instead of every tab rendering its own copy, and the
tab has a single layout to build and to persist.  The chooser also shows a count
of any files that could not be read, which is where the scanner's diagnostics
surface.

A section's panel is built the first time it is opened, not when the tab is.
Together with the scanner that means starting SMAPpy imports no plugin at all,
and a tab of thirty costs thirty parsed files.  A pin whose plugin is no longer
installed becomes a section with a message in it rather than an exception during
startup, and a workspace naming plugins that have gone is pruned with a line
saying which.

The Regions tab -- *Regions* since 2026-10-11, `docs/regions.md` -- is one of
these, holding `Analysis/Regions/Segment regions` and `Analysis/Regions/Summarize/*`
pins (`ROIManager/Segment/*` and `ROIManager/Analyze/*` until 2026-10-11,
`Analysis/Regions/Find/*` until 2026-10-15) --
ordinary run-once plugins -- plus its header,
which carries the geometry every ROI shares and the ways into the two windows.

The chooser opened from a tab offers every plugin, from any branch of the
tree.  (It offered only `scope == "locs"` ones until evaluators became
ordinary plugins that run on the view as well; `docs/regions.md`.)

### The ROI evaluation pipeline is a separate window

*Replaced* -- `docs/regions.md` (2026-10-11) folded evaluators into ordinary
plugins and the pipeline into a block of a chain, which the ROI project holds
(`ROIProject.block`) and the per-region steps in the Regions tab edit; a pipeline file
of its own is gone (*Save as...* in its ⋯ menu keeps the block as a chain).  What follows
is the design as it was, kept for its reasoning.

Evaluators are the one thing that does not fit a tab.  A tab's pins are run
individually on demand; an evaluation is an *ordered pipeline* run over every
site at once, each instance contributing columns to that site's row.  Putting
thirty evaluators in the Regions tab would also bury the two or three plugins
actually used to find and analyse sites.

So the ROI manager opens an **Evaluation** window, laid out like SMAP's
`SEEvaluationGui`: the pipeline on the left as a checkbox-and-name list that can
be reordered, renamed, duplicated and removed, and the selected instance's
parameter form on the right.  Its `+` opens the same plugin chooser, filtered to
`per_region` plugins.  The list is `list[Instance]` -- the same type a tab holds --
so ordering, renaming and duplicate handling are one implementation.

A step whose plugin raises costs its own columns and not the ROI, nor the ROIs
after it; the failure is recorded against that step.  Steps share a site's row,
and a column keeps its plain name while only one step produces it -- qualified
with the step's label when two would collide, so the common case reads as it
always did and the ambiguous one is never silently lost.

A pipeline is saveable to its own named file, so an NPC recipe can be kept with
a project or sent to a colleague without dragging a window layout along.

### State lives with the data

The pipeline that produced a site table is *provenance*: the columns in that
table are meaningless without knowing which evaluators ran, in what order, and
with what parameters.  So it is written into the localization file next to the
ROI results, not only into a workspace.  The file already carries a JSON
`metadata` attribute for exactly this kind of thing.

One caveat on where: an HDF5 *attribute* is limited by the object header, in
practice about 64 kB, which a large pipeline plus a GUI snapshot could exceed.
The state therefore goes in a `/gui` group as a variable-length string dataset,
not in `f.attrs`, and the existing `metadata` attribute is left alone.

Beyond the pipeline, the rest of the GUI state -- tabs, their instances and
values, which section is open -- is saved:

* in a **GUI file**, and only when someone asks: *View > Workspace > Save*
  overwrites the loaded one (on the shipped default it asks for a file of
  one's own), *Save as* writes a new one, *Open* reads one, *Recent* lists the
  ones saved or loaded lately to read again in a click, and the next start
  opens whichever was saved or loaded last (the shipped default when none
  was, or it has gone).  Nothing is written behind the user's back: one
  installation serves a lab, and a value one person typed that the program
  remembered would silently become everyone's default.  Where the windows are
  is saved in the same file by the same Save (`Workspace.windows`), never at
  quit;
* and, optionally, **appended to the localization file**, so reopening a dataset
  restores the session that produced it.

The plugin state (tabs, instances, values) goes into `/gui/state`, small (a
few kB of JSON) and genuinely a record of how the file was produced.  Beside
it, `/gui/session` (`handoff.session_block`, the serialisation *Open in a new
window* uses) keeps the rest of the session -- layers, views, open windows --
and the window geometry, which first was left out: it travels badly to a
colleague's screen.  It is kept as plain rectangles and put back only by
*File > Restore saved session* (`gui/restore.py`), each moved onto a screen there
is and shrunk to fit it, so a file saved at a two-monitor desk opens on a
laptop with every window in reach.  A
preference turns the embedding off (`save_gui_state_in_files`) for anyone who
wants their data files to contain only data.  Reading it back is deliberately
*not* automatic: rearranging someone's tabs because they opened a colleague's
dataset would be a surprise, so it is a menu item, *View > Workspace > From data file*
for the tabs, *File > Restore saved session* for the whole.  Values are a flat map of dotted names read off the form
widgets -- so a form left mid-edit with an unparseable number is still saveable,
and a panel never opened keeps the values it was given rather than being
blanked -- and are read back a field at a time: a name the plugin no longer has
costs that field and not the form.

Localizations, layers and ROI geometry are unaffected; they stay where they are.

### The old two systems fold in

`roi_manager/plugins.py` is rewritten: `DensityPeaks`, `Statistics` and
`Histograms` become `Plugin` subclasses with `Settings` dataclasses under
`ROIManager/Segment`, `ROIManager/Evaluate` and `ROIManager/Analyze`, the
`defaults` dicts becoming typed fields with units and bounds, and `Statistics`
gaining `scope = "site"`.  Their current signatures go; nothing outside the repo
calls them.

`io/formats.py` keeps `Reader` as the low-level mechanism -- the CLI and scripts
use it and should not have to go through a plugin -- and gains a matching
`Writer` registry.  There is one loader, `File/Load/Auto`, with an advanced
*format* choice listing the readers (auto first) and the csv *columns* greyed
for anything but a csv.  There was a plugin per format as well, until
2026-10: five entries in the tree for one thing.  Adding a format is a
one-line `register(Reader(...))`, and it is a choice of the loader at once.

### The File tab

Seeded with what the File menu does not do (Load and Save stay in the
plugin tree, for chains, the batch and the Plugins menu):

    File/Export/Image         the rendered view as a picture
    File/Simulate/Simulate    `smappy.simulate`: a scene as localizations
                              into the session, or camera frames as a
                              `*.sim.yaml` recipe that a fitter opens as its file

A named format *means* it: `load` takes an explicit reader, because dispatching
by extension underneath would have *format* SMAP on a `.hdf5` quietly read it
as SMAPpy.

The menu and the plugins share one *reading* implementation,
`session.read_localizations`, which the window's `LoadTask`, `Session.load` and
every loader plugin call.  `File -> Open` still drives it through `LoadTask`
rather than through the plugin: the menu owns a multi-file queue, a progress
line and the csv mapping dialog, none of which a panel expresses, and routing it
through the plugin would add indirection without removing code.  The tab's
*Load* is a button that opens the same dialog; whether the files replace the
open ones or are added is asked there when a table is open.

A loader runs in the panel's worker thread and must not touch the session, so it
returns its work as `Result.files` and `Session.apply` adds it on the thread
that owns the session -- the same reason `Context` snapshots its table.

## Order of work

1. *Done.* `PluginRef`, the AST scanner, the roots, `smappy.config`.
   The registry keeps its `get`/`available`/`tree` API on top of refs.
2. *Done.* `Context`, the new `run`, `scope`; the five built-in plugins ported.
3. *Done.* `Instance`, the tab widget, the plugin chooser dialog, lazy panels.
4. *Done.* The workspace file, the shipped default, the preferences dialog.
5. *Done.* The ROI rewrite, the pipeline, and the Evaluation window.
6. *Done.* The `Writer` registry, the File tab, and the `/gui` group.

Every step is in.  What is left is the ordinary work of writing more plugins,
which is now a file copy.

Each step leaves the GUI working; nothing here needs a flag day.
