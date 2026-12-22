# Chains of plugins, and running them over many files

Decisions taken 2026-09-23.  Two things are built from the same parts:

* a **chain** -- an ordered list of plugins with their settings, which runs
  as one plugin, can be saved, and appears in the plugin tree like any other;
* a **batch** -- a chain applied to a list of files, each loaded, processed,
  saved and cleared on its own, headless, with the numbers and figures of every
  file written to an output folder.

The GUI is a client of two plain files, a `*.chain.yaml` and a `*.batch.yaml`,
and so is an AI agent: the most common way of writing a chain is expected to be
asking one to write it, and the section "For agents" at the end is written for
that reader.

## What SMAP did, and what is kept

SMAP had three mechanisms: the fitting `Workflow` (a graph of modules, saved
as a `.mat` of parameters plus a `.txt` of layout), the `Batchprocessor` (a
list of `_batch.mat` or `.tif` files fitted with one workflow), and
`BatchAnalysis` (a tab of Analyze plugins run over a list of `_sml.mat`, figures
per plugin, every return value into one `_results.mat`).  All three drive GUI
objects, so none can run without SMAP open; BatchAnalysis has its per-plugin
`try` commented out, so one failing plugin ends the batch; and numbers went
into a MATLAB struct and never into a table (CSV output was a TODO).

Kept: a chain is plugins with their settings, figures are saved per file and
plugin, and a fit can be the first step.  Not kept: the graph (`docs/NOTES.md`,
"No module chain" -- a chain is linear, every step works on the session's
table as a person clicking through would), the dependence on a running GUI,
and the two-file workflow format.

## The chain

```yaml
# ~/.config/smappy/chains/npc_standard.chain.yaml
schema: smappy-chain-v1
path: Analysis/Chains/NPC standard     # optional; see "Where chains live"
description: filter, drift, statistics
grouping: layer            # layer | grouped | ungrouped -- see "Grouping"
steps:
  - plugin: Analysis/Process/Layers
    label: layers
    version: "1"
    values:
      layers:
        - grouped: true
          bounds:
            - {field: xy_err_nm, hi: 20}
            - {field: photons, lo: 0.01, quantile: true}
  - plugin: Analysis/Drift/RCC
    label: drift
    values: {segments: 10}
  - plugin: Analysis/Measure/Localization Statistics
    label: statistics
    grouping: ungrouped       # auto | grouped | ungrouped
    enabled: true
```

* `values` is the flat dotted map every other saved form uses
  (`settings_values`): `fit.roisize: 13`, not a nested `fit:` block.  A nested
  block is accepted on reading, because the session's log has always written
  settings that way.
* A step's **key** is its label made into an identifier (`"NPC radius"` ->
  `npc_radius`), unique within the chain.  Overrides address a field as
  `<key>.<field>`.
* `version` is the plugin's `Plugin.version` when the chain was saved.  A
  mismatch is a warning on validation, and part of what makes a re-run
  "the same" (see "Skipping what is done").
* A step that is not `enabled` is kept in the file and skipped.
* A step's grouping is `<key>.use_grouping` among the chain's settings (the
  field a step's settings gain; a plugin may not have a field of that name),
  and the chain's own is `grouping`.
* A step may be a **block** (`docs/regions.md`): steps of its own run once in
  each region, written

  ```yaml
  - block: each pore            # its label; empty: "for each ROI"
    regions: rois               # rois, or an id column such as cluster_id
    write_back: [corner]        # optional: columns merged into the table
    write_values: [n_corners]   # optional: numbers, each region's onto its rows
    merge: last                 # optional: last | first | mean | any (any: write_back only)
    steps:
      - plugin: Analysis/Measure/NPC Corners
        values: {}
  ```

  A block's step may be a block or a chain.  A block inside a block cannot
  change the real table: its *write back*, its *write values* (unless the
  outer block writes them back) and a last step that changes the table are
  discarded, and the editor and the run say so.  Among the chain's settings a
  block is a part, `<key>.regions`, `<key>.write_back`, ... and its steps
  inside it, `<key>.<step key>.<field>`.

### A chain is one plugin

`chain.chain_class(spec)` builds a `Plugin` subclass from a spec.  Its
`Settings` is a generated dataclass with one field per step, typed as that
step's own settings, so the form the GUI already builds from nested dataclasses
draws each step as a collapsible section: collapsed, the step's simple view
when expanded, its "more" one level further in.  The step's `grouping` choice
is a field of the section, under "more".

It runs its steps on a **scratch session**: a headless copy of the session's
table, layers, filters, grouping, ROI and slab (`Session.scratch`), where each
step's result is applied exactly as `Session.apply` would apply it.  That is
what lets step 3 see what step 2 did, and it is also why the chain can run in
the GUI's worker thread like any plugin: nothing touches the real session
until the chain's single result comes back.  So:

* **one undo step**, named after the chain;
* **one log entry**, `what: <chain path>`, whose `steps` list holds every
  step's plugin, version, values, the line it reported, whether it changed the
  table, and how long it took.  A chain is logged whether or not it changed
  the table (`logged = True`): a measurement step is in it, because in a chain
  the measurement is the point.  *Analysis/Process/History* shows the entry
  as its steps, each with its settings;
* the figures of all steps, as tabs of one window, `"<label>: <figure>"`;
* what each step keeps (`Plugin.keep`) goes in the file under the chain's
  path, one entry per step, so two RCC steps in one chain do not overwrite one
  another.

A step fails -> the chain stops, and the file is not saved (in a batch, the
file is marked failed and the batch goes on).

Run in the GUI, a chain that starts with a fit does not stream: the table
appears when the chain is done, not block by block as a fit in the Localize
tab does, because the chain's steps run on the scratch copy.

A plugin's `preflight` is asked for each step before it runs.  In the GUI the
chain asks all of them once, up front, and runs without asking again; in a
batch the job says what an answer is (`preflight: skip | proceed | abort`,
default `skip`: the file is skipped and the report says why).

### ROIs: segment, measure, analyse

Decided 2026-10-05, and since 2026-10-11 through blocks (`docs/regions.md`).
A chain can do what the ROI manager does by hand:

* a **segmenter** (`Analysis/Regions/Segment regions`) is an ordinary step; the ROIs it
  finds go into the scratch session's ROI project;
* a **block over the ROIs** runs its steps in *every* ROI the project
  includes -- ticked *use*, whoever made it -- with
  `ROIProject.evaluate`, and the chain goes on only when all of them are
  done.  A ROI on which a step fails loses that step's entry and is counted
  in the block's line; no ROI at all fails the block.  Results still current
  (same ROI, data and settings) are carried forward, unless the block writes
  columns back;
* its results are **stored with the ROIs** as an evaluation run of their own,
  marked with the block (`run["chain"]`, ``block <label>``), under each
  step's name -- the
  plugin's when the step is not renamed.  The per-region steps' list
  is not touched: it is the user's, set up for whatever they do next.  A
  result belongs to its ROI and says how it was made
  (`ROIProject.evaluations`: the newest result under each name that is
  still true of the ROI's data, with its plugin, version and parameters),
  so the results table (`ROIProject.results`) holds the chain's columns beside
  the per-region steps', and an analysis step -- in the chain, or run from the GUI
  afterwards -- reads them without knowing who ran them.  The name is the
  identity: the same plugin under its name again replaces its numbers,
  renamed it adds a second set to compare;
* a step in a block sees the ROI with every layer's filter and grouping
  (`ROIProject.region_context`; the layer the ROI manager follows, the first
  unless changed, is its default), so its grouping choice is greyed out; a
  `Analysis/Process/Layers` step before the block is how a chain sets that up.  What
  a block measures per region of an id column is handed back the same way,
  as `Result.id_regions` into `Session.id_regions`.

The scratch session carries a copy of the ROI project as it is
(`Session.scratch`), and the chain hands the copy back as
`Result.roi_project` when a step changed it; `Session.apply` loads it
into the session's project, the object the ROI manager's window holds.  So,
as for the table, nothing reaches the ROI manager until the whole chain has
succeeded.  Undo does not take the ROIs back: the ROI manager has no undo.

The shipped `Analysis/Regions/Workflow/NPC Analysis` is such a chain
(`src/smappy/plugins/npc_analysis.chain.yaml`): group, Segment regions'
circle template with the NPC preset's ring and *keep*, NPC
Corners, NPC labelling efficiency, which takes the counts by the plugin that
made them and its cutoffs from their settings.  `Analysis/DNA-PAINT/Workflow`
(`dna_paint.chain.yaml`) is another, over an id column rather than ROIs: RCC,
Find clusters' local maxima, Fiducials on the sites, the sites again, a block
of Binding kinetics over `cluster_id`, Molecular mapping; it names four
settings in its `interface:`.

What a chain's block measured in the ROIs is browsed afterwards in the
Regions tab, a folded section per chain under the per-region steps: its
steps' states for the ROI selected in the ROI manager, their figures in the
ROI results window drawn with the chain's settings, *Measure all* and *Add
to per-region steps* (`ROIProject.groups`, `docs/regions.md`).  The block
logs its run as ``"<chain> / <block title>"``, which is how the section is
named.

An ROI analysis (`plugins.roi.SiteAnalysisPlugin`: `evaluator`, the path of
what it reads, and a *results from* field) reads the evaluation the chain
made, told by `Context.evaluations` -- the chain's evaluations so far,
planned ones included when the chain asks its questions up front.  Without
one, the only evaluation on the ROIs; with several and none named, its
`preflight` asks *which* -- a `PreflightQuestion` with no plain run -- and
the chain puts that question as its own before running, the choice setting
the step's field (the GUI asks again until nothing is left to choose).  In
a batch nobody is there to answer, so such a file is skipped, saying why:
name the evaluation in the chain.

### Building a chain in the GUI

A chain is always a single collapsed plugin panel, and its steps are the
list: each a folded section of its settings with a tick in its title that
switches it on or off, and rename, move up, move down and remove on a right
click on that title.  **New chain** in a tab's add menu creates an empty one,
with **build** open: *add...* (a plugin from the tree), *block...*,
*interface...* and *check*; a right click on *add...* lists the plugins
used last (`config.recent_plugins`: run from a panel or added as a step).
The Regions tab's per-region steps are the same panel on one block without
*build*: *add...* beside *Measure all*, the steps always over the ROIs
(`gui/region_steps.py`).  The **⋯** menu in the section's title bar opens
a saved chain, and **Save chain / Save as…** writes the `.chain.yaml`.  A chain that has
not been saved lives in the workspace with its steps inline, like any pinned
plugin's values, so nothing is lost on restart.  There is no separate chain
tab: building and using are the same widget.

### A chain's interface

Most of a chain's settings are how it is made, not what its user decides.  A
chain's file may name the few that are (`ChainSpec.interface`, a dotted name
in the chain's settings and a label each):

```yaml
interface:
  rcc.n_timepoints: drift windows
  localization_statistics.bins: ""      # "": the field's own label
```

Its form then shows those at the top (`FormState.keys`, the same key
parameters *Simulate*'s presets use), and its steps start folded in one
section, *steps* (`gui/chain_panel.py`'s `_fold_steps`; open on a chain
without an interface, where the steps are all there is).
A key parameter is hidden or greyed with the field it copies, or with a part
above it (`SettingsForm._flag_keys`): a step's `describe` decides for both, so
a chain can name every setting a data set may need and its user sees only
those the settings as they stand read -- the kinesin chain's *bead movies*
only when the registration is from bead movies.
Nothing else changes: every step's settings are still there, saved and run,
and the batch window shows the chain the same way.  **interface...** in the
step editor ticks the settings and types their labels
(`gui/chain_interface.py`, the choices from `chain.interface_choices`).  A name
is its step's key, so renaming a step renames it (`renamed_interface`); one
whose step is gone, or that names a part rather than a field, is left out when
the chain is built (`ChainPlugin.interface`).
A fitter step whose file's camera is not recognised adds, after the chain's
own, its *microscope* selector -- which brings the microscope's camera -- and
the camera numbers nothing has said (`_FitPlugin.camera_keys`, merged by
`ChainPlugin.describe`): a crop saved again without Micro-Manager's metadata
is fitted from the top of the form, and the fields go once the camera is known.

### Where chains live

Discovery reads `*.chain.yaml` beside `*.py` in every plugin root, and also in
`config_dir()/chains`, which is where **Save chain** writes by default.  That
one implicit folder is deliberate, and differs from the rule that a plugin
folder is always something the user names (`config.plugin_roots`): a chain
holds no code, so reading one runs nothing the user did not write.

A chain's path is its `path:` key, else `Analysis/Chains/<Title of stem>` for
one in the chains folder, else the folder it sits in, as for a `.py`.  Reading
the file is `yaml.safe_load` of a few lines: discovery still imports nothing,
and a chain whose step plugins are missing fails when it is opened, with the
name of what is missing, not when the tree is built.

## Layers, filters and grouping

### The `Analysis/Process/Layers` step

A fresh file has one layer with the default bounds (`session.DEFAULT_BOUNDS`)
and the default grouping -- the same as opening it in the GUI -- so a chain
without this step filters as a freshly opened file does.  The step sets up
the layers explicitly, as the Render tab does by hand: one block per layer
with

* `grouped` -- the layer's own grouping;
* `bounds` -- rows of `field`, `lo`, `hi` (either may be empty), `quantile`
  (then `lo` and `hi` are fractions, resolved per file with
  `filter.quantile_range` -- absolute photon counts differ between files),
  and `required` (a field the file lacks aborts the file; otherwise the row is
  skipped and the report says so);
* `start` -- `defaults` (the default bounds, then these rows), `empty`, or
  `keep` (the layer's current bounds, then these rows -- interactively, what
  you set in the Render tab).

Fields are not known before a file is open, so the bounds are a table of rows
rather than one settings field per column, and the GUI's editor offers the
session's columns when there is a session and takes free text when not.  A
**from current layers** button fills the step from what the Render tab shows.

`remove` (off by default) goes further than a filter: localizations that no
layer keeps are dropped from the table, and so from the saved file.  SMAP did
this in the writer ("save visible only"); here it is a step, so it is in the
log.

A layer the step names but the session does not have is created; in the GUI
the step acts on the session's layers, which is how the Render tab then shows
what the chain did.  It hands its layers back as `Result.layers`,
which `Session.apply` honours, the same way `Result.bounds` works.

### Grouping

Grouping is what the GUI calls *merge blinks* (also called linking): the
localizations in consecutive frames that come from one blinking event are
combined into one row.  The chain files keep the word `grouping`, with the
values `grouped` (the GUI's *merged*) and `ungrouped` (*not merged*).

Which table a step reads -- one row per localization, or one per blink -- is
decided, lowest priority first, by:

1. **the layer** -- its own *merge blinks* tick, as in Render.  The default.
2. **the chain** -- `grouping: grouped | ungrouped` overrides every layer.
3. **the step** -- `grouping:` in the chain file, the user's choice for that
   plugin, on every layer.
4. **the plugin** -- `Plugin.grouping = "grouped" | "ungrouped"` for a plugin
   that can only work one way.  This wins, and the GUI does not show the
   step's choice.  Nor does it in a block, where every layer is read as it is
   shown.

A plugin reads the result through `ctx.table(layer)`, which returns
`(locs, selection)` for that layer with the grouping resolved -- the
equivalent of SMAP's `getloc(..., 'grouping', ...)`; for the step's own
layer that is `ctx.locs` and `ctx.selection`.  A step that runs on the grouped
table and hands back a new table is refused: a grouped run is for measuring,
and there is no way back from one row per blink to the localizations it came
from -- which is why a plugin that changes the table requires *ungrouped*.

## The batch job

```yaml
schema: smappy-batch-v1
name: NPC 2026-09-20
chain: ~/.config/smappy/chains/npc_standard.chain.yaml   # or a mapping: an inline chain
overrides: {drift.segments: 8}
inputs:
  - folder: /data/2026-09-20
    filter: "*640* & !*bead*"   # default: every data set of the chain's input kind
    exclude: [cell2/cell2.h5]   # data sets left out (unticked in the window)
    min_frames: 2               # images: shorter ones left out (2 is the default)
  - file: /data/extra/cell3.h5
    overrides: {layers.layers: [...]}   # per file
  - file: /data/extra/cell4.h5
    include: false
output:
  folder: /data/2026-09-20/smappy_batch      # default: <job>_output beside the job
  suffix: _proc                 # <stem>_proc.h5 (localization input)
  locs: true                    # save the processed table
  figures: png                  # png | pdf | svg | none
  fitted: beside_image          # image input: beside_image | output
  delete_fitted: false          # with locs: false, delete the fit's file too
  trends: ["stats.*", n_localizations]   # summary page; default: what varies
preflight: skip                 # skip | proceed | abort
rerun: skip_identical           # skip_identical | always
```

* Inputs are explicit files (what the GUI's table writes) and folder rules
  (what an agent writes), both at once.  The runner resolves them to one list
  at the start and writes that list into the report, so the report is the
  record of which files a run saw, whatever the rules would match tomorrow.
  A file named twice -- by a folder rule, and again to give it overrides --
  keeps its place and gains the overrides.  The output folder is never
  searched, so a second run does not take its own results for input.
* A folder rule gives every **data set** of the chain's input kind in the
  folder and its subfolders (`smappy.datasets.find`, which the PSF and bead
  calibration windows use too): for images a TIFF file, a Micro-Manager
  series once however many files it fills (`..._MMStack_Pos0.ome.tif`,
  `..._1.ome.tif`, ...), an NDTiff folder, a DCIMG or 4Pi quadrant series;
  for localizations `*.h5`, `*.hdf5`, `*_sml.mat`, `*.csv`.  A file of the
  other kind is left out -- a file named on its own too, with a warning --
  so one folder holding raw stacks and their fits serves both kinds of
  chain.
* `filter` narrows a folder by name: shell patterns matched, regardless of
  case, against the path inside the folder and against the name, joined by
  `,` or `|` (OR), `&` (AND) and `!` (NOT) -- or the words `OR`, `AND`,
  `NOT` -- and grouped by parentheses, NOT binding tightest, then AND:
  `(*640* & !*647*), *600*`.  `exclude` lists data sets (or patterns) left
  out: what is unticked in the window.
* `min_frames` leaves out a folder's image data sets with fewer frames, by
  default the single images.  EMU saves each step at each position as an
  acquisition of its own (`Pos3_<name>_BFP_1/`, `Pos3_<name>_Loc_2_1/`), so
  a position is one movie and several snapshots, and is to give one
  localization file.  The frames decide and not the name, whose number is
  only the step's place in EMU's list.  A `file` always runs.
* Overrides, the job's and each file's, use the chain's settings names,
  `<step key>.<field>` (a part may be given as a mapping, `drift: {n_timepoints: 8}`).
  A file's own override wins over the job's.
* The **input kind** follows from the first step: a plugin that makes its own
  table (`Localize/*`, the simulator) means images, and each file becomes that
  step's `source.path`; anything else means localization files, each opened
  with `File/Load/Auto`.  One input is one file: two-file inputs (a two-colour
  pair in separate stacks, several files per cell) are not supported yet (see
  "Not yet").
* `.json` is read too; the GUI writes `.yaml`, which allows comments.

### What is written

Per file, in `<folder>/<stem>/` (the parent folder's name is prefixed when two
inputs share a stem):

* the processed table with its history, which ends in the chain's log
  entry, and the steps' kept results (a drift curve among them) -- for
  localization input `<stem><suffix>.h5`; an input `.h5` is never
  overwritten.
* for image input that table is the fit's own `<stem>_locs.hdf5`, beside
  the image or in this folder (`fitted`): one file, the same the fitter
  leaves when run by hand -- the finished fit, its *after the fit* steps
  done (drift, colours), with what the later steps did written into it.  No
  `_proc.h5` beside it.  With `locs: false` the fit's file is left as the
  fit wrote it, or deleted at the end if `delete_fitted`;
* `figures/<key>_<figure>.png`, drawn headless with Agg;
* `results.json` -- status, timings, the fingerprint, and per step its text,
  the JSON-able part of its `data`, and the settings it ran with.

Per batch: `summary.csv` (one row per file, a column per scalar
`<key>.<name>` any step returned), `batch_report.json` (the resolved job,
the resolved chain, versions, every file's status and traceback), and the
summary page, `index.html` with `trends.png` (below).  All three are written
again after every file, so a long batch -- or a watched folder -- can be
followed in them while it runs.  `results.json` also records `input_mtime`
and, where the table's metadata has Micro-Manager's `StartTime`, `acquired`.

Files run one after another: the plugins are parallel already, and two fits
on one GPU are slower than one after the other.

### The summary page

`index.html` in the output folder (`smappy/batch_page.py`): a row per file
with its status (the reason on hover), when it was taken, its figures as
thumbnails linked to the full ones (`<name>/thumbnails/`, made from PNG
figures; an SVG is shown as it is, a PDF linked), and its `summary.csv`
numbers.  Above the rows, `trends.png`: the numbers `output.trends` names --
`summary.csv` columns, patterns allowed -- plotted across the files in the
order they were taken (`acquired`, else the input's modification time), a
dashed line at the median.  Without `trends`, every number that differs
between the files and does not repeat another column, at most twelve.  This
is instrument QC over time, as Picasso Server's history page: the precision
or the photon count of the same bead sample, week after week.

The page is static HTML with relative links and no script, so the output
folder can be zipped or served as it is; while a batch or a watch runs it
reloads itself every 20 s.  `trends` is not part of the fingerprint: it
changes the page, not a file's result.  There is no PDF: `trends.png` is the
figure to put in a report, and the thumbnails are what a browser is for.

### Watching a folder

    smappy-batch watch job.batch.yaml [--settle 10] [--poll 2] [--force]

runs the job on the files the inputs match, then keeps looking (every
`--poll` seconds) and runs it on each new file once it is **complete**:

* a smappy localization file (`.h5`, `.hdf5`) when its writer has closed it
  -- `LocalizationWriter` marks the file `writing` until `close`, so a live
  fit that waits minutes for the next frames is never taken half-way, however
  quiet the file is.  A file whose writer crashed keeps the mark and is not
  taken; run it with `smappy-batch run`;
* any other file when neither its size nor its modification time has changed
  for `--settle` seconds -- for a Micro-Manager series, of every file of the
  series, since the writer fills one file and then begins the next;
* a Micro-Manager series, besides, once its folder holds
  `DisplaySettings.json`, written when the acquisition ends
  (`datasets.end_marker`).  Size and time alone do not say it: each file is
  4 GB on disk however full, and Windows may update an open file's time
  only when it is closed.  Without the marker (a crash, files moved without
  it): once an acquisition in a folder beside it has newer files, or after
  30 minutes unchanged (`batch.UNMARKED_SILENCE`).

A data set with fewer than `min_frames` frames is passed over once it is
complete, not before: a movie just begun has one frame too.

The rest is `run`'s: what is done with the same fingerprint is skipped, so a
watch restarted on the same folder carries on where it was, and a file that
changes after it was run is run again.  A file keeps the output name it was
first given (a later file with the same stem does not rename its folder).
The summary, the page and the report are rewritten after each file, with the
status `watching`.  The job validates as for `run`, except that inputs which
match nothing yet are fine.

**Stopping.**  Ctrl-C or SIGTERM ends the watch at once: the file in hand is
left without a record, so it is run again next time, and the report, summary
and page are written with the status `stopped`.  A line `stop` on stdin ends
it after the file in hand -- what the batch window's Stop sends, on every
platform (on Windows a signal can only kill).  The end of stdin is not a
stop, so a watch started by a scheduler with nothing on its stdin runs on.
The exit code is 0 once stopped, 2 if the job did not validate.

Not meant for: a chain after a live fit.  The fitter's *after the fit*
(`plugins/after_fit.py`) runs its steps on the table before it is saved,
and MicroClaw drives the fit; a watcher would only run the same steps on
the file a second time.

### Skipping what is done

A file is skipped when its `results.json` says it finished with the same
**fingerprint**: a hash of the resolved chain (every step's plugin, version
and values, after the overrides and the file's own), the output options that
change what is written, and the input's size and modification time.  A plugin
whose code changed without its `version` changing counts as the same -- bump
`version` when a change moves the numbers.

### Running it

    smappy-batch run job.batch.yaml [--limit N] [--force]
    smappy-batch watch job.batch.yaml [--settle S] [--poll S] [--force]
    smappy-batch validate job.batch.yaml | chain.chain.yaml
    smappy-batch plugins [prefix]
    smappy-batch describe Analysis/Drift/RCC | chain.chain.yaml

Progress goes to stdout as one line per event (`SMAPPY_START 3/20 path`,
`SMAPPY_DONE`, `SMAPPY_SKIP`, `SMAPPY_FAILED`, `SMAPPY_REPORT path`; a
watch begins with `SMAPPY_WATCHING folders` and numbers its files without a
total, `SMAPPY_START 3 path`), which is what the batch window reads.  A failed file costs that file; the exit code
is 1 if any failed.

**Validation is strict**, unlike reading a saved form.  `settings_from` drops
names it does not know so that a file written by an older version still opens;
for a file somebody has just written, that turns a typo into a silent default.
`validate` refuses any key the plugin does not have, any choice it does not
offer, any step whose plugin does not exist, and an input list that resolves
to nothing.  `run` validates first.

## The batch window

`smappy-batch-gui`, or *Plugins -> Batch…* in SMAPpy: the same window class
either way.  A list of inputs (*Add...* -- files and, on a Mac, folders --
with *Select several folders...* in its menu, drag and drop, remove; a
folder unfolds into its data sets, each with a tick, with a *filter* and a
status; the chain's input kind said above it; *watch the folders* beside
it), the chain panel (the same widget as in the plugin tabs, so a chain is
edited the same way everywhere), the output options (the ones most batches
leave alone under *more*), and **Run**, which writes the job file and starts
`smappy-batch run` as a subprocess -- so a crash or an exhausted memory costs
the batch and never the GUI -- and reads its progress lines.  With *watch
the folders* ticked, Run starts `smappy-batch watch` instead; Stop then asks
it to end after the file in hand, and a second Stop ends it at once.
*results* opens `index.html` in the browser, or the output folder; *job*
opens and saves the job file.  Overrides per file are the job file's alone:
the window keeps those it loaded, and has no column for them.

## Not yet

* **Pooling across files** -- one histogram of NPC radii over every cell.
  `summary.csv` is the only aggregate for now; a later "summary chain" could
  run over every file's `results.json`.
* **Several inputs per dataset** -- the channels of one acquisition in
  separate files, a cell split over several.  Not a batch question alone:
  the fitters, File > Open and the PSF calibration all take one file per
  dataset, and it will have to be solved once for all of them (how the files
  of a dataset are named and paired, what the table records of each).  No
  use case asks for it yet (`docs/smap_porting/SMAP_porting_plan.md`).
* **Branching chains.**  Deliberately linear; see above.
* **A table across batches** (Picasso Server's database of every run): each
  output folder has its own `summary.csv` and trends.  A watch on one
  folder for months gives the same for one instrument.
* **A plugin registry** (Picasso's index with pinned downloads): later
  (`docs/survey/candidates.md`).

Not wanted: **parallel files** (`jobs: N`, decided 2026-10-28).  The
analysis is parallel already -- the fitters, the C++ neighbour searches and
the BLAS under the rest use the cores, and two fits share one GPU no faster
than one after the other -- so files side by side would mostly multiply the
memory a batch needs and interleave its logs.

## For agents

This section is for an agent asked to "analyse these files with ...".  You
have the code base; you do not need the GUI.  To work on one session
interactively -- try a plugin, look at its figures, scan a setting -- the
MCP server `smappy-mcp` serves the same plugins as tools
(`docs/ai-integration.md`).

**The loop.**

1. `smappy-batch plugins Analysis` (or no prefix for everything) -- what
   exists, by path; saved chains are marked `(chain)`.
2. `smappy-batch describe <path>` -- the plugin's fields as the flat dotted
   names a chain uses, with type, default, unit, range, choices and help;
   whether it only works grouped or ungrouped; whether it makes its own
   table (a fit or a loader, which can only be a first step).
3. Write the chain and the job, starting from `docs/examples/`:
   `filter_drift_statistics.chain.yaml` (localizations in),
   `fit_and_measure.chain.yaml` (images in) and `cells.batch.yaml`.
4. `smappy-batch validate job.batch.yaml` until it prints no errors.  It
   refuses unknown fields and says which ones exist, so a failed validation
   is the quickest way to learn a plugin's names.
5. `smappy-batch describe chain.chain.yaml` -- the values every field will
   run with, under the names overrides use.
6. `smappy-batch run job.batch.yaml --limit 1`, then read
   `<output>/<name>/results.json` (status, each step's text and numbers, the
   traceback if it failed) and look at `<output>/<name>/figures/`.
7. Run the rest; `summary.csv` has a row per file, and `index.html` shows
   them with their figures.  Re-running skips what is done with the same
   settings, so fixing one step and running again only redoes what changed.
   `--force` redoes everything.  For a folder still being filled,
   `smappy-batch watch` runs on each file as it arrives.

**Things that are easy to get wrong.**

* Values are flat: `camera.offset: 100`, not `camera: {offset: 100}` inside a
  step's `values` (the nested form is read, but write the flat one).
* Leave `source.path` and `output.path` of a fit out of the chain: the batch
  sets them per file.
* A step key is its label made into an identifier: `label: NPC radius` ->
  `npc_radius`; without a label it is the plugin's name (`Localization
  Statistics` -> `localization_statistics`).  Overrides use the key.
* Without a `Analysis/Process/Layers` step every file gets the default filter
  (precision below 25 nm, `logl_rel` above -2, and so on) and is grouped.
  Say what you want explicitly; `start: empty` gives no bounds but yours.
* Grouping: a plugin that reads `ctx.table()` gets the table the rules in
  "Grouping" decide; one that reads `ctx.locs` always gets the ungrouped
  table, whatever the chain says (the shipped drift corrections and colour
  assignment are of this kind).  A step that read the grouped table and hands
  back a new one stops the chain with a message.
* A step that asks before running (COMET estimating hours) skips the file
  by default; the job's `preflight: proceed` runs it anyway.

**If a step needs a plugin that does not exist**, write it first --
`CLAUDE.md`, "Writing a plugin" -- give it a `version`, and put it in a
plugin folder (`config.plugin_roots`, set in Preferences).  A plugin that
measures should return its numbers as scalars in `Result.data` (nested
dictionaries are fine): that is what reaches `summary.csv`, as
`<step key>.<name>`.  Arrays up to a thousand values reach `results.json`;
larger ones and tables are left out.  If it should work on one row per
blink, read the table with `ctx.table()` rather than `ctx.locs`.
