# Working in this repository

SMAPpy (`smappy` in code) is a Python SMLM package: TIFF -> photons -> peak finding -> MLE fit ->
localization table -> analysis, with a Qt GUI over the same functions.  Read
`docs/NOTES.md` for the decisions behind the fitting pipeline and
`docs/plugin-architecture.md` for why the plugin system is shaped as it is,
and `docs/regions.md` for ROIs, clusters and what is measured per region.
`docs/plugin-reference.md` is the reference: the context, the result, the
table's columns.  This file is the practical part: what a session needs before it can write a
plugin, and the traps that cost time.  It is a summary written at one moment
and the code moves, so treat it as a starting point, not as authority -- and
see "Keeping this file true" at the end.

`src/uipsf/` is a second package beside `smappy`: uiPSF v2, the PSF learning
in PyTorch, with its own rules in `src/uipsf/CLAUDE.md` (read it before
working there), its docs in `docs/uipsf/` and its tests in
`tests/uipsf_tests/`.  Where smappy uses it, it imports it inside the
functions that need a model, so that nothing else loads torch.

`src/decode_smlm/` is a third: DECODE v0.10.2 ported to current PyTorch
(`docs/decode.md` §9, the plan and its record in `docs/decode/poc-plan.md`),
with its tests in `tests/decode_tests/` (DECODE's own, ported, and the port's
against the original's outputs in `tests/decode_tests/fixtures/`).  It is
**GPL-3.0, DECODE's licence** (`src/decode_smlm/NOTICE.md`) -- the rest is SMAPpy's own GPL-3.0-or-later,
for which commercial terms can be granted, DECODE's not -- began as
verbatim copies, and every change is a commit of its own; the extra
`smappy-smlm[decode]`, lint with `ruff check --config
src/decode_smlm/ruff.toml src/decode_smlm tests/decode_tests`.  It is imported
only where a DECODE model is used, as uipsf is (a test checks); `import
decode_smlm` itself loads no torch, so its torch-free parts (`prefit`, the
estimates of what to train on) serve the GUI.  What a training needs that is
no method's -- the prefit, the job folder, the model and progress files, the list of jobs
(`jobs.py`), a training on a workstation over ssh (`remote.py`), how long a job will take and on what
hardware (`estimate.py`, said before *Start*) -- is `src/smappy/training/`; a job folder trains with `smappy-decode train FOLDER`
(`decode_smlm/training.py`).  `src/decode_smlm/plex/` is DECODE-Plex (two channels:
biplane, colour), ported the same way and GPL-3 too, as step 5's baseline
(`docs/decode/plex-plan.md`; its tests in `tests/decode_tests/plex/`).

`src/smappy/assistant/` is the AI assistant's side: SMAPpy's tools served over
MCP (`smappy-mcp`), plain functions over a `Session` in `assistant/tools.py`,
which nothing else imports but the GUI's socket server and pane
(`gui/assistant_server.py`; `gui/assistant_pane.py`, the render toolbar's
button, the proposals and the settings; *Assistant > Start assistant*, which
starts the user's client through `assistant/launch.py`, reached by
`smappy-mcp --attach`), and they only when asked;
the design and the plan are `docs/ai-integration.md`.
What the assistant tried, the help pages read, how updates went
(`gui/updates.note`, `updates.usage_state`) and the client's transcripts
go, when a user turns it on, into the usage log (`smappy/usage_log.py`,
Preferences > Usage log), sent to an upload-only cloud link for the
developers to read; a tool call is logged in `protocol.Server.tools_call`.
The bundles are read with the `usage-logs` skill (`.claude/skills/usage-logs`),
whose `digest.py` is tested by `tests/test_usage_digest.py`.
A widefield microscope's spherical aberration -- a collar or camera series of
bead stacks, the best setting for a depth -- is the `spherical-alignment`
skill's (`.claude/skills/spherical-alignment`), whose `spherical.py` is tested
by `tests/uipsf_tests/test_spherical_skill.py`.
A tool's description is what a model reads, so a change to a plugin's
interface that a tool describes (`run_plugin`'s settings, `INSTRUCTIONS`)
updates it too.  What the menus and buttons do is the assistant's through
`gui/assistant_actions.py` (`list_actions`, `do_action`): a new menu item
or plugin window button is added there as an action, or to `LEFT_OUT` with
the reason -- `tests/test_assistant_gui.py` fails until it is.  What is inside
a window `open_window` opens -- its fields and buttons -- is
`gui/window_actions.py`'s ("PSF calibration/Detect"), or the
window is in `WINDOWS_WITHOUT_ACTIONS` with the reason --
`tests/test_window_actions.py` fails until it is.  What every tab, panel
and window shows is read and its fields set generically by `gui/gui_read.py`
(`read_gui`, `set_gui`, `focus_gui`): a control is named by its label, so a
new window needs no code there, but a control without a label reads as
"choice" or "number" -- give it one (`tests/test_gui_read.py` reads them all).
A larger task the assistant teaches is a *guide* (`smappy/guide.py`, the
window `gui/guide_panel.py`, the tools `write_guide` / `read_guide`): steps
the user makes, each opened filled in by *Do next*, its run checked, the
whole saved as a chain; a proposal is a guide's step of one (`Proposal.step`,
opened and drawn by the same `guide_panel` functions).

**Never copy other groups' GPL code into SMAPpy**, though its licence now
allows it: commercial terms can only be offered for code that is the lab's own
or permissively licensed (MIT, BSD, Apache; ported with attribution, in
`THIRD_PARTY_NOTICES.md`).  Re-implement from the paper, without reading the
code.  `src/decode_smlm/` is the one exception, kept apart for that reason;
another is Jonas's decision.

## Before you edit anything: a worktree of your own

**Work in a worktree of your own**, never in the checkout at
`/Users/ries/git/SMAPpy`: that one is Jonas's, kept on `main` and clean so he
can pull and test in a terminal while sessions run.  Never edit, commit or
stash there.  Several sessions work on this repository at once; in one working
tree their half-finished edits mixed, tests ran on each other's changes, a
dirty tree refused every pull, and one session's push published another's
commits (2026-11-19).  So, before the first edit:

    git fetch origin
    git worktree add .claude/worktrees/<name> -b claude/<name> origin/main
    cd .claude/worktrees/<name>
    python setup.py build_ext --inplace     # the C++ extensions, this tree's own: ~40 s

The app's own worktrees (a session started with one) are the same thing; a
session started inside another's folder that will edit makes its own.  A
session that only reads or runs benchmarks may run in Jonas's checkout, but
writes nothing into it.

**The tests test the tree they run in**: `tests/conftest.py` puts its `src`
first (SMAPpy is installed editable from Jonas's checkout, so a worktree's
tests imported his code before) and stops, with the command, when the tree's
extensions are missing or older than their sources in `csrc/` -- after a
rebase that moved `csrc/`, build again.  The shared files outside the tree
(`~/.cache`, the stash list) are shared: never a bare `git stash` / `pop`.

**Land the work from the worktree**, never through a local `main`, when
Jonas says **`/land`** (the `land` skill, `.claude/skills/land/SKILL.md`):
commit by name, `git fetch origin && git rebase origin/main`, the tests --
only those this tree has not passed yet: a whole passing run stamps the
tree, and `scripts/tested.py check` says what is left (nothing, the fast
tier after a rebase onto others' files, or the tier asked) --
`git push origin HEAD:main` -- or `/land pr` for a pull request.  His `/land`
is the permission to push to main, for that landing.  After the push, his
checkout follows: a fast-forward of `/Users/ries/git/SMAPpy` to the new main
when it can be done without touching his changes, and its extensions built
again if `csrc/` moved -- every Python on the machine imports SMAPpy from
there.  Then the worktree and its branch are removed.

**Propose landing, explicitly**, when a task in a worktree is finished and its
tests pass: ask "Land this on main?" in the wrap-up, with a button that
answers `/land`.  Unproposed work is forgotten work; `/land status`
(`scripts/worktrees.py`) lists every worktree and branch with commits main
lacks.  Rebase late and often: `docs/NOTES.md` and the plans under `docs/` are
where conflicts come from.

## Remind the user to release

Users get SMAPpy from PyPI, and the GUI's update check (`smappy/updates.py`)
offers only a release there -- a change on `main` reaches nobody who
installed with pip until it is released.  So, **at the end of a session
that finished major work, an important fix, or the last of many small
fixes since the last release, remind the user to make a release** --
in one line of the summary, saying what has gathered since the last tag
(`git log --oneline $(git describe --tags --abbrev=0)..origin/main`).
Do not release yourself: a tag publishes to PyPI, which cannot be taken back.

A release is: `python -m pytest tests -q -n auto --release` passing on
`origin/main` (`--slow` with every package's slow tier, changed or not; see
below), `version` in `pyproject.toml` raised (and pushed to `main`),
then an annotated tag of that commit, `git tag -a vX.Y.Z -m "smappy-smlm
X.Y.Z"` and `git push origin vX.Y.Z`; `.github/workflows/wheels.yml` builds
the wheels on every platform, tests them and publishes them to PyPI.

## Getting the checkout to run

A fresh container has **no numpy**.  There, before anything else (not in a
worktree on Jonas's Mac: an editable install would point every Python on the
machine at that worktree -- build the extensions with `setup.py` as above, and
use the environment that is there):

    pip install -e .                    # builds the C++ extensions too
    pip install -e .[test]              # pytest, pytest-timeout (a 300 s limit per test), pytest-xdist

Running the tests -- three tiers, and the run before a release:

    python -m pytest tests -q -n auto           # after each change: ~1 min, the slow tier skipped
    python -m pytest tests -q -n auto --slow    # before a PR or a push of major work: ~4.5 min on four cores
    python -m pytest tests -q -n auto --long    # by hand, when uipsf's learning changes: --slow and the studies
    python -m pytest tests -q -n auto --release # before a release: --slow with every package's slow tier

* **The packages beside smappy (uipsf, decode_smlm, and those to come) run
  their slow tier only when they changed.**  Their fast tests always run;
  under `--slow` a package's slow tests run only if one of its paths differs
  from the merge base with `origin/main` (committed, staged, unstaged or
  untracked) -- the paths are `PACKAGES` in `tests/conftest.py`: the package,
  its tests and the parts of smappy its tests lean on most.  A change to
  `tests/conftest.py` or `pyproject.toml` counts for all.  `--package NAME`
  runs one anyway, naming its tests folder on the command line does too,
  `--since REF` moves the comparison, and `--release` and `--long` run them
  all.  The run's summary ends with a line per package saying whether its
  slow tier ran.  A new package bundled here is an entry in `PACKAGES` and a
  folder `tests/<name>_tests/`, with its tests marked `slow` / `long` as
  smappy's are.

* **Run the slow tier before you open a PR, and before you call major work
  done** -- a new plugin, a change to the GUI, a tutorial, a page or what an
  algorithm computes.  It is about 130 tests marked `@pytest.mark.slow` (the
  tutorials, the pages' figures, the large numerical checks) that are two
  thirds of the suite's time, and they are where a GUI or docs change breaks.
  The summary's "skipped" count includes them, so a run without `--slow` has
  not checked them; say so if you stop short of it.  CI runs only uipsf's
  fast tier (`tests/uipsf_tests`, `.github/workflows/uipsf.yml`) on Linux,
  macOS and Windows, on a push that touches uipsf or its tests -- not on a
  change to `src/smappy/` alone, though those tests use `smappy.calibrate`.
  The rest of the suite is run by hand.
* **A PR description states the `--slow` run's result** on a line of its own
  -- "`--slow -n auto`: 1321 passed, 4 skipped" -- or says plainly that it was
  not run and why, so a reviewer can see from the PR whether it was done.
* Mark a new test `slow` when it takes more than about 4 s, and `long` when
  it takes more than about 20 s: `--long` is uipsf's learning studies (a
  benchmark against the CRLB, a pupil learned in the window, one region size
  against another), which had taken `--slow` from 3.5 to 10.5 minutes.  It
  includes `--slow`; its tests have a 1200 s limit (`LONG_TIMEOUT` in
  `conftest.py`) where every other has 300 s.  A `slow` test that grows past
  20 s is shortened or moved to `long`, not left to stretch `--slow`.
* **A test never waits for a person.**  `conftest.py` closes a modal dialog
  left open 10 s and fails its test, naming it (`modal_guard`); `plt.show()`
  returns at once (on QtAgg, which `gui/figures.py` sets, it waited for its
  window); and the 300 s limit runs on a thread, which fires inside Qt's event
  loop where a signal's never did.  A hung `--slow` run is a bug to fix there.
* `-n auto` needs pytest-xdist (the `test` extra).  `conftest.py` gives each
  worker one BLAS thread (without it four workers are barely faster than one),
  makes work stealing the default (xdist's own piles the tutorials onto one
  worker) and runs the slow tests first.
* **Memory is shared between sessions' runs.**  Under `-n auto` a run starts
  a worker per GB the machine has available, at most one per core, and every
  test waits before it starts while less than 15 % of the memory is available
  (at most 60 s, outside the test's limit), so concurrent runs back off
  together instead of swapping; the summary says when either happened.
  `SMAPPY_TEST_MIN_FREE_GB` sets the floor (0: never wait); `-n 4` asks for
  four workers whatever the memory.
* **Automatic garbage collection is off, in the tests and in the app.**  The
  collector otherwise runs in whichever thread allocates and frees every
  cycle in the process, whatever that thread holds.  PySide sends only plain
  `QWidget`s back to the main thread, not subclasses, so a widget left in a
  reference cycle is destroyed on the worker.  On a fit's reader thread that
  deadlocked a test worker, and with automatic collection switched on again
  in 2026-10, `--slow` segfaulted a worker in 9 runs of 9.  `conftest.py` collects on the main thread every 100 tests;
  the GUI's entry points install `gui/collector.collect_on_gui_thread`, a
  timer on the GUI thread.  A test that needs an object gone calls
  `gc.collect()` itself; a new entry point gets its QApplication from
  `gui.make_app()`, which installs the collector, the icon, the fields'
  style and the look (`gui/theme.py`: Fusion, light, dark or as the system,
  from Preferences > General), and one that makes a session installs its
  identity too (`gui/identity.install_identity`: its name and colour in
  every window title).
* **Which window takes the keyboard** is a real window system's matter:
  the offscreen platform moves no focus, so a test cannot see a window
  coming to the front.  `SMAPPY_DEBUG_FOCUS=1` logs every focus change and
  every raise, activate and show with SMAPpy's code that asked for it
  (`gui/focus_log.py`, into the config directory's `focus.log`): one run of
  the user's makes the culprit plain.
* **A colour is read from the palette, never fixed for a light window**:
  the windows can be dark.  A secondary grey is `widgets.note_style()`,
  which a switch of theme finds and rewrites (`theme._rebake`); a warning
  or error colour is a mid tone that reads on both, `#c06000` or `#e0453a`.
* **A `QTimer.singleShot` callable must never raise.**  PySide leaves its
  exception pending inside `processEvents`, and the next Python override Qt
  calls segfaults (6.10) or hangs.  Catch and print inside it, or connect a
  `QTimer`'s `timeout` signal instead.  Make matplotlib canvases with
  `gui/canvas.canvas_class()`, whose queued redraw survives a deleted canvas.
* **A layout item's wrapper must not outlive the item.**  A `QWidgetItem`
  Python has seen (`itemAt`, or PySide's glue in `addLayout` of a filled
  layout) stays in shiboken's map after Qt deletes it, and the next QObject
  made at that address segfaults in `retrieveMetaObject` (6.11, the workers
  lost in `--slow` runs of 2026-11).  `gui/layout_items.py` forgets them as
  PySide makes them; ask for a layout's widget with `layout_items.widget_at`,
  not `itemAt(k).widget()`, and give a Python layout (`FlowLayout`) a widget
  of its own rather than `addLayout` it.  `tests/test_layout_items.py`
  fails on a window that leaves one.

* The Qt tests need Qt's own libraries, not a display: on a bare container they
  fail with `ImportError: libEGL.so.1`.  Install them once --

      apt-get update && apt-get install -y libegl1 libgl1 libxkbcommon0
      QT_QPA_PLATFORM=offscreen python -m pytest tests -q

  -- and the whole suite runs.  Without them about 30 fail (`test_workspace`,
  `test_calibrate_qt`, `test_roi_pipeline`, parts of `test_context` and
  `test_roi_session`), which is the environment and not your change.
* `SMAPPY_TEST_CAL=/path/to/_3dcal.mat` enables the tests that want real
  calibration data; without it they skip.
* uipsf's tests (`tests/uipsf_tests/`) need torch, the extra `uipsf`:
  `pip install -e .[test,uipsf]`.  Without torch they are not collected at
  all (`collect_ignore` in `tests/conftest.py`), so the count drops by several
  hundred and nothing says so; `--gpu` adds their GPU tier, run by hand on a Mac
  and a CUDA machine.

## Writing a plugin

The framework is the same whatever the plugin does; the shipped ones differ in
shape, so read the one closest to what you are writing:

| shape | example |
| --- | --- |
| measures the selection and draws it | `statistics.py` (settings, selection, several figures in one window) |
| rewrites the table and hands it back | `assign_colors.py` (`Result.locs`, a preview; MINFLUX's `dcr` read as the two channels' photons, `DCR_PAIR`) |
| a long computation with progress | `drift_comet.py`, `drift_rcc.py` |
| measures drift from beads, a `Drift` the others' way | `drift_fiducials.py` (*Fiducials*: tracks of the bright localizations from *Link tracks*' linker, one linear fit of each bead's offset and COMET's spline in `smappy/fiducials.py`, on frames, of `smappy/beads.py`'s `fit_offsets_and_spline`, which is also in seconds; `KeepsDrift` keeps the curve; beads simulated by `smappy.simulate.simulate_beads`.  Which beads to trust is `beads.select_beads` (here and in *MBM*; a bead named by where it is, `fiducials.bead_names`, so a choice by hand survives the linker numbering beads otherwise; the bead selector through `bead_view` / `with_overrides`): each bead's noise, wander and jump against the other used beads, a caller's rule (`MadRule`), choices by hand by name never overruled; bead tracks in time with bad ones, `simulate.simulate_bead_tracks`; each bead's localizations named, `bead_id`, and a region table of the beads, `beads.bead_values`; *markers* = structures, Picasso's *Undrift from picked*: DNA origami or binding sites, every localization of a region weighted `1/(σ² + s²)` (`fiducials.marker_weights`, `beads.fit_offsets_and_spline` with a weight per axis), named never found -- from the ROI manager or an *id column* (`fiducials.column_markers`, e.g. `cluster_id` from *Find clusters*' local maxima), judged against the curve of all above `beads.LEAVE_ONE_OUT` markers) |
| loads, saves, exports | `file.py` (one loader with an advanced *format* choice, no input table -- a format is a `Reader` / `Writer` in `io/formats.py`, its columns *standard* -- all but the reader's `drop` -- or all or a list (`load(columns=)`), each narrowed as read: float32 but time, offsets and integers (`io/column_types.py`); *Load*, the launchers of File > Open -- *Open* and *Add*, `Plugin.window_buttons`, in the section's title bar as every launcher with nothing to set has them (`CollapsibleSection.put_in_title`), and with `buttons_in_title` the section unfolding to *columns*, which every way of opening reads (`import_columns`: a column dialog when a file's standard columns would not fit, `gui/columns_dialog.py`, from a reader's `catalog`) -- while the menu's Open asks replace or add; *Save localizations* (`File/Export/Localizations`), whose column list is `kind="columns"`; Abbelight's exported tables, turned and moved onto a fit of their movie (`io/abbelight.py`, which also opens its bare TIFFs with the metadata of the files beside them, for `open_stack`); Picasso's file (`io/picasso.py`): merged blinks as a linked table, `len` and `n`, each blink's last frame from the localizations (`group.last_frames`), a Picasso file's metadata list kept and smappy's entry with its steps appended, every id offered as Picasso group (`file.picasso_groups`); *Save image* (`File/Export/Image`), the one renderer of the view -- `smappy.picture`, framed by the windows' `Session.view_frames`, which the ⋯ of the render window and of the 3D window call too; *Save stack*, movies and z-stacks and along any attribute, `smappy.movie` -- and the Render tab's *player*, the same window moved live through any coordinate (`smappy.scan`, `gui/scan_player.py`), drawn by one renderer, `movie.stack_frames` on `scan.scanned`, with one output part, `file.StackOutputSettings`, which the player's *Record...* asks; Save stack's *Play* (`Plugin.window_buttons` beside *Run*, the `"player"` window) plays its settings there and the player's *Save as stack...* hands them back (`file.scan_for_stack`, `stack_settings_for_scan`; the camera frames beside stay Save stack's; Space plays whichever of it and the 3D window's ⟳ was used last, `gui/animation.py`, and Alt+wheel or Alt+drag over the picture steps or scrubs it), narrowing the windows' snapshots through `Session.scan`, never the filters, of the layers `Scan.layers` names; its *view path* moves the 3D view and its box along key views, smoothly through them, `smappy.view_path`, interpolated about the screen's centre and set through `Session.set_projection` and `set_slab`; both under the player's *more*; the 3D window's ⟳ rocks or spins the view live, `gui/view3d.Motion` on `view_path.motion_angle`, and hands the same motion to the player as a path, `motion_path` through the `"view path"` window opener; its axis from the view, `motion_axis`, or chosen in its menu) |
| simulates a scene, from presets | `simulate.py` (*Simulate*, `File/Simulate/Simulate`: `smappy.simulate.scene`, a `List[ComponentSettings]` shown as a list with a form per item; *same as* links between components; a `kind="preset"` field filling every setting through `react`, YAML in `data/simulation_presets`; it records a frame time, set by hand for a file in *File > File properties*, `Session.set_frame_time`; and the preset's key parameters at the top, `FormState.keys`; saved components in `data/simulation_components`; a split camera writes its halves' map beside the recipe, `simulate.source.write_transform`, which a two-colour fitter takes in `react` and *Fit this* hands to Gaussian 2D 2C -- or, with a dual-colour *PSF calibration*, that calibration's halves, registration and two PSFs (`simulate.camera.split_layout`) for Spline 3D 2C, the fitter's `react` filling its calibration from the recipe (`simulate.source.recipe_calibration`); a *4Pi* camera, four phase images drawn with a 4Pi model or a closed-form one written beside the recipe (`simulate.camera.fourpi_model`), the source carrying its `layout` for Spline 4Pi, which takes the model through `_FitPlugin.calibration_kind`; *molecules that bind and leave*, a component kind of its own drawn by `simulate/molecules.py` -- walkers on filaments that pause and detach, stuck, diffusing and cytosolic molecules in a 3D cell, each a dimer of two-colour dye sites, followed through the exposure for motion blur (`GroundTruth.blur_nm`, drawn by `camera._draw_many`), with the scene's `acquisition` (alternating lasers, a background per colour and varying over the field, `camera.background_map`) and `cell`, a side-by-side mirrored split (`split_arrangement`), the preset *Kinesin tracking (two colours)*; the design in `docs/simulation-redesign.md`) |
| draws every ROI as a picture, a PDF gallery or a TIFF stack | `roi_images.py` (*Save ROI images*, `File/Export/ROI images`: a `SiteAnalysisPlugin` for the titles' values; the visible layers cut to each ROI's square and file and turned to a named line before rendering, `roi_layers`; pages through matplotlib's `PdfPages`, the stack as ImageJ's with slice labels) |
| corrects MINFLUX again from its MBM beads, with a bead window | `drift_mbm.py` (*MBM drift correction*: the beads from each file's metadata, `mbm.measurements_of`; judged by `beads.select_beads` per measurement; `x = x_nc - d(t)`, replacing Imspector's correction, on a time-axis `Drift`; a bead file beside it corrected too.  Its notice's *Select beads...* opens `gui/bead_window.py`, one window for any plugin that implements `bead_view` / `with_overrides`: an opener with `replies = True` gets the plugin and a `reply` into the panel's form (`PluginPanel.take_settings`), so a choice by hand is a setting (*by hand*); with the bead file open, its beads named `bead_id` and a region table of them) |
| reads a container of several measurements and images | `io/msr.py` (Abberior `.msr`, read by *File/Load/Auto*'s *Abberior MSR* part: the OBF container `io/obf.py`, the MINFLUX archive and zarr `io/zarr_lite.py`, blosc/LZ4 `io/blosc.py`, both record layouts `io/minflux.py`; File > Open asks which parts, `gui/msr_import.py`, through a reader's `needs=("measurements",)`; a file per measurement in `Result.files`, images in `Result.image_layers`, each file's own metadata in `FileInfo.metadata`; a tracking measurement, told by its sequence's name (`minflux.is_tracking`), opens drawn as tracks (`Session._open_as_tracks_if_tracking`); every iteration on request, `final` marking the localizations (`minflux.table(every=True)`), and a sequence per thread (`minflux.sequences`) and a `channel` per localization from its thread's laser, numbered over the file's lasers, longest first (`minflux.colours`); the MBM beads' tracks as a file of their own beside a measurement, `msr.bead_table`, paired with it by `msr.mbm_partner` -- a two-colour measurement's grid per colour read as two tracks per bead (`msr._beads`, `R0@638`), one curve fitted to all by *MBM drift correction*; written, for simulations only, by `io/msr_write.py`: `simulate.minflux.motor_msr`, motors stepping in two measurements, is the MINFLUX tutorial's file) |
| finds, measures or summarises ROIs | `roi.py` (a segmenter derives from `SegmenterPlugin`, which gives it a Preview, *replace* (`replace_param()`) and a step of the ROI undo; `per_region = True`; analyse) |
| finds ROIs by one of several methods, with presets | `segment.py` (*Segment regions*: one `SegmenterPlugin`, a *method* part each -- circle template (a ring or a disc over a range of radii, `segmentation.find_circles`), beads (`segmentation.measure_beads` on `fiducials.find_beads`), from an id column (`region_column.column_regions`), positions from a file (`segmentation.read_positions`), like examples (Picasso's *pick similar*: the used ROIs, all, or those with a keyword, each measured on what it holds, `segmentation.measure_rows`; candidates of the ROI manager's shape and size moved onto the structures by a mean shift, `similar_candidates`; the examples' window, `similarity_window`, joined to *keep*); every candidate measured -- shared values and its model's own, `segmentation.VALUES` -- and judged by one *keep* condition in Filter ROIs' syntax (`segmentation.judge` on `roi_manager.order.condition`); the values kept in `origin["values"]` and shown as results columns (`core.segment_columns`); a *preset* is a YAML file in `data/segment_presets` or the config directory that fills the settings, *keep* included, through `react`; each ROI's `origin["segment"]` names its method, so *replace* removes that method's only; the array-level helpers, for a user's own `SegmenterPlugin`, in `smappy/segmentation.py`) |
| parts, a C++ backend | `fit.py` (nested settings dataclasses; four fitters, thin subclasses of `_FitPlugin`; every fitter's *channels* part, `ChannelsSettings`: the chip read whole or, on request, as a split camera's two channels each fitted on its own (`multichannel.SplitEngine`, which camera channel in `camera_channel` -- `channel` is the dye's colour), the arrangement the microscope's (one line, `calibrate.dual.arrangement_line`) or chosen by hand, never detected, cut in one place, `calibrate.dual.chip_channels` -- the same fields wherever a split chip is asked about (`dual.ArrangementSettings`: *Calibrate transform*, the PSF window's dual samples), apart from how a registration is measured (`RegisterSettings`); Spline 4Pi's is its four rectangles, `channels.FourPiChannelsSettings`, which the 4Pi bead scan reads too (`channels.fourpi_layout`); the map between channels is the model's *registration* (`model.registration`), never a part of its own; positions always on the camera chip; the *fit region* drawn on the Preview's frame: a figure panel that takes shapes is `Plot.edit`, a `ShapeEdit`, and the figure window adds the region editor, `gui/region_editor.py` -- two one-shot buttons, every shape live, a right-click menu -- the shapes (rectangle, axis-aligned ellipse, polygon), the test and the copies onto a split chip's other channel one module's, `smappy/drawn_region.py`, a pixel mask cut as the frames are (`channel_masks`), which the PSF calibration's *fit region* on its Stacks page shares (`psf_run.with_region`, each method's spot finder asking `drawn_region.keep`); the Preview's panels side by side, below each other or a grid as the window is shaped, `smappy/figure_layout.py`, `Plot.relayout`; every fit keeping the calibration it used inside its localization file -- knots, pupil model, registration, `io/embedded.py`, the group `/calibration` read by the calibration loaders, so a fitted file is the calibration of the next data set; where the spline fitters' PSF model comes from, one selector *PSF model* -- *auto*, *file*, *microscope*, *in situ* (with *start from* and *learn*, which exist only there) -- in `calibrate/psf_source.py`, `PSFSource` mixed into each *model* part, resolved by `_FitPlugin.psf_start` / `with_calibration`, Spline 4Pi offering fewer of the choices, Spline 3D 2C's *microscope* a PSF per arm with the map from the movie (`microscope_psf.dual_record`); *auto* is `smappy/calibration_list.py`, its matches offered in a path field's menu through `FormState.choices`; Spline 3D's *focus*, the calibration's pupil model drawn for the focus in the sample, z the height above the coverslip, the focus from the *coverslip edge* (the lowest localizations) before the fit, *typed* or the *beads' focus*, and in situ's *learn* -- focus and blur (every aberration held; the PSF window's in situ *learn*, `insitu_run.InSituModelSettings`, the same words), phase, phase and apodisation -- refining it in situ, the phase up to the form's *Zernike order* (`learn_order`, auto 6, never the start model's own), a pupil kept only where it explains the molecules held out better than the focus alone and moves the focus less than `depth.DEPTH_GUARD_NM` from it, `depth.insitu_focus`, `judged`, `insitu_run.heldout_deviance`, found once per file and settings and drawn by Preview, `calibrate/depth.py` (`focus_mode`; docs/psf-model-parts-plan.md); the sample's refractive index there and in the PSF calibration a choice with presets -- water, blinking buffer, index matched, typed -- `calibrate/medium.py`, recorded with the spline as `sample_index` and a notice when drawn at another; everywhere else a spline is taken -- *Train DECODE* (edge, typed, and *learn*, before the prefit; the job's `calibration.h5` the drawn spline), *Simulate* (typed) and Spline 3D 2C (the edge from the brighter channel or typed, and *in situ*: both channels learnt from the movie's molecules found in each half and paired through the map, `calibrate/insitu_dual.py`, judged and kept as Spline 3D's, `depth.insitu_dual`, *learn* and *learn registration* in the model part, a share of the light per molecule when *link photons* is off -- uipsf's `Channel(share_per_emitter=True)` -- learnt at Run only, a Preview taking what a Run kept, as in Spline 3D, `fit._LearnsAtRun`) -- the same choices are a part of their own, `depth.SampleSettings`, shown by `depth.sample_state` for a calibration with a model and resolved by `depth.for_sample`; with no bead calibration, the microscope's kept pupil (*PSF model* = `microscope`) -- or, keeping none, its optics in theory (`microscope_psf.theory_pupil`: the entry's NA, astigmatism and γ), a start for *learn* -- drawn into a spline file by `calibrate/microscope_psf.py` from uiPSF's `export.from_description`, which `depth.model_of` draws at depth like a model file; a calibration learnt with *field dependence* holds a spline per node of a grid over the chip, blended per spot by the four around it, `smappy/field_splines.py`, `fit_cspline_field` -- in Spline 3D 2C a grid per channel over that channel's own chip, `fit_cspline_field_global`, each channel's chip position from `MultiChannelEngine.flush` -- its learning uipsf's `model/field.py`) |
| fits several channels of one frame as one emitter, 4Pi | `fit_4pi.py` (*Spline 4Pi*: the channel layer -- `channels.ChannelSource` after the loader, through the `_FitPlugin.open_source` and `view_camera` hooks, so everything after it sees (n, C, h, w), and positions are put back on the camera chip where channel 0 saw them (`ChannelLayout.on_frame`, the ROI's corner added), as a whole-chip fit's are, and so are the raw frames kept (`RawFrameKeeper.image`) and the fit region (frame pixels, `ChannelRegionFinder`) -- the two-colour fitters, Spline 3D 2C and Gaussian 2D 2C, run on the same layer: their registration's channels, rectangles on the chip kept in its geometry (`calibrate.dual.geometry_layout`), read as a two-channel layout (`calibrate.dual.ChannelTransform.layout`, the secondary spline flipped exactly along a mirror, `mirrored_spline`), channels of different sizes, a camera ROI cutting into them (`ChannelLayout.origins`), each channel searched with its own cutoff and the peaks paired (`MultiChannelEngine(detection="pairs")`, `multichannel.paired_candidates`); the geometry (chip rectangles, mirrors) from the microscope database, `Microscope.channel_layout`, or typed, and on *auto* without either the model's own, its bead scans' (`fit_4pi.model_geometry`); the registration (maps between channel images) from the model, beads or a file -- `channels.ChannelLayout`; the molecules found on the channels' sum, each fitted in all of them by `multichannel.MultiChannelEngine` with `psf.Global4PiPSF`; the model learnt from the movie first on request (*PSF model* on *in situ*, `FourPiFit.with_focus` and `fit_4pi.learn_insitu` over `calibrate/fourpi_insitu.py`: a fit of the first frames, the window's 4Pi in situ, kept only where `warnings_of` finds nothing, kept in the configuration directory's `fourpi_insitu`); 4Pi data read by `io/dcimg.py` (live too: the frames counted by their footers, `DcimgSource.watch`, through `_FitPlugin.watch_blocks`), `io/quadrants.py` (quadrant `.mat` series, side by side) and `io/fourpi_capture.py` (the Vienna 4Pi's own software: an OME-TIFF per recording and a `metadata.json` giving the series, per-frame planes, the quadrants as recorded (`recorded_layout`, after the microscope's entry, `channels.fourpi_layout`), and tags for the camera and microscope databases -- what they mean is the entry's (*4Pi Vienna*: the arms, each deformable mirror a device read as *modes*, `microscope_db.modes_of`, the filter of the recording's own laser) -- and whether both arms were open: one shut is a single-channel bead stack, `io.tiff.holds_phase_images`) through `open_stack`; how the microscope was set is kept with every saved calibration (`psf_run.keep_conditions`) and compared in one place, `microscope_db.device_differences`; the maps come with the model, `FourPiCalibration.maps`, or from beads summed over the stack, `channels.register_channels`; the channels' drift from fits with x and y free per channel, `multichannel.measure_channel_drift`; *after the fit*'s *4Pi z*, `Plugin.phase`; the phase grouped as an angle, `group.COMBINE_MODES` "circular"; the Preview's *molecule* figure, `fit_4pi.brightest_molecule`, and each channel's photons in its box, `roi_photons_ch<c>`, for *4Pi z*'s split against the phase, `fourpi.channel_shares`) |
| localizes with a trained network, no peak finding or fit | `fit_decode.py` (*DECODE*: a `_FitPlugin` without detection, region, channels or fit parts -- its own settings dataclass with the shared ones by name; the engine `smappy/window_engine.py`'s `WindowEngine`, blocks of frames joined by keeping the last ``2 window`` as the next block's context and an `end` that `pipeline.drive` calls at the source's end; the network behind `smappy.training.predictors.load` -- DECODE's port, SMAPpy's own network (`smappy.netfit`, *DECODE, optimised*; on a field-dependent calibration drawn with each spot's blended node splines and told where each pixel is on the chip by u, v maps made from the camera ROI, `netfit/field.py`, `docs/decode/fd-plan.md`) or a published DECODE-Plex model exported (`decode_smlm/plex/fitter.py`, `smappy-decode export-plex`), by the model file's `method`; a 4Pi model (`training.predictors.fourpi`, a *4Pi* part) its frames cut by Spline 4Pi's layout and maps (`fit_4pi.layout_of`, `netfit/fourpi.py`'s `FourPiPredictor`), the phase out and *4Pi z* after the fit, trained by the training window's 4Pi job (Spline 4Pi prefit, `netfit.fourpi.prefit`; docs/4pi.md §30); the plan for netfit and two channels in the fitter and the training window is `docs/decode/gui-plan.md`; a two-channel model's frames cut into its channels by `netfit/fit_two.py`'s `TwoChannelPredictor` through its calibration's registration -- the part `two_channels`, not `channels`, which `_FitPlugin` reads as the spline fitters' split -- moved since the beads by the *move* of the two-channel fitters' *channel registration* part (`plugins/fit.py`'s `ChannelTransformSettings` / `SplineTransformSettings`, the move's fields `ChannelMoveSettings`, `move_of`; Gaussian 2D 2C's map from this movie or a file, Spline 3D 2C's the calibration's, this movie's (Gaussian 2D 2C's measurement with each half's spline, `_ChannelSplines`, the move still on top) or a file; `smappy/channel_move.py`: typed, or measured by Spline 3D 2C with x and y free per channel, constant or over time, cached beside the movie; `_TwoChannelFit.channel_move`) -- shipped 2D Gaussian models (`SHIPPED_KIND` "gaussian", `shipped_models`) in *trained model*'s menu, downloaded at the run, never by the form; whether a model suits the data -- photons, background, a Gaussian model's widths in pixels against its training's -- after the fit, kept with the table for the form's notice, and in the Preview, with a better shipped model or a training's ranges, `training/suited.py` through `fit_decode.model_verdict`; imported only in `model`, so `describe` reads the `.safetensors` header with numpy (`model_problems`: the calibration's sha256; the mirror from `calibration_em_on` and the data's EM, `_mirrored`); its record through the `_FitPlugin.provenance` hook; the network on a training host, *run on*, by `smappy/decode_remote.py`'s `RemotePredictor` talking to `smappy-decode serve` (`decode_smlm/serve.py`) over ssh, the frames read and converted here; an original DECODE model exported by `predict.export_original`; a model trained for the data in the *Train DECODE* window, `gui/train_window.py`, which the fitter's *model* part opens with its settings (*Train a model...*, a button at a part's foot opening a window, `Plugin.part_windows` -- a chain's its steps', under the step's key (`fit.model`), below the key parameters when the chain asks that part there (`SettingsForm.keys_foot`), and a window that answers with fields (`sets_values`, *Use this model* through `ControlWindow.use_decode_model`) sets them in the asking step; *Training hosts...* opens Preferences on that page) -- the work in its module-level functions, the training always a process of its own, `python -m decode_smlm.cli train` here (an optimised model's job -- `netfit-v1`, *model* under the Prepare form's *more* -- handed by its method to `smappy/netfit/job.py`'s `train_folder`, the same folder, lock, STOP file and progress; a two-channel calibration's job prefitted by Spline 3D 2C, `netfit/prefit_two.py` -- the kind, each channel's background, the brighter half, the dyes -- its channels `job.two_channel_settings`), the jobs listed in `smappy/training/jobs.py` with the training hosts of Preferences (`preferences.HostsPage`), a job on one sent, started, followed and fetched over ssh by `smappy/training/remote.py`, and the jobs in a host's folder this list lacks found in the background and added by a double-click, `remote.others` and `adopt`; a training finishing once it no longer improves, `training.progress.converged`; its test set's error over each molecule's bound alone, with its neighbours and with the frames read, `training.joint_crlb` through `decode_smlm.training.test_crlbs`; without beads, Gaussians over the data's widths, the window's *PSF* *Gaussian*: `calibrate/gaussian_psf.py` writes them as a spline whose z axis is the width, so both networks train on it unchanged -- two channels as two Gaussian splines on one width axis with Gaussian 2D 2C's registration, `dual_calibration`, prefitted by `netfit/prefit_two.prefit_two_gaussian` -- and the fitter writes `sigma_nm` where z was, `WindowEngine` through `as_widths` on the model file's `psf`) |
| fits moving spots -- walkers in dense, dim widefield movies -- and hands back tracks as regions | `fit_tracks.py` (*Fit moving spots*, `Localize/Track fit`: a `_FitPlugin` with the standard parts by name and five of its own, not an option of the standard fitters; one colour on the whole chip or two on *two channels*, which only add the beads, the overlay and the colour columns; its engine `smappy/track_fit.py`'s `TrackEngine` holds the whole movie (`push` buffers, `end` works, no live fit) and per half, in its own frames, runs `fit_half` -- each half's own frames from brightness, the half that stands out most deciding (`dynamic_layer.own_frames`), the static layer a running median sampled every 5th frame, the pedestal a smooth map of its level (`dynamic_layer.layers`, `pedestal_map`), the motion filter's long window on the dynamic layer computed once so a Preview re-thresholds without it (`motion_filter.walker_score`, `path_points`), one filtering with two cutoffs (`TieredFinder`), `SplitEngine`'s per-half `LocalizationEngine` fitting the dynamic layer handed back as counts, dim fits near a path kept (`motion_filter.admit`); after the fit the halves overlaid by *beads* (*Overlay channels*' `registration_for` / `overlay_table`), *after the fit*'s steps, each colour linked in its own frames (`link_colours`, `TrackEngine.own_index`) and the tracks a region table of `track_id` with the walking test (`traces.walking`, `line_velocity`), `Result.id_regions`; the static layer's spots fitted where the median is exact, rows of `layer` 1 linked apart, a moving fit near one dropped (`track_fit.duplicate_rows`), every fit `lit` or not (`track_fit.lit_mask`), and the own frames and lit areas kept in the table's metadata, `track_fit.RECORD`; why each step, `benchmarks/kinesin_sim/RESULTS.md` and `docs/track-fit-plan.md`) |
| localizes and links moving molecules with a network trained on moving molecules | `fit_tracks_net.py` (*Fit moving spots (network)*, `Localize/Track fit network`, a `FitTracks` subclass with the network in place of detection and fit: per half in its own frames through netfit with track outputs (`smappy/track_net.py`'s `NetTrackEngine`; `netfit.predict.Predictor` hands each detection's cues, `off_dx_px` / `off_dy_px` and their sigmas to the frame before, `p_still` / `p_walk` / `p_diff`), the beads' overlay moving the offsets with the positions (`track_net.moved_with_offsets`), each colour linked by its motion states -- each track's still, walking and diffusing predictions, one assignment per own frame, run forwards and backwards and the links both make kept (`tracking/states.py`, `link_states_both`; the older two layers by the offsets alone a *linker* choice, `tracking/offsets.py`; the arms tried, `docs/tracking-network-plan.md` §9) -- and cut at jumps (not between diffusing localizations) and walking turns (`track_net.link_table`, `track_net.link_options`, `tracking/cut.py`); a model trained by the training window's *molecules move* (`gui/train_window.MotionPrepare`, `netfit.job.from_physical`) -- on a split camera a job per half (`run_prefit_halves`, `write_jobs`, *estimates of*), each prefitted on its half's own frames (`own_frame_readers`) and on the moving layer, the photons and widths from the fits near the median width and the background from the static layer under them (`dynamic_reader`, `core_widths`, `under_fits`); a model of the tracks pilot with outputs since pruned (presence, lag 2, anchor: `netfit.network.PRUNED_TRACK`) refused; the chain *Kinesin tracking (network)*; models shipped without the wheel, `shipped: NAME` in a model field, listed with their sha256 in `data/shipped_models.json` and downloaded once from a u:cloud share (read-only link; `models/<kind>/`) or a mirror by `smappy/shipped_models.py`, published by `scripts/publish_model.py` with the owner's login (the training host's paths cut from the copy's record, `without_paths`); the model on *auto* by default -- each half the shipped tracking tier (dim, mid, bright) its own frames call for, the lowest whose bottom edges lie under the half's background and spots, `track_net.half_levels` / `choose_tier` through `fit_tracks_net.TierChooser`, resolved by `NetTrackEngine` on the half's own frames and said in the run's text and `network_tracks_models`; why each step, `docs/tracking-network-plan.md`) |
| sorts tracks into classes, pairs two colours' tracks into molecules, counts per lit area | `classify_tracks.py` (*Classify tracks*, `Analysis/Tracking/`, after *Fit moving spots*: each track's precision from its own second differences, never the fit's alone (`track_classes.track_sigma`), cut by `tracking.processive.segment_tracks` and labelled walker / stopped / diffusing / unclear / short, a static-layer track stuck (`track_classes.classify`); a tracking network's mean ``p_walk`` gating the walkers and promoting tracks (*network state*, `ClassOptions.state_gate` / `state_promote`); `track_class` a code, the names in `metadata["track_classes"]`; two colours paired by `dual_colour.link_traces` and judged by `co_movement` (`track_classes.pair_tracks`), `pair_id` on the localizations and a region table of it, dual = co-moving, and the same with colour 2 shifted for chance (`chance_pairs`); densities per the drawn ROI or the fit's lit area, own frames from the fit's record or `kymograph.own_frames`) |
| measures clathrin-coated structures in every frame of their life and around it, and classifies them | `fit_cme.py` (*CME events*, `Localize/`: a `_FitPlugin` like *Fit moving spots*, one colour on the whole chip, its engine `CMEEngine` holding the movie; the standard detection and free-width fit, then `smappy/cme.py`'s `measure` -- linked, one row per track and frame with `frames around` before and after it (`measured`: detected, gap, before, after, extended), every row's amplitude fitted jointly with its neighbours at a fixed width (`joint_fit`, its groups solved in C++ over the threads, `csrc/cme.cpp`, numpy where that is not built; the significance `p_spot` from the reduced-chi-square-scaled error), pieces of one structure joined (`joins`, `duplicates`) and tracks extended into significant frames in passes that refit only what changed (`refit`), split at gaps at background, the structures' brightness over the movie measured and divided out only on request (`gain_curve`; a rise with the far-red dose is the pits', stalled); cmeAnalysis (Aguet 2013) re-implemented, GPL code not read into it; simulated by `simulate.cme.simulate_cme`) and `cme_analysis.py` (*CME analysis*, `Analysis/Tracking/`: categories, pits / abortive by the early maxima's threshold, visitors, lifetimes weighted for the movie's length, initiation density over the fit's cell area, cohorts; `cme_class` / `cme_category`, a region table of `track_id`, a row per movie in `Result.data`, kind "cme summary", pooled by `pool_batch`); the chain *CME lifetimes*, the tab set `workspaces/CME.gui.yaml`; the plan `docs/cme-plan.md`) |
| calibrates the camera and enters it in the camera database | `camera_noise.py` (*Camera noise calibration*: an sCMOS's offset and read noise per pixel from dark frames, `smappy/scmos.py` -- moments over blocks, `NoiseMap` with the chip region it covers, cut to a file's camera ROI or refused, `NoiseMap.crop`; entered as the readout mode's `noise_map`, `camera_db.with_noise_map`; read by a fit with *per-pixel noise* on, `FitSettings.per_pixel_noise`, the variance added pixel by pixel inside the fitter, `lm.hpp`'s and `global.hpp`'s `PerPixel`; through the channel layer cut and mirrored as the frames are, `scmos.for_layout`, `MultiChannelEngine.frame_shape`; sCMOS cameras simulated by `simulate.scmos_maps`, `scmos_frames`, `dark_frames`) |
| measures the camera's pixel, angle and mirror from beads the stage moved, and enters it for the microscope's state | `pixel_size.py` (*Pixel size calibration*, `Localize/`: one stack, the stage's position in each frame's tags (`frametags`, `XPositionUm`); the beads associated over all frames before the pixel is known -- a vote per pair of frames, the network of offsets solved by least squares, the groups left apart joined where the frames placed so far put them, every bead in every frame that saw it -- then the offsets against the stage, `o = M s + c` with a backlash term per reversing axis, jackknife errors, in `smappy/pixel_size.py`; simulated by `simulate.simulate_stage_scan`; the pixel entered for the state of the device it follows, `microscope_db.with_pixel`, at once (*enter*) or shown unsaved in the microscope manager by its notice's `"pixel size entry"` window) |
| turns a 4Pi fit's interference phase into z | `fourpi_z.py` (*4Pi z*, `Analysis/After fit/`: the cavity's phase measured from the localizations as a smooth curve in time and a polynomial map over the field, with the envelope's bias along z, smoothness and order chosen on held-out squares of the field -- `smappy/fourpi_phase.py`'s `fit_phase`, §37 -- each phase put on the fringe its envelope z makes most probable with that probability a column, `fringe_probability`, beside `phase_corrected_rad` and `fringe`, and the period refined on request -- array functions in `smappy/fourpi.py`, which also holds the IAB model, `FourPiCalibration`, its simulation, readers of uiPSF v1's and SMAP's 4Pi models and a model built from a bead scan, per channel where the beads' phases determine it, `iab_from_beads`; the fit is `psf.Global4PiPSF` on `csrc`'s `CSpline4Pi`; plan and findings in `docs/4pi.md`; the drift after it, COMET / RCC on the phase z from the sure fringes (*sure fringe*, `drift.sure_fringes`) with z on knots of its own (`drift.z_knot_frames`), `z_env_nm` moved with `z_nm` by `Drift.apply`, tested on `simulate.simulate_fourpi_drift`, §31) |
| puts a split camera's two halves on top of each other, one dye in each | `overlay_channels.py` (*Overlay channels*, `Analysis/After fit/`, and the *overlay channels* step of every fitter's *after the fit*, before drift: a fit on *two channels* moved by a registration from a `_2ct.h5`, a bead table or bead movies it fits with Gaussian 2D in the fitter's arrangement and camera (`overlay_channels.with_fitter`), registered by `registration.register_table` and kept beside the beads with the files and settings it came from, `channel_overlay.cached_transform`; the bead map used as it is -- a correction from the sample's crosstalk pairs was tried and removed, a shift left between the dyes is *Register layers*' on the overlaid channels; `channel` written from `camera_channel`) |
| measures how far a split camera's bead map is off in the sample, from the raw frames | `raw_offset.py` (*Raw channel offset*, `Localize/`: each molecule's crosstalk into the other half, too dim to detect, summed from the raw frames where the map puts its partner, less the patch `lag` frames later, on a grid four times finer than a pixel with each bin at its pixels' mean offset (`smappy/raw_offset.py`, `PatchSum`); per direction and per region, a shift or affine correction kept as a named transformation for *Transform* and, on request, folded into a `<map>_raw_2ct.h5`; the movie found from `metadata["source"]` or near the table, `find_raw`; the map from *Overlay channels*' record, which names its `_2ct.h5`) |
| subtracts the bias of a fit with one spline over a field-dependent PSF | `field_correction.py` (*Field correction*, `Analysis/After fit/`, first of *after the fit*'s steps, shown only where the fit's calibration has `field/`: noise-free spots drawn with the node splines -- at the fit's depth, `calibrate.depth.at_depth` from the table's `calibration` record or DECODE's model -- at the table's median brightness, fitted with the centre spline, the bias a polynomial in chip x, y times Legendre in fitted z, clamped outside, never extrapolated, in `smappy/field_correction.py`; ticked in Spline 3D the fit uses the centre spline, `SplineFit._corrected_afterwards`; a fitter says it can through `_FitPlugin.field_dependent`; the study, `docs/uipsf/field-dependence.md` §11) |
| takes a network's pixelation out of the picture, and puts it back | `pixel_equalisation.py` (*Pixel equalisation*, `Analysis/After fit/`: each localization moved within its camera pixel so that, among alike ones, the places are even -- the density's Fourier coefficients smooth in signed z and the uncertainty's rank, only the harmonics above counting noise kept, in `smappy/pixel_equalise.py`'s `fit_smooth`, per file, channel and `camera_channel`; the first step of DECODE's *after the fit*, off by default; the moves kept as `x_pixel_shift_nm` / `y_pixel_shift_nm`, so a second click reverts, the Run button saying which through `FormState.run_label`; refused on a drift-corrected table; cosmetic, the study in `benchmarks/decode/pixelation/estimators.py`) |
| turns a fit's widths into z, from a calibration | `astigmatic_z.py` (*Astigmatic z*, `Analysis/After fit/`, beside *Assign colours*: z and `z_err_nm` from the elliptical Gaussian's `sigma_x_nm` / `sigma_y_nm` and their errors, least squares on both started by the `sx^2 - sy^2` lookup, in `smappy/astigmatic_z.py`; the calibration a file from the PSF calibration window's *elliptical Gaussian* method, `calibrate/elliptical.py`, or typed curves; *Fit this* on astigmatic frames opens Gaussian 2D with *elliptical* ticked and its *after the fit* set to it) |
| runs fixed steps over every finished fit, and from a button on the table | `after_fit.py` (*After the fit*: pixel equalisation (a network's fit only, `_FitPlugin.network`), field correction, astigmatic z, drift none / RCC / COMET, colours, then a saved chain, in that order -- each the shipped plugin with its settings, a part of every fitter (`fit._Finishing`, `finish`) run before the file is saved -- the streamed raw fit rewritten as the finished table, one file, each step's `keep` (the drift curve, which `transform.kept_drift` finds) in it under the fitter's path, `Finished.kept`; a batch whose chain fits saves its table into that same file, no `_proc.h5`; a step shown only where the fitter's table can take it and its settings only while it is on, `after_fit.shown` through `FormState.shown`; one the table cannot take passed over, `applicable`; the fitter's button inside the part, *Run these now*, is `Plugin.part_runs`, the plugin at a path run on the session with that part's settings and applied under its own name) |
| renames or removes columns, or collapses the table to one row per id | `edit_columns.py` (*Edit attributes*, also on a right-click of an attribute in the Render tab, `gui/attribute_menu.py`, which runs it on the session: what a column name is tied to and what follows a rename -- recipes, kept bounds, the layers' bounds and colour through `Result.renamed_columns`; the columns not to touch, `table_edit.STRUCTURAL`); `collapse.py` (*Collapse by id*: `group.combine` keyed by any id column per file and channel, `n_in_group` handed back as `n_merged`); the work in `smappy/table_edit.py`, which *Save smappy HDF5*'s *columns* uses too |
| adds a derived column, no output | `math_parser.py` (an expression, kept with the table as a recipe; *on* a region source, an expression over what was measured per region -- evaluations by alias, `npc_corners.n_corners` -- kept as a recipe of the source's `maths` region table and computed again when its inputs are measured again, `smappy/region_maths.py`, optionally onto the localizations) |
| removes or flags localizations | `remove_locs.py` (a region -- the drawn ROI, the ROIs, an image above a threshold (`smappy/masks.py`) -- a new table or a filtered flag; `mark_region.py` writes the same regions as an attribute, `in_mask`, merged by its mean, for a filter or *Region statistics*; a region in time, *binding-event edges* -- Steen 2024's cores, Picasso's `select_binding_event_cores` -- in `group.event_cores`, its hidden flag merging by "any") |
| makes the open files one acquisition | `combine_files.py` (*Combine files*: frames and time continued, ids kept apart -- as they already are once files share a table, `file_ids.keep_apart` in `Session.add_file`, the file's own numbers in `tid_file` (`<name>_file`), read back by `file_ids.own_ids`; the table's `metadata["files"]` is the new file list, which `Session._follow_files` takes when a table change changes how many files there are.  Anything else that works along time works per file -- files share frame numbers: `drift_result.per_file`, `locs.frames_apart`) |
| makes an ROI that is not a shape | `segment.py`'s *from an id column*, *its id alone* (an ROI of one track: `ROI.ids` with `spatial` off, drawn as its line; any ROI's ranges on any attribute, `ROI.ranges` (frame and `z_nm` by default, the attributes offered `ROIProject.range_columns`; a time or an id drawn as bars, a measured quantity as dots, `range_kind`), set in the ROI manager's *annotate*, `gui/roi_ranges.py`; membership in `ROIProject.members`, never `rows_in` alone; one track picked by a click in the ROI manager with the Regions tab's *shape* set to *track*, `ROIProject.track_at`) |
| fits a model to what is in a ROI | `line_profile.py` (unbinned likelihood, models compared by AIC; one fit per layer, `follow_roi` and `per_region`: in an ROI the line is one of its named lines, `region_line`); `circle_fit.py` (the NPC segmenter's `fit_circle` with errors) |
| moves the ROIs onto what was measured in them | `roi_centre.py` (*Centre ROIs*: `ROIProject.move_roi` in one ROI undo step); `roi_results.py` (*Write results* to the ROIs, `region_column.WriteResults`, which also writes onto the localizations; the two old plugins' paths read as it through `plugins.MOVED`: a measured column written onto the ROIs as their angle, frame or z range, a named line, a keyword or the centre, one ROI undo step; `ROI.set_by` says who set which property (`angle`, `frames`, `z`, `line:<name>`, `keyword:<list>`, `centre`), so what was set by hand is left alone; a segmenter orients what it finds through its sites' `angle`, `ROIProject.add_site`; *Apply proposals to ROIs*, at `Analysis/Regions/Accept proposals`: what a per-region step proposed (`Result.proposals`, the Regions tab's *Apply* likewise, `roi_results.apply_proposals`); all of these act on the ROI manager's selected ROIs, `ROIProject.chosen` (all when none is)) |
| counts in time: blinks, dark times, bursts | `blinking.py` (one region on one time line, the view linked into molecules per file; seconds from the file's frame time, `metadata.file_frame_time`) |
| measures one site's time trace: binding events, qPAINT, curation | `binding_kinetics.py` (*Binding kinetics*, in `Analysis/DNA-PAINT/` with *qPAINT*, *Molecular mapping*, *SPINNA* and the *Workflow* chain -- the DNA-PAINT-specific plugins in one group, the general tools with a DNA-PAINT option (*Find clusters*' local maxima, *Fiducials*' structures, *Remove Localizations*' event edges) left where they are: every localization of a region linked in time alone into binding events, `blinking.bursts` on its blinks; the dark time by a likelihood censored at the acquisition's ends, the qPAINT index and sites from an *influx*, Picasso's frame analysis as values for *Filter ROIs*; array functions in `smappy/binding_kinetics.py`; the trace kept with an ROI's row, `keep` / `restore`; *DNA-PAINT/qPAINT* calibrates the influx on an ROI keyword, a `SiteAnalysisPlugin` reading the regions' arrays through `Curves.regions`; DNA-PAINT simulated by `simulate.simulate_binding_sites`) |
| reads the session and reports | `history.py` (the log, with an optional export; or the methods and papers, `smappy/methods.py`, which *File properties*' Methods page shows too: the log replayed without what was undone, a file's own past nested in the *load* line that added it, the measurements from `Session.analyses`) |
| maps each layer against an image, as a column, an image layer and a TIFF | `image_quality.py` (*Image quality*, `Analysis/Measure/`: SQUIRREL's error map against a widefield image, `smappy/squirrel.py` -- the localizations counted finer than the reference's pixels, blurred and summed back into them, never the reference interpolated; the local FRC map, `frc.local_frc`, moved here from Localization Precision; one map per visible layer, a row two layers show keeping the first's value; QnR across layers; an image saved as a 32-bit TIFF ImageJ and File > Open read back in place, `images.save_tiff`, which *Save image layer* (`File/Export/Image layer`) writes too) |
| registers two-colour MINFLUX and joins each colour's traces into molecules | `dual_colour.py` (*MINFLUX dual colour*, `Analysis/MINFLUX/`: the colour is the laser, `channel`, else `thi` (`dual_colour.colour_column`); the offset from a bead measurement open beside the tracking -- the last before it and the first after, by acquisition date, interpolated, or one read merged with it told by its long traces (`_bead_like`) -- or fitted over the molecules as registration plus a lead along the motion (`dual_colour.fit_track_offset`), plus the colours' drift from MBM beads recorded in both colours, a free offset per bead (`mbm_colour_drift` on `beads.select_beads`); colour 1 moved, the shift recorded in the table's metadata so a rerun starts from the positions as read; traces joined by time and place, the share of matches within a distance, several of one colour one after another (`link_traces`), as `pair_id` with a region table; what is left of the offset after it, across the field and over time, robust plane and line fits reported, never applied (`offset_trends`); the arrays in `smappy/dual_colour.py`, the bead measurement's pairing in `smappy/pairing.py`; the chain `minflux_kinesin.chain.yaml` runs it between the quality cuts and *Segment regions*' *MINFLUX kinesin* preset and *Find steps* on the ROIs' molecules, `in_rois`) |
| sets filter bounds found in the data | `quality_filter.py` (*Quality filter*, `Analysis/MINFLUX/`: cfr below its median + k robust sigmas, efo below the valley before the two-molecule peak, in `smappy/quality.py`; handed back as `Result.bounds`, measured without the layer's own bounds on those columns; where cfr is measured once a trace -- a range drops NaN -- the cut per trace instead: `trace_cfr`, each trace's NaN-skipping mean, written onto its localizations and bounded) |
| shows what a MINFLUX sequence told the instrument, files side by side | `sequence_table.py` (*Sequence table*, `Analysis/MINFLUX/`: each open measurement's (and thread's) sequence from its file's metadata, an iteration a line, and the parameters that differ between them, the estimator's internals left out) |
| reports how a MINFLUX sequence ran, from every iteration | `sequence_qc.py` (*Sequence QC*, `Analysis/MINFLUX/`: abberior's ParaFlux plots -- the attempts passed and lost per iteration and why (`sta`), background, catching offsets, localizations and photons per burst, time per iteration -- on a table read with *every iteration* (`minflux.table(every=True)`); every row of the files the layer shows, whatever its filter (`shown_files`); the maths in `smappy/minflux_qc.py`, a region table of `tid`; attempts simulated with a known truth by `simulate.simulate_attempts`) |
| sets up layers and filters from settings | `chain_layers.py` (bounds as rows per layer, `Result.layers`) |
| scores a fit against a simulation | `ground_truth.py` (the truth redrawn from the recipe, matched per frame) |
| draws what the microscope recorded per frame | `time_course.py` (*Time Course*: the fit's `metadata["frame_tags"]` as `tag: <name>` series at every frame, never in windows, against frames or seconds; it absorbed *Plot image tags*, whose old path `plugins.MOVED` maps with a function, `time_course.image_tags_values`; the drawing and summary helpers stay in `image_tags.py`, a module with no plugin, for the fit's live piezo figure, `OutputSettings.show_tags`) |
| finds a structure by its shape and judges it, then counts it | `npc.py` (the pores found by *Segment regions*' circle template with the *NPC* preset, a per-site count, and a model of whole pores in `smappy/npc.py` fitted to the site table) |
| summarises what evaluators measured | `roi.py`'s `SiteAnalysisPlugin` (an evaluator to read, a *results from* field, a preflight that asks which when there are several; under `Analysis/Regions/Summarize`, qPAINT's under `Analysis/DNA-PAINT`; `roi.py` registers no plugin itself, its bases named in `__plugin_bases__` for discovery) |
| histograms an attribute, or what was measured per region | `histogram.py` (*Histogram*, `Analysis/Measure/`: a *source* choice -- the localizations per layer, or region results through `SiteAnalysisPlugin` (*results from*), every measure a panel when *attribute* is empty, a bar set per group of regions instead of per layer; the old *Summarize/Histograms* read through `plugins.MOVED`, whose second element may be a rename map) |
| writes what differs between the open files onto their localizations | `file_conditions.py` (*File conditions*, `Analysis/Process/`: conditions from the file names by a regex with named groups, or typed per file; numbers as numeric attributes, words as codes with the words in `metadata["conditions"]`; *Compare groups* groups by them) |
| compares a region table's measures between groups of regions | `compare_groups.py` (*Compare groups*, `Analysis/Regions/Summarize/`: a `SiteAnalysisPlugin`; groups by file -- an ROI's, or the file an id column's region lies in -- or a results column with few values, the grouping every region summary shares, `smappy/region_groups.py`; medians as a table, a box or violin per group, a panel per measure) |
| inspects one trace, or a gallery of the longest | `trace_inspector.py` (*Trace inspector*, `Analysis/Tracking/`: `per_region`, SMAP's Cluster_MINFLUX_Roi -- positions and quality against time with a running median, the spectrum, sd / robust sd / consecutive-difference precision per axis; on the view the longest trace or *trace*'s; *gallery* the longest few turned onto their axes) |
| shows one track as a kymograph of the raw movie, its path and its position along itself | `track_view.py` (*Track view*, `Analysis/Tracking/`: `per_region`, an ROI of one track; the movie from `raw_offset.find_raw`, read along the track's fitted line or smoothed path in `smappy/kymograph.py` (`line_points`, `path_points`, `sample`); a split chip's second half read at the same places through the inverse of *Overlay channels*' map, the points mapped, never the image (`raw_offset.chip_map`); each colour's own frames under alternating excitation from where its localizations are, `kymograph.own_frames`, an off frame's row its last own one, `held`) |
| plays a movie of the raw frames in its result window, and sums up a movie as one row | `track_summary.py` (*Tracking summary*, `Analysis/Tracking/`: the frames of the movie *Fit moving spots* fitted, the second half read where the bead map sends the first half's pixels (`raw_offset.chip_map`, as *Track view*), cropped to where both halves see (`track_summary.overlap`), a movie frame per pair under alternating excitation (`frame_pairs`), green and magenta, boxes round the walkers -- green, magenta, white for a dual one (*Classify tracks*' `dual`), classes from its `track_class`, chance from `track_pairs`; the movie a `track_summary.Movie` drawn per frame on request and handed back as `Plot.movie`, which the result window plays instead of drawing (`gui/movie_player.py` in `gui/figures.FigurePane`) and `movie.write_stack` writes (an MP4 enlarged by an even factor and tagged BT.709, so green and magenta keep); the numbers one row per movie in `Result.data` (`kind` "tracking summary"), per colour: tracks per class per um^2 of the cell (the static layer's pedestal, `cell_mask`) and minute, dual share, speeds and run lengths with their lists, the background in photons; pooled over a batch's `results.json` by `track_summary.pool_batch`; the arrays in `smappy/track_summary.py`) |
| summarises curves over the regions | `curves.py` (*Curves*: a `SiteAnalysisPlugin` reading each region's `Result.arrays` from its stored entry; groups by an ROI keyword list or `region_groups`' choices; pools through the evaluator's `Plugin.pool` where it hands back counts) |
| runs the ROI manager's segment, measure and analyse as one | `npc_analysis.chain.yaml` (a shipped chain: a block runs NPC Corners in every ROI before the next step; `docs/batch.md`, "ROIs: segment, measure, analyse"); `dna_paint.chain.yaml` (*DNA-PAINT/Workflow*: the same over an id column, `regions: cluster_id`, with an `interface:` of four settings and `grouping: ungrouped`, which a chain carries to its class)) |
| links localizations into tracks | `link_tracks.py` (*Link tracks*: an id column, `track_id` / `track_length` or an *output column*, of the localizations whatever the layer shows; everything that reads tracks has a *track id*, *auto* by default, resolved by `tracking.columns.track_column` -- never a hardcoded `track_id`; two linkers, an *algorithm* choice, in `smappy/tracking/link.py`, and a third for a table of *Fit moving spots (network)*, *predicted offsets* -- the fitter's linking by its offsets run again, in each colour's own frames (`link_tracks.link_by_offsets` over `track_net.link_cues`), offered only where the table has the cues; candidates from `csrc/neighbours.cpp`'s `Index.pairs`, a simple linker's loop in C++ (`greedy_links`); tracks simulated by `smappy.simulate.simulate_tracks` -- in the GUI *Simulate*'s *Diffusion* presets, a homogeneous component that diffuses, `track_id_true` / `state_true` -- scored by `tracking.score`) |
| finds steps in every trace, a motor's along its track | `find_steps.py` (*Find steps*, `Analysis/Tracking/`: AutoStepFinder re-implemented from the method (greedy fit, counter-fit S-score, two rounds), SMAP's split/merge to an expected size and boundary refine, in `smappy/steps.py`; or, by its *method*, BNP-Step's Gibbs sampler, ported over prefix sums and batched over traces, in `smappy/bnp_steps.py` (MIT, its licence in `data/licenses/bnp-step.txt`), each method's own settings a part shown only while it is chosen; the figure's *steps* and *smoothed* ticks, a figure's layers switched without a run (`Plot.switches`); per trace a region table, pooled step sizes, dwell times and their Erlang shape (MINFLUXStepsAnalyze); the plateaus on the localizations or as a file (`Result.files`, MotorPAINT) by an *output* choice; the track's axis from where it moves, `traces.moving_direction`, proposed as an ROI's angle when run per region; a two-colour table's molecules each colour its own steps on one clock and frame on *auto*, and whether they move together, lines fitted per colour in windows (`dual_colour.co_movement`), proposed per region as the *colours* keyword *dual* or *apart* (the list *Segment regions* makes: *single*, *dual*, *apart*) (`keyword:colours`)) |
| measures each trace's path: speed, axes, consecutive-difference precision, its start (tail) | `trace_statistics.py` (*Trace statistics*, `Analysis/Tracking/`: any id column, `tid` or `track_id`; displacement, velocity, the covariance's long and short axis turned forward in time, std(diff)/sqrt(2) per axis and across the track, the trend across it, the tail by a *still* or *moving* rule and the numbers without it, a cut after a cfr violation; a region table, and on request `x_rot_nm`/`y_rot_nm` and `in_tail` written (`changes_locs_for`); vectorised over all traces in `smappy/traces.py`, which Steps and the Trace inspector call) |
| measures how tracks move, per track and pooled | `tracking_analysis.py` (*Tracking analysis*: approaches ticked as in *Spatial statistics*, a part each shown while ticked; an *id column*; vectorised over the whole table in `smappy/tracking/analysis.py`; the jumps at several lags corrected for the focus, `analysis.in_focus`, and saSPT's D spectrum per piece of track, `tracking/spectrum.py`, its D onto the localizations; switching states as ExTrack's HMM, `tracking/hmm.py`, rates and each localization's state; `per_region`, and per-track columns only on a tick, `changes_locs_for`; over the view the per-track fit also goes back as a region table of the track id, `region_runs.column_table`, where the run saw the layer's own filter, `region_runs.layer_mask`) |
| diagnoses the instrument from beads, approaches to come | `stability.py` (*Stability*: *vibrations* ticked, its part shown while on; beads by an *id column*, each, their mean or differential; a regular grid with gaps filled and counted, Welch's spectrum, the cumulative RMS and peaks in `smappy/stability.py`; each figure a tick; `per_region`, values pooled over the region's traces; with *each bead* over the view a region table per bead, `per_bead`; *random scatter*, the Allan deviation of each trace's measured points against the precision, `stability.scatter`) |
| writes a number per localization from what is around it | `neighbourhood.py` (two layers as they show, *around* and *neighbours from*; a recipe column, NaN outside the filter, a blink's value through `group_id`; the search in C++, `csrc/neighbours.cpp`) |
| measures curves over pair distances, with envelopes | `spatial_statistics.py` (*Spatial statistics*: approaches ticked on or off, each one's part shown only while on; pair distances from `Index.pair_histogram` in `csrc/neighbours.cpp`, normalised by the window's set covariance; Monte Carlo envelopes; per region, curves as `Result.arrays` with their numerator and denominator; the directional approaches -- a correlation image, a correlation along a line in a line ROI's own axes -- in `smappy/correlation.py`) |
| finds clusters and names them in the table | `clusters.py` (*Find clusters*: an *algorithm* choice, a part per algorithm, only the chosen one shown -- DBSCAN, Voronoi, HDBSCAN with an optional dependency, *local maxima* (Picasso's SMLM clusterer, one cluster per DNA-PAINT site) -- all writing `cluster_id` / `n_in_cluster`, and Picasso's *frame analysis* for any of them; DBSCAN and local maxima on the C++ cell search of `csrc/neighbours.cpp`, `Index.dbscan_join`, `Index.pairs`; what is ported from Picasso, and the plan for the rest of its DNA-PAINT tools, `docs/dna-paint.md` and `THIRD_PARTY_NOTICES.md`; ROIs of them are *Segment regions*' method *from an id column*, for any id column) |
| fits mixtures of structures to nearest-neighbour distances | `spinna.py` (*SPINNA*, `Analysis/DNA-PAINT/`: Picasso's SPINNA ported in `smappy/spinna.py` -- structures placed at random in the window (`spatial_statistics.Window`), turned, labelled, blurred; the k-th NN distances scored by the mean KS statistic; brute force or coarse to fine, a parametric bootstrap; the labelling-efficiency fit, `fit_efficiency`; targets the visible layers, A the first; structures a `List` of parts filled from YAML models in `data/spinna_structures`; `per_region`, one ROI of even density each) |
| turns clusters into molecules, a new file of them | `molecular_mapping.py` (*Molecular mapping*, `Analysis/DNA-PAINT/`: RESI's centres or G5M per cluster of an id column, ported from Picasso in `smappy/molecules.py` -- G5M's EM vectorised over its starts in numpy; the molecules as a file per source file through `Result.files` with `append`, or `molecule_id` on the localizations, an *output* choice because a result cannot both replace the table and add files (`Session.apply` adds the files first); seeded, so both agree; `preflight` before a long G5M run) |
| measures every region at once, ROIs or an id column, as a region table | `region_statistics.py` (*Region statistics*, until 2026-11 *Id statistics*, its old path in `plugins.MOVED`: per ROI, trace (`tid`), track or cluster in one pass -- n, centre and `std_xy_nm` always, and the ticked attributes' statistics and percentiles -- one `kind="columns"` list in groups (position, time, localization, MINFLUX), a header ticking its members (`ParamInfo.groups`), a missing name warned about and passed over -- and on its *shape* tick *Cluster shape*'s values under its names (`region_shapes`, which `cluster_shape` calls for its one region; the convex hulls the one loop) -- in `smappy/id_statistics.py`, regions by a lookup table on the ids, no loop -- the ROIs, which may overlap, by their rows joined into one index, `member_statistics`, the same pass; the table handed back whole in `Result.id_regions` (the ROIs' under `"rois"`, each row signed with its ROI's inputs, `roi_table`), an id column's made by `region_runs.column_table`, which signs it as a block's run so `region_results` finds it current; `RegionTable.from_columns`, `RegionTable.groups` for the statistics of one quantity; the plan it starts, `docs/region-filter.md`) |
| keeps the localizations of the regions whose results pass | `region_filter.py` (*Filter regions*: conditions on region-table values, per region, OR within a source, AND across, out where no region, in `smappy/region_filter.py`; kept in the table's metadata, answered by one column `region_filter` with a bound on every layer (`KEPT_BOUNDS`), recomputed by `Session.refresh_region_filter`; handed back as `Result.region_filter`; summaries honour it through `region_results.rows`; a region's measurement never sees it, `region_runs.unmeasured`; by hand the Regions tab's section, `gui/region_filter_panel.py`, and the Render tab's *regions* button) |
| orders or filters the ROIs by what was measured in them | `roi_order.py` (*Sort regions*, at `Analysis/Regions/Sort ROIs`: `ROIProject.order`, which the list and the results follow, never the numbers; *Filter ROIs*: a parsed condition setting *use* in one undo step, on the measured columns, the keywords and each ROI's place (`roi_x_nm`, `in_drawn_roi`); *Remove double ROIs*: a pair closer than d, the larger kept; `roi_manager/order.py`) |
| superimposes the ROIs into a new table | `average_rois.py` (*Average ROIs*: a centre and a turn per ROI from its centre, its lines (`ROI.lines`) or its results row; one table added as a file through `Result.files` with `append`, each ROI's frames moved apart so merging blinks never joins two) |
| moves a file's localizations or an image layer | `transform.py` (*Transform*: the target -- a file and channel, or an image, resampled into a new one, `<name>_T`, `transformation.transform_image`, which the layers that showed the original then show (`Result.images_replaced`), by default only its secondary channel onto the main, cut by the chip regions the map keeps (`transformation.channel_regions`) -- and the source -- typed, a named transformation (`Session.transformations`, added through `Result.transformations`), a move a loaded table records (a two-channel fit's *Overlay channels*, `transform.recorded_moves`), a file (`_2ct.h5`, `_T.h5`), another file's drift (`Drift.apply(rows=)`) or *measured from the layers* -- Register layers' measurement, `register_layers.measure_layers`, its figure the Preview, and what moves what the measured layer shows, `transform.layer_target`, refused where that is several files or channels; the maths in `smappy/transformation.py`; Register layers opens it with `settings_for(name)` through the GUI's `"transform"` window) |
| makes a new image layer from another | `process_image.py` (*Process image*: background subtraction and local contrast, ticked operations in a list, `_STEPS`; the maths on arrays in `smappy/image_processing.py`; the new image keeps the original's grid and goes back through `Result.image_layers`) |
| measures and hands its result to another plugin | `register_layers.py` (*Register layers*: the shift of a layer against another, localizations or images, by `correlation._xcorr` and RCC's `_peak` -- no third correlation -- in `smappy/layer_registration.py`; kept as a named transformation through `Result.transformations`, and a `Notice` with `window="transform"` and `transform.settings_for` opens Transform on it; Transform's source *measured from the layers* calls the same `measure_layers` to measure and apply in one step) |
| puts one MINFLUX measurement onto another by its MBM beads | `mbm_registration.py` (*MBM registration*: each bead's position at the start, the median of its points less the beads' drift curve, `start_positions`; beads paired by a vote on their shifts, never by name -- slots are reused; a translation, or Kabsch's rigid map from three beads, in `smappy/mbm_registration.py`; kept as a named transformation for *Transform*, `Result.transformations`) |
| writes what was measured per region onto its localizations | `region_column.py` (*Write results* to the localizations, `RegionsToColumn` inside `WriteResults`: `region_runs.write_values`, NaN outside, never over a column of the localizations' own; a block's *write values* calls the same.  Only to *draw* a region's value, nothing is written: the Render tab's *colour by* › *region value*, a `color_field` named `per cluster_id › Region statistics › n_locs` (`region_colour`), made a column of the layer's snapshot alone by `ViewState.snapshot` through `Tables.column_source` (`Session.region_column`), the mean where ROIs overlap; every region's values as one table, `gui/region_results_window.py`, from the Regions tab's *Results table...*) |
| runs steps once per region, writes columns back | `smappy/blocks.py` (a `chain.Block`; the regions through `region_runs.regions_of` -- ROIs or an id column, one interface; `RegionScratch`, `WriteBack`, *write values*; per-cluster results in `Session.id_regions`; the ROI project holds one, `ROIProject.block`) |
| opens an interactive window of the GUI's, and runs without it | `psf_calibration.py` (`Plugin.window`: the button opens what the GUI registered in `session.window_openers`; `form_in_window`: its settings are the window's, for a run without it -- `run_plugin`, a chain, a script -- while the panel shows the launcher alone): the PSF calibration window, `calibrate/psf_window.py` (the old *Bead calibration* window it replaced was retired in 2026-11; its method is the *bead average*, `calibrate/core.py` and `calibrate/dual.py`, explained on `docs/panels/Bead average.md`), whose inputs the window and the plugin's `run` gather alike in `calibrate/psf_run.py`, whose samples come first (`psf_methods.SAMPLES`: beads, molecules on the coverslip in z sweeps, in situ) and narrow its methods (`SAMPLE_METHODS`) -- bead average, uipsf's pupil model, in situ from blinking molecules: `calibrate/insitu_run.py`; a dual sample's *channels* part the fitters' (`DualColorSettings.channels`, `MoleculeStackSettings.channels`), its *registration* how the map is measured or (molecules) a file; molecules on the coverslip, known z per frame, `calibrate/molecule_stack.py`, `molecule_dual.py` (a split chip) and `molecule_stack_run.py` on uipsf's `CoverslipStackGeometry` and `workflows/molecule_stack.py`, `docs/uipsf/molecule-stacks.md`; the elliptical Gaussian's width curves for Astigmatic z, `calibrate/elliptical.py`; and the *4Pi* mode, beside single channel and dual colour -- the pupil model and the bead average of 4Pi bead scans read through the channel layer, saved for Spline 4Pi, `calibrate/fourpi_beads.py`, `psf_methods.for_mode`) are Qt-free entries in `calibrate/psf_methods.py` -- each a *Detect beads* and a *Calibrate*, its pages and, after a run, the model against the data in `calibrate/model_views.py`; a saved run of the pupil model or the bead average -- in 4Pi too, the numbers its pages draw from (`_FourPi.kept`, drawn by `psf_methods.pages_of` fresh or saved) -- keeps its pages, table, settings and stacks' paths in its file, opened again by *Open calibration...*, `calibrate/saved_run.py`; a uipsf method's learning -- the named calls of `calibrate/remote.py`'s `CALLS`, nothing else of it -- on a training host where *run on* (`RunSettings.run_on`) names one: `remote.Learner` over one ssh held open to `smappy-decode learn-psf` (`remote.serve`), objects sent as fields by `calibrate/wire.py`, never pickled, so a new class a learning takes or returns lives in a module of `wire.MODULES`; a host whose learning code differs is refused; `docs/uipsf/remote-calibration-plan.md` |
| learns a scanning microscope's excitation beam from bead scans, a window of scans and their fits | `scanned_beam.py` (*Scanned beam calibration*, `Localize/`: one bead scanned in 3-D -- a Gaussian beam, a top-hat, a half-moon, a vortex -- fitted by uipsf's `workflows/scan_beads.py` (the iris and its Fresnel shadow, `model/iris.py`; the figures `diagnostics/scan_figures.py`); read from Micro-Manager TIFFs by `calibrate/scanned.py`, the pattern from the SLM's label, or from an Abberior `.msr` -- its lit z stacks (`msr_stacks`), its optics from Imspector's tree on *auto* (`msr_optics`, `scanned_beam.optics`) and its SLMs' settings kept with the result (`msr_slm_settings`), what no file says -- the scanner's nm per volt, the detector, what sets the NA (the PhaseFLUX's iris shadow, an Abberior's disc), the relays -- the parameters of the file's microscope in the microscope database, found by its `identify` (`scanned.scan_microscope`, `scan_metadata`; *microscope* names one) and on *auto* through `scanned_beam.optics` (typed, the file, the microscope, `GENERIC`), a field's beads found and one cut out (`find_beads`, `cut`; *stack*, *bead*), each bead a line of the window's list (`scanned_beam.entries_of`, an entry `path::stack::bead`) and its files `<file>_<stack>_b<bead>_beam.*` (`Scan.tag`); each beam and pattern parameter a field, empty learnt and typed held (`ScanOptions.fixed`), a half-moon's centre its offset across the step line, *beam from* a Gaussian scan's saved result held in the pattern scans' fits (`scan_beads.beam_of`); a vortex retarder (a q-plate, Thorlabs' WPV10L / WPV10) in the beam, `model/excitation.RetarderSpec`, its rotation learnt with the light's angle as 2δ − ψ, linear light in or circular with a half-wave plate after it (`RetarderSpec.hwp_after`); `fit_one` the run's and the window's, each result `<scan>_beam.json` with its parameters, drawn again by `open_saved`, and its PDF `<scan>_beam.pdf` (*report*; the window's *Save report...* several, the comparison table first: `write_report`, Agg figures through `PdfPages`), and a line per fit in `scanned_beam_log.jsonl` (`log_fit`: the configuration directory or *log folder*; key numbers, a settings hash, `microscope` None until the optical path names it), and a model file `<scan>_beam.h5` (*model file*, the window's *Export model...*: uipsf's `export/scanned_model.py`, model-file version 8 with `modality`, the input field at the back aperture for SimuFLUX); `Plugin.window` / `form_in_window` open `calibrate/scanned_window.py`, the PSF calibration window's shape with a scan list, fits only on *Fit*, and a table of the fitted scans; the instrument's constants and pitfalls, the `scanned-beads` skill; the PhaseFLUX confocal itself -- beam path, SLM, vortex, alignment -- `docs/phaseflux.md`) |
| hands the session to a new instance | `smappy.handoff` (*File > Open in a new window*: the table through shared memory, the rest as JSON, `smappy-gui --handoff`; the same layers and views as a saved file's session block, `handoff.session_block` in `/gui/session`, put back with the windows, clamped to the screens there are, by *File > Restore saved session*, `gui/restore.py`) |
| is run by MicroClaw during an acquisition | `gui/live_session.py` (the GUI on a fit another program controls through `Context.stop` and `writer_finished`; the package and its protocol runner are `ries-lab/smappy-microclaw`) |

A chain of plugins that runs as one, and running one over many files
(`smappy-batch`, the batch window): `docs/batch.md`.  A chain may name the few
settings it asks (`interface:` in its file, `ChainSpec.interface`, chosen with
*interface...* under the chain panel's *build*): its form then shows those as
key parameters and its *steps* section, which holds every chain's steps,
starts folded (`ChainPanel._fold_steps`).  In the chain
panel (`gui/chain_panel.py`) the steps are the list: each a section of the
form with a tick in its title (a step switched off keeps its section and
values, `ChainPlugin.off`), rename / move / remove on its title's right
click, open and save in a ⋯ menu the tab puts in the title bar.

### Shipped plugins and the user's own

Everything in this file about pages, tests, `version` and house style is for
what is **shipped**: a plugin under `src/smappy/plugins/`.  A plugin in a
user's own folder (`config.user_plugin_dir`, `<config dir>/plugins`, always
scanned; a file at its top level lands under `User/`) needs only to load --
a page and tests are recommended, never required, and no test enumerates
it.  That folder is made ready by `smappy/user_plugins.py` (*Plugins > New
plugin...*, *Show my plugin folder*, `smappy-plugins new|check`) with an
`AGENTS.md` written from `src/smappy/data/user_plugins/AGENTS.md.in`: the
self-contained guide an assistant working in that folder reads, kept to the
installed version.  A change to the plugin API that it describes (the
context, the result, `param`, the column names) updates that file too, and
its human counterpart, the help page `docs/panels/Your own plugins.md`.  A
user's plugin proposed for the distribution moves under `src/smappy/plugins/`
with `@register` and then meets every rule here.

A plugin maintained in a package of its own is not shipped either: the
package names its folder of plugin files in the entry point group
`smappy.plugin_roots`, a root between `builtin` and the user's folder found
without importing the package (`plugins.package_roots`, a missing one a
diagnostic).  The few offered before they are installed are a list,
`smappy/optional_plugins.py` -- *(not installed)* at their place in the
Plugins menu, installed by `gui/optional_install.py` through the helper the
PSF window's *Install PyTorch* uses (`gui/installer.py`) -- and each is an
extra in `pyproject.toml` too, so an update keeps it
(`updater.extras_present`; `tests/test_optional_plugins.py` checks).

A plugin is a settings dataclass plus a `run`:

```python
@dataclass
class ThingSettings:
    radius_nm: float = param(50.0, label="radius", unit="nm", min=0.1,
                             help="what the GUI puts in the tooltip")

@register("Analysis/Measure/Thing")
class Thing(Plugin):
    Settings = ThingSettings
    version = "1"

    def run(self, ctx: Context, settings: ThingSettings) -> Result:
        locs = ctx.selection.apply(ctx.locs)
        return Result(text="...", data={...}, plot=draw, settings=settings)
```

* `param(...)` is a dataclass field carrying the GUI presentation -- label,
  unit, bounds, `choices`, `advanced=True` to hide it under "more".  The GUI
  builds its widgets from these; nothing in a plugin imports Qt.  A field
  that is itself a dataclass is a part, a section of its own
  (`collapsed=True` starts it folded); a `List[X]` of one is a list of parts
  the user adds to, one value of flat maps in a saved file, an item's field
  named `field.<i>.<name>` in `react` and `FormState` (`gui/params.ListField`);
  `beside=True` puts a field on the row before; `under="field"` sets its
  label in a step, an option of that field (*moving window* under *track axis
  from*); `kind="preset"` is a name
  from saved settings (`smappy.presets`).  Rows and parts are laid out in the
  order they are declared.
* `version` -- bump it when a change moves the numbers: a chain records it,
  a batch re-runs files whose steps' versions changed, and the plugin's page
  must be re-read and brought along (see "The plugin's page" below).
* `cites` -- the papers the method, its idea or its code came from,
  `Cite(doi, "what for", when={setting: value})`, only where there are any: no
  plugin needs one.  *File > File properties > Methods* (`smappy/methods.py`)
  lists them beside the plugin's name; the reference goes into
  `data/references.yaml` and the paper on the plugin's page
  (`tests/test_methods.py` checks both).
* `@register("Tab/Group/Name")` places it in the tree; a class's `name = "..."`
  is what the GUI shows in its place (`COMET drift correction` at
  `Analysis/Drift/COMET`), so a plugin is renamed without moving its path,
  which saved chains, GUIs and batches name it by.  Without `@register` the *folder*
  decides the path (`<root>/Analysis/Drift/comet.py` -> `Analysis/Drift/COMET`),
  which is how a user drops a plugin in and it appears.  A standalone file
  (outside the package) is imported again when it changes, so a user's
  plugin is tried without a restart.
* Discovery *parses* plugin files with `ast` and never imports them, so a
  plugin that imports torch costs nothing until someone opens it.  Keep heavy
  imports inside functions (`from scipy.ndimage import ...`), as the shipped
  plugins do.
* `per_region = True` says `run` hands back `Result.values` (numbers, a
  column each of the region table) and `Result.arrays`, so it can run once
  per ROI -- in `ROIProject.region_context(roi)`: `ctx.locs` the ROI's rows,
  each layer's filter over them, `ctx.region` its shape, `ctx.frame` its own
  frame (`regions.SiteFrame`: its centre and its angle, whether or not the ROI manager shows it turned),
  also as columns `x_site_nm` / `y_site_nm` beside the absolute `x_nm` -- as well as on the
  view like any other plugin.  The per-region steps (the Regions tab) offer these; in a chain
  it runs once in each region as a step of a block (`chain.Block`,
  `smappy/blocks.py`): over the ROIs or an id column such as `cluster_id`
  (`docs/regions.md`).  Its results belong to
  the ROI, whoever ran them, under the evaluation's name
  (`ROIProject.evaluations`; a renamed one is a second evaluation), or to
  the id column (`Session.id_regions`), so an analysis reads them through
  `region_results` (`rows`, the current ones of either) and never the
  pipeline.
* Override `preview` for a plugin that can show its work before committing;
  the GUI grows a button when it is overridden and nothing when it is not.
  A plugin that changes nothing needs none: Run opens its figures.
* Override `preflight` to put a question before a run whose cost you can know
  in a fraction of a second -- `drift_comet.py` does, rather than letting
  someone find out over the next twenty minutes.  Returning a
  `PreflightQuestion` instead of a string offers named alternatives beside the
  plain yes, each carrying the settings it would run with: COMET offers an RCC
  prepass, because "no" is not a useful answer to "this will take an
  afternoon".
* Override `describe(ctx, settings)` to say what the form should show about
  the settings as they stand, before any run, as a `FormState`: `hints` (what
  fields on *auto* resolve to), `active` (which fields are read; the rest are
  greyed), `shown` (which are shown at all: the parts of the algorithms not
  selected are hidden), `choices` (lists the session decides) and a `notice` -- a line
  under the form, and optionally a button that opens a GUI window by name
  (`Notice(text, action, window)`, the same `session.window_openers` as
  `Plugin.window`).  `ctx` is None when there is no session.  The fitters
  use it for a file whose camera is not in the database, opening the camera
  editor; the saver says which region results its settings leave out.  A
  chain forwards its steps' with the one hook.
* `changes_locs` -- True if `run` hands back a new table (or files), False
  if not; required, a class that does not declare it is refused when it is
  defined (`tests/test_changes_locs.py` checks the shipped ones say it
  truly), and `changes_locs_for(settings)` refines it where it depends on the
  settings.  While a fit is still appending, `Session.apply` refuses a table
  change and the GUI asks before such a run, offering a new window.  A change
  that is a column computed from the others can return a `ColumnRecipe`
  instead (`Result.recipe`, with `column_recipe_for`), which follows the
  live table: `math_parser.py`, `assign_colors.py`.
* Set `chain_only = True` on a plugin that exists for chains, batches and
  the assistant while the GUI does the same by hand another way (*Save
  smappy HDF5* and File > Save, *Filter regions* and the Regions tab's
  *Region filter*): it is left out of the Plugins menu and the chooser
  that pins or opens plugins, and offered where a chain's steps are
  picked (`gui/chooser.py`'s `chain_steps`).  A plain literal: the scan
  reads it (`discovery.PluginRef.chain_only`).
* Set `follow_roi = True` on a plugin whose work is tens of milliseconds: the
  GUI grows a *follow ROI* tick and measures again while the ROI is dragged (its
  `preview` if it has one, else `run`, never applied), silently (no log line,
  no window, no focus).  It turns a measurement one asks for into one that
  can be aimed.
* **A plugin that measures usually wants one answer per layer**, not one over
  the selection: a line is drawn over two channels and the measurement is how
  they differ.  `ctx.layers()` is every visible layer's table and selection,
  as it shows it, named and coloured (`smappy/layer_tables.py`; a hidden
  layer is never measured), and a region's values per layer end in its
  `suffix` (`_L2`); `ctx.table(i)` is one layer's (not `session.table(i)`:
  during a live fit the session's table has grown since the context was
  made).  `blinking.py` is a small one to copy.  A plugin that reads one
  table -- one answer, or a table it rewrites -- carries a *layer* field,
  `use_layer: str = layer_param(default)`: the base class hands its `run`,
  `preview` and `preflight` the context narrowed to it (`Context.on`), the
  panel shows it only while more than one localization layer is visible
  (`layer_field_state`), and `Session.run(layer=k)` names one.  `""` is the
  first visible layer (a measurement's default), `"together"` all visible
  ones joined (a correction's or a rewrite's: drift, clusters, tracks).
  Without one a plugin reads `ctx.locs`, layer 1 in the GUI.

**Put the algorithm in module-level functions that take arrays** and let `run`
be the thin wrapper.  A script, a test and a notebook should be able to get the
same numbers without a session, a plugin or a window.  Every shipped plugin is
written this way; it is also what makes the tests readable.

### The essentials

The full reference -- every field of the context and the result, the column
vocabulary, the picture's axes, simulated data -- is `docs/plugin-reference.md`.
What a plugin gets wrong without it:

* `ctx.locs` is **the table the layer shows** -- one row per blink on a
  grouped layer -- and `ctx.selection` is what the user is looking at
  (filter, ROI, slab) as a mask over it.  A plugin that needs the
  localizations (it hands back a new table, or pairs frames as the pairwise
  displacement does)
  declares `grouping = "ungrouped"` and gets them whatever the layer shows;
  a new table made from the grouped one is refused.  `ctx.ungrouped()` is
  the localizations for a plugin that measures blinks and writes onto them
  (`clusters.py`), and `ctx.table(layer)` another layer's table.  Say on the
  plugin's page which table it reads.
* `ctx.session` may be `None`: a script says `Context(locs=locs)`.
* **How much of the computer a run may use is `smappy/resources.py`'s**: a
  tier, from all of it to one that leaves an acquisition room (Preferences >
  General; the control window's *limit resources* switches to the limited
  one), and it limits only *jobs* -- a Run, a live fit, a batch, the PSF and
  training windows' work, `resources.job()` -- never the window or the
  renderer.  Threads are `n_threads=0` to the C++ (capped, and lowered in
  priority, for a job's calls by `set_job_limits` / `set_in_job`,
  `csrc/parallel.hpp`) or `resources.threads()` for a Python pool, never
  `os.cpu_count()`; a pool or thread started inside a job takes
  `initializer=resources.carry()` / `resources.carried(target)`, since
  macOS and Windows threads inherit no priority; memory a run spends in
  proportion to the movie is checked against `undo.memory()`, which is
  within the profile's limit.
* **A file a run writes is asked about before it is replaced**
  (`smappy/overwrite.py`): the GUI at Run, the assistant in SMAPpy's own
  dialog, headless under the next free name.  It finds the files through
  `Plugin.writes` -- by default every `save_file` field that holds a path; a
  plugin that fills an empty one itself (a fit's `<movie>_locs.hdf5`)
  overrides it, or its file is replaced unasked.
* `ctx.report` for progress, `ctx.warn` for what must not be missed (progress
  overwrites the one, not the other; a Run's warnings, and its failure, are
  also the control window's status bar mark, `gui/activity.py`).
* Return a **new** table in `Result.locs`, never edit `ctx.locs`, and return
  the settings actually used: the undo and the history hang off the result.
  A run that changes the table is logged; one that only measures is not.
* `plot(ax)` gets one axis; for a grid use `Plot(draw, panels=n, size=...)`.
  Never set a figure's size or layout engine (on the *All* page it is a
  `SubFigure`), and make a plot a closure over its data: tabs draw lazily.
* Columns are `<quantity>_<unit>` and precisions `<quantity>_err_<unit>`
  (`x_nm`, `xy_err_nm`, `photons_err`); look a column up rather than assume
  it, and name the columns the table *does* have when one is missing.
* A column that needs a rule for grouping is a recipe (`metadata["derived"]`),
  not plain data: `math_parser.py`.
* A region's count of localizations is `n_locs`, and a statistic is named
  `<quantity>_<statistic>[_<unit>]` (`photons_median`, `xy_err_mean_nm`,
  `id_statistics.stat_name`); names renamed since are read as the new by
  `region_table.RENAMED` / `current_name`, where an old name is added.
* **An id column's "none" is -1, and 0 is an id** (`smappy/ids.py`: `NONE`,
  `assigned`, `is_id`): DBSCAN's noise, a point in no track, a row left out
  of merging are -1; MINFLUX's `tid` and Picasso's picks count from 0.  Ask
  `assigned` (or `>= 0`), never `> 0`; mask with -1, never 0; and no
  `bincount` over a column that may hold -1.  Ids SMAPpy numbers still
  start at 1 (`group_id - 1` is the grouped row).

## Tests

`tests/test_*.py`, pytest, no classes.  Name a test as the sentence it proves --
`test_the_precision_fit_finds_sigma_c_and_both_landmarks` -- and test the
numbers: simulate data with known parameters and assert they come back.
`tests/test_statistics.py` is the pattern.

The discovery and workspace tests (`test_discovery.py`, `test_workspace.py`,
`test_file_plugins.py`) check that the shipped plugins are found and that
every plugin the shipped GUI names exists.  Adding a plugin needs no test
edits unless it is under `Analysis/Regions/` or offered per region
(`test_roi_pipeline.py` lists both), or a File plugin
(`test_file_plugins.py` lists those).

`tests/test_control_width.py` builds every shipped plugin's panel and fails if
it is wider than the control column (`CONTROL_WIDTH`): a new plugin with a long
label, a long choice or a wide row of widgets fails there.

`tests/test_tutorial.py` runs every tutorial storyboard against the real GUI
(slow tier: `--slow`)
(`python -m smappy.tutorial`, see `src/smappy/tutorial/__init__.py`), so a GUI
change that breaks a tutorial fails there: fix the storyboard in
`src/smappy/tutorial/topics/`, which usually means a widget that was renamed
or moved.  Before writing or editing a storyboard, read
`src/smappy/tutorial/STYLE.md`: the reviewers' directions for how tutorials
speak.

`tests/test_user_plugins.py` checks the user's folder: where its files land,
and that the template a new plugin starts from loads and runs.

`tests/test_plugin_docs.py` checks every shipped plugin's page: that it
exists, that its `version` is the plugin's, that every setting is explained, and that it
renders with its maths and figures (the figures in the slow tier).

A plugin is in the tree as soon as it exists; which ones a fresh install
pins to its tabs is a list, `src/smappy/data/default.gui.yaml` -- a GUI file
like any other (*View > Workspace > Save* writes the same format), so a new
plugin that belongs in the shipped GUI gets a line there.  The tabs of one
technique (MINFLUX, DNA-PAINT, Tracking, 4Pi) are GUI files of their own in
`src/smappy/data/workspaces/`, added beside a workspace's tabs by *View >
Workspace > Tabs* or a tab's right click (`MainWindow.fill_tabs_menu`,
`workspace.tab_sets`, `Workspace.add_tabs`) -- and so are the user's own
tabs, saved by a tab's *Save tab to Tabs list...* into the config
directory's `tabs/` (`workspace.save_tab_set`, `user_tab_sets`, a saved
tab of a shipped set's name replacing it there) -- where unticking a tab hides it
(`Tab.hidden`, kept with its plugins) and *Detach* floats it
(`Tab.detached`, `app.TabWindow`); a tab's page is `MainWindow.tab_page`
and `show_tab` brings it forward wherever it is, never
`tabs.setCurrentIndex`; their
plugins and preset settings are checked by `tests/test_workspace.py`.  Likewise the
per-region steps a new ROI project starts with are a list,
`roi_manager.pipeline.DEFAULT_REGION_STEPS`.

## The plugin's page

Every plugin has a page, `src/smappy/plugins/docs/<Tab>/<Group>/<Name>.md`
(or `<file>.md` beside a dropped-in `<file>.py`), which the **?** in its title
bar, F1 in its panel and Help > Plugin documentation open, and which
`python -m smappy.docs -o DIR` writes as a static site.  The page is for the
people who use the plugin -- biologists and biophysicists -- so they can
understand the algorithm without reading the code.  The format is in
`src/smappy/docs/__init__.py`; `Analysis/Drift/RCC.md` is the example to copy.

The tabs and windows that are not plugins (the Render tab, the Regions tab,
the ROI manager, the per-region steps, the 3D view, the PSF calibration, the batch window) have pages too,
in `src/smappy/docs/panels/`, with `title`, `summary` and `widget` in the
front matter and a *Controls* section in place of *Parameters*: one
`### label` per control, the label exactly as the panel shows it.
`tests/test_panel_docs.py` builds each panel and fails on a label it does not
show, so a session that renames a control or adds one updates the panel's
page too.  Beside them is `Glossary.md`, which has no widget (`WIDGETLESS`
in that test): the field's words with the other names they go by, which a
page links (`plugin:Panels/Glossary`) where it first explains one.
`tests/test_plugin_docs.py` checks that every link between pages leads to a
page.

**Writing it is part of the work, and it is yours.**  A session that adds a
shipped plugin writes its page in the same change (for a user's own plugin a
page is offered, not required).  A session that changes what a
plugin computes -- the algorithm, a normalisation, a default that moves the
numbers, anything that bumps `version` -- re-reads the page against the new
code, rewrites what is no longer true, redraws what needs it, and sets the
page's `version` to the plugin's.  The test fails until it does, and bumping
the page's version without reading it defeats the only check there is.  A
refactor that changes nothing a user could see needs neither.

What is generated and must not be written by hand: the title, the menu path,
the version line, the summary (`Plugin.description`) and the settings table
(labels, defaults, units, bounds, choices and the `help` text).  The page
holds everything else.

**How a page is written:**

* **Sections, in this order**: *What it does* (the problem, what the plugin
  does about it, when to use it and when not, what it needs), *How it works*
  (the steps, one bold lead-in each, with figures), *In detail* (the maths,
  the constants, the edge cases), *Parameters* (notes only), *Output* (what
  each number and figure means, what a good and a bad result look like),
  *Differences from SMAP* (only for a plugin ported from SMAP),
  *References*.  Leave out a section that has nothing to say.
* **Two registers.**  The first two sections are for a biologist: plain
  words, one idea per sentence, an equation only where it says something a
  sentence cannot, every symbol explained where it first appears.  *In
  detail* may be as mathematical as the method is, for the reader who wants
  to know exactly what is computed.
* **Describe the code, not the paper.**  Every claim must be true of the
  code as it is: read the functions before writing about them, take the
  constants from them (5 iterations, the 1.4826, the 20th and 80th
  percentiles), and name them in `covers`.  Where the code departs from the
  textbook method, say what it does and why -- the reason is usually in the
  module docstring or docs/NOTES.md.  Check a claim about the GUI (a button, a
  default, what is saved) in the GUI code.  If you are not sure, find out or
  leave it out.
* **Settings by their GUI label**, in italics (*time windows*), in the
  prose.  Column names in backticks (`xy_err_nm`).
* **Jargon** is explained at its first mention on each page: the names
  common in the field and one plain line, linked to the Glossary
  (`plugin:Panels/Glossary`) and worded as it is there.
* **Parameter notes add to the tooltip, never repeat it.**  The tooltip
  (`param(help=...)`) is a short phrase and is shown in the table anyway; a
  `### field` note says how to choose the value, what goes wrong at either
  extreme, or a typical range.  A setting with neither fails the test, and a
  tooltip is the better place for anything short, because the GUI shows it
  on hover.
* **Figures show the method working** -- for a plugin with a method; a
  loader, a saver or a plugin that only reshapes the table needs none.  They
  are drawn by the plugin's own
  module-level functions on data from `smappy.simulate`, with the known
  truth drawn beside the answer where there is one.  Put the shared
  simulation in one ```` ```figure-setup ```` block; keep a page's figures to
  a few seconds in all.  Simulated tables keep spots down to 10 photons, so
  filter them (at 200 photons, say) before anything about precision.  The
  caption says what to see, not what is plotted.  No screenshots and no
  images checked in: they go stale.
* **Maths is LaTeX, in what both renderers take**: ziamath sets it, and
  matplotlib's mathtext is the fallback, so write the subset mathtext knows
  too -- `\leq`, `\geq` (not `\le`, `\ge`), `\mathrm{}`, `\frac`, `\sqrt`,
  `\sum`, `\left( \right)`, braces around what a `\hat` covers
  (`\hat{N}_0`); no `\texttt`, `align` or matrices.  The test sets every
  formula with both.
* **Differences from SMAP** from the MATLAB itself (`SMAP` beside the main checkout, `jries/SMAP`),
  concretely: what SMAP does, what this does, and why -- again the main
  changes only, the ones that can substantially change the output.  A plugin
  ported from SMAP says so in one line at the start of the section, naming
  SMAP's plugin, and cites SMAP (Ries 2020) there and in *References*.
* **The paper a method comes from is cited in *What it does***, where the
  method is first named ("RCC (Wang et al. 2014)"), with its DOI link, so a
  reader knows at once whose method it is.  *In detail* cites it again and
  says what the code does differently from the publication, and why -- but
  only the main changes, the algorithmic ones that can substantially change
  the output (a different estimator, a step added or dropped, a model that
  differs), not every constant, option or speed-up.  A plugin with no method
  paper behind it cites none.
* **References** that were checked (PubMed or the journal) -- only where
  there is a paper to cite -- with a DOI link;
  write a `(` or `)` in a URL as `%28` / `%29`.  Say in a few words what each
  one is cited for when it is not obvious.
* Spelling as the plugin's module.  Look at the rendered page (the Help
  window, or the exported HTML) before calling it done.

## Porting a plugin from SMAP

SMAP is the MATLAB original, at `/Users/ries/git/SMAP` beside the main checkout
(`../SMAP` from there, not from a worktree) and `jries/SMAP` on
GitHub.  Its plugins live in `plugins/+Analyze/+<group>/Name.m` and
`plugins/+ROIManager/+{Segment,Evaluate,Analyze}/Name.m`, with the real work
usually in a helper beside them (`private/`, `shared/myfunctions/`) rather than
in the class.

**Port the algorithm, not the structure.**  A SMAP plugin is a
`DialogProcessor` subclass whose `run(obj, p)` reads a GUI struct, and most of
its length is GUI plumbing that has an equivalent here and should not be
transliterated.  The correspondence:

| SMAP | here |
| --- | --- |
| `classdef X < interfaces.DialogProcessor` | `class X(Plugin)` |
| `guidef` / `pard.*` | the `Settings` dataclass and `param(...)` |
| `obj.getPar` / `setPar`, global parameters | `ctx.session`, or a setting |
| `obj.locData.getloc(fields, 'layer', L, 'position', 'roi')` | `ctx.selection.apply(ctx.locs)` |
| `'position', 'all'` | `ctx.locs` |
| `'grouping', 'grouped'` | `ctx.table(layer)` (`docs/plugin-reference.md`) |
| `obj.setPar('status', ...)` | `ctx.report(text)` |
| `obj.showresults` / `initaxis` | `Result.plot` / `Result.plots` |
| `out.clipboard`, the tab-separated summary | `Result.text` and `Result.data` |

Column names differ; `src/smappy/io/formats.py` (`SML_COLUMNS`) is the
authoritative map -- `xnm`->`x_nm`, `phot`->`photons`, `locprecnm`->
`xy_err_nm`, `locprecznm`->`z_err_nm`, `PSFxnm`->`sigma_nm`, `LLrel`->`logl_rel`.  SMAP's
`numberInGroup` is `n_in_group` and no loader writes it: it comes from linking
here.

Deviating is expected and welcome -- simplify, drop options nobody used, fix
what was wrong -- but say so in the module docstring, the way `docs/NOTES.md`
records the departures in the fitting pipeline.  Read the MATLAB carefully
first: the useful part is often a normalisation, an edge case or a constant
buried in a helper, not the shape of the file.

## House style

The code is written to be read.  Docstrings say *why*, not what -- the
trade-off, the failure it avoids, the number that was measured -- and comments
mark the decisions someone would otherwise undo.  Match the density of the file
you are in; see `group.py` (why one column at a time, with timings) or
`assign_colors.py` (the derivation, with the maths) for the register.  British
or American spelling, whichever the file already uses.

Keep changes minimal and finish them: a new plugin means the module, its tests,
and its page.

## Keeping this file true

A stale instruction here is worse than none: it is confidently wrong, and a
session will follow it instead of reading the code.  So, while you work:

* **Check what you use.**  When this file tells you something you are about to
  rely on -- a column name, a signature, which test enumerates what -- confirm
  it in the code as you go.  The code wins, always.
* **If a fact here disagrees with the code, trust the code and correct the
  line** -- a renamed file, function, column or test -- in the same change,
  and say so in the summary.  The same goes for `docs/plugin-reference.md`.
* **Stop and ask only when a line states a rule or an intention** (how
  plugins are written, what is logged, what a test must cover) that the code
  contradicts: it may be the code that is the mistake, and which one changes
  is the user's call.
* **If your own change makes a line here wrong, fix it in the same change.**
  Adding a plugin shape, moving the grouped table or renaming a column lands
  here.  Changing a *rule* -- a section of this file, not a fact in it --
  is proposed first: quote the old line and the new one and ask.
