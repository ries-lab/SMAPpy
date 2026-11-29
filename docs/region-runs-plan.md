# Browsing what a chain measured in the ROIs

A plan, 2026-11-29, built the same night (the record is at the end).  `docs/regions.md` is the design it
extends; what changes there is listed at the end.

## The problem

A shipped chain with a block over the ROIs -- *NPC Analysis*: find the
pores, NPC Corners in each, the labelling efficiency -- does its per-region
work inside the chain.  Afterwards one wants to step through the pores in
the ROI manager and look at what NPC Corners found in each, and today one
cannot without adding NPC Corners to the per-region steps by hand.  The same
holds for a file opened later whose region results a chain, a batch or a
script made.

What already works: every row a block stores keeps the step that made it
(plugin, version, parameters; `RegionTable.step`) and, where the plugin
implements `keep`, its figure data; `ROIProject.runs` keeps every run's
steps in order (`pipeline`), marked `chain` when a chain's block ran it; all
of it is saved under `/regions`.  The Regions tab's *measured values*, the
*Results table*, the summaries and the region filter read a chain's results
through `ROIProject.evaluations` and `region_results`.

What does not:

1. **Figures.**  The ROI results window has a tab per step of the project's
   own block only (`ROIManagerWindow.evaluate_active`, `SiteWindow.set_steps`).
2. **Measuring again.**  *Measure this ROI* and *measure the selected ROI*
   run the project's block only.
3. **A stale result vanishes.**  `evaluations()` returns current results
   only; `latest()` adds those.  Move an ROI and a chain's corner count
   leaves its panel without a word, where a step of one's own says *stale*.
4. **A step after a table-changing step is never current.**  A block signs
   each step's rows with the identities of the steps before it that change
   the region's table (`"after"`, `ROIProject.step_signature`);
   `evaluations()` checks them without it.  Checked 2026-11-29 with a chain
   block *Drop, Count* over two ROIs: `tables` holds both, `evaluations()`
   returns `Drop` only, and `results()` has no `Count` columns -- so the
   summaries and the region filter do not see a measurement made after a
   filter in a chain's block.  The shipped NPC block has no filter step,
   which is why nothing showed it.

## The decision

**The Regions tab shows every run that left results on the ROIs, as a group
of its own, below the project's per-region steps.**  The results belong to
the ROIs and say how they were made (`evaluations`' docstring); the tab
reads them from there, whoever ran them, and never changes the project's
block on its own.

Rejected: a chain's block copied into the project's block when it runs (a
flag on the block).  Little code, and figures and measuring would follow --
but a chain would rewrite the user's list of steps, two chains or a user's
own step collide on labels, a project has one *for each*, and a file whose
results came from a script or an older chain gains nothing.  The copy is
offered instead, one click per group (*Add to per-region steps*, below).

Rejected: recorded results frozen as current.  A corner count from before
the ROI moved, or from another filter, would read as a fresh one, and the
region filter and the summaries would use it.

## What the user sees

In the Regions tab, under *per-region steps*' own list, a section per run,
folded by default (`CollapsibleSection`), its title the run's name, how many
ROIs it covers and how many of its results are stale for the selected ROI:
*From NPC Analysis · 412 ROIs · 1 stale*.  Inside, a line per step with its
state for the selected ROI (*current*, *stale*, *missing*, *failed*), as the
project's own steps' titles say it (`RegionSteps.show_states`); a *draw*
tick on each step whose plugin draws something; *Add to per-region steps*.

* **Figures.**  The ROI results window has a tab for each of the project's
  steps and for each ticked step of a group, its tab text the label and the
  run's name (*NPC Corners · NPC Analysis*).  The tab looked at is drawn, as
  now: from the row's kept data where the plugin implements `restore`,
  otherwise by running the run's steps on the ROI (below).  The ticks are
  saved with the project (`navigation["draw"]`), so a file opens with the
  same tabs.  Off by default for a run with more than a few steps, on for
  one or two -- to be tried.
* **Stale results stay**, marked stale, in *measured values* and in the
  group's lines.  Selecting an ROI does not measure a group's steps (*measure
  the selected ROI* stays the project's steps'); *Measure this ROI* measures
  what is stale in both, the groups' with their recorded settings.  A
  group's own *Measure all* runs its steps over every included ROI: the
  chain's block again, not its other steps (no segmenting, no summary).
* **Add to per-region steps** appends the group's steps, with their recorded
  settings and labels, to the project's block; from then on they are the
  user's to edit, and the group no longer lists them (a step of the
  project's block with the same label and identity is shown there only).
  Refused, with the reason, when the project's *for each* is an id column.
* **A file** shows the same: its saved block as the per-region steps, and a
  group per run that left results.  Nothing to install on loading.

## How it is built

**A group is a recorded run, not a step.**  A step measured after a filter
measured what the filter left, so drawing or measuring it again runs the
run's steps in order in the ROI's scratch table, as the block did.  The
run's block is `pipeline.block_from_run(run["pipeline"])`, which exists for
scripts.  Which steps of it run is the block's rule: the step asked for and
every step before it that changes the table.

**Which run a table belongs to.**  Tables are keyed by label, and a later
run under the same label replaces rows (the NPC chain's step is called
*NPC Corners* on purpose).  So per table and ROI: its row's step identity is
looked up among the project's own steps first, then in the runs, newest
first, by label and identity; the first match owns it.  The runs list grows
with every run, but a run that owns no row is not shown.  One pass per
selection over the tables that hold the ROI -- as `evaluations` already does.

**The run's name.**  A block marks its run `chain="block <title>"`
(`blocks.py`); the chain's own name does not reach it.  `ChainPlugin.run`
puts its name (`name`, else the path's last part, else the file's stem) on
the steps' context, and the block marks its run `chain="<chain> / <block
title>"`.  A run with no mark is *script*; `scope="site"` runs are the
project's own steps and own nothing here.  Old files' runs keep their
`block <title>` and are shown by it.

**Signatures that can be checked** (fixes 3 and 4).  The run record keeps,
per step, whether it changed the table (`changes_table: true` beside the
step's record in `pipeline`; not inside the record, whose identity signs
the rows).  `evaluations()` and the groups compute a step's signature with
the identities of the steps before it in its run that changed the table --
the run that owns the row, found as above.  A run written before this has
no flag; for it the plugins are resolved and asked (`changes_table`), and a
plugin that is not installed counts as not changing the table.
`evaluations()` returns the stale ones too, marked, and its callers that
want current results only (`results`, `region_results`) filter, so what the
summaries and the filter read does not change.

**What runs where.**  `ROIManagerWindow.evaluate_active` gets the steps to
draw and measure from one function of the project, `browse_steps(roi_id)`:
the project's steps, then each ticked group's run block, each with the
labels to keep.  `ROIProject.evaluate_one` already takes a step list;
a group's is run as its own block (its own scratch, its own `before`), so
the project's steps and a group's never share a scratch table.

**Id columns.**  Unchanged: no figures per cluster (`docs/regions.md`,
"Figures"), and their numbers are in the *Results table*.  The same groups
could head the table's columns later; not part of this.

## Changes, in order

1. **The signature fix**, with a test: a chain block *Drop, Count* over ROIs
   leaves `Count` current in `evaluations`, `results` and `region_results`;
   moving an ROI makes both stale.  `changes_table` recorded per step in the
   run; old runs resolved.  This is a bug today and lands on its own.
2. **Stale results kept**: `evaluations(..., stale=True)` and `latest`
   showing them marked; test that a moved ROI keeps its chain values,
   marked, in *measured values*' data.
3. **The run's name** through `ChainPlugin.run`; test that NPC Analysis's run
   is called so.
4. **`ROIProject.groups(roi_id)`** -- the runs that own rows of this ROI,
   each with its steps and their states -- and `browse_steps`, Qt-free; tests
   on the NPC chain over simulated pores (`smappy.simulate`), with a project
   step of the same label and other settings beside it.
5. **The Regions tab's groups**, the *draw* ticks, *Add to per-region steps*,
   the group's *Measure all*; the results window's tabs from `browse_steps`;
   *Measure this ROI* over both.  GUI tests: after the NPC chain, stepping to
   an ROI with *draw its figures* on shows an *NPC Corners · NPC Analysis*
   tab with a figure; after a save and reopen, the same.
6. **Pages**: the Regions tab's *Controls* (`docs/panels/Regions tab.md`, which
   `test_panel_docs` checks against the labels), `docs/regions.md` ("What a
   region keeps", "Where results live"), the assistant's actions for the new
   buttons (`gui/assistant_actions.py`, or `LEFT_OUT` with the reason), and a
   tutorial line if the NPC tutorial steps through ROIs.

1--3 are small and change nothing one sees but the bug; 4 is the model; 5 is
most of the work.  The slow tier before landing (GUI and pages).

## Open

* The *draw* default: every step of a group ticked, or only one- and
  two-step runs.  Try on NPC Analysis and the DNA-PAINT workflow.
* A run replaced in full by a later run of the same chain leaves the old
  run in `runs` owning nothing; shown never, kept as history.  Whether
  `runs` should be pruned on save is a separate question.
* Settings of a group's step shown read-only on its line (what the chain ran
  with) -- cheap, maybe useful; not in the first version.

## Built, 2026-11-29

In the order above, each its own commit.  Decided while building:

* **The draw default: every step ticked.**  Only the tab looked at is
  drawn, so a tab costs nothing until it is opened; the worry behind "only
  one- and two-step runs" was unfounded.  DNA-PAINT's workflow repeats over
  `cluster_id`, so it shows no group; NPC Analysis has one step.
* **Groups are by name, not by run.**  A group measured again (one ROI, or
  *Measure all*) is logged under the group's mark, so its results stay
  one group; a row's owner is the newest run with its step
  (`ROIProject._owner`).  A step that the project's own steps have (by
  label) is the project's, current or stale -- so a step taken out of the
  per-region steps leaves its rows as *earlier per-region steps*.
* **Runs are pruned** on save and load (`kept_runs`): kept are the runs
  that could have made a stored row -- for each step, the newest run per
  distinct set of table-changing steps before it -- and the newest run of a
  script's steps, which `resolved` falls back to.  A chain that changes the
  table runs on a copy of the project made through `to_dict`, so its run log
  is pruned there too.
* **Measuring a group stores only its own results** (`labels` on
  `evaluate`, `evaluate_one`, `_store`): a filter step before its
  measurement that the project's steps also have is run, not stored.
* **Unsigned rows are stale.**  A row stored without a step and without
  the ROI's data signature cannot be checked, and is marked stale where it
  was silently fresh; the region filter's made-up test rows are now stored
  with their ROI's data.
* **Not built:** settings shown read-only on a group's line; groups at the
  head of the *Results table*'s columns for id columns.
