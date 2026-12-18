---
title: Scanned beam calibration
summary: Fits a scanning microscope's bead scans -- a Gaussian beam's, a top-hat's, a half-moon's, a vortex's -- with a model of its excitation beam, one after another on Fit, and sets their numbers side by side -- the NA, where the beam enters the objective, where the SLM pattern sits, the aberrations.
widget: smappy.calibrate.scanned_window.ScannedBeamWindow
covers: [smappy.calibrate.scanned_window.ScannedBeamWindow, smappy.plugins.scanned_beam.table_row, smappy.plugins.scanned_beam.write_report, smappy.plugins.scanned_beam.export_model, smappy.plugins.scanned_beam.fit_one, smappy.plugins.scanned_beam.open_saved, smappy.plugins.scanned_beam.save_result, uipsf.workflows.scan_beads.beam_of, uipsf.workflows.scan_beads.model_for, smappy.calibrate.stack_browser.StackBrowser, smappy.calibrate.stack_view.StackViewer]
---

## What it does

The window of [Scanned beam calibration](plugin:Localize/Scanned beam calibration),
which its button opens.  The plugin's page explains the model and its
numbers; this page explains the window.

A day at a [scanning microscope](plugin:Panels/Glossary) gives several bead
scans: one with the SLM bypassed (a plain Gaussian beam) and one per
[donut](plugin:Panels/Glossary) pattern.  The window holds them all.  Each is
fitted on *Fit*, and the table under the pages sets their numbers side by
side, so a beam that moved between scans, or a pattern that is off centre in
one, shows at a glance.

**Fits run only on Fit.**  A fit takes a minute or a few.  Adding a scan,
changing a setting or selecting a row never starts one.  *Fit* fits the scans
selected in the list, all of them when none is selected.  The settings are
the same for all; on *auto* the pattern is each scan's own, read from its SLM
label.

**A day's scans, in order.**

1. Add the scans, select the Gaussian scan and press *Fit*.
2. With its row selected, press *Hold this beam in the others*: its NA, iris,
   fill and aberrations go into *beam from* (under *beam*).
3. Select the pattern scans and press *Fit*: each learns only its pattern,
   the bead and the detector, on the Gaussian scan's beam.

The beam before the SLM does not change with the pattern, and a pattern scan
alone confuses some of it with the pattern: an iris and a top-hat off centre
both make the donut lopsided.  Without a Gaussian scan, fit the pattern scans
alone; their numbers are then each scan's own.

## Controls

### bead scans
The scans to fit: Micro-Manager TIFFs of one bead scanned plane by plane, or
Abberior `.msr` files.  An `.msr` holds several z stacks, each usually a
field of beads, and is listed as one line per bead of every stack a laser
lit -- "Zstacks.msr  Ch1 {13}  bead 2" --, numbered brightest first.  A tick
marks a scan fitted in this window.  Selecting one shows it on *Scans*, and
its fit, if it has one, on the other pages.

### Add...
Scans, or a folder of them (its TIFFs and `.msr` files).  Scans can also be
dropped onto the window.

### Remove
The selected scans out of the list; their fits stay in the table.

### Clear
Every scan out of the list.

### SLM pattern
The settings from here down are the plugin's, explained on
[its page](plugin:Localize/Scanned beam calibration).  Fields left empty are
learnt; with a value typed in, the fit holds them at it.

### Fit
Fits the selected scans one after another (all of them when none is
selected), each shown as soon as it is done, with the time left.  With *save
the result* on, each fit is written as `<scan>_beam.json` beside its scan,
and with *report* on its PDF report as `<scan>_beam.pdf`; a bead of an `.msr`
as `<file>_<stack>_b<bead>_beam.json`, `Zstacks_Ch1-13_b2_beam.json`.

### Stop
Stops after the current step.  The scans already fitted are kept.

### Scans
The scans as recorded, one plane at a time: a slider over the scans, one
over the planes.  Before fitting, it shows whether the bead is alone, in the
middle of the field, and in focus somewhere in the stack.  An `.msr`'s bead
is shown in its whole field, every bead of the field ringed with its number
and the selected line's in blue: the ring is the box it is cut with.

### Numbers
The selected fit's numbers in plain words, with the warnings.  A number
marked *(held)* was typed, not learnt; one marked *(from ...)* is held at
another fit's.

### Planes
Data, model and residual, plane by plane.  Residuals that repeat across
planes are something the model misses; stripes along lines are background.
Data and model of a plane share one scale; *global contrast* above the
figure puts every plane on the brightest's, which shows how the light falls
off with z and whether the bead's brightness jumps between planes.

### global contrast
Above *Planes* and *Sections*: off, each plane (or section) on its own
contrast, so that its shape shows; on, one for all.  Only a redraw: nothing
is fitted again.

### Sections
Slices through the bead along z, in x and in y.

### Tilt
How far the focus moves sideways with z, in the data and in the model, and
the fit's deviance per plane.

### Pupil
The excitation pupil's magnitude (the iris, the fill, γ) and its phase in
π, the SLM pattern shown in the phase only; then the aberration over the lit
disc with its Zernike modes, in the form's *aberration units* (nm of
wavefront by default).  Changing the units redraws this page and *Numbers*,
and the next *Save report...* uses them; nothing is fitted again.

### Alignment
Where the iris and the SLM pattern sit in the objective's back aperture, in
µm there and at the SLM.

### Browse stacks...
The selected scan beside its model and the residual, slice by slice in XY,
XZ or YZ, in a window of its own.

### Hold this beam in the others
Puts the selected fit's saved result into *beam from*, so the next fits hold
its beam (it is saved first if it was not).  Empty *beam from* again before
fitting another day's Gaussian scan.

### Open result...
A saved `_beam.json` drawn again with its scan, without fitting: last week's
fits beside today's.  The scan must be where it was fitted or beside the
result.

### Save report...
One PDF of the fits selected in the table (all of them when none is
selected; Shift- or Ctrl-click selects several): the comparison table first,
the table under the pages as it is, then each scan's page -- its name, when
it was fitted, the key numbers, the warnings, the settings changed from the
defaults -- and its five figures.  Results opened with *Open result...* go in
as fitted ones do: a week's scans in one report.

### Export model...
The selected fit as a model file (`_beam.h5`): its settings, its
parameters with their errors, the beam's field at the back aperture and its
intensity around the focus.  uipsf builds the beam again from it, and
SimuFLUX reads the field to simulate a MINFLUX measurement with this
microscope's beam.
