---
title: PSF calibration
summary: Makes the PSF calibration the Spline 3D fitters read, from beads in a z stack, from single molecules on the coverslip in a z stack, or in situ from the blinking molecules of a measurement -- the bead average or a physical model of the microscope's pupil learnt with uiPSF v2 -- or, as a fourth, the curves of an elliptical Gaussian's widths in z that Astigmatic z reads, or, in the 4Pi mode, a 4Pi model for Spline 4Pi from 4Pi bead scans or in situ from a 4Pi movie, and shows what each found and how well it fits.
widget: smappy.calibrate.psf_window.PSFCalibrationWindow
covers: [smappy.calibrate.remote.Learner, smappy.drawn_region.keep, smappy.gui.region_editor.RegionEditor, smappy.calibrate.psf_run.with_region, smappy.calibrate.pupil.half_split_uncertainty, smappy.calibrate.pupil.fit_quality, smappy.calibrate.plots.draw_pupil_fit_quality, smappy.torch_install.command, smappy.torch_install.cpu_build_on_nvidia, uipsf.device.describe, smappy.calibrate.psf_methods.BeadAverage, smappy.calibrate.psf_methods.PupilModel, smappy.calibrate.pupil.run_calibration, smappy.calibrate.pupil.bead_rois, smappy.calibrate.pupil.single_rois, smappy.calibrate.pupil.dual_rois, smappy.calibrate.pupil.spline_calibration, smappy.calibrate.pupil.dual_calibration, smappy.calibrate.pupil.save, smappy.calibrate.saved_run.write, smappy.calibrate.saved_run.load, smappy.calibrate.saved_run.find_sources, smappy.calibrate.pupil.bead_size_warning, smappy.calibrate.pupil.OpticsSettings, smappy.calibrate.pupil.BeadSettings, smappy.calibrate.pupil.learns_tilt, uipsf.diagnostics.figures.coverslip_tilt, smappy.calibrate.core.find_stack_beads, smappy.calibrate.psf_window.PSFCalibrationWindow, smappy.calibrate.pupil.estimate_seconds, smappy.calibrate.psf_methods.LearningProgress, smappy.calibrate.model_views.average_views, smappy.calibrate.model_views.pupil_views, smappy.calibrate.model_views.draw_model_vs_data, smappy.calibrate.model_views.planes, smappy.calibrate.stack_browser.StackBrowser, smappy.calibrate.stack_view.StackViewer, smappy.calibrate.pupil.covered_z_nm, smappy.calibrate.psf_methods.InSitu, smappy.calibrate.psf_methods.EllipticalGaussian, smappy.calibrate.elliptical.bead_widths, smappy.calibrate.elliptical.align_beads, smappy.calibrate.elliptical.calibrate_widths, smappy.calibrate.elliptical.save_path, smappy.calibrate.elliptical.EllipticalCalibrationSettings, smappy.calibrate.insitu_run.run_insitu, smappy.calibrate.insitu_run.movie_rois, smappy.calibrate.insitu_run.block_order, smappy.calibrate.insitu_run.enough, smappy.calibrate.insitu_run.start_astigmatism, smappy.calibrate.insitu_run.held_pupil, smappy.microscope_db.gamma_of, smappy.calibrate.insitu.quotas, smappy.calibrate.insitu_run.insitu_spline, smappy.calibrate.insitu_run.InSituModelSettings, smappy.calibrate.insitu.InSituSettings, smappy.calibrate.insitu.select, smappy.calibrate.insitu_views.draw_z_bins, smappy.calibrate.insitu_views.draw_rounds, smappy.calibrate.insitu_views.model_vs_data, uipsf.workflows.insitu_rounds.calibrate_insitu, uipsf.workflows.insitu_rounds.coverslip_edge, uipsf.workflows.insitu_rounds.focus_from_data, uipsf.workflows.insitu.twin, smappy.calibrate.psf_methods.FourPiPupil, smappy.calibrate.psf_methods.FourPiAverage, smappy.calibrate.psf_methods.FourPiInSitu, smappy.calibrate.fourpi_insitu.run_insitu, smappy.calibrate.fourpi_insitu.choose, smappy.calibrate.fourpi_insitu.cut, uipsf.workflows.fourpi_insitu.learn_insitu, uipsf.workflows.fourpi_insitu.localise, uipsf.workflows.fourpi_insitu.outliers, smappy.calibrate.psf_methods.for_mode, smappy.calibrate.fourpi_beads.average_model, smappy.fourpi.iab_from_beads, smappy.calibrate.fourpi_beads.scan_beads, smappy.calibrate.fourpi_beads.read_scan, smappy.calibrate.fourpi_beads.scan_layout, smappy.calibrate.fourpi_beads.scan_step_nm, smappy.calibrate.fourpi_beads.find_spots, smappy.calibrate.fourpi_beads.scan_facts, smappy.calibrate.fourpi_beads.bead_fits, smappy.calibrate.fourpi_beads.FourPiBeadSettings, smappy.calibrate.psf_methods.MoleculeStack, smappy.calibrate.psf_methods.MoleculeElliptical, smappy.calibrate.psf_methods.methods_of, smappy.calibrate.molecule_stack.molecule_rois, smappy.calibrate.molecule_stack.read_file, smappy.calibrate.molecule_stack.stage_z_um, smappy.calibrate.molecule_stack.split_sweeps, smappy.calibrate.molecule_stack.width_curve, smappy.calibrate.molecule_stack.contrast_focus, smappy.calibrate.molecule_stack.crossing_focus, smappy.calibrate.molecule_stack.detect, smappy.calibrate.molecule_stack.select, smappy.calibrate.molecule_stack.draw, smappy.calibrate.molecule_stack.illumination_radius, smappy.calibrate.molecule_stack.molecule_widths, smappy.calibrate.molecule_stack.MoleculeStackSettings, smappy.calibrate.molecule_dual.dual_molecule_rois, smappy.calibrate.molecule_dual.registration_from_molecules, smappy.calibrate.molecule_stack_run.run_molecule_stack, smappy.calibrate.molecule_stack_run.spline_range, smappy.calibrate.molecule_stack_run.estimate_seconds, smappy.calibrate.molecule_views.draw_selection, smappy.calibrate.molecule_views.draw_z_check, smappy.calibrate.molecule_views.draw_foci, smappy.calibrate.molecule_views.model_vs_data, smappy.calibrate.focal_planes.focal_planes, smappy.calibrate.focal_planes.widths_px, uipsf.diagnostics.field.field_maps, uipsf.diagnostics.field.map_items, uipsf.diagnostics.field.pair_vector, uipsf.diagnostics.figures.draw_field_maps, smappy.calibrate.pupil.hold_gamma, uipsf.model.build.spec_held, uipsf.workflows.molecule_stack.learn_molecule_stack, uipsf.workflows.molecule_stack.z_check, uipsf.workflows.molecule_stack.molecule_chunk, uipsf.model.geometry.CoverslipStackGeometry]
---

## What it does

A 3D fit needs to know what one molecule looks like at every height, the
*point spread function* (PSF).  This window makes that calibration from one of
three samples (*sample*), each offering the methods that fit it (*method*):

* **beads in a z stack**: fluorescent beads on the coverslip, imaged while the
  objective steps through focus.  Methods: the **bead average** -- the beads
  aligned onto one another, averaged and smoothed, the
  the old bead calibration's method, explained on
  [its page](plugin:Panels/Bead average) -- the **pupil model (uiPSF)**, the PSF learnt as a **model of
  the optics**, explained here, and the elliptical Gaussian;
* **molecules on the coverslip in a z stack**: single dye molecules stuck to
  the coverslip in blinking buffer, imaged through repeated z sweeps.  The
  pupil model learnt from them, and the elliptical Gaussian (*Molecules on the
  coverslip*, below);
* **blinking molecules in the sample (in situ)**: the pupil model learnt from
  the blinking molecules of a measurement itself, at one focus
  (*pupil model (in situ)*: *In situ*, below).

The pupil model writes the same kind of file from all three and hands it to
the same fitter, so they can be compared; the in situ one is valid at the
focus the data were imaged at.  One method makes no PSF at all:

* **elliptical Gaussian**: how the two widths of an elliptical Gaussian fit
  change with z, for [Astigmatic z](plugin:Analysis/After fit/Astigmatic z),
  which turns the widths of Gaussian 2D's *elliptical* fit into z
  (*Elliptical Gaussian*, below).

The pupil model: the light from a point is collected by the objective, and
everything the microscope does to it -- the astigmatism of a cylindrical lens,
the objective's own aberrations, the refractive indices it passes through --
is described by the objective's **pupil**, a disc whose phase is written as a
sum of Zernike modes (standard shapes such as astigmatism, coma or spherical
aberration).  From the pupil the PSF at any height follows by the physics of
light, so the model is smooth without smoothing and also holds where the beads
were noisy.  The method is uiPSF (Liu et al. 2024,
[doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x));
this is its re-implementation in PyTorch (uiPSF v2), run inside SMAPpy.

Its input is the bead calibration's: z-stacks of sub-diffraction fluorescent
beads, imaged while the objective steps through focus.  Its output is the same
kind of [spline calibration](plugin:Panels/Glossary) file, so
[Spline 3D](plugin:Localize/Spline 3D) and
[Spline 3D 2C](plugin:Localize/Spline 3D 2C) read it as they read a bead
average, and beside it the model itself, which can start the next calibration
of the same microscope.

Use it to calibrate for fitting, and to look at the microscope: every run
shows the aberrations with their uncertainties and where the model and the
data disagree.  Untick *save model* to only look.

A calibration goes in two steps.  *Detect beads* finds the beads, rings them
on the *Stacks* page and says how many there are and, for the pupil model,
about how long learning them will take and how much memory it will hold at
most -- so a run of an afternoon is never started by accident.  The memory is
measured, not guessed: the model's work for one bead is run once and what it
held is read from the system (the graphics card's own count on a Mac's GPU
or a CUDA card), and learning then takes as many beads at a time as fit in
80 % of the memory free at that moment -- half of the graphics card's free
memory on a CUDA card -- counting each at 1.25 times what one bead held.
Where even one bead does not fit, it is computed in smaller pieces (fewer
Jacobian columns at once) until it does, and the line says so if it never
does.  On a CUDA card the memory said is the card's own.  After a run the
summary says when the card's memory ran out and its driver used system
memory instead, which Windows does rather than fail, and which makes
learning many times slower.  More memory only lets more beads go at once, which is hardly
faster: 19 beads of 100 slices of 27 × 27 pixels on a laptop's GPU took 40 s
in fours, about 2 GB a bead, where all at once had filled 32 GB and swapped.
When a run ends, the memory it used is handed back to the computer.  *Calibrate* then learns from them; pressed first, it
detects too.  Pressed again after a change, it calibrates with the settings
as they are then.  A bar shows how far the run is and about how long it has left.

The pupil model needs PyTorch, an optional part of SMAPpy.  Without it, or
with one too old, *Install PyTorch* installs the right build for the computer
(for Apple's GPU, an NVIDIA card or the CPU) into the Python running SMAPpy;
the window also shows the command to type instead.  The bead average works
without it.  It uses the
GPU where PyTorch finds one (NVIDIA, or Apple's), and the line *Detect* writes
says where: *learnt on the graphics card*, *on Apple's GPU* or *on the CPU*.
A PyTorch built for the CPU only on a computer with an NVIDIA card -- a plain
`pip install torch` on Windows brings that one -- works, several times
slower; the window says so and offers *Install PyTorch* to replace it with
the card's build.

## How it works

This section and the next describe the pupil model from beads; in situ
learning has its own section after them, and the bead average's are on
[its own page](plugin:Panels/Bead average).

**Looking at the stacks.**  The *Stacks* page shows each added file as it was
recorded, one plane at a time, with a slider for the file and one for the
plane.  After *Detect beads* each bead found is ringed and numbered with its
row in the table: cyan, or red for one *too dim* or a *double?*; after a
calibration the ring's colour says whether it was used (blue), excluded
(grey) or rejected (red).  A mark made in the table and not yet applied by
*Calibrate* dashes the ring, in the colour it will take.  Clicking a ring
selects the bead.  Molecules' z sweeps and in situ's movies are shown frame
by frame instead: every frame until the molecules are detected, then only
the frames they were found on, each ringed on its own frame.  A z sweep's
frame also shows its sweep and the stage's z, read from the file's
metadata.  Each plane has its own contrast, unless *same contrast in
every plane* is ticked: then one contrast for the whole stack shows how the
beads dim away from focus.

**Where to look.**  Dim beads at the edge of the field, a clump, scattered
light along a split chip's seam: a *fit region* drawn on the *Stacks* page
keeps them out, as the fitters' fit region does on their Preview, and in the
same way.  Press *fit in: rectangle* or *leave out: rectangle* above the
plane and drag; a right-click on a button chooses an ellipse or a polygon
instead.  Drawn shapes stay editable -- drag a handle or the inside, or
right-click one to change it or delete it -- and a right-click on empty space
offers *clear all regions*.  Spots are found over the whole image, then only
those inside a shape to fit in (anywhere, when there is none) and in no
shape left out are used.  The region holds for every method -- the beads,
the molecules on the coverslip, in situ and the 4Pi scans -- and for every
file, in the files' pixels.  On a split chip a shape drawn on one channel is
copied onto the other, where the same part of the sample lies.  Drawn after
*Detect beads*, it marks the beads it leaves out at once (dashed, *exclude on
Calibrate*) and lets them in again when it is changed, so *Calibrate* uses it
without detecting again; in situ, which marks nothing, says to detect again.

**Finding the beads** is the bead calibration's own: the same detection, the
same settings under *beads*, the same verdict on each bead's brightness.  Of
that verdict only *too dim* is applied here, before learning: a spot much
fainter than the typical bead (below it divided by the square root of
*brightness range*; the typical bead is the median weighted by each spot's
light, so a crowd of specks does not pull it down) is a speck, not a bead,
and its fit would be noise.  A pair of two channels is judged by its light
in both together.  Specks do not cost a bead its isolation either, so a lower
*threshold* finds more beads rather than fewer.  A second bead the detection's
smoothing merged into the first costs it its isolation, and a bead whose shape
is far from the others' -- two beads closer than any search can split -- is
marked *double?* and excluded on Calibrate, a dashed red ring, where space
lets it in again -- in two channels a pair, when either channel's bead is one (the bead calibration's page says how both are found).  A
*too bright* bead is kept and judged by its fit, which shows a doublet.  The camera's numbers come from the camera database, as a fit of
the same files would take them.

**Cutting** one box of raw pixels around each bead, converted to photons, with
saturated pixels left out of the fit rather than the bead dropped.  The first
slice of every stack is left out: on real data it is often brighter than the
rest.

**Estimating the time.**  After detection the model is built for these beads
and its image of one bead is computed a few times and timed, which takes a
few hundredths of a second.  Learning costs about two such images per bead and
per fitted number (the pupil's modes, the blur, each bead's position,
photons and background), measured on simulated beads at Zernike orders 3 to
8, so the estimate is that time × 2 × the beads × the numbers.  It is good to
about a factor of two: the number of iterations a fit needs depends on the
beads.

**Choosing beads by hand.**  The detected beads are listed in the table at
once.  A bead marked there (*Exclude / include*) is left out of the next
calibration -- or, after one, for the pupil model a rejected bead let in.
Press *Calibrate* again to apply the marks.  A bead excluded (or included) by
hand stays so through every later *Calibrate* until its mark is withdrawn, as
long as the beads are not detected again.

**Learning** fits one model to all beads at once: the pupil's phase as Zernike
modes and its magnitude (shared), an extra blur of the image (shared), and each bead's position,
brightness and background.  It runs in two stages, the low orders first, then
all of them.  With *start from*, a previous model of the microscope starts
the first stage: its low orders move with the beads before the higher ones are
freed, which saves a third to half of the time and is safe even from a model
of another camera.  For two channels the transformation starts from where an
elliptical Gaussian fit puts each bead in both channels, slice by slice --
closer than the bead centres the detection pairs, and never from the previous
model's, which a splitter can lose between sessions -- unless too few beads
give a position in both.

**Rejecting beads** by their fit: a bead whose residuals, brightness or
position stand out from the others by more than *rejection (k)* robust
standard deviations is left out, and the model is learnt again without it.
The table says which beads were used and why the others were not.

**Checking**, after every calibration without a button.  The fit quality
fits every slice of every bead with the saved spline by the [Spline 3D](plugin:Localize/Spline 3D) fitter itself, as
the bead average's fit quality and SMAP's bead calibration do: what a
localisation with this calibration will see.  Each bead becomes a curve of
fitted z against frame; a bead whose curve jumps or bends away from the
others is one to exclude, and clicking its curve selects it in the table.
For dual colour each pair is fitted by [Spline 3D 2C](plugin:Localize/Spline 3D 2C)'s
global fit, both channels at once with one position and one z, as the data
will be.

Then the model is set against the data (*Model vs data*): every bead is
moved onto the model -- each slice to the height the fit found for it, the
image shifted by the bead's fitted x and y in each channel -- with its
background removed and divided by its photons.  The model of the same bead
is moved the same way, so the residual shows the misfit and never the
alignment.  The average of the used beads is shown, or one bead alone.  For
the bead average the data is its average before smoothing and the model the
smoothed PSF the spline is made from.

**The ends of the stacks.**  Each bead sits at its own height, so its slices
cover the stage's range shifted by it, and at the top and bottom only some
beads remain.  The pupil model keeps to the range every used bead covers: the
spline on *auto* reaches that far, *Model vs data* shows only those planes,
and the fit quality leaves out the slices of a bead beyond the spline.  The
bead average crops its average the same way.

**Saving.**  With *save model*, the model is turned into a spline: the PSF of a
point on the central pixel is computed on a grid through the z range every
used bead covers,
each pixel as the model saw it when it learnt, and normalised as the bead
average is.
The calibration goes beside the stacks, named as the bead calibration names
it, with the model inside the same file, and goes to the fitter.  One file:
the spline cannot be copied without the model it was drawn from, which
Spline 3D's *focus* and in situ read, and *start from* starts from.  A calibration
saved before November 2026 has its model in a `.uipsf.h5` file beside it;
that is still read.

**What the file keeps of the run.**  For the pupil model and the bead average,
one channel or two, the calibration also keeps what this window showed of it,
so that *Open calibration...* can show it again when its beads are long gone:
the settings of every section the method read, where each bead stack was
(its path, its path from the calibration's folder, its size), the bead table
and where each bead was, the averaged data and model of *Model vs data*, the
fit quality, where the spline is narrowest in x and in y (*CRLB*), and, for
the pupil model, its bead map and the *start from* model it began with; a
field-dependent model's *Aberration map* is drawn again from the model and
the bead positions the file holds anyway.  A few hundred kB, written after every save, *Save
as...* and *Uncertainty from halves...*.  A single bead's own volume is not
kept: it is the stacks', and comes back with them.  A *4Pi* calibration from
beads, the pupil model's or the bead average's, keeps what its own pages draw
from: the beads fitted back (*z against the stage*), each bead's centre and
its row through the centre in the data and the model (*Model vs data*), the
modulation curves, the *Parameters* table and the two objectives' pupils
(*Pupils*) -- not the beads' boxes, tens of MB, which come back with the
scans.  4Pi in situ keeps no run: it is a movie's.

## In detail

The model is vectorial and high-NA: the pupil field carries the dipole
emission's polarisation through the immersion, coverslip and sample media
given under *microscope*, and the image is taken at each camera pixel's
centre.  The pixel's width blurs the image too, by its size / √12 (30 nm for
105 nm pixels), which the model always adds under the learnt blur, so that
*blur σ* is what blurs the image beyond the pixel.  Every camera integrates
over its pixels, so there is no setting to leave it out; a script that
reproduces a model learnt before November 2026, without it, can
(`PSFModelSettings(pixel_blur=False)`).
**The coverslip.**  Between the sample and the immersion lies the coverslip,
with its own refractive index (*coverslip index*) and thickness (*coverslip
thickness*).  The objective is corrected for one thickness, its design
thickness: 170 µm, or what the microscope's entry gives for its objective
(`coverslip_design_um`).  With an oil objective the coverslip is the immersion
-- glass and oil have the same index -- and neither thickness changes
anything.  With a water or silicone objective the coverslip is a layer of its
own: a thickness other than the design's leaves a spherical aberration (what
a correction collar takes out), and a coverslip tilted against the optical
axis leaves mostly coma.  The thickness is held at its value, never learnt:
the few micrometres a coverslip varies give a spherical aberration that is the
same at every depth, which the pupil's Zernikes take up anyway.

**The coverslip's tilt** -- t_x and t_y, the angles about the two axes -- is
learnt with *learn coverslip tilt*, beside the pupil.  Its prior is a normal
distribution about 0 with a standard deviation of 0.05 rad (about 3°): it
only keeps the tilt at 0 where the data say nothing.  The tilt also moves the
image sideways; that shift is taken out of the model, so the positions stay
where the images are and the PSF stays centred for the spline.  Who sees the
tilt:

- *Beads with an oil objective* see none: nothing but immersion lies between
  them and the objective.  The choice is not offered then.
- *Beads with a water or silicone objective* see it through the tilted glass
  plate: about 1.1 rad of coma (Noll 8) and 0.3 rad of secondary coma (Noll
  16) per degree through 170 µm, the same at every height.  The same coma
  could be the objective's own, so the two are told apart only by the
  parts of the tilt's phase that the pupil's Zernikes up to *Zernike order*
  cannot hold: read the tilt with its uncertainty.
- *Molecules in situ* see it through the glass-to-sample interface, more the
  deeper they lie (with oil, 1° gives about 0.18 rad of coma at 1 µm deep and
  none on the coverslip).  Because it grows with depth, in situ learning
  tells it apart from the pupil's own coma; on simulated molecules from 0 to
  1.5 µm deep, a tilt of 2° was found to ±0.15-0.2°.

A tilt makes coma, linear in the angle; astigmatism only at second order
(0.02 rad at 2°, 1 µm deep, oil), so a tilt cannot explain a large
astigmatism.  A model with a tilt, or with a coverslip off its design
thickness, is saved as a version-3 model file, which older SMAPpy refuses
rather than reading without the tilt.

The likelihood is Poisson with the camera's read noise added as a shifted
Poisson, SMAPpy's own fitters' likelihood; with EM gain, the excess noise
factor 2.  Slices closer than *largest z step* (50 nm) are thinned for learning,
and with *learn z range* only the slices that near the focus are kept.  The first
stage frees the modes up to radial order 4 and stops early; the second frees
all of them up to *Zernike order* (auto: 6, and for beads and molecules on the
coverslip third-order coma and spherical as well).

The pupil magnitude is by default the *minimal* model: rotationally
symmetric and physical, a few numbers that mean something.  It is
cos θ^γ -- θ the angle of the ray in the immersion, γ learnt, the shape an
apodisation that falls towards the edge of the pupil has -- times, when the
sample's index is below the NA, the light beyond the critical angle damped as
from an emitter a height h above the glass, exp(−2πκh) with
κ = √((ρ·NA)² − n²)/λ (h learnt, in nm, with *SAF damping*; the spline for
single molecules is drawn with h = 0), times the aperture, a cutoff at the
objective's NA.  The pupil is sampled a little beyond the NA (1.51 for 1.50),
so that the aperture is this cutoff and not the edge of the sampling, which
on M5's beads cut light the data wanted.  On M5's 100 nm beads γ was 0.32–0.41
in both colours, both media and with and without the 3D lens.  An asymmetric
magnitude is left out: learnt freely it gains likelihood on every set, but
held at what the other sets learnt it costs as much as it gained -- it
follows the acquisition, not the objective.

*minimal, γ held* is the same pupil with γ not learnt but held, as in situ
holds it: from *start from* when that is a minimal model (with the NA it
learnt, if it learnt one), else from the pupil kept with the beads'
microscope, else from the microscope's entry (its *gamma*).  With none of
these the run stops and says so: a γ chosen to be held is never guessed, and
*minimal* learns it.  It is for beads that do not determine γ well -- few or
dim beads, a short stack -- or to compare calibrations of one objective at one
γ; γ is the objective's, the same over days and colours (on M5's beads
0.32–0.41).  The ring's h is still learnt; *learn NA* still learns the NA,
now against the held γ, which a held NA with a learnt γ never does
(γ and the aperture trade).  The molecules on the coverslip offer it too; 4Pi
does not.

The magnitude can instead be 1 plus Zernike modes: all of them up to the
order (*Zernike*), only the rotationally symmetric ones (*symmetric Zernike*:
Noll 4, 11, 22, ...), or none, so that only the apodisation of the objective
remains (*fixed*).  The blur beyond the pixel's is a Gaussian, one σ (*round*,
the default) or σ for x and y (*free*), learnt, or held at *blur σ* (*fixed*);
held at 0, the image is blurred by the pixel alone.

**The stage's drift** (*drift*, under *more*): a lateral drift of the stage
through each stack, *linear per stack* -- the beads of a stack shifted by a
rate (nm per µm of the stage's travel) times the slice's z, a rate per stack
-- or *free per slice*, a shift of every slice shared by all beads.  Unmodelled,
a steady drift reads as coma, which also moves the image through focus.  On
M5's beads every stack drifted the same way, 5–54 nm per µm, and a linear
drift per stack took the beads' lateral bias from 2.4–7.2 nm to 1.3–2.5 nm
with two numbers per stack.  The drift follows the time since the stack
began, not the stage's z (stacks starting at different heights drift alike
from their start), and bends where it settles; a free drift per frame follows
that, but the PSF it gives is the linear one's -- coma within 0.5 nm, σ
within 0.1 nm, γ within 0.01 -- where no drift biased the coma by up to 5 nm.
So *linear per stack* is the default.

Bead rejection scores each bead from the learning fit itself: its mean
deviance per pixel (about 1 where the model is right), |log| of its photons
against the median, its distance from its box's centre and the fraction of
its pixels that were saturated.  A score more than *rejection (k)* robust
standard deviations (1.4826 × the median absolute deviation) above the median
rejects the bead, with floors so that near-identical beads are not rejected
for tiny differences; *include* and *exclude* in the table always win.

The spline is sampled on the knots of SMAPpy's spline grid, a pixel apart,
each pixel sampled as in learning, at its centre, with z steps of *spline z step*
(auto: the stacks' step) through ± *spline z range* (auto: the stacks'
range).  One channel: clipped at zero and scaled so that the brightest plane
sums to 1.  Two channels: both sampled on one z grid and scaled together, so
that each channel's share of the light is the learnt one.  The pixels are not
integrated again: the model's blur already holds them, and integrating once more
widened the spline's PSF, which pulled Spline 3D's z in by 1 % and bent it by
up to 7 nm against the model's own localisation of the same beads.

**The focal separation** is read from the saved spline, at its planes (all
but the outermost), as the fitter evaluates it in its 13 px box: the PSF
summed onto x and onto y, a Gaussian with an offset fitted to each profile
(the offset takes the defocused rings and wings a second moment would count
as width), the plane of the least σ refined by a parabola through it and its
neighbours on a fifth of the plane spacing.  A minimum at an end of the range
is none.  On simulated beads with the focal lines 600 nm apart it found 612 nm.

**The aberration map** evaluates the field's polynomial on a grid of up to
25 points along the longer side of the used beads' span, adds it to the
centre's coefficients and draws each place's pupil phase, held modes
included; the RMS is the phase's spread over the aperture.  A pair of modes
of one radial order n and azimuthal order m (cos mφ, sin mφ, coefficients
c and s) is one aberration of size A = √(c² + s²) turned to θ = atan2(s, c)/m:
for astigmatism (m = 2) the axis along which the wavefront is advanced, for
coma (m = 1) its direction.  A family's variation is its largest departure
over the grid from its mean.

In *Model vs data* the beads' images come from the learning itself: the used
beads' fitted positions, photons and backgrounds, and the other beads
localised on the final pupil.  Each slice goes to the emitter's height in it
(stage drift and z scale included) by linear interpolation onto the slices
learnt from; x and y are shifted by the bead's mean position over its
slices, in each channel where the transform puts it.  Planes outside a bead's
own slices are left blank, and only the planes every used bead reaches are
shown.  The XY planes shown are 100 nm apart, or 150 nm when 100 nm would
need more than nine.  Each image is scaled to its own peak, the residual
symmetric about zero.

The covered range is the highest of the used beads' lowest emitter z and the
lowest of their highest, from the fitted geometry; the spline's *auto* range
is the nearer of its two ends about focus.  A slice of the fit quality is left
out when the nominal z plus the bead's offset (the median of fitted − nominal
over its central slices) lies beyond the spline.

The progress bar's fraction during learning is how far the fall of the
objective per iteration has come from the first iteration's to the solver's
tolerance (10⁻³), on a log scale: a fit's gain falls roughly geometrically,
and how many iterations it will need is not known in advance.  The low orders
are its first 45 %, all orders the next 45 %, the fit quality and the model
views the rest.  The time left is the time so far scaled by what is left.

The fit quality fits every bead, used or not, so a rejected bead's curve
shows why.  The fit box is the bead box less two pixels a side; the camera's
read noise is added to the data as the learning's likelihood does; each slice
is started from five heights and the best likelihood kept, so an ambiguous
PSF shows as jumps.  The *centred error* removes each bead's own offset (its
height on the coverslip is not known), leaving the curve's distortion.  For
dual colour each slice of a pair is one global fit: x, y and z shared, the
secondary channel placed where the learnt transform puts it and the photons
free in each channel, so a wrong transform or channels whose z disagree show
as they would in the data; one z per pair, and the photon ratio beside it.

## Elliptical Gaussian

The simplest 3D for an astigmatic microscope needs no PSF model: fit every
spot with an elliptical Gaussian, which measures its width in x and in y, and
read z off how those widths change with z.  This method measures that change
on the same bead z-stacks (Huang et al. 2008,
[doi:10.1126/science.1153529](https://doi.org/10.1126/science.1153529)).

**1. The beads** are found as the bead average finds them (*beads*), the
too-dim ones left out as there.

**2. Every plane of every bead** is fitted with the elliptical Gaussian of
[Gaussian 2D](plugin:Localize/Gaussian 2D), in a box of *fit box* pixels
around the bead.  The box should be the one the data are fitted in: a
Gaussian fitted to a PSF that is not a Gaussian finds widths that depend on
the box.  The camera's conversion turns the beads into photons, so the widths'
errors are those a real fit reports, and its pixel size turns them into nm.

**3. The beads are put onto each other.**  Beads on a coverslip are not all
at one height -- a tilted coverslip moves them by tens of nanometres across
the field -- so each bead's z is moved to put its own round spot, where its
two widths are equal, at 0.  A bead whose widths never cross in the stack is
not used.  z is the height in the sample: the objective raised by dz leaves
the bead dz below focus.

**4. One curve per axis** is fitted to all the beads' widths, weighted by
their errors,

$$s(z) = s_0 \sqrt{1 + u^2 + A u^3 + B u^4}, \quad u = \frac{z - c}{d}$$

where $s_0$ is the narrowest width, $c$ the focus of that axis and $d$ how
far from it the width has grown by $\sqrt{2}$.  $A$ and $B$ are the two
terms Huang added for what a real objective does beyond a perfect beam; with
*higher orders* off they are 0.  A bead that touched another, or a plane
whose fit failed, is not allowed to pull the curve: the fit's loss grows only
linearly beyond three errors.  z is then moved once more, so that 0 is where
the curves cross, and the range of the beads is the range the curves are
trusted over.

It takes seconds and needs no PyTorch.  Its file, `<name>_astigz.h5` beside
the stacks, is handed to Astigmatic z -- the step of Gaussian 2D's *after the
fit* -- and never to a fitter's model: it is not listed for the fitters'
*auto*.  Its pages are *Widths in z* -- every bead's widths
over the curves, the selected beads ringed -- and *z from the widths*: each
bead plane's widths turned back into z by Astigmatic z's own method, against
the z it was taken at, and the error it reports there.  A good calibration
scatters a few nanometres about zero near focus and more towards the ends,
with no trend; a trend means the curves miss the beads, and the table's
*residual (nm)* says which bead misses most.

## 4Pi

In the *4Pi* mode the window makes the model
[Spline 4Pi](plugin:Localize/Spline 4Pi) reads, from 4Pi bead scans.  A 4Pi
microscope sees each molecule through two objectives, in four phase images.

**1. The scan comes in as the fitter's data do,** through the channel layer:
a Hamamatsu DCIMG z stack with the four images on one chip, MATLAB
quadrant files, or a folder written by the Vienna 4Pi's own software (an
OME-TIFF per z step and a `metadata.json` beside them).  *channels* says where the images are: the
quadrant files' own layout, the microscope's from the microscope database
(or, without one that fits, the rectangles the 4Pi software recorded), typed
corners, or the 4Pi-SMS design.  The 4Pi software's folders also bring the
camera, the microscope and the z step, so nothing has to be typed; a scan
it took with one objective's shutter shut has no fringes and is calibrated
in the *Single channel* mode instead, one image at a time (draw its
rectangle as the *fit region*).  The calibration keeps how the microscope was set for the scan -- the
arms, the filter, the deformable mirrors -- and the fitters warn when a movie
was taken otherwise: the pupil learnt holds what the mirrors applied.  Scans
that differ in one of these are calibrated together, with a warning, and the
calibration then leaves it unknown.  A scan may have phase steps of the deformable
mirrors at every slice (*mirror steps*), or one phase per slice, as a scan
that only moves the stage has.

**2. The beads** are found on the first channel's image, summed over the
whole scan, where the interference averages out: every peak above *peak
threshold* of the brightest one and above the noise.  A bead is left out
when its neighbours put more than 5 % of its own light into its box
(*isolation* on *auto*): a much dimmer bead beside the box costs it nothing,
and of two beads close together the brighter may stay.
A bead brighter or dimmer than the median one by more than *outlier factor*
is marked excluded in the table, where it can be let in again.  The channels are
registered from the same images (an affine map from a few beads, a
projective one from eight or more, a shift where the beads all sit in one
place), or, by *registration*, from a field of beads or a saved
registration; every channel's box (*box*) is cut where the registration
puts the bead.  A file in a scan's folder that the channels do not fit (a
crop of one channel saved beside the scan) is left out, and the progress
says so.

**3. The model,** by the method:
- **pupil model (uiPSF):** uiPSF's 4Pi pupil model.  One pupil per objective,
  shared by the channels.  The two arms' fields are added with each
  channel's phase offset, coherence and arm balance, and each bead has its
  own phase.  The extra blur is round, one σ for x and y: a blur wider in x
  than in y is astigmatism, which belongs to the pupils.  It refines the maps between the channels itself, starting from the scan's registration, which measured every bead the scan shows: away from the beads it learns from, the maps stay near that start.  When those beads are fewer than three, or cover less than a third of the channel's width or height, the run warns that the maps are only extrapolated elsewhere: lower *peak threshold* or take a scan with beads over the whole field.  The saved
  model is rendered from it at three phases and separated into the
  incoherent part I and the interference A, B, demodulated by the fringe
  period the model itself shows.  The bead's size (*bead diameter*, 40 nm by default) is taken out:
  its dyes sit at different heights, each at its own point of the fringe,
  which lowers the interference a point emitter would show -- by 2–4 % for
  40 nm, 13–22 % for 100 nm.  The saved model is a point's.  Its *Pupils*
  page shows each objective's phase (in the *units* chosen above it) and
  magnitude, a row each, their Zernike coefficients beside them, the key
  aberrations (astigmatism, coma, spherical) in colour, and a third row,
  what the two leave together: the upper
  pupil turned through the centre, as it sees the emitter from the other
  side, added to the lower one -- zero where the two arms make the same PSF
  at every height.  The deformable mirrors' opposite astigmatism cancels
  there; equal comas do not.  The images alone cannot tell which objective is
  which, so *lower* and *upper* may be exchanged; the sign of each one's
  astigmatism does not depend on that.  The learning runs twice, from two
  opposite misalignments of the objectives, and keeps the better fit, because
  from one start alone it can stop at a poorer one.
- **bead average:** I, A and B solved from the beads themselves, with no
  physical model.
  - Each bead's box is moved onto the bead to a fraction of a pixel, its
    background taken off, and its brightness scaled to the beads' mean.
  - The phase of every bead at every slice comes first, from the beads'
    brightness at their centre: the stage moves the phase along the scan,
    each bead sits at its own phase, and the mirror steps add theirs.
  - At every pixel and height, a least squares over the beads and steps
    then gives each channel's own I, A and B.  That needs the phases spread
    round the circle.  Mirror steps always spread them; without steps it
    takes beads at different phases.  Where they are not spread enough, the
    four channels are taken to share one PSF, differing only in brightness
    and phase offset, and solved together.
  - The model is smoothed along z by 60 nm.  A model of a few beads carries
    their noise, and a noisy model claims precisions it does not have.
  - Seconds to a couple of minutes, no PyTorch.

**Which way is up.**  In a 4Pi the objectives are fixed and the stage moves the
sample, so z is the height in the sample: a molecule nearer the upper objective
has the larger z.  The direction in which a scan ran is read from its files, and
scans that ran in opposite directions are refused together.  A model calibrated
before 2026-12-17 has z upside down; *Spline 4Pi* says so when it is used, and
calibrating the beads again puts it right.  A stack taken with one objective
shut is calibrated as *single channel*, and its z grows away from the
objective that was open: upwards for the lower one, downwards for the upper.

The model is saved with the channel layout its maps belong to, as
`<name>_4pi.h5` beside the scans.

**Which to use.**  On the 4Pi-SMS example's five beads (a scan without
steps, their phases too close for a model per channel), both models fit the
example's Nup96 movie.  The bead average fits its pixels better (a
likelihood per pixel of −0.66 against −0.75).  But its precisions are too
small: its envelope's z scattered 2.5 times its error, the pupil model's 1.1
times.  The pupil model's errors can be taken at their word; the bead
average is a check of it that assumes no optics, and the better choice the
more beads, and the more phases, the scan has.

The pages are *Model* -- each channel's I, A, B or modulation |A, B| / I
through focus, the channels on one colour scale, and the modulation at the
centre -- and *z against the stage*: every bead fitted back
with the saved model, the envelope's z and z from the phase, each less the
stage.  A good model gives a flat line for the envelope's z, a few tens of
nanometres wide, in the model's z range.  It should give a flat line for the
phase's z too.  If the phase's z runs at a slope, the model's fringe period
is not the beads': for the pupil model, the emission wavelength under
*microscope* is likely off.  On the 4Pi-SMS example data, 680 nm made z from
the phase run 7 % steep.  The bead average fits back to its own beads almost
perfectly, so this page says little about it.

**The fringe period is checked.**  After the pupil model is learnt, the
window measures the fringe period the beads show on their own, with no optics:
the same fit of each bead's brightness through the scan the bead average
starts from, on the eight brightest.  If the model's period differs from it by
more than 8 %, a line under the detection says so, with both periods and
the emission.  A smaller difference is not a sign of the wrong optics: with
its own optics uiPSF's example learnt 264 nm against its beads' 251 nm.  A pupil model cannot learn the period away: the period follows
from the emission and the immersion index under *microscope*, so with the
wrong ones the model lowers its coherence to make up for it, and its
modulation comes out low in every channel.  uiPSF's 4Pi example learnt with
the 4Pi-SMS example's microscope (660 nm, 100 nm pixels, against 600 nm and
129 nm) gave 279.5 nm against its beads' 251 nm, and a coherence of 0.2;
with its own, a coherence of 0.77–0.83.
The bead average needs no check: its period is the beads'.

## 4Pi in situ

With the sample set to *blinking molecules in the sample (in situ)* and the
mode to *4Pi*, the window learns the 4Pi pupil model from the movie's own
molecules, starting from a pupil model learnt from beads.  A bead model is the
instrument on the day of the beads, through a bead sample; in situ adapts it
to the sample and the day of the movie: the aberrations a sample adds, the
coherence, the channels' maps and phase offsets, the objectives' axial
misalignment.

**1. The molecules** come from a fit of the movie with the bead model: the
*localizations* given (a [Spline 4Pi](plugin:Localize/Spline 4Pi) fit of
these movies with that model), or, if none, a fit made here of the first
*frames fitted* frames with the section's *channels*.  Of these, molecules
brighter than *min photons* (the brighter half on 0), inside the model's z
range less *z margin*, and alone -- no other localization within *alone within*
boxes, in their frame and *alone over* frames beside it -- are taken, spread evenly over
z in *z bins* bins, up to *molecules*.  Each is cut in every channel where the
fit's layout puts it, in boxes of *box* pixels.

**2. *held out*** of them are put aside.  The rest are learnt from: each
molecule localised on the bead model (x, y, z, its own cavity phase, photons,
backgrounds) from its fitted z and from a fringe period above and below, since
a molecule's z has an optimum on every fringe; those whose fit is poor are
left out; then the channels' maps, the objectives' misalignment and each
channel's coherence, balance, share and phase offset are learnt together with
every molecule -- with *learn* on *everything* also both objectives' pupils
and the blur, the lateral misalignment then held by a tight prior.  This is
done *rounds* times.  The objectives' apodisation and the buffer's index are
kept from the bead model.  While learning, each
molecule's interference phase is held near the cavity's -- the phase all
molecules of a frame share, found from the molecules themselves in windows of
1000 frames, with a tilt over the field -- within *cavity tie* (0: each its
own).  Without it a molecule's phase and its z trade freely, and nothing holds
the model's z axis: on a tubulin movie the envelope's z warped and the share of
uncertain fringes doubled.

**3. The held-out molecules judge the result**: each is localised on the bead
model and on the in-situ model, and the summary says how many nats per
molecule the in-situ model explains them better, and how many of them it puts
on another fringe than the bead model does, and how many of those that blink
on in the next frame each model puts a fringe from that blink -- one
molecule, so one of the two is on a wrong fringe.  A line says to keep the
bead model when it explains them no better, and warns when more than 5 %
change fringe -- unless in situ keeps the blinks together clearly more often
than the bead model (McNemar's test, two standard deviations): then it is the
bead model's fringes that were wrong -- or the fringe period moved by more
than 2 %: a better likelihood alone is no proof of better z.  The model is saved for Spline 4Pi as
`<name>_insitu_4pi.h5`.

The pages are *Pupils* (the learnt objectives) beside *Bead model's pupils*,
*Model* as for beads, *Molecules* -- their z from the bead model's fit and as
in situ localises them -- and *Parameters*, the bead model's numbers and the
in-situ model's side by side.

**What to expect** (docs/4pi.md §27).  On the Ries-lab Nup96 movie, index-matched
and near the coverslip, in situ explained held-out molecules better by 4 nats
each, but measured the pores no better than a good bead model of the same
instrument: the rings' separation, the share of uncertain fringes and the
agreement of the envelope's and the phase's z were all the same.  Its
coherence rose from 0.8 to 0.96, which makes the precisions it claims smaller
than its scatter shows; check *4Pi z*'s line, the envelope's scatter against
its error, before taking them at their word.  In situ should matter more where
the bead model is wrong: a buffer of another index, a deep sample, beads from
another day, or only a few.  On a dense tubulin movie with a bead model from
three one-bead scans (docs/4pi.md §29), in situ explained held-out molecules
better by 97 nats each and still measured no better than the beads: it widened
the PSF and lowered the coherence to take up neighbours' light in the boxes.
Fit the movie with both models and compare *4Pi z*'s uncertain fringes before
keeping it.  Learnt from molecules alone within 1.5 boxes and a frame either side,
with *learn* set to *maps, misalignment, channels* (§34), the same movie's misfits
in *4Pi z*'s *channels* figure and Spline 4Pi's Preview mostly went, and z
measured as well as with the beads.

## Molecules on the coverslip

Beads are not single molecules.  A bead's dye sits in polystyrene up to its
diameter above the glass, the bead's size blurs the PSF along z, and the
light a molecule right at the glass sends beyond the critical angle -- the
supercritical-angle fluorescence (SAF), part of a high-NA objective's
image -- is a bead's only in part.  Molecules stuck to the coverslip have
none of this: they are what a single-molecule fit sees.  With the sample
*molecules on the coverslip in a z stack*, the pupil model is learnt from
them: dye molecules (AF647 on M5, for instance) on a clean coverslip in
blinking buffer, imaged while the stage sweeps through focus again and again
-- 41 frames at 50 nm over ±1 µm, 10 to 15 sweeps per file, one frame per
step.  A molecule blinks on for a frame or a few, so each detection is its
own emitter, as in situ; but its height is known, as a bead's: it is on the
glass, and the stage says where the focus was.

**Reading.**  The stage's z of every frame comes from the files themselves:
Micro-Manager's `ZPositionUm` (NDTiff, MMStack) or an OME-TIFF's
`PositionZ`.  The frames are cut into sweeps where z turns back or jumps, so
sweeps upwards, downwards or both in turn are each a sweep.  A file without
a recorded z needs *z step* and *frames per sweep*.

**What a molecule should look like.**  Every frame is searched with a
difference of Gaussians and each spot fitted with an elliptical Gaussian.
Each file's focus is where the spots are round (σx = σy, behind a
cylindrical lens) or, without one, where the frames have the most contrast,
so the sweep need not be centred on it.  The median widths of the
brighter half of each z step, against the distance from that focus, are the
*width curve*: the spot each frame should show.

**Finding them.**  Each frame is filtered with the spot of its own defocus --
an elliptical Gaussian of the curve's widths, its mean subtracted so that a
flat background cancels -- and a peak above *significance* robust standard
deviations of the filtered frame is a candidate.  A spot 1 µm out of focus,
dim at its peak, is found at its own size.  Only molecules inside the
illuminated circle count (*illumination radius*): the illumination is a
circle a little larger than the image's inscribed circle, and the corners
are dark and full of false detections.

**Choosing them**, stringently, since free and loosely bound dye images too:
the spot's Gaussian centred in its region (within 1.5 pixels, or the
curve's width where that is wider), its widths within 30 % of the curve's
on both axes (*shape*; twice that beyond 400 nm of defocus), no neighbour
within reach with a fifth of its light (weaker ones are masked), its photons
in one window for every z, set by the spots within 300 nm of focus: from
half their median (a quarter beyond 400 nm, where the Gaussian counts a
defocused spot's photons short) up to their bulk, since the brightest are
overlaps.  Then at most *molecules* are drawn evenly over 100 nm bins of
defocus, so that the far defocus, where fewer are found, keeps its share.

Out of focus a spot is broader and its Gaussian less sure of its centre
and widths, so those limits widen with it; and the molecules on the glass
are one population at every z, so the brightness window is the in-focus
spots'.  A window per defocus bin, as before, took its median from what
that bin held, and far out of focus that was mostly overlaps and the
brightest blinks, several times the in-focus median.  On M2's sweeps of
November 2026 the defaults (with *significance* 3.5) found twice as many
molecules beyond ±600 nm, and the model learnt from them described those
molecules better.  The table counts
them by state and rule; the *Stacks* page rings each on its frame.

**The geometry.**  A molecule found in frame k of sweep s, at (u, v) on the
field, is at defocus

$$d = z_k - f_s - (a u + b v)$$

with z_k the stage's z, f_s a **focus per sweep** (the stage drifts between
sweeps, about ten seconds apart) and (a, b) the **focal plane's slope** --
the coverslip's tilt, shared by all sweeps.  All molecules sit at one
**height** h above the glass, their z in the sample: the dye's linker and
whatever holds it.  It is held at 5 nm by default; *auto* under *more*
(*height*) learns it from 0.  It is the sample's, never the
microscope's, and it is the only thing the supercritical (SAF) light sees:
that light decays as $e^{-2\pi\kappa h}$ above the glass, κ its decay
rate, so the height is told by how bright the outermost ring of the pupil
is.  The focus, the plane's slope and a molecule's own offset only defocus
it.  The phase a molecule at h carries is the same for all of them, so the
pupil and the foci take it up rather than the height.

The model saved is the objective's: the learnt pupil with that phase taken
out, kept as its Zernikes and h.  A fit then draws each molecule with the
whole physics of its own z -- its SAF and its phase -- and needs only one
height per molecule.  Learnt, the height is told by the ring's brightness
alone, which the pupil's magnitude can trade with: if it runs off, hold it.

**Learning, in rounds.**  The pupil, the foci, the plane and the height are
learnt as from beads -- the low orders first, molecules judged by how well
they fit, then every mode.  Then each molecule is localised again on the
learnt model with its z free, the **z check**: how far it lands from where
the plane puts it, against the precision the model promises (the
[CRLB](plugin:Panels/Glossary)).  A molecule more than three CRLBs and
100 nm off is not on the glass, or not one molecule, and the next round learns
without it, from the last model.  The rounds stop when the pupil no longer
moves by more than its noise, or after three.

**What it gives.**  A spline as the pupil model's from beads -- the PSF of a
molecule at the learnt height against defocus, z = 0 in focus -- for
[Spline 3D](plugin:Localize/Spline 3D) on *auto*, with its model inside the
same file, which Spline 3D's focus model reads for data deeper in the sample.  The
pages: *Selection* (the molecules by defocus and state), *z check* (the bend
-- the median offset per 100 nm of defocus -- and the scatter, in CRLBs),
*Foci and plane*, the pupil's pages as for beads (*CRLB* among them, the
spline drawn at the molecules' height), and *Model vs data* per
defocus bin.  On M5's AF647 (November 2026) the bend was about 5 nm rms over
±600 nm and the scatter 1.75 CRLB; the bins at +900 and +1000 nm break away,
which the spline's range on *auto* leaves out (it reaches to the 2nd and 98th
percentiles of the molecules' defocus).

**Dual colour.**  On a chip split into two channels, each gets its own width
curve and detection, and the molecules are paired through the map between
the channels: a dual bead calibration or a registration file
(*registration*), or, left empty, measured from the molecules themselves, as
a movie's registration is -- the chip cut into its channels as *channels*
says (the microscope's entry, the arms' sides or regions in the
[Microscope manager](plugin:Panels/Microscope manager), or a layout chosen
by hand), each spot in the channel it lies in.  A
molecule seen in one channel only keeps the region the map puts in the
other.  One focus per sweep is shared by both channels; each
channel learns its own pupil, and the map is refined.  It saves as a dual
bead calibration does, for [Spline 3D 2C](plugin:Localize/Spline 3D 2C).

**The elliptical Gaussian**, with this sample, fits each chosen molecule in
the *fit box* with the elliptical Gaussian the data will be fitted with, its
z the stage's from its file's focus, and fits the curves to all of them, for
[Astigmatic z](plugin:Analysis/After fit/Astigmatic z).

**Time.**  About 13 minutes for 4000 molecules over three rounds on a laptop's
GPU (the first round most of it); *Detect molecules* says how long, from a
timed pass of the model.  The memory a chunk of molecules takes is set from
what the computer has free: about 120 MB per molecule of a 25-pixel region.

## In situ

A PSF measured with beads on the coverslip is not quite the PSF of molecules
in a cell: the light from deep in the sample crosses the index mismatch
between the sample and the immersion oil, which adds spherical aberration that
grows with depth, and the sample itself may add more.  In situ learning fits
the pupil model to the molecules of the measurement instead (uiPSF's in situ
learning, Liu et al. 2024).  A molecule's height in the sample is not known,
unlike a bead's in a z-stack: it is learnt with the pupil, molecule by
molecule, and the *focus* -- how far above the coverslip the objective put its
focal plane -- with them.

**Finding the molecules.**  The movies are read in blocks of 200 frames,
coarse to fine over the whole of each -- first ten blocks spread from its
start to its end, then the blocks between them -- until *molecules* spots pass
the selection below, or the movies are read.  How many frames that takes
depends on how dense the molecules are and how large the field, which is why
it is a number of molecules that is set and not of frames.  Reading stops
with some z bins still short once another holds twenty times its share: those
heights are rare in the data (below the coverslip there is nothing), and
reading on would not fill them.  In each block the background is a sliding
median over time.  Spots are looked for at three sizes and kept when they
hold significantly more photons than the background around them, never by
comparison with the brightest spot of the frame: a molecule far from focus is
dim per pixel but has as many photons, and it is these that tell most about
the PSF.  Each spot is fitted with an elliptical Gaussian; a molecule's frames
are linked into one blink.  A molecule with another closer than three widths
of each is rejected with all its frames; a farther neighbour's pixels are
masked, unless it has less than a fifth of the molecule's photons.

**Choosing them.**  The molecules are sorted by an estimate of their height
-- an astigmatic spot's elongation (*z proxy*) -- into 21 z bins, and each bin's
share of *molecules* is drawn at random from a window of brightness below its
brightest: the very brightest are where two unresolved molecules collect.  A
bin with fewer than its share gives all it has, and the others make up the
number.  A tenth of the molecules is held out of learning.  The *z bins*
page shows what was chosen.

**Learning, in rounds.**  The first round learns from the Gaussian's choice,
started from *start from* or the *astigmatism* typed in -- the start sets the
sign of astigmatism and spherical aberration, which the data alone can barely
tell.  Each further round localises every molecule found on the model, chooses
again by the model's height, photons and fit, and learns again from the last
model, until nothing moves beyond its noise or after *rounds*.

**What is held.**  Molecules tell less about the pupil than beads do, and two
parts of it are better taken from the microscope than learnt from them.  The
pupil's *magnitude* -- how much light the objective passes at each angle -- is
the objective's own: on M2 its rotationally symmetric part was the same over
eight bead calibrations of different days, cameras and colours, and it is what
keeps a bead's z straight through focus.  Learnt from molecules, it trades
with the focus, so that two starts end a hundred nanometres apart.  And the
finest aberrations, above the *Zernike order*, gain little over a bead
model's.  So with *learn* on *phase*, in situ takes the magnitude and the
phase above the order from *start from*, or else from the objective's pupil
kept with the microscope (*Add to microscope...*), and learns the rest: the
phase up to the order, the blur, the focus.  From a *minimal* bead model the
magnitude is its γ; from a Zernike one, its rotationally symmetric modes (the
others are never learnt in situ: there they took over the astigmatism from the
phase).  The beads' SAF damping is never taken over: it is the beads'.

**γ belongs to the microscope.**  γ is how the objective passes light at
steep angles: a property of the objective -- perhaps a little of the colour --
and of nothing else, not of the sample or the 3D lens.  So without *start
from* in situ takes it from the microscope's entry: a *gamma* typed there (one
value, or one per emission filter), or else the γ of a minimal pupil kept with
the microscope (*Add to microscope...*), under any state of the 3D lens, the
one nearest in colour, with the NA it learnt if *learn NA* was on.  Only when
the microscope has none is a nominal γ (0.36, from M5's beads) held, and the
window warns: it matters.  On M2's January clathrin movie the beads' γ, 0.08,
gave in situ the beads' astigmatism, and 0.36 gave a quarter of a radian more
(and fitted the molecules a little better); on another M2 movie 0.36 cost 2
nats per molecule.  With *learn* on *phase and apodisation*, γ is learnt from the molecules,
and the focus is then pinned (*focus fit*), since the two cannot both be
learnt.

**One model, handed on.**  Every method builds its model from the same
choices, the *PSF model* section (*Zernike order*, *pupil magnitude*, and
under *more* *blur*, *blur σ* and *SAF damping*), and a learnt
model hands itself on in one form: its kind, its phase in nanometres of
wavefront, γ or the magnitude's Zernikes, and its blur.  That is what *Add to
microscope...* keeps, what in situ holds and starts from, and what Spline 3D's
*PSF model* on *in situ* holds of its start.  A pupil kept before November 2026,
in the older form, is not used: keep it again from a new bead model.

**The coverslip.**  The focus and all the heights can move together, changing
the images only a little; the fit alone places the focus to some tens of
nanometres.  With *on the coverslip*, the lowest molecules are taken to lie on
the coverslip: the lower edge of the localised heights must be at 0, and
where it is found moves the focus in the next round.  With molecules on the
coverslip this pins the focus to a few nanometres.  On *auto* the *focus* is
found this way before the first round.

**The sign.**  After the last round the mirror image of the learnt pupil --
astigmatism and spherical aberration of the other sign, the molecules
mirrored about the focus -- is fitted too.  If the data clearly prefer it, the
status bar warns: the start's sign may have been wrong.

## Controls

### bead stacks
The files or folders of bead z-stacks, all learnt from together; for *in situ*
the section is *movies*, the measurements' movies.  Several at once -- the
folders of a few z-stacks, say -- with *Add...* on a Mac, with *Select
several folders...* (Cmd- or Ctrl-click), or by dropping files or folders
from the Finder or Explorer on the window.  A folder gives every
acquisition in it, as the batch finds them (a Micro-Manager series once, an
NDTiff folder as one).  A blinking movie added for a bead method, or a bead
z-stack for *in situ*, is said at once -- told apart by what Micro-Manager
wrote, z slices or time points, else by length -- with the method that
reads it offered, or the file removed.

### Add...
Adds stacks.  On a Mac the system's open panel takes files and folders
together, several at once (Cmd- or Shift-click), so the folders of a few
z-stacks are added in one go.  On Windows and Linux it takes files only;
add folders with the arrow beside it, or drop them on the window.

### Select several folders...
In the arrow beside *Add...*: adds folders, several at once (Cmd- or
Ctrl-click); with *search subdirectories* ticked, every acquisition inside
them.

### Remove
Removes the selected entries.  Delete (or Backspace) on the list does the
same and selects the next entry, so pressing it again and again empties the
list from there.

### Clear
Empties the list.

### search subdirectories
Whether a folder added -- by *Add...*, *Select several folders...* or a
drop -- is searched in its subfolders too.

### sample
What the files show: *beads in a z stack*, *molecules on the coverslip in a z
stack*, or *blinking molecules in the sample (in situ)*.  It decides which
methods *method* offers.  Switching keeps the files and settings and clears
the result.

### method
What the sample offers: for beads the *pupil model (uiPSF)*, the default,
which models the PSF rather than averaging the beads' noise, the *bead
average* and the *elliptical Gaussian*; for molecules on the coverslip the
pupil model and the elliptical Gaussian; in situ, the *pupil model (in situ)*.
The window shows only what the method reads.

### mode
*Single channel*; *Dual colour* for a camera split into two halves, a PSF
per half and the transformation between them; or *4Pi*, four phase images
of a 4Pi microscope (*4Pi*).  The pupil model learns a pupil per channel,
with the photon share and the focus offset.  Only the modes the method has
are offered: in situ and the elliptical Gaussian are single-channel; the
molecules on the coverslip single channel and dual colour.

### start from
Pupil model only, under *model*.  A previous model of this microscope: its calibration, which carries
the model, or for an older one its `.uipsf.h5` file.  It starts the learning and is drawn beside the new
Zernikes, so a change in the microscope shows.  Empty, the learning starts
from the beads alone.

### save model
On: the calibration (for the pupil model with the model inside it) is saved beside
the stacks, named as the bead calibration names it and never over another
file, and handed to the fitter.  Off: the figures only; *Save as...* still
saves.

### run on
Pupil models only (from beads, from molecules, in situ, 4Pi): where the model is
learnt, *this computer* or a workstation with a GPU set up in Preferences >
[Training hosts](plugin:Panels/Training hosts).  Learning is what takes the
time, and a workstation's GPU does in minutes what takes a laptop an hour.

Everything else stays here: the files are read and the beads or molecules found
on this computer, and the calibration is drawn and saved here, under the same
name.  Only the small cut-out images and the settings are sent, never the
movie.  The result agrees within its error bars; as with a second run on
this computer, a molecule on the edge of being rejected can be judged the other
way.  A workstation busy with other work is slower, sometimes slower than this
computer.  The
summary and the saved calibration say where it was learnt.

The connection is held open for the run.  *Stop* works as it does here.  If the
connection is lost, the window says so within about a minute, nothing is saved,
and the beads and their marks are kept: press *Calibrate* again, or choose
*this computer*.  PyTorch is needed here too, to draw the spline.  A
workstation with another version of SMAPpy is refused before anything is sent,
unless its settings allow it.

*Uncertainty from halves...* runs where *run on* says as well.  The time
*Detect* gives is this computer's.

### microscope
The microscope control, folded, titled with the microscope found for the
first stack (*M2 · 3DA on · iXon 1 · 127 × 116 nm*), orange when something
the method needs is missing.  Open: the microscope, recognised or chosen by
hand for stacks no entry recognises (for this window's runs, not the entry),
the camera, and only the values the method uses -- the camera and the pixel
for the bead average, the optics too for a model.  Each value comes from the
microscope database for the microscope that took the first stack (recognised
from its metadata, else the last one used) and the state its devices were
in, and from the camera database for its camera; the field shows it in grey,
with where it comes from in its label's tooltip.  The values are locked: the
lock opens them, a value typed over the found one wins and is marked, and ↺
gives it back.  Also the
[Microscope manager](plugin:Panels/Microscope manager).  There is no default for the NA and the wavelength: a
microscope the database does not know needs them typed, because a wrong value
cannot be noticed in the result, only in a model that does not fit.  The
calibration keeps the microscope's state -- which filter, the 3D lens in or
out -- and a fit warns when its data were taken otherwise.

### NA
The objective's numerical aperture, as engraved on it.

### emission
The beads' emission wavelength, the centre of the filter's band.  On *auto*
read from the name of the filter the microscope was set to (676/37: 676 nm);
with a filter whose name is not a band (a long-pass) it has to be typed.

### emission, 2nd
For dual colour, the secondary channel's; auto: the microscope's arm on the
other half of the chip.  An arm whose filter gives no wavelength (an empty
slider, the band set by the splitting dichroic) has to be typed; a microscope
with no second arm takes the same as *emission*.

### immersion index
The immersion oil's refractive index; auto: the microscope's, else 1.518 (the
standard oils of Olympus, Leica and Zeiss).

### sample index
At the head of *model*, not under *microscope*: it is the sample's, and it
often needs changing.  The refractive index of the medium the emitters sit
in -- the beads' or the molecules' -- which decides how much light beyond
the critical angle reaches the objective (supercritical-angle fluorescence,
SAF) and the spherical aberration that grows with depth when it differs from
the immersion's:

* *water, 1.33*: beads in water or PBS, live cells in medium.
* *blinking buffer, 1.345*: fixed cells or molecules on glass in a dSTORM
  buffer -- a GLOX buffer with about 10 % w/v glucose measures 1.345 at
  690 nm, 1.340 with 5 %; PFA-fixed cells in PBS are about 1.340 on average,
  nucleoli 1.35.  On AF647 molecules on glass in such a buffer a model learnt
  at 1.345 fitted better than at 1.33 and its astigmatism and coma came
  closer to the same day's beads.
* *index matched*: the immersion's, for a mounting medium matched to the oil.
* *typed*: the number beside it, *n*, which on the others shows the index
  they stand for in grey.

On *auto* each mode keeps its own assumption: water for one objective, and
for *4Pi* the immersion's, the buffer taken as index-matched; the box says
which.  The index is saved with the calibration, and a fitter that draws the
PSF for another one says so.  Choose what the *calibration's* emitters sat
in: beads in water are water, even when the cells will be in buffer -- the
fitter's own *sample index* draws the PSF for the sample.  Learning the index
(*learn sample index*) is no substitute: in situ, learnt freely, it ran to
1.41.

### n
In grey, the index the choice stands for; typing over it makes the choice
*typed*, and ↺ gives it back.  *learn sample index* starts from it.

### coverslip index
The coverslip's refractive index.  Leave it on *auto* with an oil objective;
with a water or silicone objective it is the glass's, about 1.52 for #1.5
coverslips.

### coverslip thickness
Shown only when the coverslip's index differs from the immersion's.  The
coverslip actually used, if it is known to be off the objective's design
thickness; #1.5 coverslips are 170 ± 5 µm.  A collar set to it does the same
in the microscope.

### model
The choices of the model, explained under *In detail*.  The method's own
fields (bead diameter, drift, field dependence, the coverslip's tilt, the
rejection) sit beside the *PSF model* section; in situ shows only the tilt of
them.

### PSF model
The PSF model's choices, one section wherever a model is learnt -- beads in
one or two channels, in situ, 4Pi -- so that the same choices build the same
model in each, the *4Pi* mode too: *minimal*, one γ for both objectives
(*same magnitude*), a round blur over the pixel's own.  On uiPSF's 4Pi
beads the minimal pupil fitted as well as the rotationally symmetric
Zernikes, with fewer numbers, once the NA under *microscope* was the
objective's effective one: 1.32 for its nominal 1.35.  At the nominal NA
it fitted 1 % worse (9 700 nats) and bent the envelope's z by up to 9 nm,
against 5 nm: learn the NA once (*learn NA*) and type what it finds.

### Zernike order
The highest radial order of the pupil's modes.  Higher orders describe finer
aberrations and cost more time and more beads.  *auto* is order 6; with beads
and with molecules on the coverslip it adds the third order of coma (two
modes, Z(7, ±1)) and of spherical aberration (Z80), 27 modes in all.  On a
microscope with strong spherical aberration, order 6 alone put spots up to
17 nm wrong in z compared with order 8, and these 27 modes 4 to 5 nm, about
what differs between two bead files of one day; on one with little, they change
nothing.  In situ and 4Pi stay at order 6; in situ holds the three from a bead
model it starts from.  A typed number means all modes up to that order and no
others.  Compare a coefficient only between calibrations that learnt the same
modes: the orders share an aberration between them, and Z40 changes by up to
0.15 rad when Z80 is added.

### pupil magnitude
*minimal* (cos θ^γ, the ring beyond the critical angle and the aperture),
*minimal, γ held* (the same, γ held from *start from* or the microscope, the
summary saying where from), *Zernike*, *symmetric Zernike* or *fixed* (the
apodisation only); *In detail* says what each is.  Not shown for *in situ*, which decides it by its *learn*.
With two channels each learns its own γ: two colours pass the objective's
edge differently.  Should the two come out alike on real pairs, one shared γ
would be fewer numbers to learn; that is to be revisited.

### blur
Under *more*.  Whether the blur beyond the pixel's is learnt or held at *blur
σ*; the output page reports what it came to.  *free* learns it
along x and y apart, *round* one value for both: the default everywhere, in
situ too, since a free blur takes up astigmatism the pupil should hold.
*free* stays as an option.  In situ was measured on both (November 2026):
on two M2 movies and Zenodo's tubulin a round blur found the same
astigmatism as a free one, within 0.05 rad from either start (on M2 as
close to the beads'), and fitted the held-out molecules as well; on simulated
molecules whose blur is 50 × 65 nm a round one cost 0.01 rad of astigmatism.
The 0.2 rad once seen with a round blur came from regions of 15 pixels, since
replaced by 25.  Do not take the beads' blur over: on M2 the molecules wanted
about 50 nm, the beads 67 nm.

### blur σ
Under *more*.  The blur beyond the pixel's own: its start, or its value when
held, so 0 holds the image at the pixel's blur.  A large learnt value is worth
a look: on M2 it is about 67 nm, which the pupil alone cannot replace (with
the blur held at 0 the in-focus core comes out 15 % too sharp).

### SAF damping
On by default, for *minimal* only.  The supercritical-angle ring -- the light
beyond the critical angle, present when the sample's index is below the NA --
is damped by exp(−2πκh) with h learnt: the beads sit on the coverslip, yet
their ring is weaker than a point's there (their dye is spread over the bead,
and the bead model takes them as points).  Off, the ring is a point's on the
coverslip.  The damping belongs to the beads, as their size does: the spline
for single molecules is drawn without it, their supercritical light following
the physics of their own depth, and in situ never learns it.  Shown only for
the *minimal* magnitude over a sample whose index is below the NA.

### learn NA
Off by default, for *minimal* (and *γ held*) only, in every method: the aperture then cuts
at the NA under *microscope*.  On, the NA is learnt -- an effective NA,
started at the typed one and kept between 0.8 of it and 5 % above it -- and
saved with the model; an in situ model that holds the beads' γ holds their
learnt NA with it.  On uiPSF's 4Pi beads the typed 1.35 fitted 9 700 nats
worse than a learnt 1.31, and bent the envelope's z twice as much.  So, for
a new objective, learn the NA once with this tick and then type the learnt
value under *microscope*.  It is not a fixed ratio of the nominal NA: on M5's
beads it ran to the edge of the sampled pupil, 1.51 behind a typed 1.50.  Why
the aperture comes out smaller is not understood; the sample's index does
not explain it.

### learn sample index
Off by default: the sample's index is *sample index* at the head of *model*.
On, it is learnt from that value, one index for every channel and for both
objectives of a 4Pi, and saved with the model -- a diagnostic, for when the
buffer's index is not known.  The index decides where the critical angle
lies, how much light the Fresnel transmission lets through at each angle,
and the depth's wave in situ; with *SAF damping* the supercritical ring
follows it.  Whether there is a ring at all is decided by the typed index:
learning from an index above the NA adds none.  On simulated beads it comes
back to 0.001; in situ the pupil's spherical modes, the blur and the focus
take most of a wrong index up, so there it says little.

### drift
*linear per stack* by default, two numbers per stack; *free per slice* two per
slice, kept small (5 nm) where the data say nothing; *none* for stacks without
drift.  Offered for beads, not in situ.

### bead diameter
The beads' size, so that it is taken out of the model: a 100 nm bead is not a
point.  0 for beads much smaller than the resolution.  It is 0 by default --
the beads in use are 40 or 100 nm, and neither would be right for the other --
but 0 is rarely right, so with beads its label is red while it is 0, and a
run says so in the warning line under the buttons.

### learn coverslip tilt
Learns the coverslip's tilt beside the pupil (*In detail*): always offered in
situ, and for beads only when the coverslip's index differs from the
immersion's.  Tick it when the coma of the result differs between samples
mounted on different days, or in situ when molecules lie well above the
coverslip.  Off, the tilt is 0.

### field dependence
Learns astigmatism and coma that change over the field of view, beside the
pupil at the field's centre: each a smooth polynomial of where the bead is on
the chip, astigmatism up to the square of the distance, coma in proportion to
it, as nodal aberration theory says an objective's aberrations vary.  The
spline is then one per point of a grid over the beads' span, as fine as the
learnt field needs (one spline when it is flat), and Spline 3D fits each spot
with the splines around it blended.  Offered for beads and for molecules on
the coverslip in z sweeps, in one channel or two.  With two channels of a split
chip each channel learns its own field -- the two colours cross the objective
at different wavelengths and then each half passes its own optics -- and keeps
its own grid of splines over its half of the chip; Spline 3D 2C blends each
channel's where its spot is.  In situ, from the blinking molecules of the data
(one channel), the molecules are drawn evenly from 4 × 4 regions of the field,
so its dimmer edges count as much as its centre.  Each molecule's height is
learnt anyway, so a focus tilted or curved against the coverslip is taken up
by the heights and changes the PSF only through the depth; the coverslip's
edge measured in 3 × 3 regions says how much the focus moves over the field,
with a warning beyond 150 nm.  The sign of the field's astigmatism is the
data's: after the first round its mirror is fitted too and kept if it fits
better, as the twin test does for the whole pupil.  On Zenodo's Nup96 movie the
field learnt in situ came within 0.05-0.07 rad of the beads' over 177 µm, once
the start's astigmatism had the sign the twin test agreed with.  Over a field of less than 20 µm the field is
not judged and no grid of splines is made: there a polynomial of the position
takes up the model's own misfit.  Molecules are thousands of points
spread over the chip, so they sample the field more densely than tens of beads;
but each molecule's z is the stage's, held to the focal plane, so with the
field the plane learns its curvature too (field curvature: the focus a few
hundred nm lower or higher at the edges), which would otherwise be read as
astigmatism.  The *Foci and plane* page shows it.  Tick
it for a field of view of more than about 50 µm, or when beads at the edges
fit worse than in the middle.  After the run the summary says whether the
field is real -- a test of its coefficients against none, in nats beside its
threshold -- and the largest change of each mode across the beads; when it is
not significant, calibrate without it.  The grid has at most 13 × 13 splines.  Beyond
9 × 9 each spline keeps only the middle of the bead box, so that the grid
takes no more memory than 9 × 9 did (about 2 GB): with the default 27 px box
a fit box of at most 18 px at 11 × 11 and 16 px at 13 × 13.  When the
field changes faster than that follows (the blend more than 0.5 % of the
PSF's peak from the model between the nodes) the summary says so: spots far
from the centre may then be fitted slightly less well.  On M5's fields of about 25 µm the
astigmatism changed by 0.09 rad from the centre to the edge, and a spline
for the whole field put spots there 4–13 nm off in z
([the study](https://github.com/ries-lab/SMAPpy/blob/main/docs/uipsf/field-dependence.md)).

### largest z step
Learning takes every n-th slice, n the largest whole number whose step stays
within this: stacks at 20 nm learn from every 2nd slice at 50 nm (40 nm
apart), every 3rd at 60 nm.  The slice at the stack's middle, its focus, is
always kept.  On dim beads at 10 nm, learning at 50 nm lost phase precision
only as the fewer photons say (0.0047 rad against 0.0077), in a sixth of the
time; the memory a run takes falls with the slices too.  Lower it for stacks
whose PSF changes fast in z (an engineered PSF); the spline is still sampled
at *spline z step*.

### learn z range
±1.5 µm by default: the slices within that of the focus are learnt from, and
a shorter stack is used whole; on *auto* the whole stack always.  On a ±2 µm
stack the far slices are mostly background.  The model is drawn over the range it learnt; *spline z range*
on *auto* then stays within it.  A narrower range also needs a smaller pupil
grid, so the run takes less memory and time.

### beads
How beads are found, and for the bead average how they are aligned and
averaged: the bead average's settings, which its
[page](plugin:Panels/Bead average) explains.  The pupil model reads only
the finding; *bead box* is also the size of the boxes it learns from and of
its spline.

### 4Pi in situ
4Pi in situ's own settings (*4Pi in situ*): the bead model it starts from, the
movie's fit with it, and which molecules it learns from.

### bead model
A 4Pi pupil model saved by this window from beads; it keeps the model itself,
which in situ starts from.  A bead average or uiPSF v1's model does not: it
is refused, with the reason.

### localizations
A Spline 4Pi fit of these same movies with the bead model, if you have one:
it saves the fit made here, and every localization of it can be chosen from.

### frames fitted
Without *localizations*: the frames, from the first, fitted with the bead
model to find the molecules.  At a few thousand molecules a frame, 20 000
frames give many times the molecules needed; more costs fitting time only.

### min photons
Dim molecules carry little of the PSF's shape; the brighter half (0) worked
on mMaple's ~500 photons.  Raise it for a bright dye.

### z margin
Molecules at the very ends of the model's z range are where the bead model is
least sure; leave them out.

### z bins
Equal numbers per bin keep the many molecules near focus from deciding the
model alone.

### held out
0.2 of 3000 is 600 molecules, enough to tell a few nats per molecule apart;
0 learns from all and says nothing of whether in situ helped.

### seed
Draws other molecules where there are more than *molecules*: two seeds that
learn different models say the molecules were too few.

### alone within
1 box keeps a neighbour's spot half inside a box.  On a dense sample (filaments)
1.5 boxes with *alone over* 1 frame is better: of the 2017 tubulin's 2 million
localizations it left 30 000 bright ones to choose from, against 300 000 at 1
box in the frame alone -- still ten times *molecules*.

### alone over
A molecule blinking beside this one in the frame before or after is often
there in this frame too, too dim to be found.  The molecule's own blink
going on (within a pixel) does not count.  0 looks at the frame alone.

### learn
*maps, misalignment, channels* by default: in situ learns only the channels'
maps, where the two objectives' foci sit against each other, and each
channel's coherence, balance, phase offset and share; the pupils, the blur and
the index stay the bead model's.  On the 2017 tubulin this set explained
held-out molecules better than learning everything, and on dense samples the
pupils and the blur take up neighbours' light.  *everything* also learns the
pupils and the blur: choose it where the sample changes the spot itself --
molecules deep in the sample, a buffer whose index differs from the beads'.
The model saved keeps its learnt maps: fit with Spline 4Pi's *registration*
set to the model's.

### elliptical Gaussian
The elliptical Gaussian method's own settings (*Elliptical Gaussian*).

### 4Pi
The 4Pi mode's own settings (*4Pi*).

### channels
Where the channels lie on the chip, as the fitters' *channels* part says it
-- in dual colour for beads and molecules alike, and in the *4Pi* mode,
whose part is Spline 4Pi's own.  On *the microscope's* it is one line, the
microscope's entry as the
[Microscope manager](plugin:Panels/Microscope manager) keeps it: the arms'
sides or regions for dual colour, each channel's `region` and `mirror` for
4Pi (the shipped *4Pi-SMS example* is one).  *main channel* is shown in dual
colour on the microscope's layout too: the entry's (its transmitted arm), or
the other half for a calibration with the dyes the other way round.  Choose
the layout by hand for a microscope without an entry; only then is the
*split position* shown.  On *auto*, 4Pi takes the layout quadrant files give
themselves, else the microscope's, else what the 4Pi software recorded; where
the last two differ, the detection's line says so.

### x corners
On the chip, as SMAP's 4Pi settings give them (`x4pi`).

### registration
*from the scans* registers the channels on the scans' own beads, which is
right for scans of many beads spread over the field.  Scans of one bead
each, or of a few in one place, fix where the channels lie there and
nothing of how they are turned or scaled: then choose *from beads* -- a
field of many beads taken in the same layout, measured once and kept
beside it -- or *from a registration file*.  The pupil model then keeps
the maps as given instead of learning them.

### mirror steps
Shown only for scans that have them, several phases at every slice; a scan of
one phase per slice reads none.  As set on the deformable mirrors.  Which way round they act is found from
the data.

### box
Large enough for a defocused bead, small enough that beads near the edge of
a channel are kept: 21 pixels for 100-130 nm pixels.  In *4Pi in situ*, each
molecule's box per channel: the fitter's 13 pixels.

### peak threshold
0.05 finds beads down to a twentieth of the brightest's peak, as long as they
stand 5 times above the noise.  Lower it when dim beads are missed beside a
very bright one; below about 0.03 the rings and diffraction spots around the
brightest bead are taken for beads.

### isolation
On *auto*, what counts is the light a neighbour puts into the bead's box, which
the model would take for the bead's own: its brightness against the bead's,
and its distance.  With a box of 21 pixels an equally bright neighbour is
too close below about 18 pixels, one a quarter as bright below about 14, one
three times brighter below about 20.  Typed, it is a plain distance: both of
any two beads closer than that are left out, however dim one of them is.

### outlier factor
2.5 marks out a bead more than 2.5 times brighter or dimmer than the median
one -- two beads stuck together, or a speck.  The marked beads stay in the
table, and *Exclude / include* lets them in again.

### magnitude modes
Shown for a Zernike *pupil magnitude* only: the minimal one has no modes.
*auto* takes the modes the *PSF model*'s *pupil magnitude* says: on
*symmetric Zernike* the rotationally symmetric modes up to
the *Zernike order* -- Noll 4, 11 and 22 up to the 6th -- for the vectorial
model, and every mode for the scalar one.  Fewer, 4 and 11 say, ask for a smoother apodisation;
an empty field or *none* holds the magnitude flat.  On eight of uiPSF's
example beads, 4 and 11 alone fitted 1 % worse than *auto*, and a flat
magnitude 11 % worse: the apodisation matters.

### same magnitude
On by default: both objectives get one magnitude shape, as twin objectives
have -- with a *minimal* magnitude, one γ; how much light each arm brings is
learnt apart either way.  On uiPSF's 18 example beads a γ per objective
came out 0.400 and 0.405 and fitted no better.  On eight of uiPSF's
example beads the two objectives, left free, learnt nearly the same
magnitude, and one shared magnitude fitted as well (0.01 % apart) in two
thirds of the time.

### vectorial
On by default: the modulation then falls off from the centre of the spot as
the data's does.  On uiPSF's bead scans it fitted 4 % better than the scalar
model, uiPSF v1's, and took no longer; on its movie it localised z a little
better.  Its pupils' magnitude is rotationally symmetric, as an objective's
apodisation is: free in every direction it let the learning end in one of
several answers by where it started.  Keep it on.  Off is uiPSF v1's scalar
model, for a comparison with v1's models; it keeps the full magnitude, which
it needs, and fits v1's beads less well.

### photons per frame
On by default: on uiPSF's bead scans it lowered the deviance from 1.16 to
1.06, the largest single term found.

### fit box
The box each bead plane is fitted in, in pixels.  Use the *fit box* of the
fit the data get (13 by default): a defocused spot is cut by the box, and a
width measured in another box does not describe the data's.

### higher orders
Fits Huang's $A$ and $B$ as well.  Off, each axis is the plain defocus curve:
better when the stacks are short or the beads few, since five numbers per
axis then follow the noise.  On, the curves follow a real objective's widths
far from focus.

### start sigma
The width every fit starts from; leave it unless fits fail on very wide or
very narrow spots.

### in situ
In situ learning's own settings, and how many molecules to learn from; the
few settings of how they are found that depend on the data are under *more*.

### focus
How far above the coverslip the objective put its focal plane, as it was moved
from the coverslip's focus.  A rough value is enough: the rounds learn it.
*auto*: estimated from the molecules on the coverslip before learning.  With
*focus fit* on *typed* it is the focus, held.

### learn
What the molecules teach, in the words of Spline 3D's *learn*.  *phase* (the
default): the phase up to the *Zernike order*, the blur and the focus, with
the symmetric magnitude and the phase above the order held from *start from*,
or else from the microscope's kept pupil (see *What is held*), and without
either the microscope's γ.  *focus and blur*: the whole pupil of *start from*
(or the kept one) held, every mode of phase and magnitude, and only the focus
and the blur learnt, with no twin test -- the beads' pupil taken as the
objective's, for a sample whose depth is the question (Spline 3D's *learn*
*focus and blur* runs this).  *phase and apodisation*: the symmetric magnitude
learnt from the molecules too, for a microscope with no pupil kept and no
model to start from; the focus is then pinned to the coverslip unless *focus
fit* says *typed*.  A run saved before November 2026 with *hold* reads back
as the same choice: *the start's* is *phase*, *every aberration* *focus and
blur*, *nothing* *phase and apodisation*.

### focus fit
*learnt*: with the pupil, the lowest molecules' edge as its guide (the
default).  *from the coverslip*: set each round where the lowest molecules'
edge puts it, not fitted.  *typed*: held at *focus*.  When no coverslip edge
is found -- the molecules lie too deep, or none touch the coverslip -- the
status bar says so: type the focus if it is known.

### astigmatism
Under *more*, and rarely typed: on *auto* the microscope database gives it, for
the state the 3D lens was in (the entry's `astigmatism_nm`, read from bead
models of the microscope).  It is the start's vertical astigmatism in nm of
wavefront, and what it really sets is the sign: the same molecules are
explained by the mirror-image pupil with z flipped, and the start decides
which of the two is learnt.  For a microscope the database does not know,
*more* opens with the field in orange and calibrating asks for it: read it
from a bead calibration of the microscope, or give a model under *start
from*, with which the field is not used and not shown.

### on the coverslip
Tick when the sample touches the coverslip, so that its lowest molecules lie
on it: their edge pins the focus.  Untick for a sample that floats above it.

### rounds
At most this many rounds; most stop earlier, when nothing moves any more.  In
*4Pi in situ* exactly this many: the second changed little on Nup96.

### spline z
What the spline's z means: the height above the plane in focus (z = 0 where
the spot is sharpest, as for beads), or the height above the coverslip, so
that Spline 3D reports where the molecule is in the sample.

### molecules
4Pi in situ: 3000 learnt the Nup96 model in 21 minutes on a Mac's GPU.
In situ: each frame of a blink counts as one: it is fitted as one.  About 2000 is
enough for the Zernikes up to the default order; more costs learning time in
proportion.  Reading and finding them took about ten seconds per thousand
frames of 128 × 128 pixels on a laptop.

### region
The square each molecule is fitted in.  On *auto* it spans 3 µm of the
sample: 25 pixels on 116–127 nm pixels, 29 on 110 nm.  Smaller regions
can bias the pupil: on dSTORM data of clathrin, 15 and 21 px regions
learnt an astigmatism a third stronger than the same day's beads, and
25 px the beads' own.  A small region does not cut the spot wrongly (the
model is cut alike); it hides the faint outer light that tells apart two
nearly equal answers -- the right astigmatism with a blur stronger along
one axis, or more astigmatism with a round blur.  A larger region costs
little: on that dense movie it masked 1.4 % of the pixels instead of
0.3 %, and rejected no more molecules as overlapping.  On a high, uneven
background (several hundred photons per pixel) a large region sees more of
the unevenness; such data need care.  Set it by hand only with a reason:
very small pixels (65 nm makes 47 px, which costs memory and time).

### significance
How far above the background's noise a spot must be.  Lower finds dimmer
molecules, and more noise.  For molecules on the coverslip it is the peak of
the filter matched to the frame's defocus, in robust standard deviations of
the filtered frame: 5 on M5's AF647.

### height
Molecules on the coverslip: one height for all of them, held at 5 nm by
default -- a dye on its linker a few nm above the glass.  On *auto* it is
learnt; then it trades with the pupil's apodisation (γ), the two damping
the outer pupil alike, so hold it again if the learnt one runs to its bound
(200 nm) or is unlikely for the sample.  Learnt on M5's AF647 it came to
11 ± 1 nm with γ 0.448.  Molecules that are not all at one height, or off
the focal plane, make it come out higher.

### PSF
How each file's focus is found: where σx = σy behind a cylindrical lens
(*astigmatic*), or where the spot is smallest (*round*).  On *auto*, from
how much the spots' elongation changes over the sweep.

### illumination radius
On *auto* the circle inscribed in the image.  Set it smaller for an
illumination smaller than the image, larger when the whole image is lit.

### z step
4Pi: on *auto* the field shows the step read from the scan's own record, or
says that there is none, and then it must be typed.  For bead stacks on *auto* the step is the files' own; after *Detect beads*
the field shows it (several if the files differ).  For molecules: only for files that do not record the stage's z for each frame; with
*frames per sweep*, every sweep upwards from the first frame.

### frames per sweep
With a typed *z step*: how many frames one sweep has.

### registration
Dual colour: the file holding the map between the channels, a dual bead
calibration or a registration from a movie.  Empty, it is measured from the
molecules' own detections, on the channels *channels* cuts the chip into;
the learning refines it either way.  Dual-colour beads have a *registration*
too, folded: how they are paired and their map fitted, always from the beads
themselves (the [bead average](plugin:Panels/Bead average)'s
*registration*).

### z proxy
*astigmatism* for an astigmatic PSF; *size* for one without astigmatism,
which sorts by distance from focus only.

### spline
How the model is sampled into the spline the fitter reads.

### spline z step
The spline's z spacing; auto, the stacks' own.

### spline z range
How far above and below focus the spline reaches; auto, the range every used
bead covers (*The ends of the stacks*).

### Detect beads
*Detect molecules* for *in situ*: finds the molecules, rings them on their
frames and counts them by state in the table; the *Stacks* page then steps
through the frames molecules were found on, and before it shows a movie's
first frame only.  For beads: finds the beads, lists them in the table, rings them on the *Stacks* page and
says how many there are, how long calibrating them will take and how much
memory it will hold at most, of how much is free (*How it works*).  A new detection drops an earlier calibration from the window; its
files stay.  Changing the files,
the *mode*, the *method* or a setting under *beads* drops the detection.

### Calibrate
Makes the calibration from the detected beads, detecting them first if they
are not, with the settings as they are and the beads marked in the table;
with *save model*, saves it.  After a calibration it is pressed again for
anything: a setting under *beads* detects the beads anew (and the marks,
which named the old ones, go); any other setting is used with the same
beads.  When nothing but the marks changed, the pupil model starts from the
last fit, which is quicker, and both methods save over that run's files;
otherwise a new calibration saves to a new file.  The fit quality and the model against
the data follow at once.  The bar under the buttons shows the fraction done
and the time left; the status line counts the iterations.

### Stop
Pupil model: stops the learning within a few seconds -- before the next bead's
share of the iteration it is in, not at the iteration's end, which on many
beads can be minutes away.  Nothing is saved, and the beads are neither
scored nor drawn against the model.

### Install PyTorch
Shown with the pupil model while PyTorch is missing or too old, or built for
the CPU only beside an NVIDIA card: installs it into the Python running
SMAPpy, with pip's progress in the status line; pressed again, it stops.  The
pupil model can be used as soon as it is done -- after replacing a CPU build
once SMAPpy is started again, if a calibration had already loaded the old one.

### Save as...
Saves the calibration under another name, or one made with *save model* off.

### Open calibration...
Shows a saved calibration again, as it was shown when it was made: its pages
-- *Model vs data*, *Fit quality*, *CRLB* and, for the pupil model, the
pupil, the Zernikes, the aberration map, the residual atlas and the bead map -- and its bead
table, all from the file; its sample, method, mode and settings set in the
window.  Its bead stacks go back into the file list where they are found:
where they were, or at the same place beside the calibration when the folder
was moved whole.  Where they are not, it asks for the folder they are in now
and finds them there, in its subfolders too, by name and size; *Cancel*
shows the calibration from its file alone, with no stacks.  Some found and
some not, none are added: *Calibrate* would make another calibration from a
part of them.  With the stacks, *Calibrate* makes the calibration again
(marks start afresh after its detection); *Browse stacks...* shows the
average.  For the pupil model and the bead average, and files saved from
November 2026 on (*Saving*) -- in the *4Pi* mode from December 2026 on, its
pages *Model*, *Model vs data*, *z against the stage*, *Modulation*,
*Parameters* and *Pupils*, and *Browse stacks...* only once the scans are
back; an older file, or another method's, says that its spline (or its 4Pi
model) can still be used by the fitters, only not shown again.

### Browse stacks...
Under the table.  The beads, slice by slice in any direction (XY, XZ, YZ), in
their own window, with the model and the residual, data − model, beside them
as ticked (*model*, *residual*), each on its own contrast.  With *average* the
average of the used beads; without, a second slider steps through the beads
one at a time, each moved onto the model as the average is.

### Uncertainty from halves...
Pupil model, after a calibration, with at least 8 used beads.  Asks how many
splits (3 by default, 2 to 10) and says about how long one takes, then
splits the used beads at random into two halves that many times and learns
each half on its own, from the same start as the run -- its *start from*
model, or none -- through the same stages, never from the finished fit.  A
split's two halves are two calibrations from different beads; how far they
disagree is the uncertainty: each half has twice the full fit's variance, so
((A − B) / 2)² estimates the full fit's, and the root of its mean over the
splits is shown.  Inside a half nothing is rejected or held out, so every
half measures the same beads.  A split costs about one calibration (two
fits of half the beads); 3 splits give the error bar to about ±40 %, 5 to
about ±30 %, and more add little when the beads are few, since the splits
then overlap.  *Stop* stops it.  The result goes into the *Pupil and
Zernikes* pages and the *Zernike table*, and, when the calibration was
saved, into the model the calibration carries.

Against the CRLB it shows what the CRLB leaves out: beads that differ from
one another, and a learning that does not end in one place from one start.
It cannot show an error every half shares -- a wrong NA, index or
wavelength.

### Use in the Spline 3D fitter
Puts the saved calibration into the fitter again (it is put there when it is
saved).  For dual colour, the Spline 3D 2C fitter; for the elliptical
Gaussian, *Use in Astigmatic z*: Gaussian 2D gets *elliptical* ticked and,
in its *after the fit*, *astigmatic z* on with this file, *calibration* set
to *from a file*.  Every saved calibration is
also listed, with the microscope and the device states of its beads, so that
a fitter left on *auto* finds it for data taken the same way, without this
button ([Spline 3D](plugin:Localize/Spline 3D)).

### Add to microscope...
After a pupil model or an in situ run: keeps the learnt pupil -- every
Zernike of phase, in nm of wavefront, and of magnitude, with the blur -- in
the microscope's entry, for the state its 3D lens was in, its colour and
its camera, in your `microscopes.json`.  It describes the objective, so it
holds for that camera's files of every day, older ones too.  In situ learning
starts from it when there is no *start from*, its vertical astigmatism
standing in for the entry's *astigmatism*; Spline 3D fits with it where there
is no bead calibration, and *Simulate* draws with it (*calibration*'s
menu).  Asks first, saying what it replaces.  Only for beads taken on a
recognised microscope in its current setup.

### log contrast
For faint beads and the rings around bright ones; with *same contrast in
every plane* the logarithm too is the whole stack's.

### same contrast in every plane
Off by default, when each plane is scaled to its own range so that a bead
far out of focus can still be seen.  Ticked, the whole stack is shown on one
range, from the darkest plane's 1st percentile to the brightest plane's
99.95th, so scrolling through the planes shows the intensity fall away from
focus.  The stack is read whole once, when it is first shown this way; not
for movies.

### fit region
The shapes drawn on the *Stacks* page, kept with the settings: a run of the
plugin, a chain or a saved calibration take them as they are.  Folded, its
title says how many shapes fit in and how many leave out.

### drawn
How many shapes there are; *clear* takes them all away, as *clear all
regions* on the plane does.

### use the region
Unticked, the whole image is used and the shapes are kept for later: a quick
way to see what the region leaves out.

### fit in: rectangle
Press, then drag on the plane: a part of the image whose spots are used.
Several add up.  Right-click the button for an ellipse or a polygon.

### leave out: rectangle
Press, then drag on the plane: a part whose spots are never used, even
inside a shape to fit in -- a clump, a bright aggregate, a dirty corner.

### Exclude / include
Marks the selected beads for the next *Calibrate*: a bead to be left out,
or, after a calibration, for the pupil model a rejected one to be included.  Pressed again, the mark is
withdrawn; a choice by hand stays until then.  Space does the same.

## Output

*Stacks* is there from the start (*How it works*); the others appear after a
calibration.  Both methods have:

- **Model vs data**: XY planes 100 or 150 nm apart as columns, and three
  rows almost touching: the data, the model and the residual (data − model),
  a set of three per channel, two channels side by side.  A plane's data and model share one contrast,
  the data's peak in that plane, so a model too bright or too dim shows as
  well as one of the wrong shape; each residual is on its own scale,
  symmetric about 0 (red above, blue below), and under it is how large it is:
  its largest |data − model| as a percentage of the plane's data peak (the
  number the stack browser gives).  A side section through the centre
  (*section*: XZ, YZ) is one picture instead, data, model and residual side
  by side, each on its own contrast, and the second channel beside the first.  With beads selected in the
  table the first of them is shown alone, unless *average* is ticked;
  otherwise the average of the used beads.  A good model leaves a residual of
  noise, with no ring, lobe or tilt that repeats from plane to plane; a
  single bead whose residual has a second spot is a double.  *global
  contrast* puts every plane and channel on one scale instead -- data and
  model on the brightest data plane's peak, the residuals on the largest
  |residual| -- so that how the light falls off away from focus, and between
  the channels, shows; the number under each residual stays in % of its own
  plane's peak.  The tick is on every *Model vs data* page: in situ and
  for molecules it puts the height bins on one scale, in the *4Pi* mode the
  four channels' sections.

The bead average's other pages are the bead calibration's (*Overview*,
*Transformation* for dual colour, *Fit quality*, *Field diagnostics*, *Bead
diagnostics*, *CRLB*), explained on its page.  The pupil model's:

- **Pupil and Zernikes**: above, the model's numbers with their CRLBs, each
  where it was learnt -- the minimal pupil's γ and ring height h, the blur σ (beyond
  the pixel's), the stage's drift (*linear per stack*: the rate
  per stack, nm per µm; *free per slice*: its rms) and the coverslip's tilt,
  then every other value learnt: the sample index, the z scale, the
  molecules' height (held too, marked so), the focal plane's slope, the
  sweeps' foci (their range), a second channel's photon share and z offset.
  *Spherical* is the spherical aberration of every order as one number, the
  root of the sum of the squared modes Z40, Z60 and so on: the number to make
  small with the correction collar.  Orders of the same sign partly cancel in
  the PSF, so with a positive Z60 the best Z40 is slightly positive too.
  The *peak height* beside it takes that into account: the brightest pixel of
  the PSF with this spherical aberration alone, against the same PSF without
  it, each in its own best plane.  Turn the collar for the highest; it can
  come out slightly above 100 %, where a little spherical aberration makes up
  for the glass-sample interface's own.
  The *ring balance* after it says which way to turn, which the peak does
  not: out of focus, spherical aberration leaves a bright spot on one side of
  the focus and a ring on the other. It compares the share of the light
  within 200 nm of the centre, of that within 1 µm, 600 nm above and below
  the focus: the difference over the sum, again with the spherical aberration
  alone, but with the bead's size and the blur, so that it is the number a
  bead stack itself gives. At 0 the two sides look alike; above 0 the ring is
  below the focus (the objective too high), below 0 it is above. More
  positive Z40 lowers it. The highest peak and a balance of 0 lie close
  together for beads on the coverslip, not at the same place: in water a
  perfect objective gives about +0.2, since the light beyond the critical
  angle makes the PSF asymmetric by itself. Beyond about ±0.4 it hardly
  changes any more, and only its sign helps. It describes the emitter at the
  coverslip; molecules deeper in the sample are balanced at another collar
  setting. The summary line under the run says the same.
  To set the collar, take a bead stack at three or more of its settings,
  always turning it the same way, and compare these numbers: the label on the
  collar is less repeatable than they are. For molecules on the coverslip take the
  highest peak. For molecules deeper in the sample go on to a more positive
  Z40, so that the beads' balance is negative: the depth acts as a negative
  Z40, which this offsets. The collar changes Z60 along with Z40, so some Z60 usually
  stays when Z40 is right. Coma and astigmatism it does not correct. A run whose fit
  stopped before it converged, usually because a few bad spots held it back,
  says so in the warning line.  On the left the learnt phase and magnitude over the
  pupil, the phase in the *units* chosen above the page: nm of wavefront,
  the first and the one shown, waves times the *emission* wavelength; waves,
  radians / 2π; or radians, as the model is fitted.  An aberration's size in
  nm reads the same at any wavelength.  (Maréchal's criterion for a near-perfect PSF is an
  rms wavefront error below 1/14 of a wave.)  The phase of an astigmatic PSF is a saddle; a
  Zernike magnitude should be close to 1, and the minimal one falls towards the edge as cos θ^γ.  On the right every mode's coefficient with
  its uncertainty as an error bar, beside the *start from* model's when
  there is one.  The error bar is one standard deviation of the
  coefficient's Cramér-Rao lower bound (CRLB; [Glossary](plugin:Panels/Glossary)):
  from the Fisher information of the whole fit, all beads together, inverted
  at the solution, so it already allows for each bead's position, photons and
  background being unknown too.  It is the precision the beads' photon noise
  allows if the model is right; an error of the model itself -- a wrong NA,
  index or wavelength, or a bead that is not a point -- is not in it, so the
  real uncertainty can be larger.  After *Uncertainty from halves...* each
  bar has a second, wider grey whisker, the uncertainty from the halves, and
  a dot beside it for every half's own value: the whisker says how large the
  error is, the dots whether one half went its own way.  A grey whisker much
  longer than the black one says the beads differ more than photon noise
  explains.  The aberrations a calibration is read by have colours
  of their own -- astigmatism, coma 1 and 2 (radial orders 3 and 5),
  spherical 1 and 2 (orders 4 and 6) -- and their phase values are written
  over the bars.  Each bar is
  named by a short abbreviation over its Noll index: *Df* defocus, *As*
  astigmatism, *Co* coma, *Tr* trefoil, *Sp* spherical, *Qu* quadrafoil and
  so on, *x* for the cos term (astigmatism at 0°/90°) and *y* for the sin
  term (±45°), a leading *2* or *3* for the second or third order of the
  family (*2Sp* the secondary spherical); the line under the figure lists
  them, and the legend under the bars names the colours.  A
  difference far beyond the error bars is a change in the microscope.  With
  *learn coverslip tilt*, the tilt is written over the figure in degrees with
  its CRLB, *coverslip tilt x 0.52° ± 0.03°, y −0.10° ± 0.03°*, and in the
  line under the buttons; the calibration file keeps it too.  A tilt within
  about two of its CRLBs of 0 is no tilt.
- **Zernike table**: the same numbers, every channel's phase -- in nm, then
  radians and waves -- and magnitude with their uncertainties (and the *start from* model's, in nm); after
  *Uncertainty from halves...* also the halves' uncertainty (*± halves*, in
  nm, and for the magnitude) and *halves / CRLB*, above 1 where the
  CRLB is optimistic.  The key
  aberrations' rows in their colours.  Below the modes, one row for every
  other number of the model, learnt or held, in four columns of their own
  (*value*, its CRLB, *unit*, *learnt or held*): γ, the ring height, the
  NA, the blur, the sample index, the z scale, the coverslip's tilt, the
  drift, the molecules' height, the focal plane's slope, each sweep's focus,
  a second channel's registration, share and z offset -- the whole model
  in one table.  A held value has no CRLB.  *Copy* puts the table on the
  clipboard, tab-separated, for a spreadsheet.
- **CRLB**: how precisely a fit with the saved spline could localize a
  molecule at each height, x, y and z in nm, as on the bead average's
  page ([Bead average](plugin:Panels/Bead average), *CRLB*).  The
  pupil model's, in situ's and the molecules' too: before the calibration is
  saved, the spline is sampled for the page as saving would, with the
  default *spline* settings.  Its title, the line under it and the run's
  summary give the **focal separation**: the z at which the spline's PSF is
  narrowest in x and the z at which it is narrowest in y, and their distance
  -- for an astigmatic PSF the two focal lines of the cylindrical lens, for
  dual colour per channel.  It belongs to the instrument, not the beads, so
  compare it between calibrations of one microscope: a change of more than a
  few tens of nm says the cylindrical lens or the camera moved.  The file
  keeps it.  *beyond the spline* where a width has no minimum inside the
  calibrated range.
- **Aberration map**, with *field dependence* (per channel in dual colour):
  how the aberrations change across the field, over the used beads' span
  (white dots) and no further -- the field is a polynomial, which beyond the
  beads says nothing.  First the total RMS wavefront error at each place, the
  pupil's whole phase (piston, tilt and defocus are never in it); then, by
  *show*, the families that vary most (the default: up to three, each
  varying at least a quarter as much as the most), all that vary, or one.
  Astigmatism is drawn as a bar along its axis, coma as an arrow along its
  tail, each over a map of its size, rather than one map per Zernike: a pair
  of modes is one aberration turned, and its size and angle are what an
  optician reads.  Bars and arrows are in the pupil page's orientation, x to
  the right and y down as the chip.  The *units* as the pupil's.  The line
  under the page gives the RMS range in nm.
- **Residual atlas**: where the model and the data disagree, grouped by
  slice, defocus, distance from the spot's centre and position on the field.
  Each group's mean deviance is about 1 where the model is right; a group
  marked in red differs by more than noise, and the title says what that
  usually points to (a stage scale, the blur, field-dependent aberrations).
- **Fit quality**: each bead's fitted z against
  the frame, and its centred error against the nominal z.  The used beads in
  colour, the others grey and dashed, the ones selected in the table thick.
  Click a curve to select its bead.  On good beads the curves lie on top of
  one another and the error stays within a few tens of nanometres.  For dual
  colour one curve per pair, from the two-channel fit.
- **Beads**: where the beads were on the chip, coloured by whether they were
  used, rejected or excluded, the selected ones ringed; a click selects one.

*Pupil and Zernikes*, *Zernike table*, *Aberration map* and *Residual atlas* describe all beads
together (one pupil per channel), so they do not follow the table's
selection.

For dual colour, *Pupil and Zernikes* comes once per channel.

The bead average's table is the bead calibration's.  The pupil model's lists each bead with its brightness verdict (as the bead
calibration would give it), its state, the reason for a rejection, and its
deviance, photon score and offset from the box's centre.

For *in situ* the table counts the frames and molecules in each state: used,
held out, not drawn, and rejected with the reason.  Its pages are *Pupil and
Zernikes*, *Zernike table*, *CRLB* (the spline at the focus learnt) and
*Residual atlas* as above, and:

- **z bins**: the frames by their height -- the Gaussian's estimate before
  calibrating, the model's after -- stacked by state.  A height with nothing
  used is one the model learnt nothing at.
- **Rounds and edge**: the focus each round with its uncertainty and the
  coverslip's prior; how much the model changed from round to round (the rounds
  stop below 1); and the lowest localised heights with the coverslip edge
  found in them.  The twin test's verdict is under the figure.
- **Model vs data**: the used frames in bins of their height, the mean of the
  data beside the mean of the model for the same molecules, and the
  difference, each bin on its own scale, or with *global contrast* all on
  one; a good model leaves noise.

## References

- Liu S, Chen J, Hellgoth J, *et al.* (2024) Universal inverse modeling of point
  spread functions for SMLM localization and microscope characterization.
  *Nat Methods* 21:1082–1093.
  [doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x)
- Huang B, Wang W, Bates M, Zhuang X (2008) Three-dimensional super-resolution
  imaging by stochastic optical reconstruction microscopy. *Science*
  319:810–813.  The defocus curves of the elliptical Gaussian method.
  [doi:10.1126/science.1153529](https://doi.org/10.1126/science.1153529)
