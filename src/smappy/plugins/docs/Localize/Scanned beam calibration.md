---
version: "3"
covers: [uipsf.workflows.scan_beads.fit_scan, uipsf.workflows.scan_beads.fit_best, uipsf.workflows.scan_beads.build, uipsf.workflows.scan_beads.tilt, uipsf.workflows.scan_beads.lit_disc, uipsf.workflows.scan_beads.correlations, uipsf.workflows.scan_beads.simulate_scan, uipsf.model.iris.FresnelIris, uipsf.model.iris.IrisPupil, uipsf.diagnostics.scan_figures.draw_alignment, smappy.calibrate.scanned.read_scan, smappy.calibrate.scanned.pattern_of, smappy.calibrate.scanned.msr_stacks, smappy.calibrate.scanned.msr_optics, smappy.calibrate.scanned.find_beads, smappy.calibrate.scanned.cut, smappy.plugins.scanned_beam.optics, smappy.plugins.scanned_beam.microscope_of, smappy.calibrate.scanned.scan_microscope, smappy.calibrate.scanned.scan_metadata, smappy.plugins.scanned_beam.entries_of, smappy.plugins.scanned_beam.scan_options, smappy.plugins.scanned_beam.key_numbers, smappy.plugins.scanned_beam.judge, smappy.plugins.scanned_beam.fit_one, smappy.plugins.scanned_beam.save_result, smappy.plugins.scanned_beam.write_report, smappy.plugins.scanned_beam.changed_settings, smappy.plugins.scanned_beam.log_fit, smappy.plugins.scanned_beam.export_model, uipsf.export.scanned_model.save_scanned_model, smappy.plugins.scanned_beam.log_numbers, uipsf.workflows.scan_beads.beam_of, uipsf.workflows.scan_beads.fixed_coordinates, uipsf.workflows.scan_beads.pattern_offset, smappy.calibrate.scanned.pattern_rotation, uipsf.model.excitation.ExcitationBeam.retarded, uipsf.model.excitation.ExcitationBeam.azimuthal_share, uipsf.model.excitation.ExcitationBeam.zero_fill, uipsf.workflows.scan_beads.retarder_row, uipsf.workflows.scan_beads.canonical_ellipse, uipsf.workflows.scan_beads.handedness_starts]
---

## What it does

A [scanning microscope](plugin:Panels/Glossary) -- a confocal, a MINFLUX or
a STED microscope -- focuses a laser beam into the sample and moves it over
the sample point by point.  How well it works depends on the beam: how wide a
cone of light it fills (its [NA](plugin:Panels/Glossary)), whether it enters
the objective on its axis, whether the pattern an
[SLM](plugin:Panels/Glossary) writes into it to make a
[donut](plugin:Panels/Glossary) sits where it should, and the
[aberrations](plugin:Panels/Glossary) of the path.  None of this can be seen
directly; all of it shapes the picture of a bead.

This plugin learns the beam from one fluorescent bead scanned in 3-D -- a
raster scan per plane, the stage stepping through focus -- and says where it
is off, in micrometres at the objective's back aperture and at the SLM, where
it can be adjusted.  It is meant for **characterising and aligning** the
microscope, on the day and over time, not for localising molecules.  The
model is uiPSF's (Liu et al. 2024,
[doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x))
extended to a focused, scanned beam.

**What it needs.**  One bead, 100 nm or smaller, alone in a scan field a few
micrometres wide, scanned in planes about 100 nm apart over ±1 to ±2 µm.  The
scan step and the planes' z are read from a Micro-Manager TIFF that records
them (the PhaseFLUX confocal writes `Confocal-StepX/Y` in volts and each
plane's `z_pos`); for any other file they are typed under *scan*.  What no
file records -- the scanner's nanometres per volt, the iris, the relays'
magnification, the detector -- is the microscope's: its entry in the
microscope database, kept in the
[microscope manager](plugin:Panels/Microscope manager) like every other
microscope's.  The plugin finds the entry from the file, by a tag that stays
with the instrument (the PhaseFLUX's SLM serial, `KopinSLM-Device`; an
Abberior's SLM serial in Imspector's settings), or takes the one *microscope*
names.  A TIFF from a microscope not in the database is not read as the
PhaseFLUX's: the form says it is not recognised, the scanner's volts are not
turned into nanometres (type the step), and the fit takes an aperture in the
pupil and an open detector until the microscope is entered or chosen.

An Abberior instrument's `.msr` is read too.  One file holds every image of
a session, each with Imspector's settings; the plugin offers its z stacks
that a laser lit (a second detector left on is no scan), takes the step and
the planes from the stack itself, and the laser, the detection band, the
pinhole and the objective's NA from the settings (*auto*).  Such a stack is
usually a field of several beads: they are found and one is cut out
(*stack*, *bead*).  A widefield bead stack is the
[PSF calibration](plugin:Panels/PSF calibration) window's, not this.

A fit takes a minute or a few on a laptop.  The plugin's button opens a
window of its own, the
[scanned beam calibration window](plugin:Panels/Scanned beam calibration):
the day's scans in a list, fitted on *Fit*, and a table that sets their
numbers side by side.  Without the window -- in a chain, a batch or from the
assistant -- the plugin fits the one scan in *bead scan*.

## How it works

```figure-setup
from uipsf.workflows.scan_beads import ScanOptions, simulate_scan, model_for
from uipsf.diagnostics import scan_figures as sf
options = ScanOptions(mask="top-hat", grid=32, correlations=False)
truth = {"iris.na": 1.2, "iris.centre": [-0.04, 0.07], "mask.centre": [-0.01, 0.06], "mask.radius": 0.57,
         "mask.alpha": 1.15, "emitter.xyz": (0.0, 0.0, 0.0), "photons": 3e5, "background": 3.0}
scan, p = simulate_scan(options, truth, shape=(41, 41), step_nm=(50, 50), z_nm=np.arange(-1000, 1001, 100.0))
shown = model_for(scan, options, p)
row = dict(shown.row, na=1.2, iris_centre=[-0.04, 0.07], mask="top-hat",
           mask_params={"centre": [-0.01, 0.06], "radius": 0.57, "alpha": 1.15}, hold=[])
```

**1. Reading the scan.**  The planes are read as counts, each plane's z from
the stage, the scan's step from its volts times the scanner's calibration.
The SLM's label says which pattern was written: `1Dz..` a top-hat (a donut
along z), `1Dx` or `1Dy` a half-moon (a donut along x or y).  The mirror that
sends the beam past the SLM is in no file, so a file named "bypass" or
"gauss" is taken for a plain Gaussian beam whatever the label says.

An `.msr` stack's step and planes are its own axes, each plane at the centre
of its slice.  Its optics come from the settings Imspector stored with it:
the laser lit for the channel (its name, "MINFLUX640", gives 640 nm), the
middle of the detector's band as the emission, the pinhole's size, and the
objective's NA and magnification from its name times Imspector's system
magnification as the pinhole's distance from the sample.  Which pattern its
SLM showed is not in the file in a form that can be read: Imspector records
only the pattern generator's mode numbers ("SLM640 modes 0 1"), shown in the
form's line, and the pattern is chosen under *SLM pattern*.

**A field of several beads.**  The fit takes one bead.  The beads of a field
are found on the stack summed over its planes, smoothed by 200 nm -- which
makes one spot of a donut's ring -- as peaks 3 pixels or more from the
field's rim (where a scan line's turnaround can be bright), higher than a
sixth of the brightest and six times the background's noise.  A peak is a
bead of its own only where the light between it and every brighter bead
dips below 0.8 of its height: two real beads a micrometre apart dip to half
or less, a half-moon's two lobes, 0.4 µm apart, hardly at all (0.98 on the
PhaseFLUX's x donut).  They are numbered brightest first, and
*bead* k is cut out as a box of ±*bead box* round its peak, narrowed so that
a neighbour's core (0.3 µm round its peak) stays outside, never below
±0.5 µm.  A field of one bead is fitted whole, as before.

```figure A simulated field of four beads, two of them 0.8 µm apart: the stack's sum over its planes, the beads found and numbered brightest first, and the box each is cut with at a *bead box* of ±0.6 µm -- the close pair's (red) narrowed to keep the other's core out.
from smappy.calibrate.scanned import find_beads
from matplotlib.patches import Rectangle
yy, xx = np.mgrid[:110, :150]
field = np.full((9, 110, 150), 2.0)
for x0, y0, h in ((25, 25, 200.0), (125, 25, 150.0), (55, 75, 120.0), (95, 75, 170.0)):
    w = 5.0 * np.sqrt(1 + (np.arange(-4, 5)[:, None, None] / 2.0) ** 2)
    field = field + h * 25 / w ** 2 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * w ** 2))
field = np.random.default_rng(1).poisson(field).astype(float)
beads = find_beads(field, (20.0, 20.0), box_um=0.6)
ax = fig.subplots()
ax.imshow(field.sum(0), cmap="magma")
for k, b in enumerate(beads, start=1):
    colour = "#e0453a" if b.crowded else "#00e5ff"
    ax.add_patch(Rectangle((b.x - b.half_px - 0.5, b.y - b.half_px - 0.5), 2 * b.half_px + 1, 2 * b.half_px + 1,
                           fill=False, edgecolor=colour, linewidth=1.5))
    ax.text(b.x, b.y, str(k), color="white", ha="center", va="center")
ax.set_xlabel("x (pixels of 20 nm)")
ax.set_ylabel("y")
fig.set_size_inches(6.4, 4.8)
```

**2. A model of the scan.**  Each count is the light the bead gives back while
the beam's focus is at that scan position: the beam's intensity at the bead,
times what the detector collects from there, times the bead's brightness in
that plane, plus a background.  The beam is computed from its
[pupil](plugin:Panels/Glossary) -- the disc of light at the objective's back
aperture -- by vectorial focusing (Richards & Wolf 1959).  The pupil holds:

* the **iris** that sets the NA: a disc, overfilled by the laser, whose size
  and centre are learnt.  Off the objective's axis it sends the light in at
  an angle.  An iris that stands before the SLM rather than in a pupil plane
  is seen there as its shadow, with fringes (*iris before the SLM*);
* the **fill**: the laser's Gaussian profile on the iris and where its centre
  is;
* the **SLM pattern**: a top-hat (a central disc shifted by a phase step), a
  half-moon (one half shifted) or a vortex (a phase that winds once or more
  around the centre: the 2-D donut of STED and MINFLUX), its centre, size,
  direction and step learnt;
* the **aberrations** as [Zernike modes](plugin:Panels/Glossary), shared by
  the excitation and the detection;
* the **polarisation**, elliptical in general, linear for a half-moon: a
  phase-only SLM shapes one linear component of the light only;
* a **vortex retarder** (*vortex retarder*), when one is in the beam: a
  half-wave plate whose fast axis turns about its centre, a q-plate
  (Marrucci et al. 2006,
  [doi:10.1103/PhysRevLett.96.163905](https://doi.org/10.1103/PhysRevLett.96.163905)),
  such as Thorlabs' zero-order vortex retarders (m = 1, WPV10L; m = 2,
  WPV10).  Its rotation, its retardance and its centre are learnt.  It turns
  linear light into a polarisation that circles the axis -- azimuthal, the
  darkest 2-D donut, or radial, a bright spot, as the plate is turned against
  the light -- and circular light into a vortex of the other handedness.
  Two *setups* have a dark zero: linear light in and nothing after the plate,
  or circular light in and a half-wave plate (HWP) after it.  The HWP leaves
  the zero dark for any ellipse of the light going in, but turns linear light
  into four spots.

The detector is a disc in the sample (*detector* over *sample to detector*):
a small one makes the scan the product of the beam and the detection's own
picture of the bead, as in a confocal; at 0 the detector is open and the scan
is the beam alone.  The bead's size blurs both.

```figure A simulated top-hat scan through focus, the iris 0.07 pupil radii off axis in y: the data (top), the model at the truth (middle) and the residual, which is noise.  The donut's zero is in focus; above and below it the light fills in.
fig.set_size_inches(10, 3.6)
sf.draw_planes(fig, shown, every=2)
```

**3. Learnt or held.**  Each of the beam's and the pattern's numbers is a
field that is empty by default: empty, the fit learns it, from the start the
field shows in grey; with a value typed, the fit holds it there.  Holding is
for what is known -- an SLM pattern's designed radius, a step set to exactly
π -- and for asking a question of the data: with the NA held at a typed
value, does the fit get worse?  Some holds follow from the pattern by
themselves:

* a **half-moon** has a centre only across its step line: along the line the
  pattern is the same everywhere, so the fit learns the line's offset from
  the objective's axis (*line offset*) and its direction (*rotation*), which
  starts at 0° for an x donut (label `1Dx`) and at 90° for a y donut (`1Dy`);
* *polarisation* on *auto* holds the light linear for a half-moon and learns
  it otherwise; *circular* holds it circular, for a vortex whose handedness
  is known;
* a **vortex**'s charge is typed, never learnt: its sign is the handedness;
* a **vortex retarder**'s rotation and the light's polarisation angle are
  learnt together: through a half-wave plate only their difference is seen,
  the angle alone only in the light a retardance off half a wave leaves
  unconverted.  With the light's ellipticity learnt the fit starts once from
  each handedness and keeps the better: from linear light it ended in the
  wrong handedness's minimum.

```figure The focus of an m = 1 vortex retarder at NA 1.4, as a fluorescent bead sees it (|E|², all three components).  Linear light with the plate's fast axis at 45° to it comes out azimuthal: a dark zero.  Turned to 0°, radial: E_z makes the centre the brightest point.  Circular light comes out half radial whatever the plate's rotation, and its zero is filled -- unless a half-wave plate follows, which makes the zero dark again, and linear light four spots.
from uipsf.model import ExcitationBeam, BeamSpec, RetarderSpec, ZernikePupil
from uipsf.optics import Optics
from uipsf.optics.grid import PupilGrid
from uipsf.params import Params
import torch
grid = PupilGrid.build(Optics(NA=1.4, wavelength_nm=640.0, n_imm=1.518, n_med=1.518, pixel_size_nm=(25, 25)), 64,
                       device="cpu", dtype=torch.float64)
cases = [("linear, plate at 45°", "x", 45.0, False), ("linear, plate at 0°", "x", 0.0, False),
         ("circular", "circular", 0.0, False), ("circular, HWP after", "circular", 0.0, True),
         ("linear, HWP after", "x", 45.0, True)]
axes = fig.subplots(1, 5)
fig.set_size_inches(13, 3.2)
for ax, (title, pol, rot, hwp) in zip(axes, cases):
    b = ExcitationBeam(grid, ZernikePupil(grid, n_max=2, magnitude_n_max=0),
                       BeamSpec(polarisation=pol, fill=None,
                                retarder=RetarderSpec(order=1, rotation=np.radians(rot), hwp_after=hwp)))
    p = Params(b.specs(), dtype=torch.float64).physical()
    I = b.intensity(p, (61, 61), (20.0, 20.0), [0.0])[0].numpy()
    ax.imshow(I / I.max(), cmap="magma", extent=(-610, 610, -610, 610), vmin=0, vmax=1)
    ax.set_title(f"{title}\nzero {b.zero_fill(p):.2f} of the peak", fontsize=9)
    ax.set_xlabel("x (nm)")
axes[0].set_ylabel("y (nm)")
```

**The beam from another scan.**  The beam before the SLM is the same whatever
pattern the SLM shows.  So a Gaussian scan's fit -- NA, iris, fill and
aberrations -- can be held in the fits of the same day's pattern scans
(*beam from*: the Gaussian scan's saved `_beam.json`), which then learn only
their pattern, the bead and the detector.  A pattern scan alone confuses
some of these: an off-centre iris and an off-centre top-hat both make the
donut lopsided.  The polarisation is not taken over, for the reason above.

**4. The fit.**  Every parameter is learnt at once by maximum likelihood with
Poisson noise ([MLE](plugin:Panels/Glossary)), by L-BFGS: two rounds of
*iterations* each.  The bead's brightness over the planes is, by *photons*,
a bleaching curve (the default): its photons at the middle plane times
$\exp(b_1 t + b_2 t^2)$, with $t$ from −1 at the first plane to +1 at the
last; or constant; or free in every slice, which also takes a laser that
drifts, whatever its course.  *starts* runs
the fit from several starting points and keeps the best.  With *errors from
the Hessian* on, the curvature of the likelihood at its best gives each
parameter's standard deviation and the correlations between them.

**5. What it measures from the fit.**

* **Where the beam enters the objective**: the iris's centre, and the SLM
  pattern's centre against it, in µm at the back aperture and at the SLM.
* **The tilt of the focus**: how far the beam's core moves sideways per µm of
  z.  Measured on the data, on the model, and on the model with the beam put
  on the objective's axis.  When the model agrees with the data and the beam
  on axis removes the tilt, an off-axis beam is the cause, not coma.
* **The aberrations over the lit disc**: the learnt phase refitted with
  Zernike modes on the part of the pupil the iris lights, tilt and defocus
  removed, as an RMS and a [Strehl ratio](plugin:Panels/Glossary), in
  *aberration units*: nm of wavefront by default.

```figure The focus's centre of light against z for the same scan: the off-axis iris tilts it by about 70 nm per µm in y.  The model with the beam put on the objective's axis (dashed) does not tilt.  The bars below are the fit's ½ deviance per scan position in each plane: about 0.5-1, Poisson noise, throughout.
fig.set_size_inches(10, 5)
sf.draw_tilt(fig, shown)
```

```figure Where the beam sits.  Left, to scale: the objective's back aperture (grey), the iris (orange) and the top-hat (blue).  Right: the centres zoomed, in µm at the back aperture and, on the top and right axes, at the SLM.
fig.set_size_inches(10, 4.8)
sf.draw_alignment(fig, row)
```

## In detail

**The scan.**  At scan position $r_s$ in plane $k$ the expected count is

$$\mu_k(r_s) = N_k \left[ I(r_e - r_s) \, D(r_e - r_s) \right] \otimes B + b$$

where $I$ is the focused beam's intensity, $D$ the detection's efficiency
(the emission PSF at the *emission* wavelength convolved with the detector's
disc back-projected into the sample), $r_e$ the bead's position, $N_k$ its
brightness in plane $k$, $B$ the bead (a sphere of *bead diameter*) and $b$
the background.  The detector's offset from the beam is learnt.  With the
detector at 0 the factor $D$ is 1.  The phase of the aberrations is a path
length, so the detection sees it scaled by the ratio of the wavelengths.

**The iris's shadow.**  The iris is a disc of radius $a$ in the collimated
beam a distance $z$ before the SLM.  Its field at the SLM is the disc
propagated by the angular spectrum, its Fourier transform times
$H(f) = \exp(-i \pi \lambda z f^2)$, on a grid of 20 µm pixels at least 256
wide.  The field's magnitude multiplies the pupil's and its phase adds.  At
the PhaseFLUX's 65 mm the Fresnel number $a^2 / (\lambda z)$ is about 7 and
the edge is blurred over $\sqrt{\lambda z} \approx 0.20$ mm.  One unit of NA
at the SLM is the objective's focal length over *SLM to back aperture*.

**The parameters** are fitted in coordinates of their own: the NA through a
sigmoid between 0.5 and the objective's, the bead's position in units of
100 nm, brightness and background as logarithms, the top-hat's radius
through a sigmoid between 0.2 and 0.98 pupil radii.  The first scan column
(the flyback) and the first line are not fitted; with a background per scan
line, two columns at each end (the turnarounds) are dropped too.  A
background *per scan line, learnt* is a value per line and plane plus a slope
along x per plane; *from its ends* takes the median of *end columns* at each
end of each line and holds a straight line between them.

**A held value** is a coordinate whose gradient is set to zero: it stays
where it was put, and the errors are those of the parameters left free.  A
half-moon's centre is $c = d \, (-\sin \theta, \cos \theta)$, with $d$ the
*line offset* and $\theta$ the *rotation*: the point of its step line nearest
the objective's axis.  A centre along the line would be a direction the
likelihood does not see, and its error would mean nothing.  What *beam from*
holds is the other fit's NA, iris centre, fill (its width and centre, or the
fall-off γ of a flat one) and Zernike phases, with its modes, its fill and
its iris distance.

**A vortex retarder** of order $m$ has its fast axis at $\theta(\phi) =
\frac{m}{2} \phi + \delta$ at the azimuth $\phi$ about its centre, $\delta$
its *plate rotation*, and a retardance $\Delta = 2 \pi w$ for $w$ in waves.
It stands after the polarisation and turns the light's Jones
vector $J$ into $M J$ with, up to a phase,

$$M(\phi) = \cos\left(\frac{\Delta}{2}\right) \mathbf{1} - i \sin\left(\frac{\Delta}{2}\right) Q(m \phi + 2 \delta)$$

where $Q(a)$ is the mirror $((\cos a, \sin a), (\sin a, -\cos a))$.  The
first term is the light left as it was, zero for a half-wave plate.  The
second turns linear light at $\psi$ to linear at $m \phi + 2 \delta - \psi$,
and circular light to the other circular times $e^{i(m \phi + 2 \delta)}$.
So:

* for **linear light**, only $2 \delta - \psi$ is seen where the plate is a
  half wave.  The fit learns $2 \delta - \psi$ and $\psi$ as coordinates of
  their own: as $\delta$ and $\psi$, L-BFGS stopped in the long diagonal
  valley between them, 125 deviance above the truth on a simulated scan;
* for **circular light**, $\delta$ is only the phase of the converted light
  against the unconverted, seen only where $w$ is off half a wave;
* $w$ with $\delta$ is the plate $1 - w$ with $\delta + 90^{\circ}$ (the fast and
  slow axes swapped, $M$ changes sign): the result says $w \leq 0.5$, and the
  rotation modulo 180°.  At exactly half a wave the two are one plate, and
  the rotation is known modulo 90° only;
* the polarisation ellipse $(\psi, \chi)$ is said with $\chi$ within ±45°
  and $\psi$ within ±90°: $(\psi, \chi)$ and $(\psi + 90^{\circ}, 90^{\circ} - \chi)$ are
  one ellipse;
* with a **half-wave plate after it** (*setup* circular in, HWP after), its
  axis along $x$, $Q(0)$ multiplies $M$: the converted light becomes
  $R(-m \phi - 2 \delta) J$, a rotation, which turns each circular
  component into a vortex of its own handedness, dark at the focus at any
  NA, so the zero is dark for any ellipse going in.  The HWP's axis is not
  learnt: one at $c$ is the same beam as one along $x$ with $\psi - 2c$ and
  $\delta - 2c$, both learnt;
* the zero's depth is the focal plane's least intensity within $0.3
  \lambda / \mathrm{NA}$ of the axis over its peak, from the fitted beam;
* the share of the light polarised azimuthally is
  $\sum |a|^2 |J \cdot \hat{\phi}|^2 / \sum |a|^2 |J|^2$ over the aperture,
  $a$ the pupil's field and $\hat{\phi}$ the azimuthal direction about the
  objective's axis.

A mirror between the plate and the objective keeps $m$ and flips $\delta$.
An SLM pattern, if there is one, multiplies both components: right for a
plate in a beam path of its own (*SLM pattern* none), or after an SLM that
shapes the one linear component the light has.  In a path of its own with
the plate removable, a scan with the plate out is that path's Gaussian scan:
its beam, held through *beam from*, leaves the vortex scan only the plate,
the bead and the detector to learn.

**An overfilled objective** (*what sets the NA*: objective) is fitted as an iris
held centred and open just inside the objective's aperture, with a flat fill;
the Gaussian beam's centre then says where the beam is.

**The tilt.**  The centre of light of each plane, background subtracted,
within 500 nm of itself (iterated from the whole field's), against z; the
slope is a straight line through the planes within ±800 nm of the stage's
zero.  The whole field's centre is pulled by the out-of-focus halo at the
field's edge and is reported apart (`tilt_whole`).  Besides the beam on axis,
the model is also drawn with the iris on the SLM pattern's axis, without coma
and without aberrations, in the result's numbers.

**The lit disc.**  The learnt modes live on the objective's whole pupil, of
which the iris lights the middle.  Over the lit disc a large part of their
"coma" is tilt and defocus, which only move the focus.  So the phase is
refitted with Noll modes 1-22 on the lit disc as its own unit disc; the map
is shown with piston, tilt and defocus removed, its RMS in waves $w$ gives
the Strehl ratio $\exp(-(2 \pi w)^2)$.  Compare aberrations between scans
only on a common disc: outside its lit disc a fit's coefficients are not
determined.

**The errors** are the inverse of the Hessian of the negative
log-likelihood, by central differences of the gradient, over every free
coordinate; the background per line is held.  They are Poisson's, a lower
bound: real scans are about twice as noisy, so each σ is about √2 too small.

## Parameters

### pattern
The PhaseFLUX's SLM keeps its label when the bypass mirror is in, so for a
Gaussian scan whose file is not named "bypass" or "gauss", choose *none*.

### microscope
The hint says which one *auto* found.  Choose one for a file whose
microscope the database cannot recognise; enter a new microscope in the
[microscope manager](plugin:Panels/Microscope manager), with the parameters
`scanner_nm_per_v` (x, y), `excitation_nm`, `emission_nm`, `detector_um`,
`detector_magnification`, `na_set_by` (*shadow*, *disc* or *objective*),
`iris_to_slm_mm`, `slm_to_pupil` and `focal_mm`, the objective's NA in its
objective, and under *identify* a tag of the file's that only this
microscope writes.  Every field on *auto* below then takes its value; a
field typed in the form wins over it, and what an `.msr` says (laser,
detector, pinhole, objective) wins over the entry.

### scan.nm_per_v_x
A wrong calibration scales every distance in the sample and the NA with it;
*scan step* overrides it for a file that records no volts.

### scan.flip
Wrong, the bead's z comes out mirrored and the tilt's sign flips with it.

### stack
Shown for an `.msr` only.  The window lists every lit stack's beads itself;
this is for a run without it, a chain or a script.

### bead
In the window each bead is a scan of its own in the list, ringed on *Scans*
with its number.  A bead near the field's edge or with a neighbour within
about a micrometre is cut narrow, which the result's warnings say: fit
another if there is one.  A neighbour outside the box still sends its
out-of-focus light into it: on a simulated top-hat, one 2 µm away at 40 % of
the brightness lowered the NA by 0.013 with a ±1 µm box and by 0.008 with
±0.7 µm.  The most isolated bead gives the cleanest numbers.

### scan.box_um
Large enough to hold the pattern's light out of focus: ±1 µm holds a top-hat
and a donut over ±1 µm in z.  Smaller boxes fit faster but cut the model's
tails, which it reads as background.

### excitation_nm
On *auto* an `.msr`'s laser, else the microscope's (the PhaseFLUX: 640 nm).

### objective.na
The NA learnt for the beam stays below this.  On *auto* an `.msr`'s
objective's, read from its name, else the microscope's objective's (the
PhaseFLUX: 1.45).

### objective.bead_nm
The bead blurs the beam, a donut's zero most; a wrong size is read as
aberration or as a filled zero.

### beam.beam_from
Fit the day's Gaussian scan first, then its pattern scans with its result
here; in the window *Hold this beam in the others* fills it in.  Empty it
again before fitting another day's Gaussian scan.

### beam.iris
On *auto* the microscope's (`na_set_by` in its entry).  The PhaseFLUX's is
*iris, shadow* -- its iris stands 65 mm before the SLM, and its shadow
fitted clearly better than a disc -- and only the PhaseFLUX's scans are
fitted with it.  The Abberior MINFLUX Vienna's is *iris, disc*: its SLM works in
its first order, so only the area its grating covers reaches the sample, a
hard edge in a plane conjugate to the pupil with no iris before it; a
microscope not known is fitted with a disc too.  The hint beside the field says which.  When
the fitted NA comes out at the objective's own (1.41 for an NA 1.4 oil
objective, as on the first Abberior scans) the SLM's area is wider than the
pupil and the objective sets the NA; choose *objective* when no iris or
aperture is in the beam at all.

### beam.iris_mm
Measure it; the PhaseFLUX's motorised iris stands 65 mm before its SLM.  The
shadow at any such distance fitted its scans clearly better than a disc at
the SLM (*iris, disc*).  The distance itself is weakly determined: an
earlier estimate of 45 mm fitted a top-hat scan marginally better, yet the
two models differed by at most 1.4 % of the peak, half a Poisson standard
deviation at any pixel.  What a wrong distance moves is the learnt NA
(1.21 at 45 mm, 1.26 at 65 mm, the same iris) and, a little, the
aberrations.

### beam.modes
5-11 (astigmatism to first spherical) is enough for a bead scan of ±1 µm;
higher modes are determined only over the lit disc and drift between scans.
Empty, the beam is aberration-free: a first fit's check of what the
aberrations explain.

### beam.polarisation
Learnt, the polarisation of a half-moon has nothing to fix it: the zero line
is the same for many.  Hold it linear there (*auto*).

### mask.rotation_deg
Hold it only to test a direction; learnt, it says how the SLM's pattern is
turned against the scan's axes.

### mask.step
1 is exactly π.  The PhaseFLUX's top-hat came out at 1.15-1.18 π: the SLM's
phase calibration at this wavelength.

### mask.balance
For a donut whose zero stays filled whatever the step: the SLM's two
regions may reflect unalike, or light the SLM does not modulate adds to one
of them, and no step alone empties the zero then.  The result says the
balance as a field ratio and as an intensity ratio (its square).  On
simulated scans it came back within 0.01 for a half-moon and 0.04 low for a
top-hat, where it trades with the radius: learn it only where the zero asks
for it.

### retarder.plate
Thorlabs' item numbers say the order: WPV10L and AWPV10L are m = 1, WPV10 and
AWPV10 are m = 2.  An m = 1 plate makes the smaller, rounder donut, but only
from linear light turned right; an m = 2 plate is much the same whatever its
rotation.

### retarder.setup
Linear light wants nothing after the plate that changes the polarisation: a
polarizer there leaves two lobes, an HWP four spots, a retarder (an EOM, a
dichroic's s/p phase) a squarish donut.  Circular light through the plate
alone fills the zero (half of it is radial); an HWP after the plate, or a
polarizer and a matched quarter-wave plate, make it dark again.  The
polarizer and QWP are not modelled: between them the light is uniformly
polarised, as a vortex phase plate's.  The input's ellipse is learnt in
both setups, from either handedness.

### retarder.rotation_deg
Learnt, its error says how well the scan determines it.  Through a half-wave
plate only its difference from the light's polarisation angle is seen: type
one of the two only to fix the frame.

### retarder.retardance
A laser-line plate used at another wavelength $\lambda$ than its design
$\lambda_0$ has about $0.5 \lambda_0 / \lambda$ waves (a 633 nm plate at
640 nm: 0.495); the rest is light left unconverted in the zero.

### detector.offset
A detector that looks beside the beam moves where the bead appears in each
plane; off, it is held centred.

### detector.diameter_um
A pinhole smaller than the detector's image is the one that counts: the
PhaseFLUX's 200 µm pinhole at ×83.3 (2.4 µm in the sample) is smaller than
its APD at ×25 (3.6 µm effective).  On *auto* an `.msr`'s pinhole, else
the microscope's (the PhaseFLUX: 90 µm, its APD); a microscope not known is
fitted with an open detector.

### detector.magnification
On *auto* an `.msr`'s objective's magnification times Imspector's system
magnification (×100 × 1.5 = ×150 on the Abberior MINFLUX Vienna, which the first files came
from), else the microscope's (the PhaseFLUX: ×25).  What matters is the pinhole's size in the sample, diameter
over magnification: 0.4 µm for a 60 µm pinhole at ×150.

### detector.emission_nm
On *auto* the middle of an `.msr`'s detection band (650-685 nm: 667.5 nm),
else the microscope's (the PhaseFLUX: 680 nm).

### report
A report takes a few seconds beside a fit of minutes, so it is on by
default.  Untick it in a batch over many scans when only the numbers are
wanted; the window's *Save report...* writes one later from the saved
results.

### model_file
Off by default: the file is about 2 MB, and the window's *Export model...*
writes one from any fit later.  Tick it in a chain that hands the beam to a
simulation.

### log
A folder on a shared lab drive gathers everyone's fits of one microscope
in one file.  Each line is written whole at the end of a fit, so two
people fitting at once do not mix their lines.  When the folder cannot be
reached, the fit is kept and a warning says it was not logged.

### fit.photons
A bleaching curve takes the decay of a bead over a stack with three numbers
and keeps what the change of brightness with z says about the beam; free per
slice gives that away for a count per plane.  Use *per slice* when the laser
jumps between planes (the planes' brightness in the *planes* figure on
*global contrast* steps up and down), *constant* for a short stack with no
bleaching.  The fit needs its full *iterations* with a curve: cut to a few
dozen, it stops before its optimum and the errors are lost.

### units
nm of wavefront at the excitation wavelength reads the same at any
wavelength, which waves and radians do not; 50 nm RMS is about 0.08 waves
at 640 nm.  It changes only what is shown -- the text, the *pupil* figure
and the report -- never the fit, the saved result or the log, whose
aberrations stay in waves.  Phase steps, the half-moon's other half and a
vortex retarder's retardance are always in π (a half-wave retarder is
1 π).

### fit.background
Look at the planes of a first fit: horizontal stripes or a background that
changes between planes want one per scan line.  Without it such a scan fails
silently: the bead runs off in z and the photons jump.

## Output

The text gives the essentials; the result's numbers (`data`) hold all of
them, and with *save the result* they are written as `<scan>_beam.json` beside
the scan -- for one of an `.msr`'s beads `<file>_<stack>_b<bead>_beam.json`,
`Zstacks_Ch1-13_b2_beam.json` for bead 2 of stack *Ch1 {13}*, and the report
and model file alike.  The result keeps which stack and bead it was, the box
it was cut with, how many beads the field held, and the optics the fit took
with where each came from (typed, the file, the microscope by its name, or
the default for a microscope not known), the microscope and its entry's
version, and what set the NA.  For an `.msr` it also keeps each SLM's settings as Imspector set
them (`slm_settings`): its pattern generator's modes, one per half of a
split SLM, the beam's diameter on it, the pattern's radius, grating and
offsets, the vortex's charge, and the aberrations it corrected -- the coma
or astigmatism the fit finds is what is left after those corrections, in
Imspector's units, which the file does not name.  With *report* ticked, every fit -- from the window, a chain or a
script -- also writes `<scan>_beam.pdf` beside it: a page with the scan's
name, when it was fitted, the key numbers below, the warnings and the
settings changed from the defaults (by their labels here; the rest are on
*auto*, the microscope's), then the five figures, drawn as the window draws
them.  The window's *Save report...* puts several fits in one PDF, their
comparison table first.

Every fit also adds one line to a log, `scanned_beam_log.jsonl`, in the
configuration directory or in *log folder*: when, which scan, where its
result went, its key numbers as numbers (the alignment in µm at the back
aperture, the NA, the pattern's step and radius, the aberrations, the tilt)
and a short hash of the settings, so that fits made alike are grouped.  Read
over weeks, it shows a beam that drifts before a measurement suffers.  There
is no viewer yet; any program that reads JSON lines reads it.

With *model file* ticked, the fit is also written as `<scan>_beam.h5`, a
model file of uipsf's kind marked as a scanned beam (version 8).  It holds
the settings and every parameter with its error, so that uipsf builds the
same beam again, and, for programs without uipsf -- SimuFLUX in MATLAB --
the beam just before the objective: the field's x and y components at the
back aperture on a grid in NA, with the wavelength, the NA and the
refractive indices, and the intensity around the focus on a 3-D grid.

* **½ deviance per scan position**: 0.7-1 is the noise; 1-4 is a good fit of
  a bright scan; tens mean the fit failed (a warning says so) -- look at the
  planes.
* **excitation NA**: the iris's; for the PhaseFLUX about 0.95 for the Gaussian
  beam and 1.20-1.21 behind the top-hat.
* **the beam vs the objective's axis**: how far off axis the beam enters, at
  the back aperture and, ÷ *SLM to back aperture*, at the SLM.  0.17-0.22 mm
  was the PhaseFLUX's in December 2026, and it tilted the focus.
* **the SLM pattern vs the beam**: the pattern's centring, the number to
  adjust on the SLM; for a half-moon only across its step line, the one
  direction it has.
* **(held)** after a number: it was typed, not learnt; **(from ...)**: held
  at the fit named, through *beam from*.
* **top-hat radius and phase step**: the radius in objective pupil radii and
  as a share of the lit radius (the design's 0.71), the step in π (a step
  above 1 moves the zero along z rather than filling it).
* **phase of the half without the step** (a half-moon): in π; it moves the
  zero sideways.
* **vortex retarder**: its rotation and retardance (in π: 1 π a half-wave
  plate; the form's *retardance* is in waves), its centre against the
  objective's axis in µm at the back aperture, the light going into it as
  an ellipse (χ = 0 linear, ±45° circular), the zero in the focal plane over
  the peak of the fitted beam (0 dark), and, without an HWP after the plate,
  the share of the light polarised azimuthally: near 1 the dark zero of a 2-D
  donut, 0.5 for circular light through an m = 1 plate, whose radial half
  fills the zero with E_z (a warning says so below 0.9).  With an HWP after
  the plate a warning says when the zero is filled above 5 %: the retardance
  off half a wave, or the plate decentred.
* **tilt of the focus**: data / model / beam on axis.  Data and model within
  ~5 nm/µm is a good fit.
* **detector offset**: where the detector looks against the beam, in the
  sample and at the detector.
* **bead at**: within the field and well inside the stack's z range; a bead
  at the field's edge or microns from the focus is a failed start (a warning
  says so).

The figures: *planes* (data, model and residual, every few planes),
*sections* (xz and yz through the bead), *tilt* (as above, with the deviance
per plane), *pupil* (the excitation pupil's magnitude -- the iris, the fill
and γ, without the SLM pattern -- and its phase with the pattern, in π, the
aberration over the lit disc and its Zernikes, in *aberration units*),
*alignment* (as above).  On *planes* and *sections* the tick *global
contrast* switches between each plane's own scale, data and model together,
which shows every plane's shape, and one scale for all, the brightest
plane's, which shows how the light falls off away from focus.
The pattern is left out of the magnitude because a pupil pixel its sharp
step crosses holds the step's mean over the pixel, near 0 where the step
halves it: that is what keeps the donut's zero as dark on the fit's grid as
on a fine one, not light the beam loses, and drawn as a magnitude it looked
like a dark ring.
Residuals that repeat across planes are something the model misses; stripes
along lines are background.

## References

- Liu, Chen, Hellgoth et al. 2024, Universal inverse modeling of point spread
  functions for SMLM localization and microscope characterization, Nat
  Methods: uiPSF, whose model this extends,
  [doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x)
- Marrucci, Manzo, Paparo 2006, Optical spin-to-orbital angular momentum
  conversion in inhomogeneous anisotropic media, Phys Rev Lett: the q-plate,
  the vortex retarder's Jones matrix,
  [doi:10.1103/PhysRevLett.96.163905](https://doi.org/10.1103/PhysRevLett.96.163905)
- Richards & Wolf 1959, Electromagnetic diffraction in optical systems II,
  Proc R Soc A: vectorial focusing,
  [doi:10.1098/rspa.1959.0200](https://doi.org/10.1098/rspa.1959.0200)
- Leutenegger, Rao, Leitgeb, Lasser 2006, Fast focus field calculations, Opt
  Express: the focused fields the model is checked against,
  [doi:10.1364/OE.14.011277](https://doi.org/10.1364/OE.14.011277)
