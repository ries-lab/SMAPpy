---
version: "12"
covers: [smappy.psf.SplinePSF, smappy.pipeline.one_per_molecule, smappy.io.calibration.load_spline_calibration, smappy.io.calibration.SplineCalibration, smappy.io.calibration.evaluate_spline, smappy.io.calibration.warn_on_em_mismatch, smappy.io.calibration.matched_to_em, smappy.fit_rois.cut_rois, smappy.calibrate.core.build_calibration, smappy.calibrate.psf_source.PSFSource, smappy.plugins.fit.SplineFit.psf_start, smappy.calibration_list.find, smappy.calibration_list.matches, smappy.calibration_list.recorded_calibration, smappy.io.embedded.image, smappy.calibrate.depth.depth_spline, smappy.calibrate.depth.auto_focus, smappy.calibrate.depth.insitu_focus, smappy.calibrate.insitu_run.heldout_deviance, smappy.calibrate.insitu_run.held_pupil, smappy.field_splines.bilinear, smappy.calibrate.microscope_psf.calibration_path, smappy.calibrate.microscope_psf.record, smappy.calibrate.depth.model_of, smappy.calibrate.depth.in_beads_orientation]
---

## What it does

This is the 3D fitter.  It does what [Gaussian 2D](plugin:Localize/Gaussian 2D)
does -- reads the camera frames, finds the single fluorophores that are on,
and fits each one to get its position far below the size of a pixel -- but
the model it fits is not a Gaussian.  It is the **measured** image of a point
source on this microscope, at every height, taken from a
[bead calibration](plugin:Panels/Glossary) (also called a spline calibration,
cspline or experimental PSF model) and interpolated with cubic splines -- the
method of
[Li et al. 2018](https://doi.org/10.1038/nmeth.4661).
Because that image changes with the emitter's distance from the focal plane,
the fit also tells how far it was: every localization gets a `z_nm` and a
`z_err_nm` besides `x`, `y` and the photons.

The shape has to change with z in a way that tells above from below.  The
usual way is a weak cylindrical lens in the detection path
([astigmatism](plugin:Panels/Glossary)):
the spot is then stretched along one axis above focus, along the other below,
and round in between.  Any other engineered [PSF](plugin:Panels/Glossary)
(point spread function: the image one molecule makes on the camera) works as
well, as long as the
calibration was measured with it -- and so do the aberrations of an ordinary
objective, which a Gaussian would get wrong and a measured model does not.

What it needs:

* **A calibration** of this microscope, in this configuration: a z-stack of
  fluorescent beads on a coverslip, turned into a model with
  the [PSF calibration window](plugin:Panels/PSF calibration) (the *PSF
  calibration* section of the Localize tab opens it; saving the calibration
  puts it into this plugin's *calibration* field).  Without one, the model
  can be the microscope's own or be learnt from the movie: *PSF model*, below.  A SMAP `_3dcal.mat` works as well, and
  can be kept as an `.h5` by loading and saving it:
  `save_spline_calibration("beads.h5", load_spline_calibration("beads_3dcal.mat"))`,
  both from `smappy.io.calibration` (SMAP's averaged bead stack is not
  carried over; the spline is, turned round if it was mirrored).  Take
  the beads with the same objective, lens, filters, camera and camera
  settings as the data; a calibration from another day is fine as long as
  none of these changed.  With *PSF model* on *auto*, the
  calibration made for this microscope in the state the data were taken in
  is found and used.
* **The camera**, exactly as for the Gaussian fitter: the conversion to
  photons must be right, or every photon count and every precision is off.
* **Sparse enough data**: an emitter with a neighbour inside its
  [fit box](plugin:Panels/Glossary) (also called ROI size or fitting window:
  the square of pixels fitted around it) is fitted
  as one spot, and its z is pulled towards focus (see *Output*).

For 2D data without a calibration, use [Gaussian 2D](plugin:Localize/Gaussian 2D);
for two channels on one camera, *Spline 3D 2C*.

## How it works

```figure-setup
from scipy.special import erf
from smappy.calibrate.core import CalibrationSettings, build_calibration, collect_beads
from smappy.calibrate.input import BeadStack
from smappy.io.calibration import evaluate_spline
from smappy.psf import SplinePSF
from smappy.simulate import ASTIGMATISM, astigmatic_sigmas, bead_stacks
# one simulated bead z-stack (nine beads, astigmatic, 40 nm steps) -> a calibration
stacks, z_objective = bead_stacks(1, seed=0, dz_nm=40.0)
beads = collect_beads([BeadStack(stacks[0].astype(np.float32), z_objective, source="beads")],
                      CalibrationSettings(roi_size=21, smooth_z_nm=40.0))
cal = build_calibration(beads).calibration
model = SplinePSF(cal)
rng = np.random.default_rng(1)

def true_psf(z_nm, x0, y0, size=13):
    """The PSF the beads were drawn with: an astigmatic, pixel-integrated Gaussian."""
    sx, sy = (w / 100.0 * np.sqrt(2.0) for w in astigmatic_sigmas(np.asarray(z_nm, float), 130.0, *ASTIGMATISM))
    k = np.arange(size)[None]
    ex = 0.5 * (erf((k + 0.5 - x0[:, None]) / sx[:, None]) - erf((k - 0.5 - x0[:, None]) / sx[:, None]))
    ey = 0.5 * (erf((k + 0.5 - y0[:, None]) / sy[:, None]) - erf((k - 0.5 - y0[:, None]) / sy[:, None]))
    return ey[:, :, None] * ex[:, None, :]

# spots at known z, drawn from the true PSF (not from the spline), fitted with the spline
levels = np.arange(-600.0, 601.0, 100.0)
z_true = np.repeat(levels, 250)
x0 = 6 + rng.uniform(-0.5, 0.5, z_true.size)
y0 = 6 + rng.uniform(-0.5, 0.5, z_true.size)
rois = rng.poisson(10.0 + 2000.0 * true_psf(z_true, x0, y0)).astype(np.float32)
fitted = model.unpack(model.fit(rois))
ok = np.isfinite(fitted["z_nm"])
```

The detection, the fit boxes and the fit itself are those of
[Gaussian 2D](plugin:Localize/Gaussian 2D), which explains them step by step:
the counts are converted to photons, candidates are found in a
difference-of-Gaussians filtered image, a square fit box is cut around each, and
the fit box is fitted by maximum likelihood with Levenberg-Marquardt.  Fits of
one frame that end less than a pixel apart are one molecule's, and only the one
nearest its candidate is kept: far from focus an astigmatic spot is a streak
whose two ends are both found as peaks, and without this a molecule there was
fitted twice (on the simulated movies of the
[DECODE](plugin:Localize/DECODE) benchmark, 12 -- 20 % of isolated molecules
300 -- 700 nm from focus; the share of fits that are real molecules rose from
0.83 to 0.99, and as many molecules were found).  What is different here is the
model, and where it comes from.

**1. The calibration.**  Beads are small and bright, so a bead's image *is*
the PSF (the point spread function: what the microscope makes of a single
point of light).  A bead calibration steps the objective through focus
over a few beads, finds them, aligns their stacks to each other in x, y and z
below a pixel, averages them, and smooths the average a little along z.  The
result is the PSF sampled on a grid: one image every *dz* nanometres (the step
of the bead stack) over a range of about a micrometre or more.

**2. A smooth model between the samples.**  An emitter is almost never exactly
on the grid.  To get the PSF anywhere -- a fraction of a pixel off centre, and
between two planes -- the grid is interpolated with a **cubic spline** in x, y
and z: within each small box of the grid, a smooth polynomial that passes
through the measured values and joins its neighbours without a kink.  That
makes the model, and how it changes with x, y and z, available everywhere,
which is what a fit needs.

```figure The calibration.  Top: the spline model at five heights, as the fitter sees it in a 13-pixel fit box.  Bottom: the PSF the simulated beads were drawn with.  The spot is stretched along x below focus and along y above it; the model has learnt that from nine beads.
heights = np.array([-600.0, -300.0, 0.0, 300.0, 600.0])
fig.set_size_inches(7.5, 3.4)
axes = fig.subplots(2, 5)
centre = np.full(len(heights), 6.0)
truth = true_psf(heights, centre, centre)
for k, z in enumerate(heights):
    image = evaluate_spline(cal, 6.0, 6.0, float(cal.z_nm_to_index(z)), 13)
    axes[0, k].imshow(image, cmap="magma")
    axes[1, k].imshow(truth[k], cmap="magma")
    axes[0, k].set_title(f"z = {z:+.0f} nm", fontsize=9)
axes[0, 0].set_ylabel("spline model", fontsize=9)
axes[1, 0].set_ylabel("true PSF", fontsize=9)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
```

**3. The fit.**  Each fit box is compared with the model: the calibrated PSF at
position $(x, y)$ and height $z$, scaled to $N$ photons, on a flat background
$b$ per pixel.  The five parameters $x, y, N, b, z$ that make the observed
photons most probable are the result.  z is found the same way x and y are:
the shape of the spot is what depends on it, and the fit changes z until the
model's shape matches the spot's.

The fit starts at the centre of mass of the fit box, at the background of its
border pixels, and at the *start z* -- the focal plane of the calibration
unless set otherwise.  From
there Levenberg-Marquardt walks to the best z; with an astigmatic PSF the
shape changes monotonically over the range, so there is one best z to find.

**4. Precision.**  As for the Gaussian fitter, the Cramér-Rao lower bound
(CRLB) from the model says how precisely each parameter can be known from the
photons there are, and it is written as `x_err_nm`, `y_err_nm` and
`z_err_nm`.  It depends on z: where the spot is small it is sharp and
precise; far from focus it spreads over more pixels and more background, and
the precision falls.  z is typically two to four times less precise than x
and y.

```figure The fit gives z back.  Spots simulated at known heights (2000 photons, 10 background photons per pixel) from the true PSF, not from the spline, and fitted with the calibration of the figure above.  Left: fitted against true z, with the line of perfect agreement.  Right: the scatter of each coordinate about the truth (dots) against the precision the fitter reported (lines) -- x and y trade places above and below focus, and z is best near focus.
fig.set_size_inches(7.5, 3.2)
left, right = fig.subplots(1, 2)
show = ok & (rng.uniform(size=ok.size) < 0.15)
left.plot(z_true[show], fitted["z_nm"][show], ".",
          ms=2, color="#1f77b4", alpha=0.5)
left.plot([-700, 700], [-700, 700], color="#d62728", lw=1)
left.set_xlabel("true z (nm)")
left.set_ylabel("fitted z (nm)")
colours = {"x": "#1f77b4", "y": "#2ca02c", "z": "#d62728"}
for name, error, truth, scale in (("x", "x_err_pix", x0, 100.0), ("y", "y_err_pix", y0, 100.0),
                                  ("z", "z_err_nm", z_true, 1.0)):
    value = fitted["z_nm"] if name == "z" else fitted[f"{name}_roi"]
    scatter, reported = [], []
    for level in levels:
        m = ok & (z_true == level)
        scatter.append(np.std(value[m] - truth[m]) * scale)
        reported.append(np.median(fitted[error][m]) * scale)
    right.plot(levels, reported, color=colours[name], label=f"{name}, reported")
    right.plot(levels, scatter, "o", ms=4, color=colours[name])
right.set_xlabel("true z (nm)")
right.set_ylabel("precision (nm)")
right.set_ylim(0, None)
right.legend(frameon=False, fontsize=8)
```

**5. The table.**  Positions are converted to nanometres with the *pixel
size* (which the file records, so a position in camera pixels is `x_nm`
divided by it; no pixel attributes are kept), fits that failed or whose z is not a number are dropped, and the table is saved as `<acquisition>_locs.hdf5`.

**6. The focus in the sample.**  A bead calibration is the PSF of a bead
*on the coverslip*.  A molecule some way into a watery sample looks
different.  The [index mismatch](plugin:Panels/Glossary) (also called
refractive-index mismatch: oil and water bend light differently) adds a
spherical aberration that grows with the depth.  And only molecules within
about a wavelength of the coverslip send the extra light beyond the critical
angle ([SAF](plugin:Panels/Glossary), supercritical-angle fluorescence) into
the objective.  A calibration made with the pupil (Zernike) method keeps its
model inside the spline's file.  From it, the fit draws a new spline for the sample:
the beads' aberrations, with molecules at every height above the coverslip
and the objective's focus moved *focus depth* into the sample.  z is then the
**height above the coverslip**, not the objective's movement.

*focus* says how the position is known:

* *coverslip edge* (the default) finds the focus from the lowest
  localizations.  In most samples some molecules are on the coverslip, so the
  heights have a lower edge, and the focus is moved until that edge is at 0.
  It takes a second or two.
* *typed* takes it as given: the focus drive's reading, for a sample that does
  not touch the coverslip.
* *beads' focus* fits with the beads' spline as it is, not drawn in the sample.

**Where the model comes from: *PSF model*.**  Four choices:

* *auto* (the default) takes the calibration listed for the file's microscope
  and state.
* *file* takes the calibration you choose.
* *microscope* takes the objective's pupil from the microscope manager, with no
  beads of the data's own day.
* *in situ* learns the model from this movie's own molecules before the fit.
  It takes minutes, and is for when there is no calibration, or when the depth
  or the PSF has to be right.

**In situ** runs the [PSF calibration](plugin:Panels/PSF calibration)'s in situ
method on this movie, without opening that window.  It needs a model to start
from, and *start from* names it: a file, the microscope, or *auto*, which takes
the pupil calibration listed for this microscope, else the microscope's pupil,
else its optics in theory.  *learn* says how much the molecules teach.  On
*focus and blur* every aberration of the start is held.  On *phase* (the
default) the aberrations are learnt too -- a refractive-index mismatch, a
coverslip of another thickness, the beads' day against today's -- and on *phase
and apodisation* the pupil's brightness profile as well.  From the coverslip's
edge, the focus starts at the edge and is learnt; typed, it is held where it was
typed and the rest is learnt around it.

The edge is found once for a file and its settings: *Preview* finds it and
draws the heights it came from, with the coverslip at 0 and the plane in focus
marked, and the Run after it uses what Preview found.  A Preview never learns in
situ: it uses what a Run learnt before, and else fits with what in situ starts
from; *focus depth* shows in
grey what was found -- the edge, and what learning made of it ("edge 692 nm,
learnt 705 nm").  A learnt result is also kept on disk, so it is not learnt
again in the next session.  A bead-average calibration has no model: there the
setting is not shown, and the edge fits as calibrated.

**Without a bead calibration: the microscope's pupil.**  *PSF calibration*'s
*Add to microscope...* keeps the objective's pupil with the microscope, for
each state of its 3D lens and each colour; smappy comes with one for M2 and
for M5.  *PSF model* on *microscope* takes the one for the file's state and
camera, and the *calibration* field names it in grey.  The pupil is drawn into a spline with the
file's emission and pixel, once, and kept as a file in smappy's settings
folder, which the fit and its history name.  It has a model, so *focus* draws
it in the sample as it draws a pupil calibration.  It is the PSF of beads of
another day: the blur, a re-aligned 3D lens and the coverslip of the data are
not in it, so a bead calibration of the data's own day is better where there
is one.  *PSF model* on *auto* never takes it; in situ starts from it.

**Without beads or a kept pupil: the theory of the optics.**  For a microscope
that keeps no pupil, *microscope* stands for its *optics in theory*,
where its entry gives the objective's NA (`microscope_psf.theory_pupil`).  The
pupil is then the minimal model with no aberration but the 3D lens's
astigmatism -- the entry's for the state of its 3D lens, else that of any
earlier model of the same microscope, camera and lens state: a pupil it keeps
in another colour, else the newest pupil calibration listed for it -- γ the entry's or one kept under
another state of the 3D lens, else 0.36, and a 20 nm blur.  It is a start, not
a calibration: the real objective's aberrations are not in it, and z can be off
by tens of nanometres.  The form says so while nothing is learnt, and a Run
warns with what the theory was made of.  With *PSF model* on *in situ* the
movie's own molecules teach the aberrations, starting from it -- the in situ
calibration without beads.  Where the NA, the pixel or the emission is not
known, there is nothing to start from, and the form and the run say which is
missing.  Where the aberrations learnt are refused by the checks (*In detail*),
the fit goes on with the theory at the focus learnt, and warns that its PSF is
uncalibrated.

**After the fit.**  Once the last frame is fitted, the steps of the folded
section [*after the fit*](plugin:Analysis/After fit/After the fit) run over
the whole table before it is saved: a drift correction (none by default),
which corrects z as well unless its *correct z* says otherwise, and a chain
of your own.  *Run these now*, at the
foot of the section, runs them on the open localizations later, without
fitting again.

## In detail

**The spline.**  The calibration is a grid of $n_z \times n_y \times n_x$
boxes (voxels): one pixel wide laterally, $dz$ deep.  Within each box the PSF
is a tricubic polynomial of the fractional offsets $u, v, w \in [0, 1)$ of the
point from the box's corner, in x, y and z,

$$\mathrm{PSF}(x, y, z) = \sum_{p=0}^{3} \sum_{q=0}^{3} \sum_{r=0}^{3} a_{pqr}\, w^{p}\, v^{q}\, u^{r} ,$$

so 64 coefficients per box, stored as an array of shape
$(64, n_z, n_y, n_x)$ in the order $16p + 4q + r$.  The bead average
computes them by not-a-knot cubic interpolation of the averaged bead
stack along each axis in turn, after normalising it so that the brightest
plane sums to 1 over the calibration ROI; $N$ is then the photons in that
plane.  A SMAP file brings its own coefficients.

**The model.**  For pixel $i$ of a fit box centred on the candidate,

$$\mu_i = b + N\, \mathrm{PSF}(x_i - x, y_i - y, z) ,$$

where the fit box sits in the middle of the (larger) calibration grid.  Its
derivatives are those of the polynomial,

$$\frac{\partial\mu_i}{\partial x} = -N \frac{\partial\,\mathrm{PSF}}{\partial u}, \qquad \frac{\partial\mu_i}{\partial z} = N \frac{\partial\,\mathrm{PSF}}{\partial w}, \qquad \frac{\partial\mu_i}{\partial N} = \mathrm{PSF}, \qquad \frac{\partial\mu_i}{\partial b} = 1 ,$$

and the same for y; z is fitted in units of grid planes and converted at the
end.  The likelihood, the Levenberg-Marquardt steps (with the expected
information as curvature) and the CRLB are exactly those of the Gaussian
fitter, with these five derivatives: the Fisher information

$$I_{jk} = \sum_i \frac{1}{\mu_i}\,\frac{\partial\mu_i}{\partial\theta_j}\,\frac{\partial\mu_i}{\partial\theta_k}$$

at the fitted $\theta = (x, y, N, b, z)$, and $\mathrm{CRLB}(\theta_j) = [I^{-1}]_{jj}$.
Because the model is the measured PSF, the CRLB includes everything the PSF
does with z -- which is what makes the z precision curve of the figure above
come out of the fit rather than from a formula.  A calibration made from few,
noisy beads has bumps of its own that the fitter takes for information, and
then reports a z precision that is too good; smoothing the calibration along
z (the bead average's *smoothing z*) is what prevents it.

**z.**  The spline's z index $k$ is converted with the calibration's plane
spacing $dz$ and its focal plane $k_0$ (`z0` in the file),

$$z = -(k - k_0)\, dz , \qquad \sigma_z = \sqrt{\mathrm{CRLB}(k)}\; dz .$$

The minus sign is the convention SMAP uses: the calibration records where the
*objective* was, and a bead is below the focus by as much as the objective was
raised.  z is therefore relative to the calibration's focal plane, not to the
coverslip, and in the nanometres the objective moved -- no correction for the
different refractive index of the sample is made (for an oil objective
imaging into water, real distances are shorter, by a factor of roughly 0.7 to
0.8; [Math Parser](plugin:Analysis/Process/Math Parser) can apply one).

**The start and the limits.**  x and y start at the fit box's centre of mass,
the background at the mean of the fit box's border pixels, the photons at the
brightest pixel above background divided by the model's central value, times
4, and z at *start z* (0 nm by default, the plane $k_0$).  A z step is capped at a third of the
calibration's depth (at least two planes) at first, and the cap is halved whenever the step reverses.
z is held inside the calibration: a fit that tries to leave it stops at an
end.  During the fit $N \geq 1$ and $b \geq 0.01$; x and y are not held.

**Mirroring.**  SMAP flips bead images in x before it builds the spline when
they were read out through the EM register of an EMCCD, which mirrors them,
and flips data from that register the same way when it loads them.  Here the
data are never flipped, so such a calibration is turned round once, when it
is loaded, and is from then on a calibration like any other.  The spline is
reflected about the middle of its grid, $\mathrm{PSF}'(u) =
\mathrm{PSF}(n_x - u)$ along x: the boxes are taken in reverse order, and
since each is now crossed the other way ($u \to 1 - u$), its polynomial is
rewritten in powers of the new offset,

$$a'_{pqs} = (-1)^s \sum_{r=s}^{3} \binom{r}{s}\, a_{pqr} ,$$

with the z and y powers untouched.  An odd $n_x$ gains one box, a copy of the
new last one, which keeps the fit box where the fitter centres it in the grid.
Fitting the data as they are with the turned spline gives the positions, z
and photons that fitting the flipped data with the original gives, to within
the rounding of single precision (checked on simulated splines).  Whether
SMAP flipped the beads is read from its own record of it, `EMon`, not from
its setting `emmirror`, whose "no mirror" (2) was once taken here for a flip;
a file with no `EMon` is taken as flipped if `emmirror` is 1 or 3.
Calibrations from the bead average are never mirrored.

**EM gain.**  A calibration records whether the beads were taken with
[EM gain](plugin:Panels/Glossary) -- the electron multiplication of an EMCCD
camera -- the PSF calibration reads it from the bead files' metadata, a
SMAP calibration carries it -- and if the data's camera says otherwise, the
spline is mirrored in x to match: the EM register of many EMCCDs reads out
mirrored, so a model from beads on the other port (the conventional
amplifier's, say, as the DECODE example beads were taken) is mirrored against
the data.  The turn is the one above, exact, done when the model is made; the
[DECODE](plugin:Localize/DECODE) fitter flips its frames instead, for the
same reason, and so does *focus* on *coverslip edge*: it fits the beads' spline and
its drawings, all in the beads' orientation, so the spots it reads are
mirrored into it.  The fit says so in a warning, which stays in the plugin's
output and its status, and goes into the run's text, so the history and the
fitted file (`metadata["warnings"]`) keep it.  Where either side does not
record its EM gain, nothing is turned.  A field-dependent calibration is not
turned -- mirroring its grid of splines needs the chip's width -- and the fit
only warns.  The EM gain's excess noise is
handled as in the Gaussian fitter.  So is the camera's read noise: its variance is
added to data and model, one electron without EM gain by default (*read
noise*), which also keeps a pixel whose spline model nears zero from
dominating a fit at low background (see
[Gaussian 2D](plugin:Localize/Gaussian 2D)).

**The focus in the sample.**  The pupil model is drawn
(`smappy.calibrate.depth`) for an emitter at height $h$ with the objective
moved $f$ (*focus depth*) from the coverslip: the stage defocus $-f$, and the
emitter's depth $h$ in the sample.  The sample's index is the one the
calibration was learnt with (recorded with the spline as `sample_index`)
unless *sample index* chooses another; *index matched* is the model's
immersion index.  The bead's size is left out and the
learnt blur kept.  The planes are the calibration's $dz$ apart, as many about
the plane in focus as the bead spline has about its own.  They reach at most
300 nm below the coverslip, into the glass, where an emitter is drawn as one
on the coverslip with the focus that much farther away.  Nothing is there, but
with a focus slightly wrong the lowest molecules are fitted there instead of
being parked on the spline's edge.  Fits below 0 are filtered afterwards, like
any other.

*coverslip edge* reads 10 blocks of 50 frames spread over the fitted range and cuts the
fit boxes as the fit does.  It keeps the 4000 with the most photons above the
fit box's edge (not the brightest peak, which would favour molecules in
focus), and fits them with 30 iterations.  It takes the lower edge of their
heights by maximum likelihood, as in situ learning does: on the lowest 30 % of
the heights, a flat density above the edge, optionally a pile-up on it, each
height blurred by at most 3 times its CRLB.  The first fit is on the bead
spline, whose z is the objective's movement, and its edge gives the first
focus.  Then come at most 4 passes on drawn splines, each moving the focus by
the edge's offset times the focus per height ($n_{imm}/n_{med}$ to begin
with, then measured between passes).  They stop once the edge is within
15 nm of 0, and the pass with the edge nearest 0 is kept.  The position found
is written into the settings as *typed*, so the history and the file name it.
Without molecules on the coverslip the edge belongs to the lowest molecules,
above it, and the position comes out short by their distance: on simulated
heights starting 250 nm above the coverslip, by about 200 nm.  The run says so
in its log.  So little depends on the depth there that it rarely matters.

*PSF model* on *in situ* runs the in situ calibration (`insitu_run.run_insitu`).  On *focus
and blur*, *hold* is set to every aberration.  The bead model's whole pupil, phase and magnitude,
is held -- a *minimal* model's γ, a Zernike model's magnitude modes -- and a
phase mode up to its order that it lacks is held at 0.  The beads' SAF
damping is not: it is the beads', and a molecule's light beyond the critical
angle follows its own depth.  Learnt are
the focus, the blur and each molecule; with nothing of the pupil to learn
there is no twin test.  It starts at the position the edge gives, from 1000
molecules, in at most 2 rounds; with *focus* *typed* the focus is held there
(*focus fit* typed) and only the blur and the molecules are learnt.  The spline is the learnt model drawn as
above, at the learnt focus.  It is kept in the configuration directory's
`sample_depth` folder (not beside the data, where *PSF model* on *auto*
would take it for a bead calibration), and the run fits with it at the
*beads' focus*, so the history names the file.

**Learning the aberrations, and checking them.**  On *learn* *phase* (*hold*
the start's: γ, the pupil's brightness profile, and the phase above the
model's order are the beads') or *phase and apodisation* (*hold* nothing), the focus
is learnt first, as above, but from the molecules a calibration in situ
chooses (2000 of them, spread over heights).  The pupil is then learnt from
the same molecules, starting at that focus, in at most 4 rounds with the twin
test.  A tenth of the blinks were set aside before either learning saw them.
Each of them is localised on both models, from heights 0 to 3000 nm in steps
of 250 nm, and the deviance of its region -- twice the log-likelihood it loses
-- is summed (`insitu_run.heldout_deviance`).  The pupil learnt is kept only if
it explains the molecules held out better; the log says by how many nats per
molecule.  If it does not, the fit uses the focus learnt alone, with the beads'
aberrations, and warns: more freedom that the held-out molecules do not
support is fitting the noise or a few odd molecules.

**The depth guard.**  A pupil learnt is refused, however well it explains the
molecules held out, when it moved the focus more than 500 nm from the focus
learnt alone (`depth.DEPTH_GUARD_NM`); the fit then uses the focus alone and
warns.  Where no molecule marks the coverslip, the brightness profile and the
focus trade against each other, and a better fit can be bought with the
depth: on one M2 data set (sun1 on the nuclear envelope) *everything* moved the
focus from 692 to 1718 nm and every localization with it, while the pupils that
were right moved it by 143 to 289 nm on the others.  Before the first such
run for a file and its settings the fitter asks, since it takes minutes,
offering the focus alone instead.

**A PSF that varies over the field.**  A calibration learnt with *field
dependence* in the [PSF calibration](plugin:Panels/PSF calibration) holds one
spline per point of a grid over the chip, as many as its learnt astigmatism
and coma need: one when the field is flat.  Each spot is then fitted with the
four splines around its place on the chip, blended in proportion to how near
each is (bilinearly).  A spline is linear in its coefficients, so the blend is
exactly the spline of the blended PSFs.  A spot outside the grid takes its
edge's splines.  With four splines a fit takes about 1.7 times as long as
with one.  A grid finer than 9 × 9 keeps only the middle of each spline, which
limits the fit box: the fit says so when it is too large.  A *focus* in the sample draws every spline of the grid at that
depth.  The study behind it, with the bias it removes,
is in the repository's `docs/uipsf/field-dependence.md`.

**Compared with the paper.**  The method is that of
[Li et al. 2018](https://doi.org/10.1038/nmeth.4661); what the code does
differently (the first two concern the bead average; a SMAP
calibration brings its own coefficients):

* **The beads' background and scale.**  The paper subtracts each bead stack's
  minimum and divides by the summed intensity of its central plane; here each
  stack loses the median of its border pixels over all planes, and the
  average is scaled so that its brightest plane sums to 1.
* **Smoothing.**  The paper smooths along z with a smoothing B-spline; here
  with a Gaussian of *smoothing z* (20 nm by default), after which negative
  values are set to zero.
* **The fit.**  The expected information as curvature (see
  [Gaussian 2D](plugin:Localize/Gaussian 2D)); one z start, where the paper
  fits twice, from 500 nm above and below focus, and keeps the more likely;
  one read-noise variance for the chip, where the paper's sCMOS model has one
  per pixel; and no refractive-index factor (the paper multiplies z by 0.75).

## Parameters

### model.source
*auto* where a calibration of this microscope is listed: every one the PSF
calibration window saves is.  With none listed, the form says so, and Run offers
to learn the model in situ instead; it never does so unasked, and a batch stops.
*in situ* where there is no calibration, or where the sample is not what the
beads saw.  *microscope* for a quick look without beads.  Choosing a file in
*calibration* sets this to *file*, and clearing it sets it back to *auto*.

### model.start_from
Shown in situ.  Nearer to the truth is better: beads of the same week with the
same 3D lens before the microscope's pupil, and that before its optics in
theory.  A bead average or a SMAP calibration holds no pupil, so in situ cannot
start from one; *auto* passes over them.

### model.calibration
Made once per microscope configuration, with the objective, filters and
camera settings of the data.

With *PSF model* on *auto* the field is empty and says in grey which calibration
that is.
Every calibration *PSF calibration* saves is kept in a list, as a link to
its file, with the microscope its beads were taken on: the entry and its
setup version, the state of each device the PSF depends on (the 3D lens,
the filters, a 4Pi's open arms and its deformable mirrors), the camera and EM gain on or off.  *auto* takes one that
matches the data on all of these -- the one taken nearest in time to the
data -- and calibrations saved in the data's folder or the folder above it
are found too, without being listed.  A calibration that matches none of
this is never taken on *auto*: one of another lens state fits, badly, without
an error.  ▾ beside the field, or a right click in it, lists every
calibration found, those that do not match marked, and *auto*.

A fitted `.h5` works here too: every fit keeps the calibration it used inside
the localization file -- the spline's knots, from which the spline is made
again exactly, and the pupil model it was drawn from, about half a megabyte --
so a file fitted once is the calibration of the next data set, with nothing
else to find.  A file fitted before calibrations were kept in it stands for
the calibration it recorded, which is refused, naming it, if it has been
moved or deleted since.

A calibration keeps how the microscope was set for its beads, and the form
and the fitted file's warnings say when the data were taken otherwise: the 3D
lens, the filter, and on a microscope with deformable mirrors (the Vienna
4Pi) each mirror, mode by mode.  The calibrated PSF holds what the mirrors
applied, so two settings count as the same only while every mode agrees
within the device's *tolerance* in the microscope's entry.

With *PSF model* on *microscope* the field is greyed and names the pupil (above,
"Without a bead calibration"): *M2's pupil, 3DA: on · far red*.  The run writes
the drawn file's path into it.

### channels.split
*two channels* is for a split camera: the frame is cut into its two channels
by *layout* and *split position*, a mirror undone, and each channel is
detected and fitted on its own -- a dim channel then has a threshold of its
own instead of the bright one's.  Nothing pairs the two, and nothing maps one
onto the other: each localization is on the chip where its channel saw it,
with `camera_channel` saying which.  That table is what *Calibrate
transform* registers the channels from.  No file records whether the
splitting dichroic was in, so the choice is yours.

### channels.layout
On *microscope*, the entry of the microscope the file was taken on gives it
([Microscope manager](plugin:Panels/Microscope manager)) -- the layout, the
main channel and where the channels lie, its arms' regions or the frame's
halves -- and the part says it in one line; a file no entry recognises asks
for it to be chosen.  *main channel* is shown either way: on *the
microscope's* it is the entry's, its transmitted arm, and choosing the other
half swaps the two dyes while the entry's regions and mirror stay.  Choose a
layout by hand and *split position* appears too.  Read only on *two
channels*.
### fit.roisize
At least 2 pixels smaller than the calibration laterally (the Bead
calibration's *bead box*, 27 by default), or the fit refuses to start:
beyond the grid the model would only repeat its edge.  Large enough for the widest,
most defocused spot; the default 13 holds the spots of the figures above, over
$\pm$600 nm.

### fit.per_pixel_noise
For an sCMOS: each pixel's own offset and read noise, from the noise map of
the file's camera and readout mode, which
[Camera noise calibration](plugin:Localize/Camera noise calibration) makes from
a dark movie.  It helps most at low backgrounds and near hot pixels, costs
about 1 % of the fitting time, and the precisions then account for each
pixel's noise.  Without a map for the readout mode, or with frames outside the
map, the fit is refused and the form says why.

### model.focus
*coverslip edge* is right for most data, and costs a second or two before the
fit.  *typed* where the sample does not touch the coverslip (a nucleus, a
tissue section), or where the focus drive's reading is trusted.  *beads' focus*
for molecules near the coverslip with the focus there too, or to compare with
an older fit.  Drawing needs torch (`pip install smappy-smlm[uipsf]`): without
it, the edge fits as calibrated and warns, and the others stop and say so.  A
live fit has no frames before it starts to find the edge in or learn from: on
the *coverslip edge* it fits as calibrated and warns -- the form says so as
soon as *live* is ticked -- and in situ stops.  Type the focus for z above
the coverslip.  In situ there is no *beads' focus* to choose: it is learnt.

### model.learn
Shown in situ.  *phase* for most: above all when the beads were not imaged as
the sample is -- beads in water, cells in a mounting medium; an old calibration
-- or when fits deep in the sample show z compressed or skewed, and always when
starting from the optics in theory, which hold no aberrations of the real
objective.  It needs a few hundred
molecules held out to judge, so a few thousand blinks in the movie.
*focus and blur* when only the depth matters, and the beads were imaged in the
same medium and on the same kind of coverslip as the sample.
*phase and apodisation* rarely: the brightness profile is the objective's, and
learnt from molecules it trades with the focus, which is then held at the edge
or where it was typed.

### model.learn_order
Read with *learn* on *phase* or *phase and apodisation*: the phase is learnt
up to this radial order and held above it.  *auto* is 6, what a calibration
learns up to, and right for most data: it includes the spherical aberration
(order 4) that a sample deeper than the beads' plane, or in another medium,
adds.  Lower it to 4 for few molecules, where the high orders only fit noise;
raise it to 8 for a movie with many bright molecules and a PSF far from the
beads'.  The order is always this one, never the calibration's own: a start
drawn from the microscope's optics in theory carries astigmatism alone, which
at its own order 2 left a sample's spherical aberration to the focus, a few
hundred nanometres off on M2.

### model.focus_nm
How far the objective was moved up from the coverslip, as its focus drive
reads, not the true distance in the sample.  An error of a few hundred
nanometres changes little.  On *coverslip edge* it shows what was found for
this file -- the edge, and the focus learnt -- once a Preview or a Run has
found it.

### model.medium
What the *sample* is in, which can differ from what the calibration's
emitters were in.  *auto* draws the PSF at the index the calibration was
learnt with (*auto (as calibrated)*, the number beside it showing it): right for a
calibration made in the same medium as the data, such as molecules on glass
in the same buffer.  For beads calibrated in water and cells imaged in a
dSTORM buffer, choose *blinking buffer* (1.345: a GLOX buffer with about
10 % w/v glucose; fixed cells in PBS are about 1.340); for a mounting medium
matched to the oil, *index matched*, and the depth then hardly matters.
*water* for live cells in medium.  When the PSF is drawn for another index
than the calibration's, a line under the form says so: expected for beads in
water and a sample in buffer, worth a second look for a calibration made in
the data's own medium.  A spline from a bead average has no model and no
index to draw at.

### model.sample_index
In grey, the index the choice stands for; typing over it makes the choice
*typed*.  Around 1.45 for glycerol-based mounting media.

### model.z_start_nm
Worth moving only when most of the data is far from focus on one side, where
a start at the focal plane has the farthest to go.  With a focus in the
sample it is relative to the plane in focus, wherever that lies above the
coverslip.

### fit.iterations
Defocused spots can take more steps than in 2D; 50 is usually plenty, and
the `iterations` attribute shows a fit that ran out.

### camera.em_on
Also compared with the calibration's EM setting; see *EM gain* above.

### output.raw_frames
50 is enough to see what the camera saw at the start, the end and a few
points between.  Each kept frame costs its size in the file: for a
256 x 256 camera ROI about a quarter of a megabyte, for a full 2048 x 2048 sCMOS
chip 16 MB, so fifty of those are 800 MB -- set fewer there.

### output.show_tags
`PIZStage` draws the piezo position, which shows at once whether the focus
lock held.  The figure opens when the fit is done; a window of it still
open from an earlier fit is redrawn every 5 seconds while the fit runs, in
place and without coming to the front, so a focus lock that slips is seen
during the acquisition.  On a microscope whose
piezo has another name, put that name (or part of it) here.  Every tag that changed is kept in the file whatever this
says; Analysis/Measure/Time Course draws any of them later.

### region.shapes
To fit only part of the camera frame -- one cell of several, or everything
but a bright bead or a dirty corner -- press *Preview* and draw on the
frame it shows.  Press *fit in: rectangle* (green) or *leave out: rectangle*
(dashed red) above the figure and drag: the shape is drawn and the button
lets go, so a drag with no button pressed never draws one by mistake.  A
right-click on a button chooses its shape -- rectangle, ellipse (along x and
y) or polygon, drawn by clicking its corners and then the first one again.
Every shape drawn stays editable: click it and drag a handle to resize it (a
polygon's corners one by one) or its inside to move it; right-click it to
change its shape, to fit it in or leave it out, or to delete it.  A
right-click on empty space offers *clear all regions*; Delete removes the
selected shape and Ctrl+Z undoes.  The Preview's panels sit side by side,
below each other or two by two, whichever shows the frame largest in the
window.  With shapes to fit in, only the candidates inside one of them
are fitted; a candidate inside a shape left out never is.  The frame is
still filtered whole, so a dynamic cutoff is set as without a region.  The
shapes are in the frame's pixels and kept with the settings -- in the
workspace, a chain or a batch they apply to every file.

Read as *two channels*, a shape marks a part of the sample, not of the
camera: its part on either channel is copied onto the other, where the
channels' layout puts the same part of the sample (dotted on the Preview).
A cell outlined on one half is fitted in both, and a strip left out along
the boundary between the channels -- where the filter's edge and scattered
light give dim, false localizations -- crops both channels' inner edges.
Before version 5 a shape acted only on the half it was drawn on, so a *fit
in* rectangle on one half left the other unfitted.  A region that leaves a
channel nothing to fit is said under the form, in the Preview and at the
run.

## Output

The table has the attributes of [Gaussian 2D](plugin:Localize/Gaussian 2D) with
z instead of the PSF width:

| attribute | meaning |
| --- | --- |
| `x_nm`, `y_nm` | the position on the camera chip (the camera ROI's corner added) |
| `camera_channel` | on *two channels*: which channel saw it, 0 the main one |
| `z_nm` | height relative to the calibration's focal plane, in objective nanometres; drawn for a focus in the sample (*focus* not *beads' focus*), the height above the coverslip |
| `z_err_nm` | its precision (CRLB) |
| `x_err_nm`, `y_err_nm`, `xy_err_nm` | the lateral precision (CRLB) |
| `photons`, `background`, `photons_err`, `background_err` | $N$, $b$ and their CRLB |
| `logl`, `logl_rel` | the log-likelihood, and per pixel |
| `peak_x_pix`, `peak_y_pix`, `iterations` | the candidate, and the steps taken |

The file also records the calibration used: its path, $dz$, $k_0$, the grid,
whether its beads were taken with EM gain, and, for a SMAP calibration of
mirrored beads, that it was turned round on load.

What to check:

* **The z histogram** should cover the depth of the sample, with no pile-up
  at the two ends of the calibration's range -- those are fits that ran out of
  it, and should be filtered away.
* **`logl_rel`** separates good fits from bad.  Two emitters close together
  are fitted as one rounder spot, whose z is pulled towards focus; those fits
  have a poorer `logl_rel`, and filtering on it is the remedy.  In simulations
  that was the whole of an apparent z compression of 7 %.
* **`z_err_nm`** of 10 to 30 nm for a few thousand photons is usual (the
  figure above); much larger values belong to dim or strongly defocused
  spots.

**The camera frames.**  The file also keeps a few of the frames the table
was fitted from, in photons (counts minus offset, times the conversion):
first the average of every frame fitted, then the first fitted frame, then
the rest spaced evenly up to the last one, as many as *raw frames* asks for,
each with its frame number -- the same number as in `frame`.  In the Render
tab they are a *source* of an image layer, placed in the table's coordinates,
so they lie under the localizations: whether a structure is really there,
where the cell edge is, or whether the focus was lost can be checked without
the original stack.  The average is the one to start with; a localization of
frame 17 should sit on a spot in frame 17.

## Differences from SMAP

Based on SMAP's `fit_fastsimple` workflow and its `MLE_GPU_Yiming` fitter in
*Spline* mode ([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)).  The
main changes:

* **The steps**, as in the [Gaussian fitter](plugin:Localize/Gaussian 2D):
  the expected information as curvature and the background started at the
  fit box's border (together they stop fits at low background from sticking at
  no background, which in the spline fitter froze z at its start), and no
  clamp of x and y.
* **One z start**, at the focal plane unless *start z* says otherwise.  SMAP
  starts at the centre of the spline grid plus an offset set in the GUI, and
  accepts several starts, keeping the fit with the best likelihood.
* **No refractive-index correction.**  SMAP's fitter has an optional factor
  (0.8 by default when switched on); here z stays in objective nanometres.
* **Calibrations of its own.**  The bead average follows SMAP's
  `calibrate3D_g`, but uses a linear rather than circular correlation to
  align beads, and crops z to where all accepted beads overlap, which can
  make its z range narrower than SMAP's.
* **Raw frames by number, not by spacing.**  SMAP's CameraConverter keeps
  every `diffrawframes`-th frame after the average; here a number of frames
  is kept, spaced evenly over the fitted range, so that a long acquisition
  does not fill the file with them.

## References

* Li Y, Mund M, Hoess P, et al. Real-time 3D single-molecule localization
  using experimental point spread functions. *Nat Methods* 15, 367 (2018).
  [doi:10.1038/nmeth.4661](https://doi.org/10.1038/nmeth.4661) -- the
  method: bead calibration, cubic spline model, and the fitter this one
  follows.
* Babcock HP, Zhuang X. Analyzing single molecule localization microscopy
  data using cubic splines. *Sci Rep* 7, 552 (2017).
  [doi:10.1038/s41598-017-00622-w](https://doi.org/10.1038/s41598-017-00622-w)
  -- cubic splines as a model of a measured PSF.
* Huang B, Wang W, Bates M, Zhuang X. Three-dimensional super-resolution
  imaging by stochastic optical reconstruction microscopy. *Science* 319,
  810 (2008). [doi:10.1126/science.1153529](https://doi.org/10.1126/science.1153529)
  -- z from astigmatism.
* Smith CS, Joseph N, Rieger B, Lidke KA. Fast, single-molecule localization
  that achieves theoretically minimum uncertainty. *Nat Methods* 7, 373
  (2010). [doi:10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449) --
  the maximum likelihood fit and its CRLB.
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
* Liu S, Chen J, Hellgoth J, et al. Universal inverse modeling of point spread
  functions for SMLM localization and microscope characterization. *Nature
  Methods* 21, 1082-1093 (2024).
  [doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x)
  -- the PSF model from a pupil, learnt or the microscope's (uiPSF).
* Huang F, Hartwich TMP, Rivera-Molina FE, et al. Video-rate nanoscopy using
  sCMOS camera–specific single-molecule localization algorithms. *Nature
  Methods* 10, 653-658 (2013).
  [doi:10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)
  -- the camera's noise per pixel.
