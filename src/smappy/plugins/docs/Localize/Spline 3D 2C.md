---
version: "20"
covers: [smappy.psf.GlobalSplinePSF, smappy.psf.signal_integral, smappy.psf.light_at_focus, smappy.calibrate.dual.ChannelTransform.layout, smappy.calibrate.dual.DualColorCalibration.layer_splines, smappy.calibrate.dual.mirrored_spline, smappy.multichannel.paired_candidates, smappy.pipeline.one_per_molecule, smappy.multichannel.build_link, smappy.multichannel.MultiChannelEngine, smappy.dualfit.paired_to_localizations, smappy.calibrate.dual.build_dual_calibration, smappy.calibrate.dual.fit_dual_transform, smappy.calibrate.core.positive_pair_models, smappy.calibrate.dual.load_dual_color_calibration, smappy.calibrate.dual.with_registration, smappy.plugins.fit.DualSplineFit, smappy.calibrate.psf_source.PSFSource, smappy.calibration_list.find, smappy.plugins.fit.finish_localizations, smappy.plugins.fit.region_copies, smappy.plugins.fit.region_problem, smappy.calibrate.depth.dual_depth_calibration, smappy.plugins.fit.DualSplineFit.with_focus, smappy.calibrate.depth.insitu_dual, smappy.calibrate.depth.judged, smappy.calibrate.insitu_dual.dual_movie_rois, smappy.calibrate.insitu_dual.dual_units, smappy.calibrate.insitu_dual.combined, smappy.calibrate.microscope_psf.dual_record, smappy.calibrate.microscope_psf.dual_calibration_path, smappy.plugins.fit.spot_light, smappy.calibrate.insitu_dual.run_insitu_dual, smappy.plugins.fit.DualSplineFit.preflight, smappy.plugins.fit._ChannelSplines]
---

## What it does

This is the fitter for **two halves of one camera in 3D**, and it serves two
experiments:

* **Two colours.**  A dichroic -- a [splitter](plugin:Panels/Glossary), also
  called a dual-view or image splitter -- sends each molecule's light to both
  halves, in a proportion that depends on the dye
  ([ratiometric](plugin:Panels/Glossary) imaging).  The photons of each half are
  fitted separately, and their split tells the dyes apart.
* **Biplane.**  A beam splitter sends the light to both halves with the two
  halves focused at different heights.  The split is the same for every
  molecule and known from the beads, so only **one photon number** is
  fitted, and both halves together pin z.  Tick *link photons* for this.

For two colours it combines two things other pages explain: the split camera of
[Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C) -- a dichroic sends each
molecule's light to both halves of the chip, and the proportion in each half
tells the dyes apart -- and the measured, z-dependent
[PSF](plugin:Panels/Glossary) (point spread function: the image one molecule
makes on the camera) of
[Spline 3D](plugin:Localize/Spline 3D)
([Li et al. 2018](https://doi.org/10.1038/nmeth.4661)), which gives every
localization a height.

Each molecule is fitted in **both halves at once, as one emitter** -- the
global fit of [Li et al. 2022](https://doi.org/10.1038/s41467-022-30719-4): one x,
one y and **one z** for both halves, and a photon number for each.  Sharing z
is the main gain.  The two spots are two independent looks at the same
height, so z comes out up to $\sqrt{2}$ times more precise than from one half
alone, while the photon split between the halves -- the colour -- is left
free.  At the end of the run the colours are assigned from that split
([Assign colours](plugin:Analysis/After fit/Assign colours)) and, if asked,
the drift is corrected ([RCC](plugin:Analysis/Drift/RCC) or
[COMET](plugin:Analysis/Drift/COMET)), as its section
[*after the fit*](plugin:Analysis/After fit/After the fit) says.

What it needs:

* **A dual-colour [bead calibration](plugin:Panels/Glossary)** (also called a
  spline calibration or experimental PSF model) of this microscope, made with
  the [PSF calibration](plugin:Panels/PSF calibration) window in its *Dual colour* mode (the *PSF
  calibration* section of the Localize tab opens it): z-stacks of beads that are seen in both halves.  It
  holds everything the fit needs about the two halves -- which half is which,
  the transformation between them (the [registration](plugin:Panels/Glossary),
  also called channel alignment), and a PSF model for each.  A
  single-channel calibration or a SMAP `_3dcal.mat` will not do.  *PSF
  model* on *auto* finds it, as in [Spline 3D](plugin:Localize/Spline 3D).
  When the splitter has moved since the beads, the PSFs and the map still
  hold: the *channel registration*'s *move* measures how far the second
  channel moved, with this fit, and fits with the map moved by it.  When it
  moved further than the move can find -- more than about 10 pixels, a
  splitter realigned or a camera remounted -- *map* *from this movie*
  measures the map anew, as [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C)
  does, with the calibration's PSFs and halves kept.
  A calibration made with the pupil (Zernike) method can also be **learnt
  again from the movie itself**: both channels' focus and blur, and on
  request their aberrations and the map between them, from the movie's own
  blinking molecules (*PSF model* on *in situ*, below).
  **Without beads**, in situ starts from what the microscope manager knows:
  the pupil it keeps, or the objective's NA and the 3D lens's astigmatism.
  The map between the halves then comes from the movie too.
* **The camera**, as for any fit.
* **Sparse data**, as for [Spline 3D](plugin:Localize/Spline 3D): a
  neighbour inside the [fit box](plugin:Panels/Glossary) (also called ROI
  size or fitting window: the square of pixels fitted) pulls z towards
  focus.

For 2D data, use [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C), which
needs no bead calibration at all.

## How it works

```figure-setup
import warnings
from scipy.special import erf
from smappy.calibrate.dual import ArrangementSettings, DualColorSettings, calibrate_dual
from smappy.calibrate.input import BeadStack
from smappy.io.calibration import evaluate_spline
from smappy.plugins.fit import DualModelSettings
from smappy.psf import SplinePSF
from smappy.simulate import ASTIGMATISM, astigmatic_sigmas, dual_bead_stacks, dual_transformation
# one simulated bead z-stack on a split camera (nine beads in each half, an
# astigmatic PSF, 50 nm steps) -> a dual-colour calibration; kept small, so quick
stacks, z_objective = dual_bead_stacks(1, seed=0, dz_nm=50.0, z_range_nm=(-700.0, 700.0))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")        # no camera ROI in a simulation: ROI-local
    cal = calibrate_dual([BeadStack(stacks[0].astype(np.float32), z_objective)],
                         DualColorSettings(channels=ArrangementSettings(layout="up-down"),
                                           dz_nm=50.0, roi_size=17,
                                           smooth_z_nm=40.0)).calibration
rng = np.random.default_rng(1)

def true_psf(z_nm, x0, y0, sigma_nm, size=13):
    """What the beads were drawn with: an astigmatic, pixel-integrated Gaussian."""
    sx, sy = (w / 100.0 * np.sqrt(2.0) for w in astigmatic_sigmas(np.asarray(z_nm, float), sigma_nm, *ASTIGMATISM))
    k = np.arange(size)[None]
    ex = 0.5 * (erf((k + 0.5 - x0[:, None]) / sx[:, None]) - erf((k - 0.5 - x0[:, None]) / sx[:, None]))
    ey = 0.5 * (erf((k + 0.5 - y0[:, None]) / sy[:, None]) - erf((k - 0.5 - y0[:, None]) / sy[:, None]))
    return ey[:, :, None] * ex[:, None, :]

def pairs(z_true, secondary_share, photons=2000.0, background=10.0):
    """ROI pairs of one molecule each, both halves cut on the spot, drawn from
    the true PSF of each half (130 and 145 nm wide)."""
    x0, y0 = 6 + rng.uniform(-0.5, 0.5, (2, len(z_true)))
    shares = (1 - secondary_share, secondary_share)
    images = np.stack([rng.poisson(background + photons * share * true_psf(z_true, x0, y0, sigma))
                       for share, sigma in zip(shares, (130.0, 145.0))], axis=1)
    link = np.zeros((len(z_true), 2, 2, 5), np.float32)
    link[:, 1] = 1.0                      # no sub-pixel offset, unit factors
    return images.astype(np.float32), link, x0

levels = np.arange(-400.0, 401.0, 100.0)
z_true = np.repeat(levels, 250)
images, link, x0 = pairs(z_true, 0.5)
one = SplinePSF(cal.main)
alone = one.unpack(one.fit(images[:, 0]))
both = DualModelSettings().model(cal)
linked = both.unpack(both.fit(images, link))
```

The detection, the pairing of the two halves' peaks, the fit boxes and the global
fit are those of [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C), which
explains them step by step: the halves are cut apart as two channels, each
searched with its own cutoff, the secondary peaks are mapped onto the main
channel, peaks within 4 pixels are merged into one candidate and peaks without
a partner are kept, and a fit box is cut in each channel and both are fitted at
once by maximum likelihood.  Fits of one frame that end less than a pixel apart
are one molecule's, and only the one nearest its candidate is kept: far from
focus an astigmatic spot is a streak whose two ends are both found as peaks, in
each half, and without this a molecule there was fitted two or three times
(on simulated two-colour and biplane movies, a fifth of all molecules).  What is
new here is the model in each fit box, where it comes from, and z.

**1. The calibration.**  The Dual-colour calibration steps the objective
through focus over beads, which appear in both halves.  From the stacks it
takes three things:

* **The transformation.**  Each bead is found in both halves; the pairs are
  matched, and a projective map from the secondary half to the main half is
  fitted to their positions -- first robustly (RANSAC), then refined on the
  pairs whose residual is within 0.15 pixels in both x and y.
* **A PSF per half, on one z grid.**  The two images of a bead are aligned to
  the other beads with **one** shift in x, y and z for both halves together,
  then averaged and interpolated with a cubic spline, as for
  [Spline 3D](plugin:Localize/Spline 3D).  Because the shift is shared, the
  two PSFs have the same focal plane and the same planes: z = 0 means the
  same height in both halves.  Any real difference between the halves -- one
  half focused a little higher, say -- stays in the models rather than being
  aligned away.
* **Their relative brightness.**  Both PSFs are scaled by **one** factor,
  chosen so that the two together hold one photon around the focal plane.
  So the pair keeps the beads' split: with a fifth of the light in the
  secondary half, the main PSF holds 0.8 of a photon and the secondary 0.2.
  Each half's share is stored with its PSF.  The median of the beads'
  brightness ratio is saved too.

**2. Two uses of one calibration.**  How the photons are read depends on
whether they are linked.

* **Linked (biplane).**  One photon number $N$ is fitted, and each half's
  model is $N$ times its PSF.  Because the PSFs carry the beads' split and
  hold one photon together, $N$ is the molecule's total photons, split as
  the beads split -- nothing has to be typed in.
* **Free (two colours).**  A photon number is fitted in each half against
  that half's PSF.  A number fitted against a PSF that holds 0.2 of a photon
  is five times the photons it stands for, so each half's number is
  multiplied by its stored share.  `photons_ch0` and `photons_ch1` are then
  the photons in each half, `photons` their sum, and `ratio` the dye's own
  fraction in the secondary half -- whatever the beads' split was.

A calibration converted from SMAP's two-channel calibration stores no
shares, and its PSFs do not hold one photon together.  SMAP scales the pair
by one half, so the other carries the beads' split: DECODE-Plex's biplane
beads hold 0.99 and 0.77 at focus, its two-colour beads 0.90 and 4.2.  Each
half's own light at focus is then taken as its share.  So here too a linked
$N$ is the molecule's total over both halves, and free photons are each
half's own.  On simulated biplane and two-colour sets the photons came back
at 1.00 of the light drawn, and the CRLB at 1.02 of the true one laterally.
Before this, a linked $N$ was read as one photon per half: a biplane
molecule's total came out 14 % high and a colour's second half off by the
split.

```figure Both uses give photons back as photons.  Left, two colours: molecules of 2000 photons with a quarter in the secondary half, fitted with the photons free -- each half's photons and their sum, against the truth (grey).  Right, biplane: molecules that split as the beads did, fitted with one photon number, which is the total.
dye = pairs(np.repeat(levels, 60), 0.25)[0]
free = both.unpack(both.fit(dye, link[:len(dye)]), link[:len(dye)])
from smappy.psf import GlobalSplinePSF
biplane = GlobalSplinePSF((cal.main, cal.secondary), (True,) * 5)
bi_images = pairs(np.repeat(levels, 60), 0.5)[0]
bi = biplane.unpack(biplane.fit(bi_images, link[:len(bi_images)]), link[:len(bi_images)])
fig.set_size_inches(7, 2.8)
axes = fig.subplots(1, 2, sharey=True)
bins = np.linspace(0, 3200, 65)
for name, truth, colour in (("photons_ch0", 1500, "#1f77b4"), ("photons_ch1", 500, "#d62728"),
                            ("photons", 2000, "#2ca02c")):
    axes[0].hist(free[name], bins, histtype="step", color=colour, label=name)
    axes[0].axvline(truth, color="0.6", lw=1, zorder=0)
axes[1].hist(bi["photons"], bins, histtype="step", color="#2ca02c", label="photons")
axes[1].axvline(2000, color="0.6", lw=1, zorder=0)
axes[0].set_title("two colours: photons free", fontsize=9)
axes[1].set_title("biplane: one photon number", fontsize=9)
for ax in axes:
    ax.set_xlabel("photons")
    ax.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("molecules")
```

```figure The calibration.  Left: the PSF model of each half at three heights, as the fit sees them -- the same astigmatism, the secondary half's spot a little wider.  Right: how far the calibration's transformation, measured on nine bead pairs, is from the true one over the secondary half, in pixels.
fig.set_size_inches(7.5, 3.3)
grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.25, 2.2])
heights = (-400.0, 0.0, 400.0)
for row, (name, model) in enumerate((("main", cal.main), ("secondary", cal.secondary))):
    for col, z in enumerate(heights):
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(evaluate_spline(model, 6.0, 6.0, float(model.z_nm_to_index(z)), 13), cmap="magma")
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(f"z = {z:+.0f} nm", fontsize=8)
        if col == 0:
            ax.set_ylabel(name, fontsize=8)
ax = fig.add_subplot(grid[:, 4])
gx, gy = np.meshgrid(np.arange(0.0, 100.0), np.arange(100.0, 200.0))
points = np.c_[gx.ravel(), gy.ravel()]
truth_map = np.c_[points, np.ones(len(points))] @ dual_transformation().T
error = cal.to_reference(points) - truth_map[:, :2] / truth_map[:, 2:]
size = np.hypot(error[:, 0], error[:, 1]).reshape(gx.shape)
shown = ax.imshow(size, cmap="viridis", vmin=0)
ax.set_title(f"map error: at most {size.max():.3f} px", fontsize=8)
ax.set_xlabel("x (px)", fontsize=8); ax.set_ylabel("y within the half (px)", fontsize=8)
ax.tick_params(labelsize=7)
fig.colorbar(shown, ax=ax, fraction=0.046, label="px").ax.tick_params(labelsize=7)
```

**3. The model in each half.**  Each fit box is compared with its own half's
PSF: for half $c$, the calibrated PSF of that half at the molecule's position
and height, scaled to $N_c$ photons, on a background $b_c$.  x and y reach the
secondary half through the transformation, exactly as in
[Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C).  z needs no mapping at all:
the two PSFs share one z grid, so the same z is the same plane in both.

**4. What is linked.**  By default x, y and z are linked -- one value each for
both halves -- and the photons and the background are free, one per half.
This is the choice that the two-colour experiment needs: every photon of both
spots informs the position and the height, and nothing forces the photons to
divide in a fixed way, so their split is measured and is the colour.  Linking
the photons too (*link photons*) would make the fit more precise still, but
then the split is imposed rather than measured and there is no colour left to
read -- the right choice for two halves that see the *same* dye (biplane),
not for two dyes.

```figure What linking buys.  Molecules simulated at known heights from the true PSF (2000 photons split evenly between the halves, 10 background photons per pixel in each) and fitted with the calibration above: the scatter about the truth (dots) and the precision the fit reports (lines), from the main half alone (orange) and from both halves with x, y and z linked (blue).  z is about 1.4 times more precise, near the $\sqrt{2}$ of two equal looks.
fig.set_size_inches(7.5, 3.1)
axes = fig.subplots(1, 2)
for ax, (name, err, truth, scale) in zip(axes, (("z_nm", "z_err_nm", z_true, 1.0),
                                              ("x_roi", "x_err_pix", x0, 100.0))):
    for fitted, colour, label in ((alone, "#ff7f0e", "main half alone"),
                                  (linked, "#1f77b4", "both halves, linked")):
        ok = np.isfinite(fitted[name])
        scatter = [np.std((fitted[name] - truth)[ok & (z_true == z)]) * scale for z in levels]
        bound = [np.median(fitted[err][ok & (z_true == z)]) * scale for z in levels]
        ax.plot(levels, bound, color=colour, label=label)
        ax.plot(levels, scatter, "o", ms=4, color=colour)
    ax.set_xlabel("true z (nm)")
    ax.set_ylim(0, None)
axes[0].set_ylabel("z precision (nm)")
axes[1].set_ylabel("x precision (nm, 100 nm pixels)")
axes[0].legend(frameon=False, fontsize=8)
```

**5. z, and the colour.**  z is converted from the calibration's planes as
in [Spline 3D](plugin:Localize/Spline 3D): relative to the calibration's
focal plane, in the nanometres the objective moved.  The photons of the two
halves come out as `photons_ch0` and `photons_ch1`, their sum as `photons`,
and `ratio` is the fraction in the secondary half, $N_1 / (N_0 + N_1)$.
Because the fitted height enters both halves' models, the photon split is
measured with the PSF of the right height in each half; the colour does not
drift with z.

```figure The colour does not depend on the height.  Two dyes simulated at known heights, putting 25 % and 75 % of their light into the secondary half, fitted as above: the fitted ratio of each molecule against its true z.
dye_z = np.repeat(levels, 60)
fig.set_size_inches(5.2, 2.9)
ax = fig.subplots()
for share, colour in ((0.25, "#d62728"), (0.75, "#2ca02c")):
    pair_images, pair_link, _ = pairs(dye_z, share)
    fitted = both.unpack(both.fit(pair_images, pair_link))
    ax.plot(dye_z + rng.uniform(-25, 25, dye_z.size), fitted["ratio"], ".", ms=3,
            alpha=0.5, color=colour, label=f"{share:.0%} in the secondary half")
    ax.axhline(share, color="k", ls="--", lw=0.8)
ax.set_ylim(0, 1)
ax.set_xlabel("true z (nm)")
ax.set_ylabel("ratio")
ax.legend(frameon=False, fontsize=8, loc="center right")
```

**6. Finishing.**  As in [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C):
once the last frame is fitted, drift correction (off by default; RCC or
COMET, which corrects z as well when the table has it), colour assignment
(on by default) and a chain of your own (none by default) run over the
whole table, with the Analysis tab's own plugins, before the file is
finished.  *Run these now* runs them on the open localizations later,
without fitting again.  A step that fails is a line in the output, and the
table is saved regardless.

## In detail

**The model.**  For pixel $i$ of the fit box of half $c$,

$$\mu_{c,i} = b_c + N_c\, \mathrm{PSF}_c(x_i - x_c,\; y_i - y_c,\; z) ,$$

with $\mathrm{PSF}_c$ the cubic spline of half $c$, $(x_0, y_0) = (x, y)$
the linked position in the main fit box, and $(x_1, y_1)$ the same position seen
through the link: $x_1 = f_x\, x + o_x$, with $f_x$ the local scale of the
transformation and $o_x$ the sub-pixel remainder of cutting the partner fit box at
a whole pixel (and the same for y).  z has factor 1 and offset 0 in both
halves; the calibration's two PSFs are checked on loading to have the same
grid, plane spacing and focal plane, and the fit refuses them otherwise.  By
default the fitted vector is $(x, y, N_0, N_1, b_0, b_1, z)$, seven numbers
for the ten of two separate fits.  The likelihood, the Levenberg-Marquardt
steps and the Cramér-Rao bound are those of
[Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C), summed over the pixels of
both fit boxes, with the spline's derivatives of
[Spline 3D](plugin:Localize/Spline 3D).  z starts at the calibration's focal
plane (there is no *start z* setting here), and is held inside the
calibration's range.

**Why $\sqrt{2}$.**  The information about z is summed over both fit boxes:

$$I_{zz} = \sum_{c} \sum_i \frac{1}{\mu_{c,i}} \left( N_c\, \frac{\partial\,\mathrm{PSF}_c}{\partial z} \right)^2 .$$

With the photons split evenly and two halves whose PSFs change with z in the
same way, each half contributes the same, and the variance of z is half that
of one half alone: $\sigma_z$ shrinks by $\sqrt{2}$.  A dye that puts most of
its light into one half gains less, since the other half adds little; and
because x, y and z are linked, the photons of both halves count in every one
of them.

**The normalisation.**  Each half's PSF is the average of its bead images,
smoothed and clipped at zero: the tails of an average of a few beads scatter
about zero, and a PSF has no negative light.  The light is counted before
clipping, where that scatter averages out.  Half $c$'s signal is

$$S_c = \left\langle \sum_{\mathrm{box}} \mathrm{PSF}_c(z) \right\rangle_{|z| \leq 2\,\Delta z} ,$$

the plane sum averaged over the focal plane and the two planes either side
of it ($\Delta z$ the calibration's step).  Both PSFs are divided by
$S_0 + S_1$, and $s_c = S_c / (S_0 + S_1)$ is stored with each, so
$s_0 + s_1 = 1$.

Clipping keeps a little of the noise, the part above zero -- 0.7% of a
bright half's signal and 2.7% of a dim one, from 9 beads -- which the fit's
background mostly takes.  Counted as light, it read the photons 1.5% high and
the ratio 0.005 high; counted before clipping, the photons come back within
0.7% and the ratio within 0.003, from 9 beads and from 27.  Why clip at all,
when the fit keeps its model positive anyway?  Because the likelihood weighs
each pixel by $1/\mu_i$: a negative dip in the PSF, times a bright
molecule's photons, brings the model close to zero wherever the background
is low, and a pixel there with a photon in it outweighs the rest.  Unclipped,
at a photon of background, z scattered by 55 nm where clipped it scatters by
10.  The camera's read noise, added to data and model as in
[Gaussian 2D](plugin:Localize/Gaussian 2D), floors those weights further.
Between its knots the cubic spline can dip
slightly below zero next to a clipped tail; the calibration records the
lowest value as `spline_minimum` (a fraction of the peak, a few per mille),
and the fit floors its model at $10^{-3}$ photons, so a low background never
makes it negative.  Before version 4 the PSFs were not clipped but lifted: a
constant was added to every pixel, large enough to prove the spline positive
everywhere.  That constant was the worst noise dip anywhere in the volume --
11% of a bright half's signal and 40% of a half with a fifth of the light,
from 9 beads -- and the fit's background took it: the photons survived, but
the fitted background read low by the photons times the constant, and at a
photon per pixel it sat on its floor.

**Photons.**  With the link's photon factor $f_c$ ($f_0 = 1$), half $c$'s
model is $f_c \hat{N}\,\mathrm{PSF}_c$ when the photons are linked, and
$\hat{N}_c\,\mathrm{PSF}_c$ when they are free.  What is reported is

$$N = \hat{N} \sum_c f_c\, s_c \quad \mathrm{(linked)}, \qquad N_c = s_c\, \hat{N}_c ,\quad N = \sum_c N_c \quad \mathrm{(free)} .$$

With no *photon ratio* given, $f_1 = 1$: the split is the one the PSFs carry,
the beads', and linked $N = \hat{N}$.  A *photon ratio* $r$ (secondary over
main photons) sets $f_1 = r\, s_0 / s_1$, which splits the one photon number
as $r$ says, and $N$ is still the total.  On simulated beads with a fifth of
their light in the secondary half, a dye with a quarter comes back at a
`ratio` of 0.25 and its true photons, and a biplane fit of molecules that
split as the beads did gives their total, both within 1%.  (Before version
2 the secondary's photons were read in the beads' units -- that dye came
back at 0.57, with 3.4 times its photons -- and before version 3 a linked
fit reported the main half's share rather than the total.)

**Mirrored splitters.**  A splitter that mirrors one half has that half
flipped back as it is cut into its channel -- a flip moves pixels, it does
not resample them -- so the local scale of the transformation is close to 1
along both axes.  The calibration stores the secondary PSF in the camera's
own orientation; it is flipped too, exactly, by reading each cell of its
spline from the other end ($c'_q = (-1)^q \sum_{p \geq q} \binom{p}{q} c_p$
for the coefficient of power $q$) and reversing the cells, rather than
fitting a spline to the flipped bead stack again.  (Before version 9 the half
was fitted as the camera saw it, with a scale of $-1$; the numbers are the
same but for the rounding of a box's corner.)

**Compared with the paper.**  The fit and the calibration follow
[Li et al. 2022](https://doi.org/10.1038/s41467-022-30719-4).  Where the code
departs from the publication:

* **The link.**  In the paper a shared parameter reaches a channel through a
  scale and a translation, the translation being the sub-pixel remainder of
  rounding the partner fit box to whole pixels.  Here the scale for x and y is
  the transformation's local derivative, applied about the fit box's centre.
* **The bead positions.**  The paper fits each channel's beads with that
  channel's own spline model to find the transformation.  Here each bead is
  located by an elliptical Gaussian fitted to the average of the 11 middle
  planes of its stack, before any spline exists.
* **One photon ratio, from the beads.**  With *link photons* on, the paper
  takes each dye's ratio from single-molecule data, and for colour it fits
  every molecule at each dye's ratio and keeps the most likely.  Here the
  ratio is the beads' split, or a typed *photon ratio*; colour comes only
  from the free photon split.

**In situ, two channels.**  *PSF model* on *in situ* learns a
two-channel model from the movie (`depth.insitu_dual`), as Spline 3D learns one,
starting from the model a dual calibration carries.  The molecules are
found in each half on its own, with in situ's detection, linking and
overlap rules (`insitu_dual.dual_units`), and paired through the
registration in force -- the calibration's map, or the file's, with the
channel *move* on top when it is measured -- a main and a secondary spot of
the same frame within 2 pixels of where the map puts it.  A spot found in one
half only keeps the region the map puts in the other, its own half's other
molecules masked there: a dye that sends little light to one half is still
learnt from.  The first round chooses its molecules by both halves
(`insitu_dual.combined`), so it does not matter which half is the main one or
that a dye is dim in it.  Each region has a Gaussian fitted; the second half's
squared widths are put on the main half's scale by a curve measured on the
molecules both see, $a + b\,p + c\,q + d\,p^2$ with $p = \sigma_x^2 - \sigma_y^2$
and $q = \sigma_x^2 + \sigma_y^2$ of the second, which holds for two focal planes
and for a half mirrored or turned; the two are averaged into the z proxy, each
weighing by the light it holds over its background (not by its own fit's error,
which a dim spot fitted too narrow makes small).  A half whose fit spread over
the background, went to a neighbour, or disagrees with the brighter half by more
than 3 standard errors is left out; the photons are the sum of the rest; and a molecule's shape is judged in each
half that measured it.  (Until version 19 all this was the main half's alone.)
The later rounds judge by the model's fit to both.  Both regions
are fitted together by one emitter (`uipsf.ForwardModel` of two channels):
one x, y and height, the secondary at the map's place and its own focal
plane, `ch1.dz` above or below the main one.  *learn* = *focus and blur*
holds both pupils whole and the channels' offset in z, and learns the focus,
each channel's blur and the molecules, in at most 2 rounds from 1000
molecules.  *phase* holds each channel's γ and its phase above the model's
order and learns the rest of both pupils and the offset; *phase and
apodisation* holds nothing, the focus then pinned by the coverslip's edge.
With *focus* *typed* the focus is held where it was typed in every case.  The map
between the channels is held unless *learn registration* is ticked.  The
light's share in the secondary half is one number for all molecules when
*link photons* is on (biplane, one dye), and each molecule's own when it is
off: two dyes send different shares, and one share for all would be wrong
for both.  More than the focus is kept only where it explains the tenth of
the blinks held out of both runs better than the focus alone does, and moves
the focus no more than 500 nm from the focus alone's (the depth guard), as for
one channel (`depth.judged`); else the fit uses the focus alone and warns.  The
learnt model is drawn for its focus on the calibration's grid, the two
channels normalised together as above, its map the model's
(`dual_depth_calibration`).  A field-dependent calibration is learnt and
drawn without its field: the nodes are left out.  On a simulated biplane
movie -- 150 molecules, the secondary's plane 300 nm above the main one, a
calibration with half the movie's astigmatism in both channels -- *learn* =
*phase* brought both channels' astigmatism back to within 0.05 rad of
the movie's, the offset to within 5 nm and the share to within 0.01; the
fit's z scattered 26 nm about the truth (median absolute deviation) where
the calibration drawn at the coverslip's edge with nothing learnt scattered
33 nm.

**Without beads.**  *microscope* is one PSF per arm of the split
(`microscope_psf.dual_record`): the pupil the microscope keeps, or its optics in
theory as [Spline 3D](plugin:Localize/Spline 3D) draws them, each at its own
arm's emission, mirrored where the arm is, both in focus at one plane and with
half the light each.  The *channels* part says how the chip is split.  No
microscope keeps the map between its halves, since a splitter moves: *map* on
*the calibration's* is then *from this movie*, each half fitted with a plain
Gaussian where the PSFs are theory.  In situ learns the rest.  With a start in
theory it holds the focus at the coverslip's edge, or where it was typed, until
the aberrations are learnt: held at theory's, the objective's own aberrations
would be made up for by a wrong focus.

What the entry must say is the *sign* of the astigmatism.  Its strength may be
off by a factor of two.  With the wrong sign the learnt model is upside down --
z runs the other way -- and the movie cannot tell: even aberrations turned over
together with z give nearly the same images.  Where neither the entry nor an
earlier calibration of the microscope gives the astigmatism, the run warns.
One bead stack with a known direction of z, on any day, settles it.

## Parameters

### model.source
The same choice as [Spline 3D](plugin:Localize/Spline 3D)'s.  *auto* takes the
dual-colour calibration listed for this microscope and state, *file* the one
chosen in *calibration*, *microscope* a PSF per arm from the microscope manager
(*In detail*, "Without beads"), and *in situ* learns both channels from the
movie first.  Nothing listed on *auto*: the run offers in situ.  Fitted without
learning, a *microscope* that keeps no pupil is only its optics in theory, with
z off by tens of nanometres; the run says so.

### model.start_from
Shown in situ.  *auto* is the dual-colour calibration made with the pupil
(Zernike) method listed for this microscope, else the microscope's pupil or its
optics in theory.  A bead average holds no pupil to start from.

### model.calibration
Made once per microscope configuration: the same objective, dichroic,
filters, camera settings and split as the data.  On *auto* it shows in grey the
one found; ▾ or a right click lists all found,
and a fitted `.h5` stands for the calibration it was fitted with, which every
fit keeps inside the localization file (both channels and their registration).  It records whether the beads
were taken with EM gain, and data taken the other way is warned about (an EM
register mirrors the image, and the PSF with it).  Its halves are rectangles
on the camera chip, so a movie from another camera ROI is cut where its
pixels lie in them; one made without the camera ROI (*ROI-local*) needs a
movie of the bead image's size, and a movie with no camera ROI in its
metadata is taken to start at the chip's corner, with a warning.

### model.learn
Shown in situ: how much of the two PSFs the movie teaches, both channels at once
(*In detail*), starting at the focus the edge gives or held at the typed one;
the fit then uses the learnt model at the beads' focus, so the history names the
file.  *phase* (the default) when the sample is not what the beads saw --
deep in a cell, another coverslip, a splitter realigned -- and the depth must
be right.  *focus and blur*: a minute or so, the beads'
aberrations trusted.  *phase and apodisation* rarely: the pupils' brightness profile
trades with the focus, which the coverslip or a typed focus then has to pin.
Learning takes minutes: the Run asks first, offering a fit without learning,
and learns once for a movie and its settings -- what it learnt is kept in the
configuration directory's `sample_depth` folder and in the fitted file.  A
Preview never learns: it uses what a Run kept, and else fits without
learning.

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

### model.sample.focus
Shown for a dual-colour calibration made with the pupil (Zernike) method,
which carries its two-channel model.  Both PSFs are then drawn for molecules
in the sample with the focus *focus depth* above the coverslip, normalised
together so that each keeps its share of the light, and z is the height
above the coverslip, as in [Spline 3D](plugin:Localize/Spline 3D)'s *focus*.
*coverslip edge*, the default, finds the focus before the fit as Spline 3D
does, from one channel: its spots, its spline and the model's drawing of it at
depth, until the lowest localizations sit on the coverslip.  Both channels see
the same edge, so the one that sees it well is used: the main channel, unless
the other's spots hold more than 1.5 times its light.  The focus found is written into the settings as typed, so the history
and the file say what was fitted with, and a Preview finds it once for the
Run after it.  *typed* takes it as typed; *beads' focus* fits the beads'
splines as they are, z above their focus.  Without torch, the edge fits as
calibrated and warns.  A live fit has no frames before it starts: on the
*coverslip edge* it fits as calibrated and warns, as the form says once *live*
is ticked, and *PSF model* on *in situ* stops.

### model.learn_registration
Leave it off: the map is the beads', and a splitter that moved since is the
channel *move*'s, which measures it with the fit itself.  Tick it for a map
that is off in a way a move cannot correct -- turned or scaled since the
beads -- and the molecules pair at all (within 2 pixels of the map).  The fit
then uses the map learnt, whatever *map* says.

### model.sample.focus_nm
How far the objective was moved up from the coverslip, as its focus drive
reads.  Drawing both PSFs takes a few seconds, once per focus.

### model.sample.medium
What the sample is in, as Spline 3D's *sample index*: *auto* the index the
calibration was learnt with, *blinking buffer* (1.345) for fixed cells in a
dSTORM buffer imaged with beads calibrated in water, *index matched* for a
medium matched to the oil.  A line under the form says when the PSFs are
drawn for another index than the calibration's.

### model.sample.sample_index
In grey, the index the choice stands for; typing over it makes it *typed*.

### model.registration.map
*the calibration's*: the map the beads measured with the PSFs.  *from this
movie*: frames spread over the movie fitted each half on its own with that
half's spline from the calibration -- turned as the half's pixels are, along
a mirror -- and the pairs registered over the whole chip, whatever the shift
(`calibrate.transform.register_channels`): Gaussian 2D 2C's measurement with
the calibration's PSFs in place of the Gaussian, the chip split as they were
learnt.  The map is then measured between the positions the fit itself finds:
a Gaussian's centre sits off a lopsided PSF's, by a different amount in each
channel, and that difference would land in the map.  The *move* can still run
on top of it, for a drift over time.  The map is measured once for a movie and its settings, at the
first Preview or Run, and saved beside the output as `_2ct.h5` (*save it*,
under *more*).  *file*: a transformation file in its place.  Use the
calibration's map where the splitter has not moved more than a few pixels:
the beads measured it better than a movie can.

### model.registration.path
Read only when *map* is *file*.  A `_2ct.h5` from [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C) or a
registration, used in place of the calibration's own; the PSFs are still the
calibration's.  It must put the main channel on the same half as the
calibration does, or the fit refuses: each PSF was made from its own half.
For a splitter that moved a few pixels since the beads, keep the
calibration's map and let *move* measure how far; for one that moved
further, *from this movie*.

### model.registration.move
How far the splitter's second channel moved on the chip since the beads, on
top of the registration: the beads' map with a translation, constant or
over the frames.  A move of a pixel or more leaves the peaks of the two
channels unpaired and each molecule fitted twice, once in each half, with
the other half's box in the wrong place.  *typed* takes the rows and
columns.  *measured* measures it from this movie, in two steps.  First a
vote: each channel's peaks, the main channel's mapped into the second by
the registration, every difference within 10 pixels in one histogram;
partners pile up at the move.  That finds the move to about a pixel, enough
to put each partner in its box -- a peak's maximum is not the PSF model's
centre, so peaks cannot do more.  Then the fit itself, with *link x, y* off
-- each channel its own x and y -- on *blocks* of *frames a block* spread
through the movie: each well-fitted pair (the better half by their error)
says where its second channel lies against the link.  The move is their
error-weighted mean, pairs more than 3 robust standard deviations off left
out; with *over time*, a robust smoothing spline of them over the frames.
*Preview* measures it and draws a tab, *channel move*: each pair's shift
against the frame with the move, and what is left after the move against
z -- a slope there means the registration and the PSF models disagree,
which a move cannot mend.  The measurement is kept beside the movie
(`<movie>.channel_move.json`), so later previews and runs read it; the
line under *move* says what was found.  Unlike *map* > *from this movie*,
which measures a new map over the whole chip, this keeps the beads' map and
measures how far it moved.
*measured* is the default.  Where too few pairs are found to measure it,
the fit goes on with the registration as it is and says so.  A constant
move whose blocks differ by more than a quarter pixel is said to change:
tick *over time*.  This is the two channels moving against each other; the
sample's own drift is the same in both channels and plays no part.
*learn* says what the correction to the beads' map learns: *shift* (the
default), or *affine* -- the shift with a rotation, scale and shear,
constant over the movie, from the same pairs: each pair's shift regressed
on where its partner lies on the chip, with z as a term of its own so that
a z-dependent offset is not taken for a turn.  Either way the correction is
composed with the beads' map into the one transformation the fit uses, and
the table records it (`registration_used` in its metadata: the
transformation, where the map came from, and the move); over time, the
transformation at the move's mean, and the curve about it.  On two of our
movies an affine was measurable but moved no position more than 6 nm at the
field's corners, so it is for a splitter turned since the beads.


### model.link_xy
Unlinked, each half fits its own position.  The table's position is the
main half's, and `dx_nm_ch1`, `dy_nm_ch1` say how far the secondary half put
the molecule from where the calibration's transformation expects it: a check
of the calibration on this data, whose median should be near 0.  Relink for
the real fit.

### model.link_z
Unlinked, each half fits its own z.  `z_nm` is the main half's -- the
precision of one half -- and `dz_nm_ch1` is the secondary half's z minus it,
which should scatter about 0 at every height if the two PSF models share
their focus.

### model.link_photons
On for biplane, off for two colours.  Linked, `photons` is the total and
`ratio` is 0 for every localization -- there is no split left to measure, and
colour assignment has nothing to work with -- but z is more precise still,
since both halves' photons count as one.

### model.photon_ratio
Only used with *link photons* on; with the photons free it has no effect.
Leave it empty: the calibration's PSFs already carry the beads' split, which
is the molecules' too when the photons can be linked at all (biplane, one
dye).  Give it only when the molecules split differently from the beads --
a narrow-band dye behind a splitter whose transmission depends on colour.

### fit.roisize
Both fit boxes have this size.  As for [Spline 3D](plugin:Localize/Spline 3D) it
should hold the widest, most defocused spot, and stay inside the
calibration's lateral size.

### fit.per_pixel_noise
Each channel's pixels weighted by their own read noise, from the camera's noise map
([Camera noise calibration](plugin:Localize/Camera noise calibration)), cut and
mirrored into the channels as the frames are.  The map must cover both channels.

### finish.drift
With z in the table, both RCC and COMET correct z as well unless their
*correct z* says otherwise.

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
are fitted; a candidate inside a shape left out never is.  The channels
are still filtered whole, so a dynamic cutoff is set as without a region.
The Preview's *frame* panel shows both channels where they lie on the chip,
and a shape may be drawn on either: it marks a part of the sample, so its
part on each channel is copied onto the other through the registration
(dotted) -- a structure that shows best in channel 2 is outlined there, and
a strip left out along the boundary between the channels crops both inner
edges.  The shapes are kept with the settings: in the workspace, a chain or
a batch they apply to every file.  They act on the pairs: each channel's
peaks are found and paired first, and a molecule is kept or left out by
where it lies in channel 1, by the shapes and their copies -- so a bead left
out is not fitted from its partner in the other channel, and a molecule only
the dim channel saw is judged where it lies.  A region that leaves a channel
nothing to fit is said under the form, in the Preview and at the run.  Draw after the registration is chosen:
without one the Preview shows the frame as the camera wrote it.

## Output

The table has the attributes of [Spline 3D](plugin:Localize/Spline 3D), with the
photons of each half beside the totals:

| attribute | meaning |
| --- | --- |
| `x_nm`, `y_nm`, `z_nm` | the linked position on the camera chip, where the main channel saw it, and the height |
| `x_err_nm`, `y_err_nm`, `xy_err_nm`, `z_err_nm` | their precision (CRLB), from both halves |
| `photons`, `photons_err` | the photons of both halves together: the sum of the two, or, linked, the one fitted number |
| `photons_ch0`, `photons_ch1` | photons free: the photons of the main and the secondary half, and `photons_err_ch0`, `photons_err_ch1` |
| `ratio` | $N_1 / (N_0 + N_1)$, the colour |
| `background_ch0`, `background_ch1` | the background per pixel of each half (`background` is the main half's) |
| `channel` | the colour Assign colours gave it: 1, 2, or 0 for none |
| `logl`, `logl_rel` | the log-likelihood, and per pixel of both fit boxes |
| `peak_x_nm`, `peak_y_nm`, `iterations` | the candidate in the main half, and the steps taken |
| `dx_nm_ch1`, `dy_nm_ch1`, `dz_nm_ch1` | unlinked only: the secondary half's position against the calibration's |

Every length is in nm, with no pixel copy beside it; the file records the
pixel size, and only the candidate (`peak_x_pix`, `peak_y_pix`) stays in
camera pixels.

What to check, beyond the checks of [Spline 3D](plugin:Localize/Spline 3D)
(the z histogram, `logl_rel`, `z_err_nm`):

* **The preview** shows the whole frame, both channels where they lie on the
  chip, beside channel 2 in its own pixels, and draws the second
  channel's peaks mapped onto the first with the calibration's
  transformation (crosses); a cross on its partner's circle means the
  calibration fits this data.  A calibration made with a different splitter
  alignment misses.  The line above gives each channel's own cutoff on that
  frame.
* **The ratio histogram** should show one peak per dye, and should not change
  with z: a ratio that drifts with height means the two PSFs do not describe
  the two halves at the same z.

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

Based on SMAP's `fit_global_dualchannel` workflow and its `MLE_global_spline`
fitter ([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)).  The main
changes:

* **The photons are scaled back differently.**  SMAP stores a
  normalisation per channel with the global calibration (`normf`),
  multiplies each channel's fitted photons by it and divides a typed-in
  photon ratio by the secondary's.  Here the PSFs are normalised together
  so that they hold one photon at focus, the share $s_c$ is what is stored,
  and a linked fit with no ratio given takes the beads' split and reports
  the total.
* **The tails are clipped, not lifted.**  SMAP's calibration (`getstackcal`)
  subtracts the volume's minimum -- lifting every pixel by the worst noise
  dip -- counts that lift into the normalisation, and then clips at zero.
  Here the PSFs are only clipped, so the fitted background is the
  background.
* **No refractive index factor** (SMAP's is 0.8 when switched on).
* **Detection per channel**, as in [Gaussian 2D 2C](plugin:Localize/Gaussian 2D 2C):
  each half is cut into a channel of its own and searched with its own
  dynamic cutoff.
* **Raw frames by number, not by spacing.**  SMAP's CameraConverter keeps
  every `diffrawframes`-th frame after the average; here a number of frames
  is kept, spaced evenly over the fitted range, so that a long acquisition
  does not fill the file with them.

## References

* Li Y, Shi W, Liu S, et al. Global fitting for high-accuracy multi-channel
  single-molecule localization. *Nat Commun* 13, 3133 (2022).
  [doi:10.1038/s41467-022-30719-4](https://doi.org/10.1038/s41467-022-30719-4)
  -- globLoc, the linked multi-channel fit this one is ported from, and the
  precision it gains.
* Li Y, Mund M, Hoess P, et al. Real-time 3D single-molecule localization
  using experimental point spread functions. *Nat Methods* 15, 367 (2018).
  [doi:10.1038/nmeth.4661](https://doi.org/10.1038/nmeth.4661) -- the bead
  calibration, the cubic spline model and the fitter.
* Bossi M, Fölling J, Belov VN, et al. Multicolor far-field fluorescence
  nanoscopy through isolated detection of distinct molecular species. *Nano
  Lett* 8, 2463 (2008).
  [doi:10.1021/nl801471d](https://doi.org/10.1021/nl801471d) -- ratiometric
  multicolour localization with two detection channels.
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
* Liu S, Chen J, Hellgoth J, et al. Universal inverse modeling of point spread
  functions for SMLM localization and microscope characterization. *Nature
  Methods* 21, 1082-1093 (2024).
  [doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x)
  -- the PSF model learnt from the data (uiPSF).
* Huang F, Hartwich TMP, Rivera-Molina FE, et al. Video-rate nanoscopy using
  sCMOS camera–specific single-molecule localization algorithms. *Nature
  Methods* 10, 653-658 (2013).
  [doi:10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)
  -- the camera's noise per pixel.
