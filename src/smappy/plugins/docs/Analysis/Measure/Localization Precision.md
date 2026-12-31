---
version: "9"
covers: [smappy.plugins.precision.measure, smappy.plugins.precision.displacement_pairs, smappy.plugins.precision.fit_radial, smappy.plugins.precision.fit_axis, smappy.plugins.precision.nearest_in_next_frame, smappy.plugins.precision.nena_density, smappy.plugins.precision.fit_nena, smappy.plugins.precision.draw_nena, smappy.plugins.precision.radial_density, smappy.plugins.precision.axis_density, smappy.plugins.precision.drift_free_sigma, smappy.plugins.precision.sigma_at_photons, smappy.plugins.precision.crlb_statistics, smappy.plugins.precision.summary, smappy.plugins.precision.draw_radial, smappy.plugins.precision.draw_gaps, smappy.plugins.precision.draw_crlb, smappy.plugins.precision.draw_frc, smappy.frc.frc_resolution, smappy.frc.blur_envelope, smappy.frc.envelope_resolution]
---

## What it does

How well was a molecule placed?  The fitter gives one answer for every
localization: its precision, `xy_err_nm`, the Cramer-Rao bound (CRLB)
computed from the photons, the background and the PSF.  That number is what
an ideal fit of an ideal spot could reach.  It knows nothing of what happens
after the fit: drift, vibration, a PSF that is not quite the model, a
wrong camera calibration.

This plugin measures the precision **on the data itself** and puts it beside
what the fitter claimed.  It reports three kinds of number, and they are
meant to disagree -- the way they disagree is the diagnosis:

* **The CRLB histogram** -- what the fitter believes.  The distribution of the
  precision attribute, with its typical value $\sigma_c$.
* **The pairwise displacement** -- what the experiment did.  A
  fluorophore is usually on for more than one frame, so the same molecule is
  localized again in the next frame, a few nanometres away.  How far apart
  those two localizations are depends only on how precisely each was placed.
  Nothing about photons or PSFs is assumed.  The closest published method is
  the pair correlation at the shortest time lag
  ([Shaw et al. 2022](https://doi.org/10.1016/j.bpj.2022.06.036)).
  [NeNA](plugin:Panels/Glossary)
  ([Endesfelder et al. 2014](https://doi.org/10.1007/s00418-014-1192-3)) is
  related, but not the same: it uses only the nearest neighbour of each
  localization, the pairwise displacement uses all pairs.  NeNA is there as
  an option, *NeNA (nearest neighbour)*, off by default.
* **FRC**, Fourier ring correlation
  ([Nieuwenhuizen et al. 2013](https://doi.org/10.1038/nmeth.2448)) -- what
  the picture resolves.  The acquisition is split in two
  halves, both are rendered, and the plugin finds up to which level of detail
  the two images still agree.  This folds in the labelling density, the drift
  and the number of localizations as well as the precision.

**Pairwise displacement or NeNA?**  Use the pairwise displacement: it is
right at any density where molecules are spread evenly, and it comes with the
photon law, $\kappa$, the axes and the frame gaps.  Use NeNA to compare with a
published NeNA value, or as a warning on a dense structure: there the
pairwise $\sigma$ reads too high and NeNA too low (step 4).  On sparse data
the two agree only if all localizations are about equally precise; when the
brightness varies, as in most experiments, NeNA reads lower.

The FRC can also be measured tile by tile, as a map of where the picture
resolves what: that is
[Image quality](plugin:Analysis/Measure/Image quality), beside the
SQUIRREL error map.

**Each visible layer is measured on its own** and drawn over the others in
its own colour, with its numbers beside the others': two channels are
usually measured to compare them -- one dye against another, or the
precision of a [layer](plugin:Panels/Glossary) filtered to bright
localizations against the rest.  A hidden layer is left out, and so is one
with fewer than 20 localizations, which the text says.  *localizations*
set to *the selection, as one* measures only the layer the panel runs on.

It measures each layer's localizations as they are shown: the layer's
[filter](plugin:Panels/Glossary) (also called bounds: the lowest and highest
values of attributes a localization must lie between), the drawn
[ROI](plugin:Panels/Glossary) (region of interest) and, while the 3D view's
slab (a slice of fixed thickness in z) is used by plugins, the slab.  To
measure all of them, clear the filter and the ROI.  A filter on precision or photons does not
bias the pairwise fit, but it does select: both partners of a pair must
survive it, and the first and last frames of a blink are the dim ones, so a
hard cut removes true pairs preferentially.  The fitted signal fraction shows
it, and $\kappa$ survives a cut better than the plain $\sigma$.

**What it needs.**  A `frame` attribute and positions for the pairwise
displacement; a precision attribute (`xy_err_nm`, and `z_err_nm` for 3D) for the
CRLB histogram and for comparing each pair with its bound; `photons` for the
photon law (below).  The displacement fit wants at least 200 pairs in the
search radius.  FRC wants at least 1000 localizations.

It always reads the **single localizations**, even when the layer merges
blinks: [merge blinks](plugin:Panels/Glossary) (also called grouping or
linking) combines the localizations in consecutive frames that come from one
blinking event into one, and those repeats are exactly what the pairwise
displacement measures.

Photons and on-times are described by
[Localization Statistics](plugin:Analysis/Measure/Localization Statistics),
which fits the same model to the precision histogram as this plugin does.

## How it works

```figure-setup
from smappy.simulate import simulate
from smappy.plugins.precision import (Measurement, measure, displacement_pairs,
    fit_radial, drift_free_sigma, sigma_at_photons, REACH_Z, median_precision,
    draw_nena, draw_radial, draw_crlb, draw_gaps, draw_frc)
sim = simulate(n_frames=3000, seed=1)
# the simulation keeps spots down to 10 photons; a cut at 200 stands in for a
# fitter's detection threshold.  Its xy_err_nm is honest: every position was
# displaced by a random error of exactly that size.
locs = sim[np.asarray(sim["photons"]) > 200]
found = measure(locs, name="simulated", max_gap=1, frc=True, nena=True,
                frc_repeats=3)
x, y = np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"])
z, frame = np.asarray(locs["z_nm"]), np.asarray(locs["frame"])
reach = found.radial.half_width
# the truth: the pairs the simulation knows are one molecule (a z far apart for
# every other emitter keeps them out of the same search cylinder)
emitter = np.asarray(locs["emitter"], dtype=float)
same = displacement_pairs(x, y, frame, reach, z=emitter * 1e6 + z,
                          dz_max=REACH_Z * median_precision(locs, ("z_err_nm",)))[1]
```

**1. Pairs.**  For every localization, every localization in the next frame
within the *search radius* is paired with it -- not only the nearest one.
By default the radius is 6 times the median precision.  In 3D the search is a
cylinder: the disc laterally, and within the *axial search* in z (6 times the
median axial precision by default).

**2. Signal and background.**  Most pairs are one molecule seen twice.  Some
are two different molecules that happen to be close.  Those are spread evenly
over the search disc, so their share of the distance histogram rises in a
straight line with the distance $d$.  The pairs of one molecule follow a
known curve instead: if each localization is off by a random error of size
$\sigma$ in x and in y, the distance between two of them has the density

$$p_{\mathrm{same}}(d) = \frac{d}{2\sigma^2}\, e^{-d^2/4\sigma^2} ,$$

which peaks at $d = \sqrt{2}\,\sigma$.  The plugin fits the sum of the two
curves, the fraction $f$ of same-molecule pairs and $\sigma$ together.  The
fit is maximum likelihood on the distances themselves, so the histogram's
*bins* change nothing but the picture.

```figure The distances between localizations in consecutive frames of a simulated dataset (blue steps), and the fit: the whole model (solid), its background of different molecules (dashed), the peak at $\sqrt{2}\,\sigma$ (dotted), and the photon law (dash-dot, step 3).  Grey: the pairs the simulation knows are one molecule -- nearly all of them.  The single $\sigma$ misses the long tail of dim pairs and hands it to the background; the photon law, with a width per pair, follows it.
fig.set_size_inches(6.0, 3.0)
ax = fig.subplots()
ax.hist(same.d, bins=80, range=(0, reach), color="0.85", label="truth: same molecule")
draw_radial(ax, [found])
```

**3. The pairs are not a typical localization, so the photons are used too.**
A single $\sigma$ describes the pairs only if every localization is equally
good.  In real data some are bright and some are dim, and the pairs are a
particular subset of them: the frames of a blink that is on in two frames in
a row.  So the plugin fits the same distances twice more, each time letting
every pair have its own expected width:

* against the **photons** of the two localizations.  A precision falls as
  $\sqrt{A/N}$ with the photon count $N$, and one number $A$ is fitted for all
  pairs.  The law can then say what a localization of *any* brightness is
  worth -- in particular the median one of the table, which the text reports.
  It needs no camera calibration: a wrong gain changes $N$ and $A$ by opposite
  factors and leaves $\sqrt{A/N}$ where it was.
* against the **CRLB** of the two localizations.  The one number fitted,
  $\kappa$, says how far the data misses the fitter's own bound.
  $\kappa = 1$: the fitter reaches its bound and the photon calibration is
  consistent with the data.  $\kappa > 1$: something is worse than the model
  says -- a wrong gain or offset, a PSF that does not match, residual motion.
  $\kappa$ does not say which.

```figure What the photon law says each localization is worth (red), against the true precision of each localization of the simulation (grey dots).  The plain pairwise $\sigma$ (blue) is one number for all of them.  Diamond: the law at the median photon count, which is what the text reports.
law = found.photon_law
photons = np.asarray(locs["photons"], dtype=float)
true = np.asarray(locs["xy_err_nm"], dtype=float)
pick = np.random.default_rng(0).choice(len(locs), 3000, replace=False)
fig.set_size_inches(6.0, 3.0)
ax = fig.subplots()
ax.scatter(photons[pick], true[pick], s=2, color="0.7", label="simulated precision")
n = np.geomspace(200, photons.max(), 200)
ax.plot(n, [sigma_at_photons(law, v) for v in n], color="#d62728", label="$\\sqrt{A/N}$, fitted to the pairs")
ax.axhline(found.radial.sigma, color="#1f77b4", ls="--", label=f"pairwise $\\sigma$ = {found.radial.sigma:.2f} nm")
median = float(np.median(photons))
ax.plot([median], [sigma_at_photons(law, median)], "D", color="#d62728",
        label=f"median photons: {sigma_at_photons(law, median):.2f} nm "
              f"(true median {np.median(true):.2f} nm)")
ax.set_xscale("log"); ax.set_ylim(0, 12)
ax.set_xlabel("photons"); ax.set_ylabel("precision (nm)")
ax.legend(fontsize=7, frameon=False)
```

**4. NeNA** (only with *NeNA (nearest neighbour)*).  For every localization,
only the *nearest* localization in the next frame is taken: one distance per
localization, however many others are close.  The distances are put into a
histogram, and the function of Endesfelder et al. is fitted to it: the curve
of step 2 for one molecule seen twice, plus a broad Gaussian and a straight
line for neighbours that are other molecules.

```figure The distance from each localization to its nearest neighbour in the next frame, for the simulated data (steps), with NeNA's fit (solid), its two terms for other molecules (dashed), and $\sqrt{2}\,\sigma$ (dotted).
fig.set_size_inches(6.0, 3.0)
draw_nena(fig.subplots(), [found])
```

**When the brightness varies**, NeNA reads low even on sparse data.  Pairs of
dim localizations lie farther apart than the single $\sigma$ allows, and the
Gaussian term, meant for other molecules, takes them.  In simulated sparse
blinks with exponentially distributed photons and a median precision of
8.7 nm, NeNA gave 7.4 nm and the pairwise displacement 9.1 nm.  Other bins or
another range hardly change this (7.2 to 7.9 nm), and with the first term
alone the same histogram gave 9.0 nm.  The figure above shows the same: the
dashed curve is not small, although nearly all pairs are one molecule.

**When molecules are dense**, the two methods go wrong in different ways.  For
NeNA, another molecule can lie closer than the true partner and take its
place, so the distances are too short.  The pairwise displacement keeps the
true partner, but assumes that other molecules are spread evenly over the
search disc.  On a narrow structure they are not: they crowd near the
localization, and part of them is counted as the peak.  This is $\sigma$ in nm
for simulated molecules that all have a true precision of 10 nm:

| molecules on, per frame and µm² | even: pairwise | even: NeNA | filaments: pairwise | filaments: NeNA |
| --- | --- | --- | --- | --- |
| 1 | 10.0 | 10.0 | 10.1 | 10.0 |
| 4 | 10.0 | 10.0 | 10.3 | 10.0 |
| 10 | 10.0 | 10.0 | 10.6 | 9.9 |
| 20 | 10.0 | 10.0 | 11.0 | 9.7 |
| 40 | 10.0 | 9.8 | 11.8 | 9.4 |

The filaments are 35 nm wide and 250 nm apart.  The highest densities are far
above what a fitter can separate in one frame; they are there to show the
trend.  Shaw et al. 2022 found the same for NeNA: a slight bias towards
smaller values in images of cellular structures and good agreement for
well-separated molecules.  They suspected the correction terms.

**5. Per axis** (a figure with *diagnostic plots*).  The same mixture is fitted to the signed displacements in
x, in y and, for 3D data, in z, each on its own.  This is how the axial
precision is measured: the z fit needs no model of how the PSF changes with
depth.  The mean of each displacement is printed as well: it is the drift
over one frame.

**6. Frame gap** (a figure with *diagnostic plots*; the numbers are always
in the text).  The whole fit is repeated for localizations 2, 3, ... up to
*frame gaps to* frames apart.  If nothing moves, a molecule is placed just as
well two frames later and $\sigma$ stays flat.  If the sample drifts or
vibrates, the displacement grows with the time between the two
localizations, and so does $\sigma$.  A straight line through $\sigma^2$
against the gap, extrapolated to gap zero, gives the precision with the
motion taken out, and its slope gives how far the sample moves per frame.
After drift correction, a rising curve says the correction missed the fast
part of the motion -- which nothing else in the program shows.

```figure $\sigma$ against the frame gap for the simulated data as it is (blue) and with a random walk of 2 nm per frame per axis added to every position (red).  The star is the extrapolation to gap zero.  Grey: what the walk that was put in should give.
walk = np.cumsum(np.random.default_rng(3).normal(0, 2.0, (frame.max() + 1, 2)), axis=0)
series = []
for name, (xx, yy) in (("still", (x, y)),
                       ("moving", (x + walk[frame, 0], y + walk[frame, 1]))):
    pairs = displacement_pairs(xx, yy, frame, reach, gaps=(1, 2, 3))
    fits = {g: fit_radial(p.d, p.d_max, sigma0=found.radial.sigma)
            for g, p in pairs.items()}
    line = drift_free_sigma(list(fits), [f.sigma for f in fits.values()],
                            [f.sigma_error for f in fits.values()])
    series.append(Measurement(name=name, n_locs=len(locs), by_gap=fits,
                              gap_line=line))
fig.set_size_inches(6.0, 3.0)
ax = fig.subplots()
g = np.linspace(0, 3, 50)
ax.plot(g, np.sqrt(series[0].by_gap[1].sigma ** 2 + 2.0 ** 2 * g / 2), color="0.6",
        lw=3, alpha=0.5, label="truth: 2 nm per frame")
draw_gaps(ax, series)
```

**7. The CRLB histogram.**  The precision attribute is histogrammed and the
distribution that exponentially distributed photons imply is fitted over it,
exactly as in [Localization Statistics](plugin:Analysis/Measure/Localization Statistics):
the single number $\sigma_c$ is the precision at the mean photon count.  The
pairwise $\sigma$ is drawn over it as a dashed line, which is the comparison
the plugin exists for.

```figure The CRLB histograms of the simulation, lateral and axial, with the fitted distribution (solid) and the $\sigma$ the pairs measured (dashed).
fig.set_size_inches(6.0, 4.4)
draw_crlb(fig, [found])
fig.subplots_adjust(hspace=0.6)
```

**8. FRC.**  The frames are cut into *FRC blocks* -- equal stretches of the
acquisition -- and the blocks are dealt at random into two halves, so that
all the frames of one blink land in the same half.  Both halves are rendered,
and their Fourier transforms are compared ring by ring: the correlation is 1
at coarse detail, where the two images agree, and falls to 0 at fine detail,
where each shows only its own noise.  The resolution is where the smoothed
curve first falls below 1/7, the threshold of Nieuwenhuizen et al.  This is
done *FRC splits* times with different deals; the curves are averaged, and
the spread of the resolutions is the error bar.

Drawn beside it, dashed, is what the blur of the measured precision alone
leaves of the correlation.  It is not a fit.

```figure The FRC of the simulation (the light line raw, the dark one smoothed), the 1/7 threshold, and the blur that the pairwise precision alone implies (dashed).
fig.set_size_inches(6.0, 3.0)
draw_frc(fig.subplots(), [found])
```

## In detail

**Several files.**  Files opened together keep their own frame numbers, and
lie in the same camera coordinates, so frame 120 of one file and frame 121
of another would make pairs of two different molecules.  A pair is
therefore always of one file: each file's frames are moved apart from the
others' before the pairs are found (`frames_apart`), and the pairs of all
the selected files are pooled.

**The pair model.**  Two localizations of one molecule are at the same true
place, so their displacement is the difference of two independent errors: a
variance $v = 2\sigma^2$ per axis.  The lateral distance $d$ of a pair follows
Churchman's law at zero true distance, truncated at the search radius
$d_{\max}$, mixed with the uniform background:

$$p(d) = f\, \frac{d}{v}\, \frac{e^{-d^2/2v}}{1 - e^{-d_{\max}^2/2v}} + (1 - f)\, \frac{2d}{d_{\max}^2} .$$

Per axis it is a truncated Gaussian of variance $v$ on a background that is
the chord of the search disc, $2\sqrt{d_{\max}^2 - \Delta^2} / \pi d_{\max}^2$,
for x and y, and flat for z (the search is a slab of $\pm$ the *axial search*
there).  Displacements are *later minus earlier*, so their mean is the drift
over the gap; the fit ignores the mean.

**Why all pairs, not the nearest neighbour.**  With every pair inside the
radius, the pairs of different molecules are uniform in the disc and their
density is exactly $2d/d_{\max}^2$.  Keeping only the nearest neighbour makes
that background depend on the density of the sample: a molecule with a close
neighbour hides its true partner.

**NeNA.**  With $d$ the distance to the nearest neighbour in the next frame,
the function fitted is the one of Endesfelder et al. 2014,

$$p(d) = A_1\, \frac{d}{2\sigma^2}\, e^{-d^2/4\sigma^2} + A_2\, \frac{1}{\sqrt{2\pi\omega^2}}\, e^{-(d - d_c)^2/2\omega^2} + A_3\, d ,$$

with the single-molecule term, a Gaussian of width $\omega$ at $d_c$ for the
short-range order of other molecules, and a line for their long-range order.
Six parameters are free: $\sigma$, $\omega$, $d_c$ and the three amplitudes.
What the paper's main text prescribes is the neighbour, the histogram and this
function.  What it leaves open is chosen here:

* the histogram has 50 bins from 0 to the *NeNA range*, by default 10 times
  the median precision; the paper's figures end at 100 and at 200 nm, for a
  $\sigma$ of 10.5 and 8.6 nm.  Neighbours farther away are not counted.
* the fit is unweighted least squares on the bins, from six starting points,
  and the best is kept.  The error is the spread of $\sigma$ over 20 histograms
  drawn again with the counts' own noise and fitted again.  The curvature of
  one fit claimed far too little, because the three terms can trade against
  each other.
* the amplitudes cannot be negative, $\sigma$, $\omega$ and $d_c$ stay within
  the range, and $\omega$ is at least one bin.

It departs from the paper in the pairs: they are always of one file (above),
and a movie with more than *frames per gap* pairs of frames is sampled evenly.
In 3D data the nearest neighbour is the nearest laterally, and only the
lateral $\sigma$ is reported, because the function is that of two dimensions.
Fewer than 200 neighbours within the range are not fitted, and a fit with less
than 10% of them in the single-molecule term says so.

**The scaled fits.**  For the photon law each pair has its own variance
$v_k = A\,(1/N_i + 1/N_j)$, for the CRLB fit
$v_k = \kappa^2 (\sigma_i^2 + \sigma_j^2)$, with $N$ the photons and $\sigma$
the precision attribute of the two members.  The density is the same mixture,
one Rayleigh per pair.  The photon law assumes shot noise dominates; with a
heavy background the dim end wants an extra term in $1/N^2$, and that is
where a deviation from the law shows (the red curve above, at the dim
end).

**The fit.**  Maximum likelihood, by a Nelder-Mead simplex in
$(\log\sigma, \mathrm{logit}\, f)$, so neither can leave its range.  It starts
from three signal fractions (0.5, 0.15 and 0.85) and keeps the best, then
restarts the simplex once at its own optimum, because on a shallow valley a
simplex stops early and would remember where it started.  The error is from
the curvature of the log-likelihood in both parameters together; if that
comes out singular it falls back to $\sigma/\sqrt{2 n f}$ for $n$ pairs.
Fewer than 200 pairs are not fitted, and a fit in which fewer than 100 pairs
are signal says so.

**The frame gap line.**  A random walk of step $w$ per frame and axis adds
$w^2 g$ to the displacement variance over $g$ frames, so

$$\sigma(g)^2 = \sigma_0^2 + \frac{w^2}{2}\, g .$$

The line is fitted to $\sigma(g)^2$ by weighted least squares, each gap
weighted by its fitted error; $\sigma_0$ is its intercept and $w$ is printed
as the motion "per root frame".  The slope counts as motion only when it is
more than twice its own standard error (from the same weighted fit) above
zero; otherwise the text says there is no motion beyond the scatter of the
gaps and $w$ is 0.  Five points that scatter by their errors always have some
slope, and on still simulated data it came out as half a nanometre per root
frame before this test.

**The CRLB histogram fit** is Localization Statistics' least-squares fit of
$p(\sigma) = (2a/\sigma^3)\, e^{-a/\sigma^2}$, $a = \sigma_c^2$, to the
histogram from zero to its 99.5th percentile.  If $\sigma_c$ lands outside 0.3
to 3 times the median, the photons are not exponential and the text says to
read the median instead.  When the selection is measured and the layer's
filter cuts the precision attribute, the histogram is fitted between the cuts
only: a lower cut would otherwise leave empty bins the model reads as a
distribution moved up (11.3 nm for a true 8.9 nm, with a cut at 7 nm), and
the fit of the part that survived recovers the whole.  The curve drawn
over the histogram carries the amplitude of that fit, not the number of
localizations: the model's tail reaches past the 99.5th percentile where the
fit stops, so a curve scaled by the count would sit below the bars it fits
by the share of that tail -- about 5% for exponential photons, more where a
filter cut the precision.

**FRC.**  With the half-images $F_1$ and $F_2$, the correlation over a ring of
spatial frequency $q$ is

$$\mathrm{FRC}(q) = \frac{\sum \mathrm{Re}(F_1 F_2^*)}{\sqrt{\sum |F_1|^2 \sum |F_2|^2}} .$$

The images are tapered at the edges first (a Tukey window over the outer
eighth), and the curve is smoothed with a Savitzky-Golay filter before the
crossing is read.  The picture is transformed in tiles of 512 pixels whose
sums are added, so the pixel can be small whatever the size of the field;
tiles with fewer than 200 localizations are skipped.  With the *FRC pixel* at
0 the resolution is first measured on a coarse grid (the field over 1024
pixels) and then again with a pixel a fifth of what that found.  A coarse
pixel cannot see a resolution finer than about two of it, so when the coarse
curve never falls through 1/7 the coarse pass is repeated at a quarter of the
pixel, down to 1 nm.  The blur
envelope is $e^{-4\pi^2\sigma^2 q^2}$, and the text reports where it alone
crosses 1/7, at $2\pi\sigma/\sqrt{\ln 7} = 4.50\,\sigma$.  That is not a limit
on the FRC: a structure localized many times per molecule resolves better
than it, a sparsely labelled one worse.

**FRC per axis** (3D).  Instead of rings of a 2D picture, planes of the 3D
transform perpendicular to one axis (a Fourier plane correlation) give a
resolution along x, y and z separately, each plane summed only over the band
of frequencies the other two axes resolve.  The volume is far sparser than
the projection, so the lateral numbers come out worse than the ring FRC,
often by a factor of two; they are the ones to quote for a 3D measurement.

**A ROI or a slab** costs only the pairs that straddle its edge, which for a
search radius of tens of nanometres is nothing -- except in z, where a slab
(a filter on `z_nm`, or the 3D view's slab while plugins use it) thinner than
four axial precisions loses the partners that fell outside and $\sigma_z$
reads low; the text warns.  The pairs within one frame
gap are searched with one KD-tree per frame.

**Compared with the papers.**  The pairwise displacement is not NeNA
([Endesfelder et al. 2014](https://doi.org/10.1007/s00418-014-1192-3)),
which estimates the precision from the nearest neighbour in the next frame
and is an option of its own here.
It is closest to the pair correlation at the shortest time lag
([Shaw et al. 2022](https://doi.org/10.1016/j.bpj.2022.06.036)), which also
uses all pairs.  Picasso's value called NeNA is from all pairs in the next
frame too, so a number called NeNA can come from either kind of method.
Here:

* every pair within the search radius is taken, not only the nearest one,
  so that the background of different molecules has the known shape
  $2d/d_{\max}^2$ (above);
* the photon law and the CRLB-scaled fit are added to the single-$\sigma$
  fit, because the pairs are the frames in which a blink began or
  ended and are not a typical localization (step 3).

FRC follows [Nieuwenhuizen et al. 2013](https://doi.org/10.1038/nmeth.2448),
with the fixed threshold of 1/7, and departs in three places:

* The paper divides the curve's numerator by the average blur of the
  localization uncertainties.  Here nothing is divided: the blur envelope is
  drawn beside the curve, because dividing amplifies the noise at exactly the
  frequencies that are read and uses the precision that is being checked.
* The halves are dealt in blocks of frames, so a blink stays in one half
  (all but the few that straddle a block boundary) and cannot correlate with
  itself.
* Each Fourier plane is summed only over the band of frequencies the other
  two axes resolve: over the whole plane, the axial resolution of one
  dataset read 89 nm on a 20 nm lateral voxel and 417 nm on a 4 nm one.

## Parameters

### pairwise
It sees drift, vibration and a wrong calibration, which the CRLB does not, and
it needs molecules that are on in consecutive frames, as NeNA does.

### nena
To compare with a published NeNA value, and to see on a dense structure how
far the pairwise displacement can be trusted.  A difference between the two
means that the brightness varies, that molecules are crowded, or both.

### nena_range_nm
The range must reach well beyond the peak at $\sqrt{2}$ times the precision,
so that the terms for other molecules have something to be fitted to.  Enter
the same range for data sets that are to be compared.

### crlb
Needs a precision attribute; without one the histogram is left out.

### frc
The slowest part of a run on a large field; untick it when only the
precision is wanted.

### max_gap
5 is enough to see a trend.  At long gaps fewer molecules are still on, so
the pairs thin out and the error bars grow.

### reach_nm
The peak sits at $\sqrt{2}$ times the precision, and the background must be
visible beyond the tail for the fit to tell them apart.  Much wider costs time
and adds background; narrower than about three times the precision cuts into
the signal.  In a very dense sample a smaller radius keeps the background
share down.

### reach_z_nm
Kept narrower than four axial precisions, it cuts off the tail of the z
displacements and $\sigma_z$ reads low; the text warns.

### frc_axes
The volume is transformed tile by tile, each tile the full depth of the data,
so a whole field of view is many tiles and a long run.

### diagnostics
Tick it when $\kappa$ is far from 1 or the *gap -> 0* line reports motion:
the per-axis histograms show a PSF that is wider in one direction or a shift
over one frame, and the frame-gap curve shows how fast the sample moves.

### frc_blocks
More blocks mix the two halves more evenly over the acquisition, which
matters when the sample changes over time; fewer keep more blinks whole.

### frc_repeats
At least 3 are needed for the spread to be the error bar; with fewer, the
error comes from the ring statistics of the curve alone.

### frc_pixel_nm
Leave it at 0 unless two measurements must be compared at the same pixel.  A
pixel coarser than about a fifth of the resolution reads the resolution too
large; one much finer only costs time.

### source
*Each visible layer* is what to use to compare channels; with one visible
layer both choices measure the same.  Each layer costs a measurement of its
own, so FRC on several large layers takes that much longer.

### max_frame_pairs
Only a speed limit: the default covers most acquisitions whole.

## Output

The **text** names what was measured -- each layer by its name -- and how
many localizations, then a line per number:

* *CRLB*: $\sigma_c$ and the median of the precision attribute, lateral and
  axial.
* *pairwise displacement*: $\sigma$ at gap 1, the number of pairs and the percentage in
  its peak (the signal fraction $f$, see below); then $\sigma_x$, $\sigma_y$, $\sigma_z$ and
  the mean shift over one frame.
* *NeNA* (when ticked): its $\sigma$, the number of nearest neighbours within
  the range, and the percentage in the single-molecule term.
* *law*: $\sqrt{A}$ and the percentage of pairs that are one molecule by
  this fit, and what it gives for the median paired localization and
  for the median localization of the table.
* *kappa*, and the bound the pairs claimed -- the root mean square of their
  precisions, which is larger than the median because dim localizations weigh
  more.
* *FRC*: the resolution and its error, and where the blur of the pairwise
  $\sigma$ alone crosses 1/7; *per axis*: the resolutions and the
  axial-to-lateral ratio.
* *gap -> 0*: $\sigma_0$ and the motion per root frame, or that there is no
  motion beyond the scatter of the gaps.
* Notes: the search radius used, too few pairs, a cut-off axial search or a
  thin slab.

Besides the text:

* **Figures**, a tab per method, each named after it: *Pairwise displacement*, the distance
  histogram with the fit; *NeNA*, the histogram of the nearest neighbours with
  its fit; *CRLB*, the histograms of the precision attribute;
  *FRC*; *FRC per axis* (with *FRC per axis (3D)*); and, with *diagnostic
  plots*, *Pairwise displacement per axis* and *Pairwise displacement vs
  frame gap* (when *frame gaps to* is
  above 1).  Several layers are drawn in their own colours in each panel,
  their numbers named in its title.  Each panel's title says first which method it shows and what is
  plotted, then the numbers; the window's title says which methods were run,
  on what, and on how many localizations.
* The numbers (not the pairs) are kept with the result.
**Reading them.**  Pairwise $\sigma$ close to the CRLB median and $\kappa$
near 1: the data are as good as the fitter says.  $\kappa$ well above 1: the
fitter's precision is optimistic -- check the camera gain and offset, the PSF
model, and the frame-gap curve for motion.  A flat gap curve means nothing
moved; a rising one, residual drift or vibration.  An FRC curve that falls
well before the dashed blur envelope means the picture is limited by
labelling density, drift or too few localizations, and better precision would
not help; if the two fall together, the precision is what limits it.

The percentage in the *pairwise displacement* line is a property of the single-$\sigma$
model, not a count.  When the precisions vary, as they always do, the one
Rayleigh describes the core of the distribution and hands part of the broad
tail of dim pairs to the background: in the simulation above all but a few
tenths of a percent of the pairs are one molecule, and about 85% are in the
single $\sigma$'s peak.  The photon law, which gives every pair its own
width, finds a fraction close to one, and that is the one the *law* line
reports.

## Differences from SMAP

The FRC is based on SMAP's `Analyze/measure/FRCresolution`, and the CRLB
histogram on its `Analyze/measure/Locstatistics`
([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)); the pairwise
displacement, NeNA and the comparison with the CRLB are new.

* **The CRLB histogram.**  SMAP reads the maximum, median and rising edge off
  the histogram.  Here it is the fit of
  [Localization Statistics](plugin:Analysis/Measure/Localization Statistics),
  with $\sigma_c$.
* **FRC halves.**  SMAP splits the table into blocks of equal numbers of
  localizations.  Here the blocks are equal stretches of *frames*, so a blink
  is never split between the halves.
* **No clipping.**  SMAP clips the brightest pixels at the 0.9999 quantile;
  here nothing is clipped, because clipping changes the spectrum.

## References

* Endesfelder U, Malkusch S, Fricke F, Heilemann M. A simple method to
  estimate the average localization precision of a single-molecule
  localization microscopy experiment. *Histochem Cell Biol* 141, 629 (2014).
  [doi:10.1007/s00418-014-1192-3](https://doi.org/10.1007/s00418-014-1192-3)
  -- NeNA, the method from nearest neighbours and its fit function.
* Shaw TR, Fazekas FJ, Kim S, Flanagan-Natoli JC, Sumrall ER, Veatch SL.
  Estimating the localization spread function of static single-molecule
  localization microscopy images. *Biophys J* 121, 2906 (2022).
  [doi:10.1016/j.bpj.2022.06.036](https://doi.org/10.1016/j.bpj.2022.06.036)
  -- the closest published method to the pairwise displacement; NeNA's bias on
  dense structures.
* Churchman LS, Ökten Z, Rock RS, Dawson JF, Spudich JA. Single molecule
  high-resolution colocalization of Cy3 and Cy5 attached to macromolecules
  measures intramolecular distances through time. *PNAS* 102, 1419 (2005).
  [doi:10.1073/pnas.0409487102](https://doi.org/10.1073/pnas.0409487102)
  -- the distribution of the distance between two localizations.
* Nieuwenhuizen RPJ, Lidke KA, Bates M, et al. Measuring image resolution in
  optical nanoscopy. *Nat Methods* 10, 557 (2013).
  [doi:10.1038/nmeth.2448](https://doi.org/10.1038/nmeth.2448) -- FRC, the
  1/7 threshold.
* Mortensen KI, Churchman LS, Spudich JA, Flyvbjerg H. Optimized
  localization analysis for single-molecule tracking and super-resolution
  microscopy. *Nat Methods* 7, 377 (2010).
  [doi:10.1038/nmeth.1447](https://doi.org/10.1038/nmeth.1447) -- the
  precision a fit can reach, and its $1/\sqrt{N}$ scaling.
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
