---
version: "15"
covers: [smappy.calibrate.dual.ChannelTransform.layout, smappy.calibrate.dual.geometry_layout, smappy.channels.ChannelLayout.on_camera, smappy.channels.ChannelLayout.cut, smappy.multichannel.paired_candidates, smappy.multichannel.channel_candidates, smappy.pipeline.one_per_molecule, smappy.multichannel.build_link, smappy.multichannel.cut_channel_rois, smappy.multichannel.MultiChannelEngine, smappy.dualfit.paired_to_localizations, smappy.psf.GlobalGaussianPSF, smappy.detect.find_candidates, smappy.plugins.fit.DualGaussianFit, smappy.plugins.fit.calibration_blocks, smappy.multichannel.SplitEngine, smappy.plugins.fit.finish_localizations, smappy.calibrate.transform.register_channels, smappy.calibrate.dual.resolve_arrangement, smappy.microscope_db.Microscope.arrangement, smappy.plugins.fit.region_copies, smappy.plugins.fit.region_problem]
---

## What it does

This is the fitter for **two colours on one camera in 2D**.  A dichroic
mirror in the detection path -- a [splitter](plugin:Panels/Glossary), also
called a dual-view or image splitter -- splits each molecule's light between
two halves of the camera chip, so every molecule appears twice in the same frame: once
in the *main* (reference) half and once in the *secondary* half, a little
shifted, turned and magnified.  Both dyes appear in both halves, but in
different proportions, and that proportion -- the **photon ratio** -- is what
tells the dyes apart.  This is [ratiometric](plugin:Panels/Glossary) multicolour imaging
([Bossi et al. 2008](https://doi.org/10.1021/nl801471d)).

The plugin fits the two spots of a molecule **together, as one emitter**, the
global fit of [Li et al. 2022](https://doi.org/10.1038/s41467-022-30719-4): one
position for both halves, and a photon number for each.  The position is then
as precise as all the photons allow, and the photon split comes out of the
same fit.  At the end of the run it assigns the colours from that split
([Assign colours](plugin:Analysis/After fit/Assign colours)) and, if asked,
corrects the drift ([RCC](plugin:Analysis/Drift/RCC) or
[COMET](plugin:Analysis/Drift/COMET)) or runs a chain of your own
([After the fit](plugin:Analysis/After fit/After the fit)).  The detection, the camera settings and
the Gaussian [PSF](plugin:Panels/Glossary) (point spread function: the image
one molecule makes on the camera) are those of
[Gaussian 2D](plugin:Localize/Gaussian 2D), which explains them.

What it needs:

* **A split-frame movie**, both halves in every frame, and the camera's
  conversion and offset, exactly as for the single-channel fitter.
* **The transformation between the halves**: where the secondary half sees
  what the main half sees -- the [registration](plugin:Panels/Glossary) of the
  two channels, also called channel alignment or chromatic correction.  There are three ways to get it, all in the
  *channel registration* part.  Its *map* on *from this movie*, the default,
  measures it from the movie itself, which is the
  usual route, because in a ratiometric experiment every molecule is already
  imaged in both halves.  Or choose a file: one written by an earlier run of
  this plugin or by *Analysis/Register/Calibrate transform* (`*_2ct.h5`), or a
  dual-colour [bead calibration](plugin:Panels/Glossary) (a PSF model measured
  on beads; the *PSF calibration* section of the Localize tab), whose
  transformation is used and whose PSF models are not.  With neither, the run
  asks before it starts.
* **How the chip is split**, to measure the transformation from the movie:
  left and right or upper and lower, whether one half is mirrored, and which
  is the main one.  It comes from the microscope's entry
  ([Microscope manager](plugin:Panels/Microscope manager)) for a recognised
  microscope; for any other, choose it under *channels* (*layout*,
  *main channel*).  It is never guessed.

For 3D data with a bead calibration, use
[Spline 3D 2C](plugin:Localize/Spline 3D 2C); for one colour,
[Gaussian 2D](plugin:Localize/Gaussian 2D).

## How it works

```figure-setup
from scipy.special import erf
from scipy.spatial import cKDTree
from smappy.calibrate.dual import ChannelTransform
from smappy.multichannel import MultiChannelEngine, channel_candidates, paired_candidates
from smappy.metadata import CameraMetadata
from smappy.camera import to_photons
from smappy.pipeline import FitSettings
from smappy.plugins.fit import DetectionSettings, DualGaussianModelSettings
from smappy.psf import GaussianPSF
from smappy.simulate import dual_camera_frames, dual_transformation
from smappy.simulate.settings import LabellingSettings
# a split camera, 100 x 100 px per half, main half on top: two dyes that send
# 25 % and 75 % of their light into the lower half, behind a known map
frames, truth = dual_camera_frames(150, seed=3, labelling=LabellingSettings(efficiency=0.1))
from smappy.simulate.camera import dual_geometry
transform = ChannelTransform(dual_transformation(), dual_geometry(100), {})
layout = transform.layout()            # the two halves as channels, and the map between them
camera = CameraMetadata(conversion=0.5, offset=100.0, pixelsize_um=0.1,
                        em_on=False, roi=(0, 0, 100, 200))
finder = DetectionSettings().finder()
engine = MultiChannelEngine(camera, finder, DualGaussianModelSettings().model(), layout,
                            FitSettings(roisize=7), detection="pairs", photon_factors=(1.0, 1.0))
engine.push(layout.cut(frames), 0)
locs = engine.flush()
# each localization's dye: the nearest true molecule in its frame
dye = np.zeros(len(locs), int)
for f in np.unique(locs["frame"]):
    m, t = locs["frame"] == f, truth["frame"] == f
    d, i = cKDTree(np.c_[truth["x_nm"][t], truth["y_nm"][t]]).query(np.c_[locs["x_nm"][m], locs["y_nm"][m]])
    dye[np.flatnonzero(m)] = np.where(d < 50, truth["channel"][t][i], 0)
```

**1. The two channels, and the map between them.**  Which half is which
comes with the transformation (its *geometry*: the two channels' rectangles
on the chip, the main one first, and which of them is mirrored).  The two
halves are cut apart as two channel images, and a mirrored half is flipped
back as it is cut -- a flip moves pixels, it does not resample them.  The
halves need not be the same size: the split is where the microscope's
arrangement put it when the transformation was made.  The transformation maps a position
in the secondary channel to the position in the main channel where the same
molecule appears.  It is a projective map -- a shift, a rotation, a
magnification and a slight tilt of the image plane -- or, when it was
measured with the *polynomial* model, a third-order polynomial that also
follows a field distortion.  The halves are rectangles on the camera chip,
so the same file serves a movie taken with another camera ROI: a ROI that
cuts into a half leaves less of it, and its pixels keep their place in it.

```figure Left: one simulated frame.  Each molecule appears in both halves; the lines join the two spots the fit treats as one emitter, each line starting at the main-half spot.  Right: why a shift is not enough -- where each point of the secondary half lands, less where the map's shift at the centre of the field would put it.  What is left is the small turn and magnification between the halves, half a pixel at the edges of this 100-pixel field -- as much as the precision many times over.
shown = 60
block = layout.cut(to_photons(frames[shown:shown + 1], camera))
found = [finder(np.ascontiguousarray(block[:, c]), first_frame=shown)[0] for c in range(2)]
at, _, inside = channel_candidates(paired_candidates(found, layout)[0], layout, 7)
ref = layout.on_frame(0, at[inside, 0])           # each fit box's centre, back on the frame
sec = layout.on_frame(1, at[inside, 1])
fig.set_size_inches(7.2, 4.4)
left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.5]})
image = to_photons(frames[shown], camera)
left.imshow(image, cmap="gray", vmax=np.percentile(image, 99.7))
for (a, b), (c, d) in zip(ref, sec):
    left.plot([a, c], [b, d], color="#34c3ff", lw=0.8, alpha=0.8)
left.plot(ref[:, 0], ref[:, 1], "o", mfc="none", mec="#ffb000", ms=6, mew=1)
left.axhline(99.5, color="w", lw=0.8, ls="--")
left.text(2, 8, "main", color="w", fontsize=8)
left.text(2, 108, "secondary", color="w", fontsize=8)
left.set_xticks([]); left.set_yticks([])
gx, gy = np.meshgrid(np.linspace(5, 95, 10), np.linspace(105, 195, 10))
points = np.c_[gx.ravel(), gy.ravel()]
off = transform.to_reference(points) - points
off -= transform.to_reference(np.array([[50.0, 150.0]])) - [50.0, 150.0]
size = np.hypot(off[:, 0], off[:, 1])
arrows = right.quiver(points[:, 0], points[:, 1] - 100, off[:, 0], off[:, 1], size,
                      cmap="viridis", angles="xy", scale_units="xy", scale=0.05)
right.set_xlim(0, 100); right.set_ylim(100, 0); right.set_aspect("equal")
right.set_xlabel("x (px)"); right.set_ylabel("y within the half (px)")
right.set_title("the map, less its shift at the centre (arrows x20)", fontsize=9)
fig.colorbar(arrows, ax=right, fraction=0.046, label="px")
```

**2. Candidates in each channel.**  Detection is that of
[Gaussian 2D](plugin:Localize/Gaussian 2D) -- a difference-of-Gaussians
filter and local maxima above the *cutoff* -- run on **each channel on its
own**, so a dynamic cutoff is set from each channel's own noise.  The two
channels happen to share a chip; a cutoff set over both would be set by the
brighter one, and the fainter partner of every pair in the dim channel would
not be found.  (An absolute cutoff is the same number in both.)

**3. Pairing.**  The peaks of the secondary channel are mapped onto the main
channel with the transformation.  A main peak and a mapped secondary peak within
4 pixels of each other, each the other's nearest, are one molecule: they
become one candidate, at their mean position weighted by the square root of
each peak's height.  Peaks without a partner are **kept**: a molecule of the
dye that puts little light into one half may be found only in the other, and
it is still fitted.  The candidate is rounded to a pixel in the main channel,
that pixel is mapped into the secondary channel and rounded again, and a box
(the [fit box](plugin:Panels/Glossary), also called ROI size or fitting
window: *fit box*) is cut at each.  A candidate whose two fit boxes do not
both lie inside their own channels is dropped -- half a fit box from the
seam too, where a fit box would reach into the other channel.

A spot that is not round can give one molecule two peaks in a channel -- an
astigmatic spot far from focus is a streak with a maximum at each end -- and
the ends of a streak in one half need not lie near those in the other, so they
are not paired.  Each end is then a candidate, and each fit box holds the whole
spot.  Their fits all end on the one molecule, so after the fit two
localizations of a frame **less than a pixel apart are one**: only the one
nearest its own candidate, whose fit box holds most of the spot, is kept.  A
single-emitter fit cannot place two molecules that close anyway -- two of them
are both fitted to the middle of their light.

**4. One fit for both fit boxes.**  Each fit box has its own Gaussian model, as in
the single-channel fit, and the two are fitted at once by maximum likelihood:
the Poisson likelihood of every pixel of *both* fit boxes.  What makes it one
emitter is that some parameters are **linked** -- one number for both halves
-- and the rest are free.  By default:

* **x and y are linked** (*link x, y*).  One position for the molecule, seen
  in the secondary fit box through the transformation.  This is what pins the two
  spots to one emitter, and what lets all the photons of both spots inform
  the position.
* **The photons are free** (*link photons* off).  Each half gets its own
  photon number, and their split is the colour.
* **The background is free** (*link background* off): the two halves see
  different filters and need not have the same background.
* **The width is free** (*link width* off).  The halves see different
  wavelengths and are rarely in the same focus, so their spots have different
  widths; forcing one width on both would push the misfit into the photon
  numbers, which are what carries the colour.

Linking x and y gains precision because the two spots are two measurements of
one position.  With the photons split evenly between halves of equal PSF
width, the position from both is $\sqrt{2}$ times more precise than from one
half alone -- a little less here, because the secondary spot in the
simulation is wider.

```figure The gain from fitting both halves as one emitter.  Spot pairs simulated at known positions, the photons split evenly, 10 background photons per pixel in each half, a 1.3 px PSF in the main half and 1.45 px in the secondary: the scatter of x about the truth (dots) and the precision the fit reports (lines), fitting the main half alone (orange) and both halves linked (blue).
rng = np.random.default_rng(5)
k = np.arange(7)
def edge(c, s):
    return 0.5 * (erf((k[None] - c[:, None] + 0.5) / (np.sqrt(2) * s))
                  - erf((k[None] - c[:, None] - 0.5) / (np.sqrt(2) * s)))
levels = np.array([250, 500, 1000, 2000, 4000, 8000])
alone, linked = [], []
for total in levels:
    x0, y0 = 3 + rng.uniform(-0.5, 0.5, (2, 600))
    pairs = np.stack([rng.poisson(10 + 0.5 * total * edge(y0, s)[:, :, None] * edge(x0, s)[:, None, :])
                      for s in (1.3, 1.45)], axis=1).astype(np.float32)
    link = np.zeros((len(x0), 2, 2, 5), np.float32)
    link[:, 1] = 1.0                   # both ROIs cut on the spot: offsets 0, factors 1
    one = GaussianPSF(sigma=1.2)
    a = one.unpack(one.fit(pairs[:, 0]))
    both = DualGaussianModelSettings().model()
    b = both.unpack(both.fit(pairs, link))
    alone.append((np.nanstd(a["x_roi"] - x0), np.nanmedian(a["x_err_pix"])))
    linked.append((np.nanstd(b["x_roi"] - x0), np.nanmedian(b["x_err_pix"])))
alone, linked = np.array(alone) * 100, np.array(linked) * 100
fig.set_size_inches(5, 3.1)
ax = fig.subplots()
for values, colour, name in ((alone, "#ff7f0e", "main half alone"),
                             (linked, "#1f77b4", "both halves, x, y linked")):
    ax.loglog(levels, values[:, 1], color=colour, label=name)
    ax.loglog(levels, values[:, 0], "o", ms=4, color=colour)
from matplotlib.ticker import FixedLocator, NullLocator
ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels(["2", "5", "10", "20"])
ax.xaxis.set_major_locator(FixedLocator(levels))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([str(v) for v in levels])
ax.set_xlabel("photons of the molecule, both halves")
ax.set_ylabel("precision in x (nm, 100 nm pixels)")
ax.legend(frameon=False, fontsize=8)
```

**5. The photon ratio.**  The fit gives each molecule `photons_ch0` in the
main half and `photons_ch1` in the secondary half.  Their total is
`photons`, and the fraction in the secondary half is

$$\mathrm{ratio} = \frac{N_1}{N_0 + N_1} ,$$

between 0 (everything in the main half) and 1.  Each dye has its own ratio,
set by its emission spectrum and the dichroic, so a histogram of `ratio` over
a two-dye sample has two peaks.  How far apart they are, against how wide they
are, decides how well the colours can be told apart; the width shrinks with
the photons, as $1/\sqrt{N}$ for a pure photon-counting spread.

```figure The colour is in the photon split.  The simulated molecules of the two dyes (true ratio 0.25 and 0.75, dashed) fitted from the frames above.  Left: the histogram of `ratio` of each dye.  Right: the ratio of every localization against its photons -- the dim ones spread widest, and are the ones colour assignment is least sure of.
fig.set_size_inches(7.2, 3)
left, right = fig.subplots(1, 2)
colours = {1: "#d62728", 2: "#2ca02c"}
bins = np.linspace(0, 1, 61)
for d in (1, 2):
    m = dye == d
    left.hist(locs["ratio"][m], bins, color=colours[d], alpha=0.6, label=f"dye {d}")
    right.plot(locs["photons"][m], locs["ratio"][m], ".", ms=2, alpha=0.4, color=colours[d])
for r in (0.25, 0.75):
    left.axvline(r, color="k", ls="--", lw=0.8)
    right.axhline(r, color="k", ls="--", lw=0.8)
left.set_xlabel("ratio"); left.set_ylabel("localizations")
left.legend(frameon=False, fontsize=8)
right.set_xscale("log"); right.set_ylim(0, 1)
right.set_xlabel("photons"); right.set_ylabel("ratio")
```

**6. Finishing.**  When the last frame is fitted, the steps of *after the
fit* run over the whole table, in this order
([After the fit](plugin:Analysis/After fit/After the fit) has them all):

* **Drift correction**, off by default: [RCC](plugin:Analysis/Drift/RCC) or
  [COMET](plugin:Analysis/Drift/COMET), with their own settings under *RCC
  drift* and *COMET drift*.  It is off because it takes minutes on a dataset
  whose size the form cannot know; COMET's question before a long run is not
  asked here, since choosing it is the agreement.
* **Colour assignment**, on by default:
  [Assign colours](plugin:Analysis/After fit/Assign colours) reads
  `photons_ch0` and `photons_ch1`, finds the peaks of their ratio and writes
  a `channel` attribute -- 1 and 2 for the two colours, 0 for what it will not
  assign.  Its settings are under *colour assignment*, shown while it is
  ticked.
* **A chain**, none by default: a saved chain of plugins, run last.

They are the same plugins as in the Analysis tab, so a fit that finishes
itself and one finished by hand afterwards give the same numbers.  *Run these
now*, at the foot of the section, runs the steps as they are set on the open
localizations without fitting again: that is how to add a step that was not
ticked, or to change the colour rule.  A step that fails is
a line in the output and nothing more -- the table is saved regardless.  The
localizations are written to the file as they are fitted; when a finishing
step changed them, the file is written once more with the finished table,
and every step goes into its history.

**Calibrating from the movie.**  With the *channel registration*'s *map* on *from this movie*, a
first pass runs before the fit.  It fits frames of the movie with a plain
[Gaussian 2D](plugin:Localize/Gaussian 2D) fit read as two channels, with the
same camera and detection settings as the real fit: the halves are cut apart
as the microscope's arrangement (or the one chosen in *channels*) says, each
detected and fitted on its own, at its own threshold, and every localization
keeps its channel.  The arrangement is never detected.
Every molecule then shows up as two localizations in the same frame, one per
channel, and *Analysis/Register/Calibrate transform*'s method finds the map
from those pairs: the layout puts the second channel roughly onto the main
one, the vector between every two localizations of a frame, one of each
channel, is collected, the extra offset is the one that turns up over and
over, the pairs are matched through it and a projective map is fitted, then
matched again, more tightly, through that map and fitted again.  The frames are chosen
carefully:

* the first *skip the first* frames (500) are left out -- at the start of a
  movie every fluorophore is on at once, and a fit of those frames is a mat
  of spurious positions;
* 100 frames are fitted first to measure how many localizations a frame gives
  in the dimmer half, and from that as many frames are taken as reach
  *localizations wanted* (at least 100, at most *at most*);
* those frames are taken as *spread over* evenly spaced blocks across the
  whole movie, first at the start and last at the end, because a map fitted
  on the molecules of one minute describes the part of the field that was
  blinking in that minute.

The measured transformation is used for the fit and, with *save it*, written
beside the output, as `<acquisition>_locs_2ct.h5` by default, ready to be chosen as a file next
time.  The output box reports how many pairs it was registered on and the
residual in x and y.

**Checking it before the fit.**  *Preview* runs the same pass, so the
registration can be judged before a long fit is started on it: the frame is
drawn with the measured map, and a tab *channel registration* shows the
figures of [Calibrate transform](plugin:Analysis/Register/Calibrate transform)
-- the vote, the residuals and where the pairs are.  The first preview takes
as long as the pass; the measurement is then kept, so another frame's
preview, and the run after it, use it at once.  It is measured again only
when something it depends on changes: the movie, its frames, the camera,
the detection, the fit or the calibration pass's own settings.  A preview
writes no file; the run saves the transformation, and its result has the
same tab.

## In detail

**The model.**  For pixel $i$ of the fit box of half $c$ ($c = 0$ the main half,
$c = 1$ the secondary),

$$\mu_{c,i} = b_c + N_c\, E_x(x_i - x_c; \sigma_c)\, E_y(y_i - y_c; \sigma_c) ,$$

with $E$ the pixel-integrated Gaussian of
[Gaussian 2D](plugin:Localize/Gaussian 2D).  Each half has the five
parameters $(x_c, y_c, N_c, b_c, \sigma_c)$, and the fitted vector
$\theta$ holds one entry for each linked parameter and one per half for each
free one -- by default $(x, y, N_0, N_1, b_0, b_1, \sigma_0, \sigma_1)$.  A
linked parameter reaches half $c$ through a factor and an offset,

$$\theta_c = f_c\, \theta + o_c ,$$

and a free one as $\theta_c + o_c$.  The main half has $f = 1$, $o = 0$.  For
the secondary half, $f$ for x and y is the local scale of the transformation
at the candidate (its derivative, by a one-pixel finite difference), and the
offset is the sub-pixel remainder left when the partner fit box was rounded to a
pixel, plus $(1 - f)\,h$ with $h$ half the fit box size, because the scale acts
about the fit box's centre and not its corner.  The link is diagonal: a rotation
between the halves has no term of its own, and at the fraction of a degree of
a splitter its effect within one fit box is far below the precision.  The images
are never resampled -- warping one half onto the other would correlate the
noise of neighbouring pixels and break the Poisson likelihood.

**The fit.**  The deviance of [Gaussian 2D](plugin:Localize/Gaussian 2D),
summed over the pixels of both fit boxes, is minimised with the same
Levenberg-Marquardt steps, with the gradient taken through the link:

$$\frac{\partial \mu_{c,i}}{\partial \theta} = f_c\, \frac{\partial \mu_{c,i}}{\partial \theta_c} .$$

Each half starts as the single-channel fitter would from its own fit box (centre
of mass, border background, brightest pixel); a linked parameter starts from
the main half's value.  The limits ($N \geq 1$, $b \geq 0.01$, the width
inside the fit box) apply per half, and a linked parameter is limited once,
through the main half.  A pair one of whose fit boxes has no light at all is
returned as not-a-number and dropped: the two halves are one measurement.

**The precision.**  The Cramér-Rao bound comes from the Fisher information
summed over both fit boxes,

$$I_{jk} = \sum_{c} \sum_i \frac{1}{\mu_{c,i}}\, \frac{\partial\mu_{c,i}}{\partial\theta_j}\, \frac{\partial\mu_{c,i}}{\partial\theta_k} ,$$

so a linked x collects the information of both spots.  For two halves with
$N/2$ photons each and the same width, without background, that is
$\sigma_x = \sigma_a / \sqrt{N}$ against $\sigma_a / \sqrt{N/2}$ for one half:
the factor $\sqrt{2}$ of the figure.

**What is written.**  `x_nm`, `y_nm` are the linked position on the camera
chip, where the main channel saw the molecule: its own pixels put back on
the frame, a mirror undone, and the camera ROI's corner added -- as every
fitter reports positions, so a whole-chip fit of the same movie puts the
main channel's molecules at the same place.  (Versions 7 and 8 counted them
from the main channel's corner instead.)  With the photons free, `photons` is
$N_0 + N_1$ and `photons_err` the two errors added in quadrature; `ratio` is
$N_1 / (N_0 + N_1)$.  With *link photons* on, one number $\hat{N}$ is fitted
and the halves see $\hat{N}$ and $r\,\hat{N}$ for the *photon ratio* $r$;
`photons` is their total, $(1 + r)\,\hat{N}$, and `ratio` is 0: there is no
split left to measure.  (Before version 2 it was the main half's $\hat{N}$
alone.)  `logl_rel` is the log-likelihood per pixel of
the two fit boxes together.  EM gain (an EMCCD's electron multiplication) and the camera's read noise are handled as in the
single-channel fit ([Gaussian 2D](plugin:Localize/Gaussian 2D)), the read
noise in both fit boxes.
A transformation measured in the bead image's own pixels (a
*ROI-local* geometry, made without the camera ROI) needs a movie of the same
size, and a movie without a camera ROI in its metadata is taken to start at
the chip's corner, with a warning.

**Compared with the paper.**  The global fit is that of
[Li et al. 2022](https://doi.org/10.1038/s41467-022-30719-4), whose software
offers a Gaussian PSF beside its spline.  Where the code departs from the publication:

* **The link.**  The paper links a shared parameter through a scale and a
  translation, the translation being the sub-pixel remainder left when the
  partner fit box is rounded to whole pixels.  Here the scale for x and y is the
  transformation's local derivative, and it acts about the fit box's centre (the
  $(1 - f)\,h$ above).  A mirrored half is flipped back as it is cut, so $f$
  is close to 1 for any splitter.
* **No bead calibration is needed.**  The paper builds its transformation from
  beads; here the movie alone can give it (*map* > *from this movie*), by
  voting on the vectors between localizations of the same frame.
* **Colour from the free photon split only.**  The paper also fits each
  molecule with the photon ratio fixed at each dye's value and keeps the most
  likely; that is not offered here.

## Parameters

### model.link_xy
Unlinked, each half fits its own position.  The table's position is the
main half's, and `dx_nm_ch1`, `dy_nm_ch1` say how far the secondary half put
the molecule from where the transformation expects it, in the main half's
coordinates.  Their median over the field should be close to 0 and their
scatter about the precision; a trend across the field means the
transformation does not hold there.  Relink for the real fit: linked, both
halves pin one position and the precision is better.

### model.link_photons
On, one photon number is fitted and the secondary half is expected to hold
*photon ratio* times as many as the main: more precise, and no colour, and
`photons` is the total over both halves.  That suits two halves that see the
same dye, not two dyes.

### model.photon_ratio
Only used with *link photons* on; with the photons free it has no effect.
Left on auto it is 1 for a transformation measured from localizations, and
the beads' measured ratio when the transformation file is a dual-colour bead
calibration.

### model.link_sigma
Worth ticking only to test whether the two halves really differ in width.

### model.registration.map
*from this movie* by default: this fitter has no bead calibration to bring a
map along, and a movie's thousands of pairs measure it where the splitter is
today.  *file* uses a *transformation* file instead -- for a movie too sparse
to register on, or to fit several movies with one map.  The calibration pass
fits at most *at most* frames with a plain Gaussian; then the real fit runs
over the whole movie.  The part shows only what the map chosen reads: the
pass's settings for the movie, the file and the *move* for a file.

### model.registration.path
Read only when *map* is *file*.

### model.registration.calibrate_locs
10,000 in the dim channel is usually plenty; a sparse movie runs out of frames
first, and the output says so.

### model.registration.calibrate_skip
Set it to 0 for a movie that does not start with everything on, such as a
simulation, or one started after a bleaching phase.

### channels.layout
*microscope* reads it from the entry of the microscope the movie was taken
on -- the layout, the main channel and where the channels lie, its arms'
regions or the frame's halves -- and the part says it in one line; a file no
entry recognises stops with a message asking for it.  All the Ries lab's
microscopes are *right-left mirrored*.  Choose a layout by hand and *split
position* appears.  *channels* says where the two channels
are on the chip; the map between them is the model's *registration*, whose
*measuring* settings are only how it is measured.
With a transformation file, the channels lie where the file says, the split
it was measured on; a layout chosen by hand that says otherwise is not used,
and a line under the form and a warning at the run say so.

### channels.main_channel
For two far-red dyes split by a long-pass dichroic, the transmitted arm is
the brighter and the usual main channel; on *the microscope's* the entry
names it, and its choices say which half that is.  Choose the other half to
swap the dyes, also with the microscope's layout, whose regions and mirror
stay.  A transformation file's own main channel wins, and the form says so.

### model.registration.measure.model
*polynomial* is refused, with a message, when the pairs are too few for its
twenty coefficients or cover less than half of the field; the projective map
is then kept.

### model.registration.measure.coarse_tolerance_px
It has to cover what the voted offset alone cannot: a 3 degree rotation over
512 px is 27 px at the edge.  Looser costs nothing measurable.

### model.registration.measure.fine_tolerance_px
About seven times the residual of a healthy registration (0.13 px); tighter
strips the edges of the field.

### model.registration.move
Shown when the *map* is a *file*.  How far the splitter's second channel
moved on the chip since that map was measured, on top of it: the beads' map with a translation, constant or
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
line under *move* says what was found.  Over a map from this movie there is
no *move*: it would be the same Gaussians on the same movie, and measure
nothing.  Only *over time* is offered there, the two channels drifting
against each other during the acquisition, measured as above as a shift.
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


### fit.roisize
Both fit boxes of a pair have this size, and both must lie inside the frame, each
on its own half.  7 pixels suit in-focus spots up to a width (sigma) of about 1.3
pixels; take 9 to 13 for wider ones, in either channel.

### fit.per_pixel_noise
Each channel's pixels weighted by their own read noise, from the camera's noise map
([Camera noise calibration](plugin:Localize/Camera noise calibration)), cut and
mirrored into the channels as the frames are.  The map must cover both channels.

### finish.drift
Their pages, [RCC](plugin:Analysis/Drift/RCC) and
[COMET](plugin:Analysis/Drift/COMET), say which to choose; the settings under
*RCC drift* and *COMET drift* are theirs, and only the chosen one's is shown.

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

The table, one row per molecule and frame:

| attribute | meaning |
| --- | --- |
| `x_nm`, `y_nm` | the position on the camera chip, where the main channel saw it |
| `x_err_nm`, `y_err_nm`, `xy_err_nm` | its precision (CRLB), from both halves |
| `photons`, `photons_err` | the photons of both halves together |
| `photons_ch0`, `photons_ch1` | the photons in the main and the secondary half, and `photons_err_ch0`, `photons_err_ch1` |
| `ratio` | the fraction of the photons in the secondary half |
| `background_ch0`, `background_ch1` | the background per pixel of each half (`background` is the main half's) |
| `sigma_nm_ch0`, `sigma_nm_ch1` | the fitted PSF width of each half (`sigma_nm` is the main half's) |
| `channel` | the colour Assign colours gave it: 1, 2, or 0 for none |
| `logl`, `logl_rel` | the log-likelihood, and per pixel of both fit boxes |
| `peak_x_nm`, `peak_y_nm`, `iterations` | the candidate in the main half, and the steps taken |

As for [Gaussian 2D](plugin:Localize/Gaussian 2D), every length is in nm and
no pixel copy is kept: the file records the pixel size, and only the
candidate (`peak_x_pix`, `peak_y_pix`) stays in camera pixels.

The finishing steps' figures -- the ratio histogram of Assign colours, the
drift curve -- open with the fit's result.

What to check:

* **The preview.**  It shows the whole frame, both channels where they lie on
  the chip, beside channel 2 in its own pixels, with the peaks
  found in each (circles), the second channel's peaks mapped onto the first
  with the transformation (crosses), and the fitted positions in both.  A
  cross that sits on its partner's circle is a good registration; a cross
  beside it shows the error directly.  The line above gives each channel's
  cutoff, the one detection applied to that frame.
* **The registration**, when it was measured from the movie: the tab
  *channel registration* of the preview or the result.  A sharp, single peak
  in the vote and residuals of a few hundredths of a pixel, from pairs that
  cover the field, are a good one; a vote with no clear peak, or pairs only
  in one corner, are not -- detect more (a lower cutoff, more *localizations
  wanted*) or choose a transformation from beads.
* **The ratio histogram** should show one clear peak per dye.  Peaks that
  merge mean too few photons or dyes too alike; a pile-up at 0 or 1 is
  molecules whose partner fit box held only background -- a dye that sends almost
  nothing into one half, or a partner fit box placed where the molecule is not.
* **The two widths** (`sigma_nm_ch0`, `sigma_nm_ch1`) should each be steady
  across the field; a width that grows towards one side is a half out of
  focus there.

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

Based on SMAP's ratiometric workflow (`fit_wavelet_dualcolorratiometric`)
and its global fit (`fit_global_dualchannel`, with the `MLE_global_spline`
fitter in *PSF free* mode)
([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)).  The main changes:

* **Fitted, not measured, photons.**  SMAP's ratiometric workflow fits the
  whole frame single-channel and then goes back to the movie to *measure*
  the intensity of the partner spot at the transformed position
  (`Get2CIntImagesWF`, `Intensity2Channel`).  Here both spots are fitted in
  one linked maximum likelihood fit, and the photon split comes out of it.
* **The transformation from the movie.**  SMAP's global fit needs it from an
  earlier registration (`RegisterLocs2`, cross-correlating rendered images).
  Here it can be measured in the same run, by voting on the vectors between
  localization pairs, weighted by their precision.
* **Detection per channel.**  Each half is a channel of its own, and the
  dynamic cutoff is set for each on its own; SMAP's workflows run one peak
  finder over the whole frame.
* **Raw frames by number, not by spacing.**  SMAP's CameraConverter keeps
  every `diffrawframes`-th frame after the average; here a number of frames
  is kept, spaced evenly over the fitted range, so that a long acquisition
  does not fill the file with them.

## References

* Bossi M, Fölling J, Belov VN, et al. Multicolor far-field fluorescence
  nanoscopy through isolated detection of distinct molecular species. *Nano
  Lett* 8, 2463 (2008).
  [doi:10.1021/nl801471d](https://doi.org/10.1021/nl801471d) -- ratiometric
  multicolour localization with two detection channels.
* Li Y, Shi W, Liu S, et al. Global fitting for high-accuracy multi-channel
  single-molecule localization. *Nat Commun* 13, 3133 (2022).
  [doi:10.1038/s41467-022-30719-4](https://doi.org/10.1038/s41467-022-30719-4)
  -- the linked global fit this one follows, and its gain for ratiometric
  colour assignment.
* Smith CS, Joseph N, Rieger B, Lidke KA. Fast, single-molecule localization
  that achieves theoretically minimum uncertainty. *Nat Methods* 7, 373
  (2010). [doi:10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449) --
  the maximum likelihood Gaussian fit and its CRLB.
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
* Huang F, Hartwich TMP, Rivera-Molina FE, et al. Video-rate nanoscopy using
  sCMOS camera–specific single-molecule localization algorithms. *Nature
  Methods* 10, 653-658 (2013).
  [doi:10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)
  -- the camera's noise per pixel.
