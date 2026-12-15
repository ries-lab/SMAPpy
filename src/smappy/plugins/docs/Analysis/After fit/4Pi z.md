---
version: "2"
covers: [smappy.fourpi_phase.fit_phase, smappy.fourpi_phase.PhaseModel, smappy.fourpi_phase.Curve, smappy.fourpi_phase.FieldMap, smappy.fourpi_phase.EnvelopeBias, smappy.fourpi_phase._Time, smappy.fourpi_phase._solve, smappy.fourpi_phase._better, smappy.fourpi_phase._tilt, smappy.fourpi_phase._fit_bias, smappy.fourpi.unwrap, smappy.fourpi.refine_period, smappy.fourpi.cavity_drift, smappy.fourpi.simulate_rois, smappy.plugins.fourpi_z.FourPiZ, smappy.plugins.fourpi_z.slope_of, smappy.plugins.fourpi_z.envelope_of, smappy.plugins.fourpi_z.draw_fringes, smappy.plugins.fourpi_z.draw_cavity, smappy.plugins.fourpi_z.draw_field, smappy.plugins.fourpi_z.draw_risk, smappy.plugins.fourpi_z.draw_z_by_fringe, smappy.plugins.fourpi_z.draw_channel_shares, smappy.plugins.fourpi_z.shares_of, smappy.plugins.fourpi_z.model_for, smappy.fourpi.fringe_risk, smappy.fourpi.roi_photons, smappy.fourpi.model_channel_sums, smappy.fourpi.model_shares, smappy.fourpi.channel_shares]
---

## What it does

In a 4Pi microscope two objectives, one above and one below the sample,
collect the light of each molecule.  The two beams interfere, and how
bright the molecule is in each of the four camera images depends on the
*interference phase*.  The phase changes by a full turn every time the
molecule moves by one *fringe period* in z, about 260 nm.  A 4Pi fit
measures it to a few hundredths of a radian, which is z to 1-3 nm.  But it
gives z only within the fringe: a phase cannot tell one fringe from the
next.

The fit also measures z from the shape of the spot, the *envelope*: how
wide or how elongated the spot is.  With the astigmatism of these
microscopes this envelope z is unambiguous, but only good to tens of nm.
This plugin puts the two together.  For every localization it takes the z
that the phase allows on the fringe nearest the envelope's z.  It writes
that as `z_nm`, with the phase's precision as `z_err_nm`.  The method is the
one of Huang et al. 2016
([doi:10.1016/j.cell.2016.06.016](https://doi.org/10.1016/j.cell.2016.06.016)),
on the IAB model of the fit (Li et al. 2020,
[doi:10.1364/OL.397754](https://doi.org/10.1364/OL.397754)).

Two things make it more than a rounding:

- **The cavity's phase is taken off.**  The path difference between the two
  arms changes slowly, by fractions of a wavelength over minutes, and it is
  not the same everywhere in the field of view.  Both shift the phase, and so
  z.  The plugin measures this *cavity phase* from the localizations
  themselves, as a smooth curve in time and a smooth map over the field.
- **It says how sure it is.**  For each localization it computes the
  probability that the fringe is the right one, `fringe_probability`.  A
  wrong fringe puts the molecule a whole period, about 260 nm, above or
  below where it is: a *ghost*.  Filtering on the probability removes the
  likely ghosts.

It needs a table from the 4Pi fit, with `phase_rad`, `phase_err_rad` and the
envelope's `z_env_nm` and `z_env_err_nm`, and `x_nm` and `y_nm` for the map.  It also needs the phase's slope
in z, which comes from the 4Pi model.

## How it works

```figure-setup
from smappy import fourpi, fourpi_phase
from smappy.psf import Global4PiPSF
from smappy.plugins.fourpi_z import (draw_fringes, draw_cavity, draw_field, draw_risk,
                                    draw_channel_shares, draw_z_by_fringe)
cal = fourpi.model_calibration()
rng = np.random.default_rng(0)
n, frames = 5000, 5000
frame = np.sort(rng.integers(0, frames, n))
drift = fourpi.cavity_drift(frames, rate_rad=0.0015, wander_rad=0.003, start_rad=1.0, seed=1)
x, y = rng.uniform(0, 15000, (2, n))
def over_field(x, y):
    u, v = x / 7500 - 1, y / 7500 - 1
    return 1.2 * u - 0.5 * v + 0.6 * u * v - 0.5 * v ** 2
cavity = drift[frame] + over_field(x, y)
photons = rng.lognormal(np.log(1500), 0.5, n)
rois, truth = fourpi.simulate_rois(cal, n, photons=photons, background=10,
                                   z_nm=(-500, 500), phase0=cavity, seed=2)
model = Global4PiPSF(cal)
fit = model.unpack(model.fit(rois))
k = cal.phase_per_nm
measured = [fit[c] for c in ("phase_rad", "phase_err_rad", "z_env_nm", "z_env_err_nm")]
cav = fourpi_phase.fit_phase(*measured, frame, k, x, y)
phase0 = cav.at(frame, x, y)
found = fourpi.unwrap(*measured, phase0, k)
sums = fourpi.roi_photons(rois, [fit[f"background_ch{c}"] for c in range(4)])
shares = fourpi.channel_shares(sums, fit["phase_rad"],
                               model=fourpi.model_shares(cal, fit["z_env_nm"], fit["phase_rad"], 13))
```

**1. The cavity's phase.**  A molecule at height z, at the place x, y in the
field and the time t, has the phase
$\phi = k z + \varphi(t) + \Phi(x, y)$.  Here $k$ is $2\pi$ over the fringe
period, with the sign of the model.  $\varphi(t)$ is the cavity's phase as it
drifts, and $\Phi(x, y)$ is what it differs by over the field.  The
envelope's z gives a rough $k z$, so $\phi - k z_\mathrm{env}$ is a rough
cavity phase for each localization.  The plugin fits a smooth curve in time
and a smooth map over the field to all of them at once, so the roughness
averages out.

How smooth the curve is, and how complicated the map, the data decide.  The
field is divided into squares like a chess board.  A fit to the molecules on
the black squares is judged by how well it predicts those on the white ones,
and the other way round.  A curve or a map that follows noise predicts badly.

```figure The cavity's phase over time, on a simulation where it drifted steadily with a random walk on top (grey).  The curve (red) goes through all localizations at once; their means in windows (blue) are drawn only as a check.
fig.set_size_inches(6, 3)
draw_cavity(fig.subplots(), cav, frame, drift[frame] + np.mean(over_field(x, y)))
```

```figure The same simulation over the field, where the cavity's phase differed by 3.9 rad from corner to corner, or 160 nm of z.  Left, the phase measured in tiles; middle, the smooth map fitted to the localizations.  Right, the envelope's z was not biased here, so there is nothing to show.
fig.set_size_inches(9, 3)
draw_field(fig, cav)
```

**2. The fringe.**  With the cavity's phase taken off, each localization's
phase allows a ladder of heights, one per fringe, a period apart.  The
plugin takes the one nearest the envelope's z.  How near, compared with the
envelope's error, says how probable that fringe is against its neighbours.

```figure The phase with the cavity's phase taken off, against the envelope's z, for the same simulation.  The molecules lie on stripes: one turn of phase per fringe period, with the slope of the model (red).  The envelope's z decides which stripe a molecule is on: the dashed lines, half a period from the stripes, are where the choice turns to the next fringe.  The few molecules on the faint stripes beside the main one are ghosts.
fig.set_size_inches(6, 3.2)
draw_fringes(fig.subplots(), fit["phase_rad"], fit["z_env_nm"], phase0, k)
```

**3. z.**  The height on that fringe is `z_nm`: the corrected phase
(`phase_corrected_rad`) over $k$, plus the number of whole periods
(`fringe`).  Its error, `z_err_nm`, is
the phase's error over $|k|$: a few nm, where the envelope alone gave tens.

```figure z from the phase against the true z (left): on the line, apart from the few on a wrong fringe, whole periods off.  The error of each against the truth (right), against the envelope's alone (grey): the phase's z is several times sharper.
fig.set_size_inches(9, 3.2)
left, right = fig.subplots(1, 2)
left.plot(truth["z_nm"], found.z_nm, ".", ms=1, color="0.3", rasterized=True)
left.set_xlabel("true z (nm)")
left.set_ylabel("z from the phase (nm)")
d = found.z_nm - truth["z_nm"]
bins = np.linspace(-60, 60, 121)
right.hist(fit["z_env_nm"] - truth["z_nm"], bins, color="0.75", label="envelope")
right.hist(d, bins, color="C0", label="phase")
right.set_xlabel("z - true z (nm)")
right.set_ylabel("localizations")
right.legend(frameon=False, fontsize="small")
```

A wrong fringe puts a copy of a structure a whole period above or below it.
In a histogram of z on a log scale, with each fringe's localizations in a
colour of their own, such copies stand out: peaks one period from the
structure, in the neighbouring fringes' colours.

```figure The final z of a simulated layer 50 nm thick, from dim molecules (500 photons) whose envelope z is poor: the layer in the middle, its ghosts one period above and below, each fringe in its colour.  The grey is all of them.
fig.set_size_inches(6, 3)
layer, layer_truth = fourpi.simulate_rois(cal, 3000, photons=500, background=10,
                                          z_nm=rng.uniform(-25, 25, 3000), phase0=1.0, seed=3)
lf = model.unpack(model.fit(layer))
lz = fourpi.unwrap(lf["phase_rad"], lf["phase_err_rad"], lf["z_env_nm"], lf["z_env_err_nm"],
                   np.full(3000, 1.0), k)
draw_z_by_fringe(fig.subplots(), lz.z_nm, lz.fringe)
```

**4. How sure, along z.**  The envelope's z is sharpest near the focus and
blurs away from it.  So the chance of a wrong fringe is not the same at every
height.  The plugin bins the localizations by their envelope z and draws, in
each bin, the expected share of wrong fringes and the share of localizations
below 90 % sure.

```figure The risk of a wrong fringe along the envelope's z, on the same simulation: low near the focus, where the envelope's z is sharp, and rising away from it, where it blurs.  Filtering at 90 % sure costs the localizations of the orange line.
fig.set_size_inches(6, 3)
draw_risk(fig.subplots(), fit["z_env_nm"], found.probability)
```

**5. The channels' split.**  The phase is how a molecule's light is split
between the four channels.  So the split, measured against the fitted phase,
checks the model: each channel's share should follow a sinusoid, the four a
quarter turn apart, and the model's curve should run through the data.  A
channel's share is its fit box's photons less the fitted background, over
the four boxes' sum.  This needs the 4Pi fit's `roi_photons_ch0` to
`roi_photons_ch3`; a table without them gets no such figure.

```figure Each channel's share of the photons against the fitted phase, on the same simulation: the median in bins of the phase (dots), the middle half of the localizations (band), and the share the model predicts for the same localizations (line).  Here the data were drawn with the model, so the lines run through the dots.
fig.set_size_inches(6, 3.2)
draw_channel_shares(fig.subplots(), shares)
```

## In detail

**The cavity's phase.**  With $\psi_i = \phi_i - k z_{\mathrm{env},i}$, the fit
maximises

$$\sum_i w_i \cos\left(\psi_i - \varphi(t_i) - \Phi(x_i, y_i) + k \, b(z_i)\right), \quad w_i \propto \frac{1}{\delta_{\phi,i}^2 + k^2 \delta_{z,i}^2 + 0.25^2}$$

less the curve's bending energy.  $\delta_\phi$ and $\delta_z$ are the fit's
errors of the phase and of the envelope's z.  This is the likelihood of
angles spread about one direction (a von Mises spread): it works on phases
known only up to a turn, so no fringe has to be known first.  The 0.25 rad
keeps a few very bright molecules from carrying the fit.  Localizations whose
envelope z is unsure by half a period or more are left out.  The parts are
fitted in turn, each to what the others leave, until the phase moves by less
than 0.003 rad.  The map and the bias are fitted on at most 200,000
localizations, spread over the movie; the curve uses all.  Each file of the
table is done on its own, since each has its own cavity.

**The curve in time**, $\varphi(t)$, is a cubic spline with closely spaced
knots (25 frames or more apart) and a penalty on its bending.  The penalty is
set by the *time scale* T: a swing of the phase with period T is halved,
slower ones are kept and faster ones averaged away.  On *auto*, T is chosen on
the chess board, from three knots to four times the movie.  On three real
movies it chose about 300 to 4000 frames.  The error drawn around the curve
is the fit's own.

**The map over the field**, $\Phi(x, y)$, is a polynomial in x and y: flat, a
plane, a quadratic or a cubic, zero on average over the localizations, and
held constant outside them.  On *auto* a higher order is taken only if the
likelihood of the squares left out of the fit grows by more than twice its
standard error over the squares.  The fit starts from the best of 225 tilts,
up to two fringes across the field either way: from a flat start it could
settle in the wrong map once the phase differed by a fringe or more.  On
simulations maps that span 0.7 and 1.5 fringes came back to 0.02 rad.

**The envelope's bias**, $b(z)$, is how far the envelope's z is off at each
height, in the same way over the whole field; a PSF model that is not quite
right gives one.  Left out of the fit, it turns the sample's own relief into a
false map: where the sample is higher, the envelope is off by more.  It is a
smooth curve in z, fitted to the localizations whose envelope error is at
most a sixth of the period, and kept only where it predicts better on the
chess board.  It is not added to z.  The fringe is chosen without it too,
unless *envelope bias* says otherwise: on the 2017 tubulin movie choosing with
it put more molecules on different fringes in two consecutive frames (2.6 %
of the pairs instead of 1.5 %).

A map and an envelope bias that differs over the field cannot be told apart:
both look like $\phi - k z_\mathrm{env}$ changing from place to place.  If the
PSF itself changes over the field, part of that is in the map, and so in z.

**The fringe.**  The candidates are
$z_n = \phi_c / k + n P$.  Here $\phi_c = \phi - \varphi(t) - \Phi(x, y)$ is the
corrected phase, between $-\pi$ and $\pi$, and $P = 2\pi / |k|$ the period.  The probability of each is
proportional to $\exp(-(z_\mathrm{env} - z_n)^2 / 2 s^2)$, normalised over
the two fringes on either side of the nearest.  Here $s$ is the envelope's
error.  The fit's error is the [CRLB](plugin:Panels/Glossary), the least the
envelope z can scatter.  A model that does not fit the data perfectly
scatters more, and every probability would then be too confident.  So the
scatter of $z_\mathrm{env}$ about the chosen z, in units of its error, is
measured first.  1.4826 times the median absolute deviation is used, which
the few wrong fringes do not move.  Where that is above one, the errors are
scaled up by it.  The result line reports the factor.  On the simulation
above, 1.1 % of the localizations were on a wrong fringe, and the
probabilities predicted 1.0 %.

**The error.**  `z_err_nm` is $|\delta_\phi / k|$.  It does not include the
error of the cavity's phase, 0.05 rad or 2 nm on the simulation, which
neighbouring molecules share.  With one phase for the whole field (*field
map* on *flat*) that error was 0.8 rad on the same simulation: z was off by
34 nm, and 1.7 % of the fringes were wrong.

**Refining the period.**  The fringe period of the model comes from beads
moved by the stage.  A dye a little redder than the beads, or a sample whose
refractive index differs from the immersion's, has another period.  *refine
period* looks for the slope $k'$, within 10 % of the model's, at which the
phases within each 1000 frames line up best.  It scores
$\sum_\mathrm{windows} |\sum_i w_i \, e^{i(\phi_i - k' z_{\mathrm{env},i})}|$,
with each term divided by $e^{-k'^2 \delta_{z,i}^2/2}$.  The envelope's own
noise shrinks every term by that factor, more for a steeper slope.  Left
alone, it biased the answer low, to about 0.99 of the true slope on
simulations; with the correction the answer was within 0.3 %.  Only localizations with
$|k| \delta_z < 1$ take part.  The answer is only as good as the envelope's
z scale, since that is what the phases are compared with.  The z it gives is
$\phi / k'$, so a z that is right needs a right envelope.

**The risk along z.**  The envelope's z between its 1st and 99th
percentile is cut into 30 bins.  In each, the expected share of wrong
fringes is the mean of $1 - p$, with $p$ the fringe probability, and the
other line the share with $p < 0.9$.  Bins with fewer than 20 localizations
are left out.

**The channels' split.**  The 4Pi fit shares one photon number between the
channels: the split is what the phase says.  Fitting a photon number per
channel would not measure it, because free photons absorb the interference
and leave the phase undetermined.  So the split is measured from the data
directly.  For each molecule and channel, the fit writes the sum of the fit
box less the fitted background on each of its pixels, `roi_photons_ch<c>`.
The model's split is summed over the same box: each channel's I, A and B,
evaluated at the molecule's envelope z, centred in a box of the fit's size.
A molecule at phase $\phi$ puts $I_c + A_c \cos\phi + B_c \sin\phi$ of its
light into channel $c$.  The figure bins the phase into 24 bins and shows,
per bin, the median and quartiles of the data's shares and the median of the
model's for the same localizations -- the same statistic on both sides: a bin
holds molecules at every z, whose shares swing far near the focus and little
away from it, so within a bin they are skewed, and their mean swings about a
fifth less than their median.  Because the model's split depends on z,
a bin full of molecules at one height (a fiducial bead, a flat structure) can
bend the model's line; the data should bend with it.  Fits at either end of
the model's z grid are left out.  The model is the one named here, or the
one the fit recorded with the table.

**Which table.**  The localizations, whatever the layer shows.  The plugin
reads `z_env_nm` and its error.  On a table that has not been through it, it
reads `z_nm` and `z_err_nm`, which the 4Pi fit writes as the envelope's.
The envelope's values are kept as `z_env_nm`, so a second run with other
settings starts from the fit again.  `phase_rad` is left as the fit gave it.
A table without positions gets one phase for the whole field.

## Parameters

### slope
*as fitted* reads the slope the 4Pi fit kept with the table.  Use *from a
model file* for a table from elsewhere, naming the 4Pi model it was fitted
with.

### path
A 4Pi model of this program's, or a uiPSF v1 `psfmodel_*_4pi.h5`.

### time_scale
Leave it on *auto*.  Type a value if the curve in the figure follows noise
(longer) or cuts through changes that the windows' points show (shorter).  A
few hundred frames need about ten localizations a frame.

### field
*auto* finds a flat field flat.  Choose *flat* to compare, or to get the
plugin's earlier behaviour.  A *cubic* forced on a few hundred localizations
follows noise.

### envelope_bias
*for the map* keeps the sample's relief out of the map and is right for most
data.  *for map and fringe* also corrects the envelope before the fringe is
chosen: try it when the bias in the *field* figure is large and smooth, and
compare the expected wrong fringes.  *off* is faster.

### refine_period
Leave it off when the model's beads were taken with the dye's filter in a
sample of the immersion's index.  Turn it on to check that the period fits
the data: the result line gives both periods.

### z_scale
With an oil objective imaging into water, the stage's z and the sample's
differ by about 0.7-0.8.  The silicone objectives and index-matched buffer
of the Ries-lab 4Pi need 1.

## Output

- `z_nm`, `z_err_nm`: z from the phase, on the most probable fringe.
- `fringe_probability`: the probability that the fringe is the right one.
  Filter it in the Render tab, at 0.9 or 0.99, to remove likely ghosts.
- `z_env_nm`, `z_env_err_nm`: the envelope's z, as the fit gave it.
- `phase_corrected_rad`: the phase with the cavity's taken off, between
  $-\pi$ and $\pi$.
- `fringe`: the number of the fringe, counted upwards from the one through
  z = 0.  `z_nm` is (`phase_corrected_rad` / $k$ + `fringe` times the period)
  times *z scale*.  This holds for the plugin's own output: a drift correction
  or merging blinks changes `z_nm` and not these, and then `z_nm` is the one
  to use.
- `cavity_phase_rad`: what was taken off, at the localization's frame and
  place: `phase_rad` - `cavity_phase_rad` is the corrected phase.

The main figure has four panels.

- **Top left: the stripes** of step 2, with the fringe
  boundaries dashed.  Clean, separate stripes, well inside their dashed
  lines, mean a good result.  Stripes smeared sideways, reaching the dashed
  lines, mean an envelope z too poor to choose between fringes: the
  localizations beyond a dashed line are put on the next fringe.  A faint
  copy of a stripe beside it is ghosts.  Stripes that bend away from the
  red line mean a wrong period: try *refine period*.  A dense spot is a
  fiducial bead or another bright object that stays in place.
- **Top right: the risk along z** (the figure of step 4).  It should be low
  over the z range of the sample.  Where it is high, filter on
  `fringe_probability` or expect ghosts there.  A risk high everywhere means
  an envelope z worse than the model promises; the result line's scatter
  factor says by how much.
- **Bottom left: the cavity's phase** over time.  The red curve should run
  through the blue points, which are means over windows, within their error
  bars.
- **Bottom right: z by fringe**, on a log scale (the figure after step 3).
  For a structure thinner than a period, such as a layer of filaments or
  a cell's base, the ghosts are copies of its peak one period away, in the
  neighbouring fringes' colours; their height against the main peak is the
  share of wrong fringes.  Where the sample fills z continuously, as a
  whole nucleus does, the fringes are only bands side by side and the
  ghosts hide in them: read the risk panel instead.  The fringes are
  counted from the one through z = 0, and their edges move with the
  cavity's phase, so one structure can be split between two colours: a
  colour is a fringe, not a structure.

The figure *field* shows the cavity's phase over the field (third figure
above).  The map should look like the tiles with their noise taken away.  A
pattern in the tiles that the map misses is finer than a cubic, or is the
structure's.  On three real movies the map spanned 0.9 to 2.4 rad.  On the
right is the envelope's bias: a curve of tens of nm says that the PSF model
does not quite describe the spots.

The figure *channels* is the channels' split against the phase
(last figure above).  Good: four sinusoids, the model's lines through the
dots.  A channel whose dots are shifted along the phase from its line has
a phase offset the model does not; dots that swing more or less than the
line are a modulation the model has wrong; a channel above or below its
line all along gets a share of the light the model does not give it.  Any
of these biases the phase, and with it z.

The result line gives the expected fraction of wrong fringes, the mean of
1 - `fringe_probability`, and for each file the time scale and the map.  It also gives how much more the envelope's z
scattered than its error said.  A factor well above 1.5 means the model
does not describe the data well.

## References

- Huang F, Sirinakis G, Allgeyer ES, et al. (2016). Ultra-high resolution
  3D imaging of whole cells. *Cell* 166:1028-1040.
  [doi:10.1016/j.cell.2016.06.016](https://doi.org/10.1016/j.cell.2016.06.016).
  The phase unwrapped by the astigmatic z.
- Li Y, Buglakova E, Zhang Y, et al. (2020). Accurate 4Pi single-molecule
  localization using an experimental PSF model. *Opt Lett* 45:3765-3768.
  [doi:10.1364/OL.397754](https://doi.org/10.1364/OL.397754).  The IAB
  model, whose fit gives the phase and the envelope's z separately.
- Liu S, Huang F (2020). Enhanced 4Pi single-molecule localization
  microscopy with coherent pupil based localization. *Commun Biol* 3:220.
  [doi:10.1038/s42003-020-0908-2](https://doi.org/10.1038/s42003-020-0908-2).
  The cavity's drift and the ghosts it causes.
- Bates M, Keller-Findeisen J, Przybylski A, et al. (2022). Optimal
  precision and accuracy in 4Pi-STORM using dynamic spline PSF models.
  *Nat Methods* 19:603-612.
  [doi:10.1038/s41592-022-01465-8](https://doi.org/10.1038/s41592-022-01465-8).
  Following the cavity's phase in time windows; here it is a smooth curve,
  and differs over the field.
