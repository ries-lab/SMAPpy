---
version: "8"
covers: [smappy.metadata.table_frame_time, smappy.plugins.statistics.statistics, smappy.plugins.statistics.statistics_values, smappy.plugins.statistics.precision_model, smappy.plugins.statistics.photon_decay, smappy.plugins.statistics.ontime_decay, smappy.plugins.statistics.frame_decay, smappy.plugins.statistics.frame_counts, smappy.plugins.statistics.shared_highs, smappy.plugins.statistics.draw_layers]
---

## What it does

Three histograms that say whether a dataset behaves as SMLM data should, and
how good it is:

* **photons** per localization -- how bright the fluorophores are;
* **[localization precision](plugin:Panels/Glossary)** (also called the
  CRLB or localization uncertainty) -- how well each position is known,
  laterally and, for 3D data, in z;
* **on-time** -- for how many consecutive frames a fluorophore stays on.

A second tab, **per frame**, shows how many localizations each frame holds
over the acquisition, which shows how bleaching thins the data out.

Each has the law it is expected to follow fitted over it, so a glance says
whether the data look normal, and the fitted numbers are what to compare
between samples, dyes, buffers or days: the mean photon count $N_0$, the
typical precision $\sigma_c$ and the mean on-time $\tau$.

It describes the localizations of the [layer](plugin:Panels/Glossary) as
they are shown -- after its [filter](plugin:Panels/Glossary) (also called
bounds: the lowest and highest values of attributes a localization must lie
between) and inside the drawn [ROI](plugin:Panels/Glossary) (region of
interest) -- unless *localizations* is set to *all*.

With more than one visible layer -- a layer per channel, say -- each is
described as it shows it, and they are drawn together: a step line per
layer in the layer's colour, its fitted law over it as a heavier line in the same colour and
its fitted number ($N_0$, $\sigma_c$, $\tau$) in the legend.  The text
reports every layer's numbers, layer by layer, and keeps them: the first
layer's under their names (`photons_n0`), the others' ending `_L2`, `_L3`
(`photons_n0_L2`).  The same holds in a region of the ROI manager: each
visible layer's rows of it are described.  A hidden layer is left out.
With *all* the whole table is described once.

The same plugin measures every ROI of the
[ROI manager](plugin:Panels/ROI manager), once per ROI: as one of its
per-region steps, or as a step of a [chain](plugin:Panels/Glossary)
(plugins run one after another as one) set to *run on* each ROI.  Each ROI then
gets a row of numbers (see *Output*), and an ROI with nothing in it gets a
count of zero rather than an error.  The precision model is fitted there as
on the view; its fit is most of what an ROI costs, and a block that will take
more than a minute says how long before it starts, when *precision fit* set
to *none* is the way to make it quicker.

```figure-setup
from smappy.simulate import simulate
from smappy.group import GroupSettings, group
from smappy.plugins.statistics import (statistics, draw_all, precision_density,
                                       MODE_OVER_SIGMA_C, RISE_OVER_SIGMA_C)
locs = simulate(n_frames=10000, seed=2)
# the simulation keeps spots down to 10 photons; a filter at 200, as one would
# set on real data, stands in for a fitter's detection threshold
locs = locs[np.asarray(locs["photons"]) > 200]
grouped, _ = group(locs, GroupSettings(dx=50.0, dt=1))
```

```figure What the plugin shows, here for a simulated dataset filtered at 200 photons: photons, lateral and axial precision, and on-time.  Grey: the histogram.  Red: the fitted law.  Blue and green: the maximum and the rising edge of the precision, solid as read off the histogram, dashed where the fitted model puts them.
found = statistics(locs, on_time=grouped["n_in_group"])
fig.set_size_inches(5.5, 2.1 * len(found))
draw_all(fig, found)
fig.subplots_adjust(hspace=0.85)
```

## How it works

### Photons

A fluorophore that is switched on emits until it switches off or bleaches.
If it does so at a constant rate, the number of photons $N$ collected in one
localization is *exponentially* distributed,

$$p(N) = \frac{1}{N_0}\, e^{-N/N_0} ,$$

and the single number $N_0$ -- the mean photon count -- describes it.  A
larger $N_0$ means brighter localizations and better precision.

The histogram is exponential only above its maximum.  Below it the detection
threshold has removed the dim localizations, so the fit starts at the
maximum (or at *photons from*, if that is set).  The fit is maximum
likelihood on the localizations above the start, which for an exponential is
simply

$$\hat{N}_0 = \overline{N} - N_{\mathrm{start}} ,$$

the mean of what is left above the start, minus the start.  It does not
depend on the bins of the histogram.

### Localization precision

The precision of a fit is set by the photons: to a good approximation

$$\sigma = \frac{S}{\sqrt{N}} ,$$

with $S$ a constant of the PSF, the pixel size and the background.  If $N$ is
exponential, $\sigma$ has a distribution of its own, which follows in two
lines: $\sigma \leq s$ exactly when $N \geq S^2/s^2$, so

$$P(\sigma \leq s) = e^{-a/s^2}, \qquad p(\sigma) = \frac{2a}{\sigma^3}\, e^{-a/\sigma^2}, \qquad a = \sigma_c^2 = \frac{S^2}{N_0} .$$

One parameter again, and it has a meaning: $\sigma_c$ is the precision at the
mean photon count $N_0$.  The curve rises steeply from zero, peaks, and has a
long tail of poorly localized, dim molecules:

```figure The distribution of the precision that exponential photons imply, for $\sigma_c$ = 10 nm, with its two landmarks.  The rising edge is where the curve first reaches half its maximum.
sc = 10.0
s = np.linspace(0.01, 40, 800)
p = precision_density(s, sc ** 2)
fig.set_size_inches(5.5, 2.4)
ax = fig.subplots()
ax.plot(s, p, color="#d62728")
ax.axvline(sc * MODE_OVER_SIGMA_C, color="#1f77b4", ls="--", label=f"maximum, {MODE_OVER_SIGMA_C:.3f} $\\sigma_c$")
ax.axvline(sc * RISE_OVER_SIGMA_C, color="#2ca02c", ls="--", label=f"rising edge, {RISE_OVER_SIGMA_C:.3f} $\\sigma_c$")
ax.axvline(sc, color="0.4", ls=":", label="$\\sigma_c$")
ax.axhline(p.max() / 2, color="0.8", lw=0.8)
ax.set_xlabel("localization precision (nm)")
ax.set_ylabel("p($\\sigma$)")
ax.set_yticks([])
ax.legend(frameon=False, fontsize=8)
```

Two positions on the curve follow in closed form, and both can be read off
a histogram by eye:

* the **maximum**, at $\sigma_{\max} = \sqrt{2a/3} = 0.816\,\sigma_c$;
* the **rising edge**, where the curve first reaches half its maximum, at
  $\sigma_{\mathrm{rise}} = 0.539\,\sigma_c$.

The rising edge is the precision of the *best* localizations, the ones that
decide the finest detail an image can show.

The plugin reports both twice: fitted (the model's landmarks, dashed) and
read off the histogram itself (solid).  They agree when the photons really
are exponential, and part company when they are not -- when the fitter
returned a population of failed fits, say, or when the sample mixes two dyes.
That comparison is the point of printing them side by side.

The precision is fitted to its **histogram** by least squares, not by
maximum likelihood on the localizations, because it is robust that way: a
fitter always returns a few rows with an absurdly small precision, a fraction
of a nanometre, which are failed fits and not good localizations.  The
likelihood weighs each localization by $1/\sigma^2$, so a few per cent of those
rows carry the answer and pull $\sigma_c$ down by an order of magnitude.
Binned, they are a few counts in the first bins and move nothing.  *Precision
fit* switches to the likelihood for anyone who wants it, or to *none*: the
histogram, its median and its landmarks without the model.

The z precision, when the table has one, is described the same way.

### On-time

How many consecutive frames a fluorophore stays on before it blinks off, one
number per blink, from merging the localizations of a blink.  If it
switches off with the same probability in every frame, the on-time $t$ (in
frames) is *geometric*,

$$P(t) = (1-q)\, q^{\,t-1} ,$$

which is a straight line on the logarithmic axis the plugin draws it on.  The
maximum likelihood estimate is the mean, $\overline{t} = 1/(1-q)$, and the
plugin reports the equivalent exponential lifetime

$$\tau = -\frac{1}{\ln q}$$

in frames, and in milliseconds with the file's
[frame time](plugin:Panels/Glossary) -- the time from one frame to the next,
which the file records, or else its exposure -- or the *frame time* set
here.  $\tau$ is what the
curve decays with, which makes it comparable to a switching or bleaching time
measured some other way.

The on-time needs the blinks merged: tick *merge blinks* on the layer once
-- [merge blinks](plugin:Panels/Glossary), also called grouping or linking,
combines the localizations in consecutive frames that come from one blinking
event into one -- and the plugin reads the result.  It does not merge by
itself, because merging can take minutes on a large dataset; it says so
instead.

### Per frame

The localizations are counted in each frame, in about 200 windows of whole
frames over the acquisition, and drawn as a rate: localizations per frame.
Each visible layer is a line of its own, as the layer shows it (a layer
that merges blinks counts blinks).

If the dye bleaches at a constant rate, the count falls as
$e^{-t/T}$, with $t$ the frame and $T$ the **decay time**, dashed over each
line.  The plugin reports $T$ in frames, and in seconds with the frame
time.  A count that does not fall (constant activation, or an activation
laser turned up) has no decay time, and the plugin says so.  Two numbers
need no model and are reported either way: the frame by which half of the
localizations are in, and the mean count per frame in the first and in the
last tenth of the acquisition.

```figure The per frame tab for a simulated acquisition whose dye bleaches: the count per frame (solid) and the fitted decay (dashed).
from smappy.simulate import SimulationSettings
from smappy.plugins.statistics import frame_counts, draw_per_frame
# a fixed activation rate, so the blinks come early and the dye bleaches
fading = SimulationSettings(n_frames=10000, seed=2)
fading.blinking.activation, fading.blinking.blinks, fading.blinking.bleaching = "decay", 3, 0.3
fading = simulate(fading)
fading = fading[np.asarray(fading["photons"]) > 200]
fig.set_size_inches(5.5, 2.6)
draw_per_frame(fig.subplots(), [frame_counts(fading["frame"], frame_time_ms=10.0)])
```

*Time Course* draws the same count against seconds, per file, beside other
quantities.

## In detail

**Which table.**  The one the layer shows.  A layer that merges blinks is
described blink by blink -- the photons of a blink added up, the precision
that of the combined position -- and one that does not, frame by frame.  The on-time is the
exception, because it is a property of a blink: it is counted once per blink
whichever table is shown.  (Counting it per frame would count a three-frame
blink three times and a one-frame blink once, and weigh the histogram towards
long blinks.)

**Several layers** share their bins: each histogram is drawn up to the
largest of the layers' own ends (below), so that one layer's longer tail
does not give it wider bins and higher counts per bin.  The fits do not see
this -- each layer's numbers are those it would have alone -- and the
precision's model is drawn only as far as its fit went.  The maximum and
rising-edge lines are left out of a figure of several layers, four lines
each being more than one panel can carry; they are in the text.  An ROI is
always one table, its own rows.

**The photon histogram** is drawn up to the 99.9th percentile; the fit uses
every localization above the start.

**The precision fit.**  The histogram runs from zero to the 99.5th percentile
of the precision, in *bins* bins, and the model is integrated exactly over
each bin (the density changes too fast near zero to be sampled at the bin
centre).  Its amplitude is solved for directly, so the fit searches one
number, $\sigma_c$: over a wide logarithmic grid first, then by golden section
on the best bracket.  The unbinned likelihood alternative uses that
$y = 1/\sigma^2$ is exponential with mean $1/a$ -- it is $N/S^2$ -- and fits it
as the photons are fitted, truncated where the sample was cut.

**The landmarks read off the histogram.**  The counts are smoothed by a
Gaussian of one bin, the maximum is refined with a parabola through its
neighbours, and the rising edge is the last crossing of half the maximum
before the peak, interpolated between bins.

**Too few.**  Below 20 values a distribution is shown without a fit.

**The decay time** is the maximum likelihood estimate on the localizations'
frames, not a fit to the drawn windows: if the count falls as $e^{-t/T}$, the
frames are a sample of an exponential cut to the acquisition $[f_0, f_1]$, and
$T$ solves

$$\overline{f} = f_0 + T + \frac{(f_0 - f_1)\, e^{-(f_1 - f_0)/T}}{1 - e^{-(f_1 - f_0)/T}} ,$$

the mean of that cut exponential, as for the photons.  A count that falls
by less than about 10 % over the acquisition ($T$ more than ten times
its length) is reported as no decay.  Files opened together share frame
numbers, so their counts are added up frame by frame.  ROIs get no per
frame tab and no number from it.

## Parameters

### bins
Only the precision fit and the pictures depend on it.

### photon_start
Setting it higher than the maximum of the histogram fits only the bright
tail, which is useful when the dim end is distorted by more than the
threshold -- a second, dim population, for example.

### precision_fit
See *How it works*: the histogram fit is robust to the failed fits every
dataset contains; the likelihood is the efficient estimator on clean data.
Either takes about 10 ms whatever the number of localizations -- nothing
next to one run on the view, but 10 s over a thousand ROIs and a quarter of
an hour over a hundred thousand clusters.  With *none* the histogram, its
median and its landmarks are still there; only the model curve and
$\sigma_c$ go.  An ROI of a few dozen localizations has too few for a
meaningful fit anyway.

## Output

* **The figures**: one panel per distribution, as in the figure above
  (several layers: a step line each), and the *per frame* tab.
* **Text**: the numbers, one line per distribution: $N_0$ and the mean and
  median photons; the maximum and rising edge of the precision, from the
  histogram and from the model, its median and $\sigma_c$; $\tau$ and the mean
  on-time; per layer, the decay time, the frame by which half the
  localizations are in, and the count per frame at the start and the end.
  If the on-time could not be shown, the reason.  With several layers, a
  block of these lines per layer.
* **Per ROI**, the row each ROI gets: `n_locs`; `photons_mean`,
  `photons_median` and `photons_n0`; `precision_mean_nm`,
  `precision_median_nm` and `sigma_c_nm` (`sigma_c` NaN when the model was
  not fitted); for 3D data the same for z
  (`z_precision_mean_nm`, `z_precision_median_nm`, `sigma_c_z_nm`); and where the ROI's table carries
  `n_in_group`, `on_time_frames` ($\tau$), `on_time_s` ($\tau$ in
  seconds; NaN without a frame time, or when the ROI's files have different
  ones) and `n_blinks`.  The on-time of an
  ROI comes from its own rows only: the session's merged blinks, which the
  view falls back on, are the whole field's.  Each ROI also keeps its
  histograms and fitted numbers (about 2 kB), so its figure is drawn again
  without measuring again; the curves are recomputed from the numbers.

What to expect: $N_0$ of a few thousand photons for a good organic dye in a
good buffer, fewer for fluorescent proteins; a lateral $\sigma_c$ of about
10 nm or better; an on-time of one to a few frames.  A precision histogram
whose landmarks disagree strongly with the model's is worth a second look at
the fit or the filter.

## Differences from SMAP

Based on SMAP's `Analyze/measure/Locstatistics`
([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)), which shows the
same histograms and reports the same numbers.  What changed:

* **Photons.**  SMAP fits an exponential to the histogram by least squares,
  from 1.2 times the position of its maximum.  Here it is maximum likelihood
  on the localizations from the maximum on, which does not depend on the
  bins.
* **Precision.**  SMAP reads the maximum and the rising edge off the
  histogram and draws a log-normal over it as a guide.  Here the same two
  landmarks are read off the histogram, and the model that exponential
  photons imply is fitted as well, so the two can be compared.
* **On-time.**  SMAP fits an exponential to the histogram of the on-time.
  Here the geometric law is fitted by its mean, and each blink is counted
  once, whichever table the layer shows.

## References

* Mortensen KI, Churchman LS, Spudich JA, Flyvbjerg H. Optimized
  localization analysis for single-molecule tracking and super-resolution
  microscopy. *Nat Methods* 7, 377 (2010).
  [doi:10.1038/nmeth.1447](https://doi.org/10.1038/nmeth.1447) -- the
  precision of a fit and its $1/\sqrt{N}$ scaling.
* Thompson RE, Larson DR, Webb WW. Precise nanometer localization analysis
  for individual fluorescent probes. *Biophys J* 82, 2775 (2002).
  [doi:10.1016/S0006-3495(02)75618-X](https://doi.org/10.1016/S0006-3495%2802%2975618-X)
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
