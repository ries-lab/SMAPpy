---
version: "2"
covers: [smappy.plugins.cme_analysis.CMEAnalysis.run, smappy.plugins.cme_analysis.analyse, smappy.plugins.cme_analysis.summary, smappy.plugins.cme_analysis.pooled, smappy.plugins.cme_analysis.pool_batch, smappy.plugins.cme_analysis.draw_lifetimes, smappy.plugins.cme_analysis.draw_cohorts, smappy.cme.categories, smappy.cme.visitors, smappy.cme.ccp_threshold, smappy.cme.lifetime_weights, smappy.cme.lifetime_mixture, smappy.cme.cohorts]
---

## What it does

After [CME events](plugin:Localize/CME events) has found every
clathrin structure of a [TIRF](plugin:Panels/Glossary) movie as a track,
*CME analysis* says what each is and sums them up the way endocytosis is
reported:

* each track's **category**: *valid* -- seen whole and alone -- or why not
  (cut by the movie's start or end, present throughout, not at background
  before or after, too many gaps, compound, too short);
* each valid track's **class**: a [clathrin-coated pit](plugin:Panels/Glossary)
  (CCP), an [abortive structure](plugin:Panels/Glossary), or a *visitor*
  (a coat that comes into the field already bright and leaves);
* the [lifetime](plugin:Panels/Glossary) distributions of pits and
  abortive structures, corrected for the movie's length;
* the **initiation density**: new structures per µm² of cell per minute;
* the [cohorts](plugin:Panels/Glossary): the intensity traces of the
  pits and abortive structures in each lifetime range, averaged.

The categories, the threshold between pits and abortive structures, the
visitors, the length correction and the cohorts are cmeAnalysis' (Aguet et
al. 2013,
[doi:10.1016/j.devcel.2013.06.019](https://doi.org/10.1016/j.devcel.2013.06.019)),
re-implemented from the paper.  It reads the table *CME events* writes, and
everything is computed again from it, so a saved fit is analysed as a fresh
one is.

## How it works

```figure-setup
from smappy import cme
from smappy.simulate.cme import simulate_cme, camera_of
from smappy.camera import to_photons
from smappy.locs import Localizations
from smappy.plugins.cme_analysis import analyse, CMEAnalysisSettings, draw_lifetimes, draw_cohorts
sim = simulate_cme(n_frames=150, shape=(110, 110), seed=4)
tr = sim["truth"]
cam = camera_of(sim["settings"])
f, e = np.nonzero(tr["traces"].T > 150)
rng = np.random.default_rng(0)
x = tr["x_px"][e] + rng.normal(0, 0.1, len(e))
y = tr["y_px"][e] + rng.normal(0, 0.1, len(e))
m = cme.measure(to_photons(sim["counts"], cam), f, x, y, cme.CMEOptions(), 127.0, 2.0,
                readvar=cam.readout_variance)
r = m["rows"]
table = Localizations({"track_id": r["track"], "frame": r["frame"], "x_nm": r["x"] * 127.0,
                       "y_nm": r["y"] * 127.0, "measured": r["measured"], "p_spot": r["p_spot"],
                       "photons": r["photons"], "overlap": r["overlap"]}, {})
record = {"n_frames": 150, "first_frame": 0, "buffer_frames": 5, "alpha": 0.05,
          "pixel_nm": 127.0, "sigma_px": m["sigma"], "cell_area_um2": 110 * 110 * 0.127 ** 2}
out = analyse(table, CMEAnalysisSettings(), record, 2.0)
```

**1. Categories.**  A track that starts or ends within *frames
around* of the movie's start or end is *cut*; one there from start to end
is *persistent*.  Of the rest, a track whose frames before or after are not
at background (no two consecutive frames without a significant spot, a
frame brighter than the track's maximum, or a spot shared with another
track) is *not at background*; one that starts or ends beside another track
is *compound* (light moving between the two); one undetected in more than half its frames has *gaps*; one
shorter than *shortest* is *short*.  The rest are *valid*: only they have
a lifetime one can trust.

**2. Pits or abortive.**  Every valid track's maximum over its first
seconds (*early maxima over*) is taken.  Most structures that start are
abortive and dim, so these maxima pile up at a mode.  A Gaussian is fitted
to the left side of that pile, below the mode, where pits are rare, and the
*percentile* of it is the threshold.  A valid track whose maximum over its
whole life reaches the threshold is a pit, else abortive.  A typed
*threshold* takes its place, so conditions can be compared at a control's.

**3. Visitors.**  A valid track shorter than *visitors shorter than* whose
first three frames are brighter than the 95th percentile of the long-lived
tracks' first frames came in bright: a coat passing through, not a pit
forming.

```figure The lifetimes of a simulation's valid tracks, weighted for the movie's length, split by the threshold (left), and the early maxima with the threshold (right).  The abortive structures, simulated with a mean of 8 s, pile up at short lifetimes; the pits, simulated with a mode of 35 s, spread out.
draw_lifetimes(fig, out)
fig.set_size_inches(7.5, 2.8)
fig.tight_layout()
```

**4. Lifetimes.**  A movie of $N$ frames holds a long track complete less
often than a short one, so each valid track is weighted by
$(N - 2b) / (N - 2b - L + 1)$, its lifetime $L$ frames, $b$ the frames
before and after.  The text gives each class's weighted median.
*fit the lifetimes* fits the pits' and abortive structures' lifetimes as a
short-lived exponential population and a productive Weibull one.

**5. Cohorts.**  The pits and abortive structures are binned by lifetime
(*cohorts*).  Each trace is stretched to its bin's mean lifetime, with its
frames before and after kept, and the traces of a bin averaged.  A pit's
cohort rises, holds and drops sharply as the vesicle leaves; an abortive
one stays dim.

```figure The cohorts of the same simulation: pits (left) grow to a plateau, longer-lived ones brighter; abortive structures (right) stay dim.  The shading is the standard error of the mean.
draw_cohorts(fig, out)
fig.set_size_inches(7.5, 2.8)
fig.tight_layout()
```

**6. Densities.**  The tracks that start where a complete track can start
(not in the first or last *frames around*), per µm² of cell --
the area where *CME events* found structures -- and per
minute of that window.  Persistent structures are counted per µm².

## In detail

**The threshold.**  The mode is the peak of a kernel density estimate of
the logarithm of the early maxima, since they are skewed.  The spread is
$\sigma = \sqrt{\mathrm{mean}((v - v_0)^2)}$ over the maxima $v$ below the
mode $v_0$, and the threshold is $v_0 + z_p \sigma$, with $z_p$ the
standard normal's quantile at *percentile*.  cmeAnalysis' paper uses the
95th percentile, its code the 99th.

**The lifetime mixture.**  Weighted maximum likelihood of
$a \, \mathrm{Exp}(m) + (1 - a) \, \mathrm{Weibull}(\lambda, k)$, each
truncated to the lifetimes a movie can measure, from *shortest* frames to
$N - 2b$; the Weibull's mode is kept above the exponential's mean.  Loerke
et al. (2009) fitted a Rayleigh (a Weibull with $k = 2$) to the productive
pits, beside two short-lived populations.  On a real movie the pits'
lifetimes were not peaked but a long decaying tail, which a Rayleigh
cannot hold, and the fit came back with $k$ near 1.  It is off by default:
the threshold classifies.

**Departures from cmeAnalysis.**  The categories are cmeAnalysis' with its
compound categories made one.  The intensities are not normalised between
cells before pooling (cmeAnalysis' scaling of each cell's maxima
distribution); a batch's pooled numbers are each movie's medians and every
movie's lifetimes together.  DASC (Wang et al. 2020), which tells pits
from abortive structures by their intensity's course rather than its
maximum, needs frames every second and is not implemented.

## Parameters

### classes.threshold_photons
To compare conditions, use one threshold for all: the control's *auto*
value, read from its text.

### valid.max_gap_share
A gap is a frame in which the peak finder missed the track; its intensity
is still measured.  Lower it for cleaner tracks, at the cost of dim pits.

## Output

`cme_class` on every row of the localizations (-1 none, 0 not valid, 1 pit,
2 abortive, 3 visitor), `cme_category` (0 valid to 6 short) and `structure`
(1 CCP, 2 abortive, 3 visitor, 4 plaque -- a persistent track, there from the
movie's start to its end, a flat clathrin lattice rather than a pit; 0 none),
the names in the table's metadata, and the tracks as a region table of
`track_id` (*CME analysis*), with each track's values: `lifetime_s`,
`photons_max`, `category`, `class`, `ccp`, `abortive`, `visitor`, `plaque`,
`lifetime_weight` and more.
[Segment regions](plugin:Analysis/Regions/Segment regions)' *from an id
column* with *keep* `ccp or abortive or visitor or plaque` and *keyword from* `structure` makes an
ROI of each, with its kind as a keyword.

The text gives the counts per category and class, the threshold, each
class's weighted median lifetime and median maximum, and the densities.
The figures: the lifetimes and the early maxima with the threshold; the
cohorts; the categories and each valid track's maximum against its
lifetime.  A run's numbers are one row of a batch's results (kind *cme
summary*).

A good movie has a clear mode in the early maxima, pits' cohorts that rise
to a plateau and end sharply, and most new tracks valid.  Few valid tracks
mean long-lived structures, a crowded cell or a frame rate too low.

## References

* Aguet F, Antonescu CN, Mettlen M, Schmid SL, Danuser G (2013).  Advances
  in analysis of low signal-to-noise images link dynamin and AP2 to the
  functions of an endocytic checkpoint.  *Dev Cell* 26:279–291.
  [doi:10.1016/j.devcel.2013.06.019](https://doi.org/10.1016/j.devcel.2013.06.019)
* Loerke D, Mettlen M, Yarar D, Jaqaman K, Jaqaman H, Danuser G, Schmid SL
  (2009).  Cargo and dynamin regulate clathrin-coated pit maturation.
  *PLoS Biol* 7:e57.
  [doi:10.1371/journal.pbio.1000057](https://doi.org/10.1371/journal.pbio.1000057)
  -- the lifetime populations.
* Wang X, Chen Z, Mettlen M, Noh J, Schmid SL, Danuser G (2020).  DASC, a
  sensitive classifier for measuring discrete early stages in
  clathrin-mediated endocytosis.  *eLife* 9:e53686.
  [doi:10.7554/eLife.53686](https://doi.org/10.7554/eLife.53686)
