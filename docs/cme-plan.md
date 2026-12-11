# Lifetimes of clathrin-coated structures: plan (2026-12-11)

Every endocytic event in a TIRF movie of a clathrin label: when it starts and ends, its intensity in every frame
(with the frames before and after it, where it is not detected), whether it is a pit that matured or one that
aborted, and the statistics biologists report -- the lifetime distribution, the initiation density, the cohort
averages.  Built like the kinesin workflow (`docs/track-fit-plan.md`): a fitter that hands back tracks as
localizations and a region table, an analysis plugin after it, ROIs per event, a row per movie pooled over a
batch.  One colour first; the second (dynamin, AP2) after it, as the kinesin's second colour came (Jonas).

## What exists, and what we may take

**cmeAnalysis** (Aguet et al. 2013, Dev Cell 26:279, doi:10.1016/j.devcel.2013.06.019; github DanuserLab/cmeAnalysis)
is the reference, and **DASC** (Wang et al. 2020, eLife 9:e53686, doi:10.7554/eLife.53686) lives in the same
repository.  Both are **GPL-3** in every file, and so are u-track, TrackMate, the Drubin lab's notebooks (Jin,
Shirazinejad et al. 2022) and the Python ports.  So SMAPpy (BSD-3) **re-implements the methods from the papers**
and cites them; no code is ported (Jonas, 2026-12-11).  Where the published text and the code differ (the CCP
threshold: the 95th percentile in the paper, the 99th in the code), we choose, say so in the docstring and the
page, and make it a setting.  The only BSD-3 relative is Shape2Fate (Harmanec et al., bioRxiv 2026; TIRF-SIM, deep
learning), whose annotated tracks (Zenodo 10.5281/zenodo.17484958, CC BY 4.0, 87.6 GB) are the one public
ground truth of CCP tracks we found.

cmeAnalysis, in brief (what we re-implement, and where we depart):

1. *Detection*: a Gaussian of fixed width fitted (x, y, amplitude, background); a spot is kept if its amplitude
   is significant against the residual noise (a one-sided t-test, alpha 0.05), so that dim, early pits are kept.
2. *Tracking*: u-track, Brownian motion only, gaps of up to 2 frames, merges and splits.
3. *Buffer frames and gaps*: 5 frames before and after each track, and its gaps, measured by a fit at the
   track's first / last / interpolated position, the same significance test per frame.
4. *Categories*: single or compound (merged/split) x complete / invalid gaps / cut by the movie's start or end /
   present throughout.  A complete track must begin and end with at least two non-significant buffer frames.
   *Visitors* (bright from the first frames, short: endosomal coats passing through TIRF) and *hotspots* (two
   events at one place, split at a gap) are taken out.
5. *CCP vs. abortive* (subthreshold "clathrin-coated structures"): a threshold on each track's maximum
   intensity, learnt from the maxima of its first few frames over all tracks (the mode of their distribution,
   a Gaussian fitted to its left side, a high percentile of it); from the control for the other conditions.
6. *Cells normalised* by scaling each cell's distribution of maximum intensities onto a reference cell's.
7. *Outputs*: the lifetime distribution, each track weighted by N/(N - L + 1) for the finite movie; initiation
   density per um^2 per minute over a cell mask; cohorts -- the traces of a lifetime bin, with their buffers,
   stretched to one length and averaged.
8. *Second channel* ("slave"): fitted at the clathrin positions, significant or not by a binomial test against
   the chance of a random detection.

**DASC** needs no threshold: from all traces it estimates, per intensity and track age, how much likelier the
intensity is to fall than to rise ("disassembly risk"), reduces every trace to three features and clusters them
(k-medoids, k = 3).  It needs 1 s frames and very many traces (~2 x 10^5 per condition) -- a later option.
**Loerke et al. 2009** (PLoS Biol, doi:10.1371/journal.pbio.1000057) fit the lifetime distribution as a mixture of
short-lived (abortive) and Rayleigh-like (productive) populations: cheap, and worth offering beside the threshold.
Dynamin as the scission marker (Hong 2015, Jin 2022), the pH-switching scission assay (Taylor 2011) and auxilin
as the uncoating marker (He 2020) need a second channel or a different experiment: later.

## Test data

* **Jonas's movies** (`Vienna/Data/smappy test/CME`, iCloud): CLC-Halo (JF552 + JF639b), one channel recorded,
  TIRF, 200 x 200 px of 127 nm, 50 ms every 2 s; 151 frames (638 nm at 100 %) and 301 frames (638 nm at 10 %,
  1 h later).  Bright: spots thousands of counts above a background of ~300 (offset ~150).
* **DASC's raw data** (NIH figshare, doi:10.35092/yhjc.12198225, CC BY 4.0; 469 movies, 223 GB, `.tif.bz2`):
  eGFP-CLCa in RPE cells, 1 s frames, 7.5 min.  Downloaded to `~/.cache/smappy_cme/dasc`: two siControl movies
  (`EAP_KD`) and one control cell of the two-colour set (`CLC_AP2_dual`, clc and ap2), with the readme and
  metadata.  The test sets of the cmeAnalysis README and manual are gone (BioHPC 401, lccb.hms.harvard.edu dead).
* **Our own simulation** -- there is no public simulated CME movie with known lifetimes, and the tests and the
  page need one.  See below.

## What the movies showed (scratch analyses, 2026-12-11)

**A plain detect-and-link is not enough.**  Spots found by a difference of Gaussians at 5 sigma and linked by
`tracking.link.link_tracks` (global, gaps up to 2 frames): 60-66 % of the complete tracks are 1-2 frames, and the
traces start and end at full height instead of rising from and falling back to the background.  This is what
cmeAnalysis's significance test, buffer frames, gap closing and merge/split handling are for.

**The brightness of each structure rises, their number does not.**  Over the first movie (5 min, 638 nm at 100 %)
the spots' count is flat (end/start 0.99) while the median spot intensity doubles (1.96), and the 40 structures
present throughout grow 2.4-fold; the diffuse background in the cell rises 1.24-fold, outside it 1.13.  In the
second movie (10 min, 638 nm at 10 %) the persistent structures grow 1.27-fold, the count again flat.  So it is
a gain on the structures that grows with the light dose, not more events and not mainly background.  A
candidate, if the JF552 channel was recorded: the JF639b acceptor bleaching under 638 nm and the JF552 donor
dequenching (FRET in the dense lattice).  To check with Jonas: which channel was recorded.  For the analysis it
means: intensities are corrected by a per-frame gain on the *amplitudes*, measured from the structures present
throughout (the median of their intensity relative to their own mean, smoothed in time) -- not by scaling the
frames, since the background rises differently; and the gain curve is shown, so a user sees it.

**Close structures are common enough to matter.**  With a 3-sigma detection on every 10th frame, 12-15 % of the
spots have a neighbour within 600 nm (where 9 x 9 px fit windows overlap and a single-emitter fit takes some of
the neighbour's light), median nearest-neighbour distance 916 nm.  The spots' fitted width (bright half) is
1.3-1.4 px median (~170 nm; wider than the PSF alone), and 7-16 % are wider than 1.5 times that: unresolved pairs,
or larger structures (plaques).

**2 s frames** are fine for productive pits (20-120 s, 10-60 frames); events of 2-6 s are 1-3 frames.  1 s frames
later if the short class matters (and for DASC).

## Design

### `Localize/CME events` -- the fitter

A `_FitPlugin` with the standard parts by name (camera, detection, output, *after the fit*) and its own, like
*Fit moving spots*; its engine holds the whole movie (`push` buffers, `end` works), because steps 3-5 need every
frame.  *Fit moving spots* itself is the wrong tool: it subtracts the static layer, and pits are the static layer.

1. **Detect and fit** every frame: the Gaussian fitter's engine with the width **fixed** (from the microscope's
   PSF, or measured from the bright isolated spots of the movie, cmeAnalysis's "from data"), and a significance
   per spot: a likelihood-ratio test of amplitude 0 against the fit (`p_spot`), in place of cmeAnalysis's t-test
   -- it is the MLE's own and holds at low counts.  *New in C++*: a Gaussian model with fixed width
   (`csrc/models.hpp` has `GaussFree` and `GaussXY` only).
2. **Link**: `tracking.link.link_tracks` (global), then a gap-closing step over the tracklets' ends and starts
   with merges and splits, as u-track does -- a cost of distance (Brownian, growing with the gap) and intensity,
   one assignment (`tracking/stitch.py` is the pattern).  A merge or split makes a compound track, kept with
   its parts, not linked through.
3. **Positions per track**: CCPs barely move, so each track's position in a frame is a smoothed one (a running
   median over a few frames); in its gaps interpolated, in its buffer frames its first / last.
4. **Intensity in every frame -- the joint fit.**  For each frame, all positions of that frame (detected, gap and
   buffer, of all tracks) are measured together: positions whose windows overlap are one group, and the group's
   amplitudes and one background (a plane, optionally) are fitted jointly with the positions and width fixed -- a
   linear problem, solved per group (Poisson-weighted least squares, or the MLE by a few Newton steps), so each
   structure's intensity is its own and not its neighbour's.  A small refinement of the positions (a joint fit
   with x, y free, bounded) only where the residual asks for it.  This is Jonas's "position fit in a small ROI,
   then a multi-kernel fit where needed", and time helps: two pits closer than resolved in one frame usually
   appear at different times, so the track knows there are two.
5. **Unresolved pairs and extended structures**: a spot wider than the PSF is tested, one Gaussian against two
   (a likelihood ratio, or BIC) in its window; a pair splits the track where the second appears.  A structure
   that stays wider (a plaque) is fitted with a free width and flagged `extended`; it is a category of its own,
   not a pit.  (Phase 2: first measure how often it matters, on the simulation and the movies.)
6. **Gain correction** over time from the persistent structures, as above; the curve kept in the table's
   metadata and drawn, the raw amplitude kept beside the corrected one.

**Out**: the localization table -- one row per track and frame, detected or not: `track_id`, `frame`, `x_nm`,
`y_nm`, `photons` (the joint fit's, gain-corrected), `photons_raw`, `bg`, `p_spot`, `measured` (detected / gap /
buffer before / buffer after), `significant` -- so the intensity profile of an event is its rows, and *Track view*
(the kymograph from the raw movie) and *Trace inspector* work on it unchanged; and a region table of `track_id`
(`region_runs.column_table`, `Result.id_regions`): start, end, lifetime, maximum intensity (and over the first
frames), category, visitor, hotspot, compound, extended.

### `Analysis/Tracking/CME analysis` -- after it

Like *Classify tracks*: reads the fitter's table and record, works on the region table.

* **Categories** as above (complete, invalid gaps, cut, persistent; compound), visitors, hotspots.
* **CCP vs. abortive**: the threshold on maximum intensity, learnt from the first-frames maxima of this movie or
  typed / taken from a control's result; and, beside it, the lifetime mixture fit (Loerke 2009).
* **Lifetime distribution** of the complete tracks, weighted by N/(N - L + 1), per class; percentiles.
* **Initiation density** per um^2 and minute over the cell mask (`track_summary.cell_mask` on the time median),
  for all tracks and per class; density of persistent structures per um^2.
* **Cohorts**: traces with their buffers, per lifetime bin (default 10-20, 20-40, 40-60, 60-80, 80-100,
  100-120 s), stretched to the bin's mean length and averaged, with the band of non-significance; aligned at the
  start or the end.
* **ROIs per event** through *Segment regions*' *from an id column* (its id alone), so the ROI manager browses
  them; the region table's values for *Filter regions*.
* **A row per movie** (`Result.data`), pooled over a batch as `track_summary.pool_batch` does, with the cells'
  normalisation (each cell's maximum-intensity distribution scaled onto a reference, Aguet 2013).
* A **chain** of the two.

### Simulation (`smappy.simulate`)

A component kind for clathrin structures in a cell, drawn into camera frames: initiations at random places and
times (a rate per um^2 per min); each event abortive (short, dim: exponential lifetimes) or productive (growth to
a plateau, then a drop at scission: Rayleigh-like lifetimes), intensity per frame with noise and photon
statistics; persistent plaques (extended, the whole movie); visitors (bright, moving through); a gain rising
with time; a cytosolic background.  It gives the known lifetimes and traces the tests and the page compare
against, and the density can be turned up until neighbours overlap -- the joint fit's test.

## Phases

1. **Simulation and the fitter's core**: fixed-width Gaussian in C++, `p_spot`, linking with gap closing,
   buffer and gap measurement with the joint fit, gain correction; tested on the simulation (lifetimes and
   traces back), looked at on Jonas's movies and the DASC movies.
2. **CME analysis**: categories, threshold, mixture fit, lifetimes, initiation density, cohorts, ROIs, pooling;
   the chain; the pages.
3. **Close structures beyond the joint fit**: one-against-two tests, extended structures, measured first.
4. **Second colour**: the second channel measured at the first's positions (as *Overlay channels* / the kinesin
   pairing), significant or not; dynamin-aligned cohorts.
5. **Options**: DASC (with 1 s data), 1 s frames.

## Open

* Which channel the two movies recorded (JF552 or JF639b), and so what the rising gain is.
* The PSF width: the movie's spots are ~1.35 px (170 nm), wider than an NA 1.49 PSF; fixed from the bright
  isolated spots, or from the microscope?
