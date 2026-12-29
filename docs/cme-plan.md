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
Shirazinejad et al. 2022) and the Python ports.  So SMAPpy (BSD-3 then; GPL-3 since, but see `docs/survey/README.md`) **re-implements the methods from the papers**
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
  A third (561 nm at 3 %, 638 nm off, 151 frames) and a fourth, `SNAP_Cell1_2s.tif` (512 x 512 px of 160 nm,
  150 frames every 2 s, background ~2000 counts).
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
second movie (10 min, 638 nm at 10 %) the persistent structures grow 1.27-fold, in the third (638 nm off)
0.99-fold.  So the rise grows with the far-red dose.  FRET is unlikely (the 640 channel's dyes blink); Jonas's
reading: phototoxicity stalls the pits, which keep gathering clathrin -- biology, not an artefact.  So the
brightness curve is always measured and shown, and divided out only on request (*divide it out*, off).

**Close structures are common enough to matter.**  With a 3-sigma detection on every 10th frame, 12-15 % of the
spots have a neighbour within 600 nm (where 9 x 9 px fit windows overlap and a single-emitter fit takes some of
the neighbour's light), median nearest-neighbour distance 916 nm.  The spots' fitted width (bright half) is
1.3-1.4 px median (~170 nm; wider than the PSF alone), and 7-16 % are wider than 1.5 times that: unresolved pairs,
or larger structures (plaques).

**2 s frames** are fine for productive pits (20-120 s, 10-60 frames); events of 2-6 s are 1-3 frames.  1 s frames
later if the short class matters (and for DASC).

## What was built (2026-12-11), and how it did

`Localize/CME events` (`plugins/fit_cme.py`, `smappy/cme.py`), `Analysis/Tracking/CME analysis`
(`plugins/cme_analysis.py`), the chain *CME lifetimes*, the tab set *CME*, `smappy.simulate.cme`, their pages and
`tests/test_cme.py`.  Phases 1 and 2 below, with these departures from the design:

* **No C++ fixed-width model.**  The detection is the standard free-width Gaussian (cutoff 1.0); the fixed width
  enters only the joint fit, which is linear and in numpy (`joint_fit`: per frame, groups of overlapping windows
  solved together, lone windows batched).  The width is the most common per-track median fitted width over the
  brighter half of the tracks (the plaques had pulled a global mode to 2.2 px for 1.3).
* **Significance**: amplitude over its standard error, the error scaled by the reduced chi-square where it
  exceeds one -- against photon noise alone, the lumpy background of a cell made nearly every buffer frame
  significant.  4.4 % at empty places of a simulation at alpha 0.05.
* **No u-track gap closing with merges and splits.**  The standard global linker (memory 2), then, in passes until
  nothing changes: pieces of one structure joined where the light stayed significant between them however long
  the peak finder missed it (`joins`; on the third movie a bright pit was missed for 6 frames and more, again and
  again, each piece "not at background"), or where two tracks sit on one structure at once (`duplicates`), and
  each track extended into the significant frames beside it (`extensions`).  A pass refits only the rows near a
  change (`refit`: 46 s to 18 s on the third movie; the fourth, 512 x 512, had not finished in 10 min without it).
  Merges and splits are a *compound* flag (a track starting or ending within 250 nm of one that goes on).
* **No one-against-two test, no extended-structure fit** (phase 3): rows closer than one sigma are fitted as one
  spot and flagged `overlap`; a track whose fitted width is 1.5 times the PSF's is flagged `extended`.
* **Brightness**: measured from the detection fit's photons of the structures present in 90 % of the frames
  (fixed effects, alternating medians), shown, divided out only on request.
* **Lifetime mixture**: an exponential and a Weibull (Loerke's Rayleigh could not hold the pits' long tail on the
  fourth movie, and the two swapped roles); still a poor description there (shape 1.1), so off by default.
* **No cell normalisation** before pooling; a batch pools each movie's medians and all lifetimes.

**Simulation** (150 frames, 128 x 128, 2 s): valid tracks' lifetimes 0.93 (abortive) and 1.00 (productive) of the
truth; 54 % of complete productive events found as valid tracks (the rest overlap others), 14 % of abortive ones
(most are 1-2 frames at 2 s); brightness end/start 1.44 for 1.49.

**The movies** (`CME events` then `CME analysis`, defaults; 2 s frames, conversion 1 assumed):

| movie | tracks | complete | persistent | valid | pits / abortive | lifetime median pits / abortive | initiations per um^2 min | brightness end/start |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1: 638 nm 100 %, 5 min | 770 | 475 | 56 | 261 | 47 / 209 | 40 s / 14 s | 0.88 | 2.15 |
| 2: 638 nm 10 %, 10 min | 782 | 494 | 86 | 203 | 20 / 164 | 30 s / 14 s | 0.48 | 1.36 |
| 3: 638 nm off, 5 min | 193 | 30 | 110 | 7 | -- | -- | 0.09 | 1.02 |
| 4: SNAP_Cell1, 512 x 512, 5 min | 7997 | 5520 | 139 | 2629 | 818 / 1655 | 44 s / 12 s | 0.69 | 1.23 |
| DASC siControl Cell7, 512 x 512 crop, 1 s, 7.5 min (65 nm assumed) | 9088 | 7491 | 55 | 2776 | 965 / 1167 (644 visitors) | 39 s / 7 s | 2.17 | 0.82 |

The fourth movie is textbook CME: cohorts that rise, plateau and end sharply, ~0.7 initiations per um^2 per min.
The third, though Jonas expected it to be the most normal, has almost no turnover: most structures stay the whole
movie, and its raw frames' spot pattern changes least over 20 s of the four (0.28, against 0.63, 0.40 and 1.17).
Whether that is the cell or the 561 nm at 3 % is for Jonas.  The DASC movie (eGFP-CLCa, 1 s) gives pits of 39 s
and abortive structures of 7 s, as published for RPE cells; its many visitors (644) and compound tracks (2089) say
that at 1 s and this density the compound and visitor tests deserve a second look.  17 min for 451 frames of
512 x 512.

## Against cmeAnalysis on the same movie (2026-12-11)

cmeAnalysis (DanuserLab, run as a reference in MATLAB R2026a, its defaults, `GaussianPSF` 'model': 'data' needed
more than 10 GB) and *CME events* / *CME analysis* on one 256 x 256 crop of DASC's siControl Cell7 (1 s frames,
451 frames, 60 nm pixels: 6.5 um camera pixels at 108x).  The paper's own test movies are gone (their link
answers 401).  Published control numbers are in plots only (Aguet 2013, Wang 2020): pits' lifetimes peak near
26 s, below-threshold structures live ~14 s on average, visitors ~10 %.

| | cmeAnalysis | ours before | ours now (PSF from the data, 158 nm) | ours now (PSF 93 nm, as cmeAnalysis) |
| --- | --- | --- | --- | --- |
| tracks / valid | 2691 / 933 | 1912 / 471 | 1929 / 571 | 2302 / 747 |
| pits / below threshold / visitors | 446 / ~96 / ~63 | 231 / 108 / 132 | 240 / 140 / 191 | 324 / 234 / 189 |
| median lifetime pits / short | 34 / 6 s | 45 / 11 s | 44 / 8 s | 42 / 6 s |
| compound | 72 | 447 | 158 | 324 |
| cell area | 237 um^2 | 59 um^2 | 238 um^2 | 238 um^2 |
| initiations all / pits per um^2 per min | 0.92 / 0.25 | 3.7 / 0.53 | 0.95 / 0.14 | 1.16 / 0.19 |
| time, memory | 2.5 min, 14 GB | 16 min, 3 GB | 2.5 min, 1 GB | 1.4 min |

Fixed in this round: the cell is where structures appear (`cme.cell_mask`; the median's brightness kept a
quarter of a crop inside the cell), a compound track needs light to move between the two
(`compound_tracks(photons=)`; place alone made a third of the tracks compound at 1 s frames), and the joint fit
is sparse with a background per row (`_solve`; crowded frames made groups of 243 rows with one plane, 6.5x
slower).

Track by track (matched within 2 px and half the shorter's frames): 575 of cmeAnalysis' 933 valid tracks are
ours too; where both call a track valid the lifetimes agree (median ratio 1.06 at 93 nm, 1.15 at 158 nm; half
within 2 s).  The difference is which tracks are valid: 177 of the matched ones fail our *not at background*
(a significant frame among the five around), the bulk of the gap.  Still open: that test's strictness at
1 s frames, the PSF width (our fits' mode 158 nm, their median 136 nm, cmeAnalysis' model 93 nm), and more
visitors than cmeAnalysis' 10 %.

## Speed, and the tracks' ends (2026-12-20)

*CME events* took 146 s on SNAP_Cell1 (512 x 512, 150 frames) and 31 s on the second movie
(200 x 200, 301 frames), detection and fitting 1 s of it.  The rest, timed per function: the joint
fit one group at a time in Python (330 000 groups, 60 %), every track's rows rebuilt in every pass
with a running median through `np.nanmedian` per track (30 %), and the passes themselves.  The
join-and-extend loop moved a track a buffer (5 frames) a pass; on the second movie it was still
going when its 30 passes ran out, about ten tracks growing by a full buffer each pass -- dim
structures the peak finder caught in 2-4 frames that live 150-290 frames (looked at in the raw
frames: real, beside brighter neighbours; a few are lumpy background).  The cap cut their ends
wherever it fell.

What changed (no change to what is fitted):

* `track_rows` builds all tracks at once, the running median of all of them one sort (the same
  rows, 25x faster);
* `joint_fit` builds one sparse, block-diagonal matrix for every group of every frame and solves
  the blocks of one size as one stack (`_solve_blocks`); the same numbers but for a handful of
  rows where close spots chain;
* `refit` fits again the groups whose rows changed, whole, instead of everything within six
  windows of a change: the same numbers as fitting everything (checked: 0 of 63 287 rows differ);
* a run that goes to the end of what was measured beside a track is measured four times as far
  the next pass (5, 20, 80, 320 frames), so the loop settles (11-12 passes) instead of running out;
* a run ends at **two** frames in a row at background, not one (Jonas: keep the ends, and dim
  frames when in doubt), and a join tolerates one too;
* a piece is joined only if it is significant at its own first detection: on the second movie a
  noise piece 1.7 px beside a structure, joined, moved the track's end there and lost 120 frames.

| movie | time before / after | valid tracks | not at background | median valid lifetime |
| --- | --- | --- | --- | --- |
| 2: 638 nm 10 % | 31 s / 9 s | 211 / 263 | 228 / 141 | 14 / 18 s |
| 4: SNAP_Cell1 | 146 s / 47 s | 2513 / 3130 | 2756 / 1654 | 14 / 18 s |

Frame by frame, the new tracks' own frames hold 1 900 (movie 2) and 17 000 (SNAP_Cell1) frames the
old ones did not, and lose 81 and 163, at crowded places where a neighbouring track goes on.

**The joint fit in C++** (`csrc/cme.cpp`, `smappy._cme`): numpy's joint fit was 35 of SNAP_Cell1's
47 s.  Each group is now solved in C++, the threads taking groups as they come free (one of 90
spots costs a thousand of one), and the grouping too, a grid per frame with union-find where the
KD tree over the frames laid side by side took 60 ms a call, a hundred calls a run.  Python still
decides which rows are one spot and which spots one group; numpy is kept where the extension is not
built.  The numbers are numpy's (to 10^-10) but in a near-singular group -- a spot in a crowd owning
too few pixels for its background plane -- where numpy's solve returned noise unflagged (a
background of 8e19, an amplitude of -575 000 with error 0) and the C++ sees the factorisation fail
and pins the undetermined backgrounds with a ridge of 10^-9 on their columns; on movie 2 that let
two tracks end one and five frames later.

| movie | Python, one group at a time | numpy, all groups | C++ |
| --- | --- | --- | --- |
| 2: 638 nm 10 % | 31 s | 9 s | 2.4 s |
| 4: SNAP_Cell1 | 146 s | 47 s | 13.2 s |

Of SNAP_Cell1's 13 s, the C++ fit is 3 s and the grouping 1 s; joins, extensions, duplicates and the
rows of the tracks under a second each.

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

* Movie 3's stillness: the cell, or the light?
* The cameras' conversion and offset for Jonas's movies (assumed 1 and 150): they change the photons, not the
  classes.
* Phase 3 (close structures beyond the joint fit) once measured to matter; phase 4 (a second colour); DASC with 1 s
  frames.
