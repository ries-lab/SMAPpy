# Network tracking in SMAPpy: what to keep, what to prune, how to integrate (2026-12-01)

The tracks pilot (`docs/decode/tracks-plan.md`) ended with a workflow that beats today's kinesin workflow (*Fit moving
spots* + *Classify tracks*) on the kinesin simulations in recall and precision at every density and colour, and on
movie 6 finds 2.5 (GFP) and 1.8 (far-red) times its walkers with no chance walkers:

> netfit (offsets and motion state) -> offset linking without the localizations it calls still -> cut at jumps and
> turns -> *Classify tracks* with the network's state as gate (0.3) and promotion (0.6).

Jonas, before integrating: look critically at what was built and prune what is not needed; do not burden the general
plugins (DECODE) -- new plugins in the Tracking tab; fit the kinesin plugins, and serve other projects too (only
diffusing and stuck molecules, say).

## 1. What the evidence supports, and what it does not

**netfit** (`src/smappy/netfit/`, ~580 lines on the branch):

| piece | used downstream? | evidence | decision |
|---|---|---|---|
| moving molecules in the simulator (`motion.py`: still / walking with pauses / diffusing, blur, exposure, planted crossings) | training | the largest gain of all (walkers 55 -> 26 nm in 2D, B / Bg) | **keep** |
| offsets to t - 1 and t + 1, with sigmas | the linker | the linking that closes the far-red gap (KD own tracks) | **keep**, t - 1 only is read; keep both (symmetric training costs nothing) |
| motion state (still / walking / diffusing) | the still cut, the classifier's gate and promotion | the step that removes every chance walker on movie 6 | **keep** |
| detached track loss | training | joint factors cost detection (C, E2: J -0.05) | **keep as the only form**; drop the joint option and its weights |
| floor on the track sigmas (0.05 px) | training | without it training stalled (Dd) | **keep, as the default** |
| presence at t -+ 1 | nowhere | none | **prune** |
| offsets at lag 2, window anchor | nowhere | none (always trained together with what is used; never ablated) | **prune**, after one confirmation training (section 4) |
| track outputs per slot, `slot_peak` | nowhere in tracking | two slots found no more crossing partners (E2, E2wg) | **prune** from this work |
| close static pairs in training (`SimulationSettings.pairs`) | static DECODE only | +3 - 4 points of 3D pairs below 100 nm over two seeds; nothing in 2D | **keep, but as a DECODE question of its own**, not part of tracking |
| test-set tracks, `Layout` after all other channels | evaluation, reading old models | needed | **keep** |

**Benchmarks** (~2300 lines): the netfit-simulation scorers (`benchmarks/decode/tracks/`: `trk_eval`, `movie_eval`,
`collect`) and the bounds (`crossing_bound`, `pair_oracle*`) are records of decisions -- keep.  On the kinesin side,
`density_compare.py` grew to seven commands and holds the network inference per half (`netfit_locs`), the offset
linker (`link_offsets`, `relinked`) and the cue extraction (`_cues`) that belong in SMAPpy; once they move there,
it shrinks to a scorer.  `cutglue.py`'s reglue gave nothing (prune it; the cut moves into SMAPpy).
`stateclass.py`'s gate and promotion move into *Classify tracks*.  `real_lengths`, `real_classified_lengths`,
`blind_netfit` stay as small records.

## 2. Algorithms that are kinesin-shaped and must change before they serve other projects

1. **The still localizations are dropped, not linked.**  The still cut leaves them out of the linking -- it removes
   the chance chains, but it also breaks a walker at every pause (*Classify tracks* then never sees its pauses), and
   in a project of stuck and diffusing molecules it throws the stuck ones away.  **Fix**: link in two layers, as
   *Fit moving spots* does with its static layer -- the moving localizations by their offsets, the still ones apart
   (their tracks stuck, `layer` 1, which *Classify tracks* already counts) -- and let a walk be joined across a pause
   where a still piece sits between two moving ones on the same line.
2. **The turn cut cuts diffusion.**  It cuts where two stretches of 4 localizations both move clearly and turn by
   more than 90 degrees -- right for a kinesin, wrong for a diffuser, whose every few steps turn at random.
   **Fix**: cut at turns only where both stretches are walking by the network's state; the jump cut stays general.
3. **The gate and promotion are for walkers only.**  **Fix**: per class -- a track's mean state probability gates
   the class *Classify tracks* gives it (still, walking, diffusing) and promotes the class the segmentation missed;
   the same rule serves a diffusion project.

And three limits to be honest about: the offset linker has **no memory** (a missed detection ends a track; regluing
did not help, but a one-frame gap bridged by the lag-1 offset doubled is cheap to try); every threshold (still 0.4,
gate 0.3, promotion 0.6, the cut's 3x / 2.5 sigma / 90 degrees / 3x) was set on **one preset and one movie**; and
the kinesin models were trained from **hand-set** photon, background and PSF ranges -- the training window's prefit
must set them for a new data set.

## 3. How it fits into SMAPpy

The DECODE fitter stays as it is.  Everything specific to tracking lives in the Tracking tab
(`data/workspaces/Tracking.gui.yaml`), beside *Fit moving spots*:

| piece | where | what |
|---|---|---|
| **netfit, pruned** | `smappy/netfit/` | motion in the simulator, offsets and state as outputs, detached loss, floor -- a model file's metadata say it has them |
| **training** | the training window (*Train DECODE*), a part *molecules move* folded under *more*, off by default | speeds (um/s), diffusion (um^2/s), shares of still / walking / diffusing, own-frame time and exposure (alternating excitation), the track outputs switched on with it; presets *kinesin* and *diffusing and stuck* |
| **localize + link: a new plugin, *Fit moving spots (network)*** | `Localize/` (shown in the Tracking tab, as *Fit moving spots* is) | the movie per half in its own frames through a netfit model with track outputs; the localizations with the cue columns (`off_dx_px`, `off_dy_px`, their sigmas, `p_still`, `p_walk`, `p_diff`); linked in two layers (section 2.1); cut at jumps and walking turns; the halves overlaid by beads; tracks as regions -- the same outputs *Fit moving spots* hands on, so everything after it works unchanged |
| shared parts | a module both fitters import | *channels*, *excitation*, *beads*, *tracks* and the region table move out of `plugins/fit_tracks.py` into `smappy/track_parts.py`, so the two fitters do not drift apart |
| **the linker** | `smappy/tracking/link.py`, an algorithm *predicted offsets* | link by the network's offsets within k of their sigmas, in two layers by `p_still`; offered by *Link tracks* when the table has the cue columns, so a table fitted once can be linked again |
| **the cut** | `smappy/tracking/cut.py`, a step of the network fitter's linking | jumps on walking and still stretches, turns while walking (section 5: it adds nothing to *Fit moving spots*' tracks) |
| **the classifier** | *Classify tracks*, a part *network state* shown only when `p_*` columns exist | per class gate and promotion (section 2.3); the still layer's tracks stuck |
| the kinesin chain | `Analysis/Tracking/Workflow/Kinesin tracking` | a second chain with the network fitter in place of *Fit moving spots* |

For a **diffusion project** (stuck and diffusing, one colour, simultaneous excitation): train with walking's share
0; *Fit moving spots (network)* on the whole chip; two-layer linking gives stuck and diffusing tracks; *Classify
tracks* gates them by state; *Tracking analysis* (jumps, D spectrum, HMM) reads `track_id` as it does now.

**Pretrained models for 2D (Jonas, 2026-12-01, for later).**  Most data are 2D, with a Gaussian PSF (molecules in
3D, no astigmatism; the Gaussian calibration's z is the width).  For these, ship one or a few pretrained models: one
colour, and two colours on a split camera (Gaussian 2D 2C's arrangement).  Each spans wide photon, background and
width ranges, with motion presets such as *kinesin* and *diffusing and stuck*.  A user then only runs inference, and
the training window is needed for 3D (a bead calibration) only.  Still open, before deciding:
* how wide one model's ranges can be before it loses to a model trained for the data;
* where the model files live (a download on first use, not in the wheel);
* which ranges and presets cover the projects at hand.

**Diffusion in fewer dimensions (Jonas, 2026-12-01, for later).**  The simulator's diffusing molecules move freely in
3D; real ones also diffuse in 2D (on a membrane) and in 1D -- along a filament, or through a network of tubes such as
the ER, whose tubes are 1D locally and form a 2D net.  The model should learn these too, at least as an effective
diffusion, and tell 1D diffusion along a line from walking (both follow a line; walking is directed, steady and
fast, 1D diffusion turns back and its displacement grows as the square root of time).  For the simulator: a mode
per diffusing component (3D, 2D in a membrane, 1D on the filaments, on a tube network), mixed in training as the
still / walking / diffusing shares are; the motion state stays three classes unless a fourth (diffusing along a
line) proves separable from walking on the simulations.

## 4. Before integrating

1. **Confirm the pruning**: train KD again with offsets and state only (no presence, lag 2, anchor), both halves;
   it must score as KD on the simulations and movie 6 (one training per half, ~1.5 h each).
2. **Two-layer linking** against the still cut, on the simulations (walkers kept through pauses, stuck counted)
   and movie 6.
3. **The cut's generality**: on *Fit moving spots*' tracks, and on a diffusion-only simulation (it must not cut
   diffusers).
4. **The static-layer session's result** (`netfit with the static layer as an input`): if the static input helps,
   it goes into the network fitter's model; if not, the motion state does that job.
5. **More real data**: movies 1 - 7 with their shuffled controls, and a small blind sample per movie.
6. **A diffusion-only check**: the preset's diffusing and stuck components alone, scored by *Classify tracks* and
   *Tracking analysis*' D against the truth.

Then the integration in that order: netfit pruned (tests); the linker and the cut in `tracking/` (tests on the
toy encounters of `joining_toy.py`); *Classify tracks*' network state (page, version bump); the shared parts out of
*Fit moving spots*; the new fitter (page, tests, Tracking tab, assistant actions); the training window's part
(page, the panel test); the second kinesin chain.  Each with its page as the house rules ask.

## 5. The checks so far (2026-12-01 afternoon)

Jonas: linking copes with gaps; the still localizations must be kept and linked (not necessarily put into the ROI
manager); training reuses the DECODE training window, opened by the new plugin with its state.

**The linker** (`smappy/tracking/offsets.py`, `benchmarks/kinesin_sim/linkcheck.py`, `linkcheck_gap.py`; each variant
cut (turns only while walking) and classified with the network's state as gate 0.3 / promotion 0.6):

| | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red | movie 6 (shuffled) |
|---|---|---|---|---|---|---|---|
| still dropped, memory 1 | 0.56 / 0.81 | 0.37 / 0.70 | 0.41 / 0.72 | 0.28 / 0.64 | 0.23 / 0.67 | 0.19 / 0.64 | 80.1 (0.5) / 26.0 (0.0) |
| still dropped, memory 2 | 0.58 / 0.76 | 0.41 / 0.66 | 0.44 / 0.67 | 0.32 / 0.59 | 0.25 / 0.61 | 0.21 / 0.59 | 92.6 (0.9) / 32.5 (0.6) |
| still dropped, memory 3 | 0.60 / 0.74 | 0.42 / 0.63 | 0.45 / 0.65 | 0.34 / 0.59 | 0.26 / 0.55 | 0.22 / 0.54 | 98.0 (1.5) / 34.3 (0.4) |
| two layers, memory 3 | 0.60 / 0.73 | 0.42 / 0.62 | 0.45 / 0.65 | 0.34 / 0.59 | 0.26 / 0.55 | 0.22 / 0.54 | 98.3 (1.5) / 34.5 (0.4) |
| two layers + pauses bridged | 0.60 / 0.71 | 0.44 / 0.58 | 0.43 / 0.61 | 0.36 / 0.53 | 0.23 / 0.47 | 0.21 / 0.44 | 94.3 (1.2) / 35.5 (0.6) |
| together, memory 1 | 0.53 / 0.78 | 0.42 / 0.57 | 0.40 / 0.72 | 0.37 / 0.55 | 0.22 / 0.60 | 0.22 / 0.48 | 75.1 (0.6) / 34.5 (0.0) |
| two layers, memory 1, still 10 | 0.56 / 0.81 | 0.37 / 0.70 | 0.41 / 0.72 | 0.28 / 0.64 | 0.23 / 0.67 | 0.19 / 0.64 | 80.1 (0.5) / 26.2 (0.0) |

* **Two layers cost the walkers nothing** against dropping the still localizations, and keep the stuck ones as
  tracks (with the still layer's memory 10: 980 / 1322 / 1670 stuck tracks of >= 20 localizations at x1 / x2 / x4,
  1030 on movie 6).  **Decision: two layers, the still layer with its own long memory.**
* **Memory is a dial**: each frame of it adds 2 - 3 points of recall and costs 3 - 6 of precision on the
  simulations (the gap's cost and growth do not change that); on movie 6 it adds walkers with the control near 0.
  **Decision: a setting, default 1 for the kinesin preset**; blinking dyes will want more.
* **Bridging pauses hurt precision everywhere** as written.  **Dropped.**
* **Together** (one linking for all) gains far-red recall and loses precision on the simulations -- but serves
  diffusion better (below).

**The diffusion check** (`diffcheck.py`: the kinesin preset without walkers, netfit KD, GFP half; per true molecule
the tracks its localizations are spread over and the largest share in one):

| | stuck: tracks / largest share | diffusing: tracks / largest share |
|---|---|---|
| two layers, no cut | 6 / 0.43 | 4 / 0.50 |
| two layers, jumps only | 7 / 0.40 | 5 / 0.45 |
| two layers, jumps and turns everywhere | 8 / 0.29 | 5 / 0.40 |
| two layers, jumps and turns while walking | 7 / 0.40 | 5 / 0.45 |
| two layers, still memory 10, walking cut | 6 / 0.45 | 5 / 0.41 |
| together, no cut | 7 / 0.39 | 3 / 0.64 |
| together, walking cut | 8 / 0.35 | 4 / 0.50 |
| together, memory 3, walking cut | 6 / 0.44 | 3 / 0.57 |

* **Turns judged only while walking: confirmed** -- cut everywhere, they shred stuck and diffusing molecules (largest
  share 0.43 -> 0.29, 0.50 -> 0.40; one cut per run of neighbouring turn candidates, the tests' finding, 2026-12-01).
* **The jump cut costs diffusers too** (0.64 -> 0.50 with one linking): a diffuser's steps are heavy-tailed against
  its median.  **Decision: cut jumps only on walking and still stretches** -- a still molecule that jumps, or a
  walker, is a mislink; a diffuser is judged by nothing of the kind.
* **The network calls half of the true diffusers still** (35 417 still, 32 473 diffusing; D = 0.05 um^2/s moves
  ~100 nm per own frame, about the localization precision), so splitting layers by each localization's state cuts a
  slow diffuser at every flip.  **Decision: the layers a setting** -- on for kinesin (walkers' precision), off for a
  diffusion project (one linking, memory 3).
* **Stuck molecules are spread over ~6 tracks in every variant**, a long still memory barely helping -- not
  their blinking; to be read from the truth before the integration (a stuck dimer's two dyes, detachment, or
  neighbours).

**Still to come** (then): movies 1 - 7 and the pruned retraining's second seed -- both done, below.

**Soft layers tried and dropped** (Jonas: still and diffusing have no boundary -- a stuck molecule is confined
diffusion below the precision -- so only directed against not directed should steer the linking; still against
diffusing by the compatibility of jump lengths later, there is much work on state changes).  One linking with a
price ``lambda * -log P(both directed or both not)`` from each localization's walking probability, the price counting
against the gate (a price that only chose between candidates changed nothing: a walker's end with one still
candidate took it):

| | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red | movie 6 | diffusers' largest share |
|---|---|---|---|---|---|---|---|---|
| two layers, still memory 10 | 0.56 / 0.81 | 0.37 / 0.70 | 0.41 / 0.72 | 0.28 / 0.64 | 0.23 / 0.67 | 0.19 / 0.64 | 80.1 (0.5) / 26.2 (0.0) | 0.41 |
| together | 0.53 / 0.78 | 0.42 / 0.57 | 0.40 / 0.72 | 0.37 / 0.55 | 0.23 / 0.61 | 0.22 / 0.48 | 75.1 (0.6) / 34.5 (0.0) | 0.64 (no cut) |
| lambda 1 | 0.53 / 0.80 | 0.43 / 0.59 | 0.40 / 0.74 | 0.37 / 0.56 | 0.22 / 0.66 | 0.22 / 0.51 | 68.8 (0.2) / 32.1 (0.0) | 0.50 |
| lambda 2 | 0.50 / 0.89 | 0.40 / 0.62 | 0.37 / 0.79 | 0.32 / 0.61 | 0.19 / 0.74 | 0.19 / 0.59 | 50.2 (0.0) / 25.4 (0.0) | 0.46 |
| lambda 4 | 0.25 / 0.98 | 0.21 / 0.92 | 0.19 / 0.95 | 0.17 / 0.94 | 0.10 / 0.97 | 0.09 / 0.95 | 12.1 (0.0) / 5.6 (0.0) | 0.36 |

A dial from walkers to precision -- what the classifier's gate already gives -- that does not beat the layers (far-red
precision 0.62 against 0.70 at like recall) and breaks diffusers the network now and then calls walking.  **Dropped:
the linker keeps two settings, layers on or off, and memory.**  And for diffusion the best is one linking with no cut
at all (largest share 0.64; the jump cut alone takes it to 0.50): **the cut acts only on walking and still
stretches**, to be built so.


**The cut on Fit moving spots' own tracks** (`fmscut.py`; turns judged where its motion filter puts a localization on
a walking path, a velocity recorded; *Classify tracks*):

| | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red | movie 6 (shuffled) |
|---|---|---|---|---|---|---|---|
| uncut | 0.22 / 0.50 | 0.29 / 0.64 | 0.14 / 0.36 | 0.20 / 0.54 | 0.04 / 0.20 | 0.07 / 0.30 | 29.8 (1.5) / 14.3 (0.0) |
| jumps | 0.23 / 0.50 | 0.28 / 0.63 | 0.14 / 0.38 | 0.20 / 0.57 | 0.04 / 0.24 | 0.06 / 0.30 | 29.5 (1.5) / 12.7 (0.0) |
| jumps + walking turns | 0.25 / 0.50 | 0.28 / 0.62 | 0.14 / 0.39 | 0.20 / 0.56 | 0.04 / 0.24 | 0.07 / 0.33 | 30.1 (1.5) / 13.3 (0.0) |

Within +-0.04 everywhere -- on netfit's tracks the same cut raised GFP precision by 0.07 at every density.  The cut
mends the offset linker's own mislinks (a walker chained onto a neighbour); Fit moving spots' small-box fits and
nearest-neighbour linking seldom make such outlier steps.  **Decision: the cut is the network linker's companion
step, part of the new fitter; as an option of *Link tracks* it would add nothing for the other linkers and is not
offered there.**

**The static layer as an input: not needed** (the static-layer session, `claude/lucid-stonebraker-7d681e` at
f1dc1313, its section of `docs/decode/tracks-plan.md` there).  KS0 / KS1 -- KD's outputs plus a static map from a
running median as one more input -- through the same gated workflow: GFP 0.44 / 0.84, 0.31 / 0.79, 0.18 / 0.77
against KD0's 0.55 / 0.82, 0.41 / 0.74, 0.23 / 0.70; movie 6 GFP 55.3 (0.0) against 73.7 (0.0).  Before the gate the
static input cut movie 6's GFP chance walkers 18.7 -> 2.8; with the network's state in the classifier that is
already ~0, and the static input then only costs walkers.  **Decision: no static input for these movies**; the
motion state does the static layer's job.

**Judged by the classes, not the walkers alone** (Jonas: the proportions of walking, stuck and diffusing matter more
than the lateral error).  `classshare.py`: for every true state, the share of its localizations that *Classify
tracks* puts in each class (`score_baseline.class_table`); on movie 6 each class's share beside the shuffled
control.  And the ceiling: the same localizations on perfect links, each molecule's matches cut at gaps of more than
2 own frames (`score_baseline.oracle_ids`), classified as they are.  The right class's share, x1 / x2 / x4:

| true state → class | half | netfit, perfect links | netfit, the workflow | FMS, perfect links | FMS, its own |
|---|---|---|---|---|---|
| walking → walker | GFP | 0.54 / 0.45 / 0.27 | 0.34 / 0.28 / 0.19 | 0.30 / 0.18 / 0.04 | 0.38 / 0.33 / 0.19 |
| | far-red | 0.60 / 0.51 / 0.30 | 0.23 / 0.20 / 0.15 | 0.36 / 0.32 / 0.13 | 0.56 / 0.48 / 0.28 |
| stuck → stopped | GFP | 0.63 / 0.56 / 0.47 | 0.51 / 0.46 / 0.40 | 0.07 / 0.03 / 0.01 | 0.34 / 0.24 / 0.15 |
| | far-red | 0.73 / 0.68 / 0.56 | 0.72 / 0.63 / 0.54 | 0.07 / 0.02 / 0.02 | 0.30 / 0.22 / 0.23 |
| diffusing → diffusing | GFP | 0.32 / 0.27 / 0.19 | 0.15 / 0.12 / 0.10 | 0.25 / 0.15 / 0.05 | 0.42 / 0.40 / 0.37 |
| | far-red | 0.15 / 0.14 / 0.11 | 0.06 / 0.06 / 0.05 | 0.22 / 0.16 / 0.09 | 0.32 / 0.34 / 0.31 |

(*stuck* is 0 throughout: *Classify tracks* calls a track stuck only when told it is the static layer's; the
network's still layer will be passed as ``static`` in the plugin, as *Fit moving spots*' static layer is.)

* **The network finds 3 times the localizations** of every kind (true walking at x1: 13847 against 4906), so a share
  covers far more molecules: at x1 the workflow puts 4700 walking localizations in walker tracks, *Fit moving spots*
  1900.
* **Stuck molecules are at the ceiling**; *Fit moving spots* calls 16 - 24 % of theirs diffusing and 6 - 11 % of
  stuck and diffusing walker; the workflow 0 - 4 % and 0 - 2 %.
* **Diffusers are short in the truth**, not only in the links: on perfect links 43 - 65 % of their localizations are
  still in short tracks -- passages through focus.  The workflow reaches half the ceiling (GFP), 40 % (far-red).
  *Fit moving spots*' 31 - 42 % is above its own ceiling: chains of several molecules called diffusing.  It is not a
  target.
* **Walkers reach 60 % of the ceiling (GFP), 40 - 50 % (far-red)**: the rest is in short pieces (0.43 against 0.31 at
  x1).  The gate and the memory of 1 trade them for precision; *together, memory 2* reaches 0.40 / 0.35 at x1 at
  walker precision 0.74 / 0.57 against 0.81 / 0.70.  That is where linking can still gain.
* **No linking variant keeps diffusers whole** (layers memory 3, together memory 1 or 2: 0.13 - 0.17 at x1, GFP).
  Even perfect links leave the classifier calling 9 - 20 % of diffusers stopped: slow diffusion and confinement are
  not told apart (Jonas: no boundary).

**The pruned outputs (KC: offsets and state only)** score as KD on the test set (J 0.851 / 0.798 against 0.845 /
0.791) and in every row of the class table within 0.03.  Walkers through the workflow: far-red as KD or better
(0.42 / 0.70 against 0.37 / 0.70 at x1; movie 6 29.3 (0.0) against 26.2 (0.0)), GFP mixed (0.49 / 0.82 against
0.56 / 0.81 at x1, more precision at x2 and x4; movie 6 70.0 (0.0) against 80.1 (0.5)).

**It was the seed** (2026-12-01; a second seed of each GFP model, each with its far-red model of seed 0): GFP
walkers, recall / precision, seeds 0 and 1:

| | x1 | x2 | x4 | movie 6, walkers per 100 um^2 (shuffled) |
|---|---|---|---|---|
| KD | 0.56 / 0.81, 0.50 / 0.81 | 0.41 / 0.72, 0.38 / 0.74 | 0.23 / 0.67, 0.23 / 0.66 | 80.1 (0.5), 77.9 (0.3) |
| KC | 0.49 / 0.82, 0.50 / 0.78 | 0.38 / 0.77, 0.38 / 0.72 | 0.22 / 0.72, 0.22 / 0.69 | 70.0 (0.0), 84.1 (0.8) |

KD0_s0's 0.56 is the outlier; two seeds of one model differ as much as KC from KD (movie 6: 70 and 84 for KC).  The
class tables of all four agree within 0.03 in every row (true walking -> walker 0.31 - 0.34 at x1, stuck -> stopped
0.51 - 0.56, diffusing -> diffusing 0.14 - 0.17), and the test set too (J 0.849 KC0_s1, 0.846 KD0_s1).  **The
pruning costs nothing the tracks show**: the plugin's model is KC, offsets and state only.  Seed spread on walker
recall is about 0.05 and on movie 6's walkers about 15 %; a difference smaller than that is not a result.

## 6. The night of 2026-12-01: the last checks, then the integration

**Movies 1 - 7** (`density_compare.py real_own` / `real_fms_own` with ``KINESIN_REAL``, `classshare.py`; KC0_s0 and
KC1_s0, two layers, still memory 10, cut, *Classify tracks* with the state's gate and promotion).  Walkers per
100 um^2 of the lit disc, the shuffled control in brackets:

| movie | network GFP | network far-red | Fit moving spots GFP | Fit moving spots far-red |
|---|---|---|---|---|
| 1 | 12.2 (0.0) | 4.4 (0.0) | 9.3 (0.0) | 3.6 (0.0) |
| 2 | 6.3 (0.0) | 1.6 (0.0) | 6.3 (0.2) | 1.0 (0.0) |
| 3 | 27.0 (0.2) | 11.7 (0.0) | 9.4 (0.3) | 6.1 (0.0) |
| 4 | 15.8 (0.0) | 4.4 (0.0) | 6.5 (0.3) | 4.4 (0.0) |
| 5 | 18.2 (0.2) | 7.5 (0.0) | 13.4 (0.3) | 5.6 (0.0) |
| 6 | 70.0 (0.0) | 29.3 (0.0) | 29.8 (1.5) | 14.3 (0.0) |
| 7 | 36.2 (0.0) | 17.0 (0.0) | 18.5 (0.9) | 9.3 (0.0) |

* **On every movie the network finds as many walkers as Fit moving spots or more** -- 1.0 - 2.9 times (GFP), 1.0 -
  2.0 times (far-red) -- **with its control at 0 - 0.2** (Fit moving spots' up to 1.5).  Movie 6, the one the
  thresholds were set on, is the walker-richest by far (twice movie 7, ten times movie 2): its ratios are not the
  rule, the others' 1 - 2.9 are.
* **The shuffled control speaks for the walkers only.**  Shuffling a laser's frames leaves a stuck molecule stuck,
  so the control's *stopped* tracks are real ones; and it turns the crowded field into chance chains the classifier
  calls *diffusing* -- the network's control has 1.2 - 2.0 times the movie's diffusing tracks per area (Fit moving
  spots' fewer, its unlinked share 0.64 - 0.90).  The diffusing and stopped densities on real data need another
  control (a diffusion-only simulation with the movie's density; section 4, item 6), not this one.
* The network leaves 9 - 13 % of its localizations unlinked, Fit moving spots 39 - 80 %: it localizes and links
  far more of what is there; the classes per localization are not comparable between the two for that reason.

**Stuck molecules' fragments, read from the truth** (`stuckcheck.py`, KC0_s0, x1): a true stuck molecule is spread
over a median of 4 (GFP) or 3 (far-red) tracks.  Where its track changes from one localization to the next: refused
links 0.36 / 0.51 (same layer, within the memory, yet not linked), unlinked singletons 0.30 / 0.26, a change of
layer 0.18 / 0.11, a mislink taking the next one 0.05, a gap beyond the memory 0.02 - 0.03.  The refused links lie
at a median 3.3 / 3.0 offset sigmas -- beyond the gate of 3: the network's offset sigmas for a still molecule have
the right median (consecutive pairs: 1.13 / 1.06 against a Gaussian's 1.18) but ten times a Gaussian's tail (11 % /
6 % beyond 3, against 1 %).  **The still layer's own gate of 5** (`link_layers`' ``still_gate``, the plugin's
default): stuck -> stopped +3 - 4 points at every density and colour (x1 0.55 -> 0.58 GFP, 0.67 -> 0.71 far-red;
x4 0.41 -> 0.45, 0.53 -> 0.55), the walkers and the diffusers unchanged; 6 adds about a point more.

**Integrated** (claude/netfit-tracks, not yet landed):

* `netfit.predict.Predictor` hands every detection's cues (`extract._values`: offsets and sigmas at its cell, the
  state's softmax) -- no second pass of the network, as `density_compare._cues` needed.
* `smappy/track_net.py`: `NetTrackEngine` (each half in its own frames through its network, the cues onto the chip,
  the lit area), `link_cues` / `link_table` (two layers, or one, then the cut), `moved_with_offsets` (the beads'
  overlay moves the offsets with the positions: the second half's map mirrors x, and offsets left as they were
  broke every colour-2 track).
* `tracking/offsets.py`: candidates within the gate from a k-d tree, each connected group assigned on its own (the
  same tracks as the dense matrix on x1, 5.4 s against 9.0 s); a group too large for the Hungarian method linked
  greedily.  `tracking/cut.py`: no jump judged between two diffusing localizations (section 5's decision).
* *Fit moving spots (network)* (`plugins/fit_tracks_net.py`, `Localize/Track fit network`, in the Tracking tab):
  its page, tests, and on movie 6 with KC0_s0 / KC1_s0 70.6 / 27.0 walkers per 100 um^2 against the benchmark's
  70.0 / 29.3, the whole movie in 18 s on the H100.
* *Classify tracks* 5: the part *network state* (gate 0.3, promotion 0.6), shown where the table has ``p_walk``;
  the still layer's tracks, ``layer`` 1, are *stuck* as Fit moving spots' static layer's are.
* The training window's *molecules move* (`gui/train_window.MotionPrepare`, `netfit.job.from_physical`): speeds in
  um/s, diffusion in um^2/s, shares (presets *walking, stuck, diffusing* and *diffusing and stuck*), lit every
  frame or every other; the job gets the motion and the KC track outputs.  *Train a model...* opens it with
  *molecules move* on.
* *Kinesin tracking (network)*, the second chain, tested end to end with a stand-in network; on movie 6 with KC0_s0 /
  KC1_s0 and the M5 bead map (`BeadsCal_2C_2ct.h5`) in 84 s: *Classify tracks* 87.6 (GFP) and 31.0 (far-red)
  walkers per 100 um^2 of its lit area (the median frame's, 501 and 425 um^2; the benchmark's discs count otherwise),
  239 co-moving pairs against 9 by chance, 158 pairs holding a walker.

**Not done, for later**:
* The per-class gate and promotion (section 2.3) for diffusing and still: no evidence yet that they help.
* A chance control for the diffusing and stopped classes: the shuffled movie keeps stuck molecules stuck and makes
  chance "diffusers" of the crowded field (1.2 - 2.0 times the movie's on the network's control).
* Pretrained 2D models (section 3), diffusion in fewer dimensions (section 3).
* Whether one model for both halves loses against one per half on these data: not measured (the window now trains
  one per half, as the kinesin models were).

## 7. 2026-12-02: a model per half from the window, its prefit, the relinking, the pruning

* **A model per half.**  *molecules move* on a split camera (a Gaussian PSF's *channels* on two channels) prefits
  each half on its own -- cut and flipped as the fitter cuts it (`ChannelsSettings.layout_for`), read in its own
  frames (`own_frame_readers`: `dynamic_layer.own_frames` on the first 200 frames, extended by parity) -- and writes a
  job per half, `<folder>_main` and `<folder>_other`; *estimates of* switches the form between the halves, each
  keeping its edits (`run_prefit_halves`, `write_jobs`).  The fitter's *Train a model...* hands over its *channels*
  and starts on Gaussians.
* **The prefit under alternating excitation, checked on movies 1 - 7.**  Reading its own frames was right (each
  movie's parity found, 2500 - 3800 times brighter), but the raw frames' Gaussian prefit was not usable: on movie 6
  the main half came to photons 131 - 64,779, background -0.9 - 1184 and widths -7 - 543 nm (KC was trained on
  200 - 8000 on 250 - 800).  The brighter the fully-on fits, the wider (median 204 - 336 nm above the 75th
  percentile): cell structures, not molecules.  The lit mask changed nothing (the fits lie in the lit disc).  Now,
  with *molecules move*, the Gaussian prefit fits the moving layer (`dynamic_reader`: the frames less their running
  median of 81 own frames, on its pedestal), keeps the fits within 1.5 robust spreads of the fully-on fits' median
  log width (`core_widths`; at 2.0 movie 3's widths reached below what the Gaussians can be drawn at), and reads the
  background from the static layer under the kept fits (`under_fits`; a fixed lit mask split a test half lit evenly
  at a bright structure).  A width range starting below the drawable floor starts there (`gaussian_psf.narrowest`).

  | movie | GFP photons | GFP background | GFP widths (nm) | far-red photons | far-red background | far-red widths |
  |---|---|---|---|---|---|---|
  | 1 | 165 - 7707 | 277 - 1038 | 50 - 171 | 31 - 728 | 8.2 - 33 | 68 - 169 |
  | 2 | 158 - 6920 | 203 - 923 | 52 - 159 | 36 - 535 | 8.4 - 33 | 70 - 169 |
  | 3 | 205 - 18334 | 325 - 1903 | 47 - 199 | 35 - 929 | 8.5 - 43 | 67 - 179 |
  | 4 | 170 - 15601 | 324 - 1511 | 47 - 208 | 33 - 749 | 8.6 - 38 | 70 - 170 |
  | 5 | 186 - 13081 | 284 - 1397 | 47 - 177 | 32 - 822 | 8.0 - 34 | 66 - 174 |
  | 6 | 159 - 9666 | 272 - 1307 | 51 - 164 | 32 - 788 | 8.7 - 42 | 68 - 185 |
  | 7 | 161 - 8007 | 293 - 1130 | 50 - 165 | 33 - 868 | 7.8 - 32 | 73 - 165 |
  | KC, by hand | 200 - 8000 | 250 - 800 | | 30 - 600 | 5 - 30 | |

  A model trained from these ranges against KC is not done: they are near, a little wider, which is the prefit's
  rule (half the 1st percentile to 1.5 times the 99th).  The raw-frame rule is unchanged where molecules do not
  move.
* ***Link tracks*' *predicted offsets*** (`link_tracks.link_by_offsets`): the fitter's linking run again on its
  table with other settings, in each colour's own frames from the fit's record, writing ``layer``.
* **netfit's pruning**: presence, lag 2, the anchor and the joint loss are gone from the network and the loss; KC's
  layout is unchanged and loads; a model with them (the pilot's KD) is refused, by the network and the fitter's
  header check.  The per-slot layout and ``slot_peak`` stay -- they cost nothing at one slot and serve static
  two-slot models.

## 8. 2026-12-02: one shipped network or several

The question (Jonas): is one shipped tracking network enough for both halves of the split chip, or does each dye
need its own?  Every arm through the same inference (`cross_models.py`), linked as the plugin links ("layers, still
memory 10, gate 5"), scored by `classshare.py`: the simulations x1 / x2 / x4 against the truth (walkers recall /
precision per half) and movies 1 - 7 against their shuffled controls (walkers per 100 um^2).  KC: KC0 on GFP
(200 - 8000 photons on 250 - 800, widths 100 - 230 nm), KC1 on far-red (30 - 600 on 5 - 30, 105 - 240 nm), 6 M
samples each.

* **Crossed (XC: KC1 on GFP, KC0 on far-red) fails outright.**  Sims x1: 0.02 / 0.03 and 0.00 / 0.00.  Movies:
  KC1 on GFP calls 150 - 280 walkers with as many on the shuffled control (all chance); KC0 on far-red finds almost
  nothing (0 - 0.4).  A model does not reach another dye's brightness.
* **One wide model (KU: 30 - 8000 photons, 5 - 800 background, 100 - 240 nm, 6 M samples, two seeds) loses the dim
  half.**  GFP as KC0 (x1 0.50 / 0.80 and 0.53 / 0.81 against 0.49 / 0.82; movies 8 - 80 against 6 - 70);
  far-red a third to a half below KC1 (x1 0.27 / 0.65 - 0.73 against 0.42 / 0.70, x4 0.12 - 0.14 / 0.55 against
  0.21 / 0.62; movies 0.4 - 15 against 1.6 - 29).  Controls 0 throughout.
* **Test 1 (KB, trained on moving molecules without track outputs, *Link tracks*' global assignment and the jump
  cut, *Classify tracks* without the state)** is behind KC at every density (x1 0.41 / 0.72 and 0.26 / 0.74, x4
  0.11 / 0.52 and 0.09 / 0.60) and its shuffled control finds walkers (3 - 15 on GFP) where KC's finds none: the
  track outputs earn their place.
* **The widths every model would share cost the dim one nothing (KN1).**  The in-focus width of a molecule in a
  cell is the diffraction limit at the buffer's index, 0.21 lambda / 1.33 -- 81 nm GFP, 107 nm far-red (72 and 95
  at the coverslip, NA 1.5) -- which the static layer's best fits on movie 1 confirm (10th percentile 91 and
  112 nm).  The dynamic layer's fits are no measure of it: their width follows their photons (correlation 0.88 and
  0.93; 53 nm at 100 - 300 photons, 210 nm above 3000), a Gaussian taking up background and neighbours.  KC's
  lower bound (100 / 105 nm) came from the simulation preset (in focus 120 / 126 nm, whose GFP is too wide and
  whose ratio is 1.05 where the wavelengths give 1.3).  KN1 is KC1 with 75 - 250 nm, nothing else changed:
  sims x1 0.42 / 0.72, x2 0.30 / 0.66, x4 0.19 / 0.61 against KC1's 0.42 / 0.70, 0.30 / 0.65, 0.21 / 0.62;
  movies 3.8, 1.2, 10.3, 5.2, 7.5, 29.9, 16.5 against 4.4, 1.6, 11.7, 4.4, 7.5, 29.3, 17.0; controls 0; test-set
  J 0.793 against 0.798 (a test set drawn at the old widths).
* **The walkers span about 5-fold in photons and 2-fold in background, not 20 - 50-fold.**  KC's tracks on movies
  1 - 7, each half's own frames inside its lit disc, p5 / p50 / p95: GFP walkers 747 / 1662 / 3821 photons on
  386 - 784 background (1202 tracks), far-red 98 / 170 / 332 on 10 - 18.5 (383 tracks); diffusing and stopped
  tracks a little wider (stopped GFP 490 - 4776, aggregates).  The wide ranges came from the training window's
  prefit rule (half the 1st percentile to 1.5 times the 99th, over all fits).
* **The brightness tiers on the shared widths (2026-12-02; walkers recall / precision, movies 1 - 7 per 100 um^2,
  controls in brackets):**
  * *KF1* (KN1 on 60 - 600 photons, 10-fold): x1 0.42 / 0.69, x2 0.31 / 0.63, x4 0.20 / 0.61; movies 3.8, 1.4,
    12.1, 5.6, 6.7, 29.9, 15.7 (0 - 0.2) against KN1's 74.4 in all; test J 0.797 against 0.792.  **A narrower
    photon range gains nothing**: tiers of about 20-fold are enough.
  * *KM* (80 - 2500 photons, 15 - 300 background) on both halves: GFP x1 0.51 / 0.77, x4 0.23 / 0.69, movies
    10 - 45 % above KC0 (controls up to 1.5); far-red x1 0.37 / 0.67, x4 0.17 / 0.56, movies 8 - 26 % below KN1.
    Its background starts at 15 where the far-red walkers' runs from 10: **a background range too narrow loses
    data, a broad one costs little** -- Jonas: rather broader than too narrow.
  * *KN0* (KC0 on 75 - 250 nm): x1 0.52 / 0.79, x2 0.38 / 0.72, x4 0.21 / 0.67 against KC0's 0.49 / 0.82,
    0.38 / 0.77, 0.22 / 0.72; movies 14.5, 7.1, 30.0, 18.9, 19.9, 77.3, 40.5 (0 - 0.5), 9 - 20 % above KC0.  The
    narrow widths cost GFP 3 - 5 points of precision on simulations whose in-focus GFP is 120 nm (no spot as
    narrow as a real one, 81 nm) -- KM's GFP pattern is this, not its brightness.  Settled only by a benchmark
    drawn at the true widths.
  * *KW0* (KN0 on background 100 - 3000): x1 0.53 / 0.78, x2 0.39 / 0.72, x4 0.23 / 0.67; movies 15.6, 9.6, 36.0,
    22.1, 21.9, 81.3, 44.5 (0.5 - 1.5); test J 0.840 against 0.848 (a test set drawn at 250 - 800).  **A broad
    background costs nothing on the simulations**, finds 5 - 35 % more walkers on the movies, controls a little up.
  * *KUL* (KU for 12 M samples; stopped itself at 9 M, no better over 100 epochs): far-red x1 0.26 / 0.55, x4
    0.13 / 0.52, movies 0.8 - 16.5 -- KU's gap unchanged; GFP x1 0.55 / 0.73 with controls 1.1 - 6.5.  **The one
    model's loss is not training budget.**

**So: a few single-channel models that differ by brightness (each with a background range tied to it), all on one
width range, 75 - 250 nm** -- the fitter takes one per half, nothing ties a model to a dye.  Not tied to a camera
either: a model sees pixels, so another pixel size is another range in nm (`gaussian_psf.as_widths`), and a
selection compares the data's spots in its own pixels (`widths_px`) with photons and background.  Shipped without
the wheel, from u:cloud's read-only share (`shipped_models`, `scripts/publish_model.py`).  The tiers and the selector are settled below; MotorPAINT (on a coverslip, NA 1.5: the narrow end
matters there) did not separate the models.

**The shipped tiers, trained 2026-12-03** (`benchmarks/decode/tracks/kinesin/make_kin.py`, TD / TM / TB; 75 - 250 nm,
6 M samples; TM stopped itself at epoch 149, no better over 100):

| tier | photons | background | on | x1 | x2 | x4 | movies 1 - 7, walkers per 100 um^2 (controls) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TD, dim | 30 - 600 | 3 - 60 | far-red | 0.42 / 0.69 | 0.28 / 0.63 | 0.19 / 0.60 | 4.0, 1.6, 10.5, 3.8, 6.5, 28.3, 16.7 (0) |
| TM, mid | 150 - 3000 | 20 - 600 | far-red | 0.24 / 0.66 | 0.18 / 0.65 | 0.12 / 0.59 | 2.2, 0.6, 5.4, 1.8, 5.0, 10.7, 7.7 (0 - 0.2) |
| TM, mid | 150 - 3000 | 20 - 600 | GFP | 0.53 / 0.79 | 0.42 / 0.74 | 0.25 / 0.70 | 13.9, 8.5, 39.1, 23.3, 22.4, 90.1, 46.5 (0 - 0.6) |
| TB, bright | 200 - 8000 | 100 - 3000 | GFP | 0.54 / 0.76 | 0.39 / 0.70 | 0.23 / 0.65 | 16.4, 9.7, 42.3, 23.2, 23.0, 91.7, 46.8 (0.2 - 2.0) |

  * TD is KN1 again (x1 0.42 / 0.72, movies 3.8 - 29.9), TB is KW0 again (x1 0.53 / 0.78, movies 15.6 - 81.3).
  * **TM is the best GFP model there is**: TB's walkers on the movies with a third of its controls, and 3 - 5 points
    more precision on the simulations -- though GFP's walkers (750 - 3800 photons on 390 - 780) reach past both of
    its ceilings.  A tier's top edge is cheap to cross, its bottom edge is not: on far-red (100 - 330 photons on 10 -
    18.5, under TM's 150 and 20) it loses half to two thirds of TD's walkers -- KM's lesson again.
  * MotorPAINT (`plugin_models.py`, TB / TD against TM on both colours): the dim colour 2 keeps 18 - 35 stuck motors
    per 100 um^2 with TD and 5 - 9 with TM; colour 1 is alike under TB and TM.
  * So a selector errs downward: the lowest tier whose bottom edges lie under the data's photons and background.

**Shipped and chosen, 2026-12-03.**  The three are on u:cloud as *tracking dim*, *tracking mid* and *tracking bright*
(`data/shipped_models.json`, kind tracking), and *Fit moving spots (network)* starts on *auto*: each half's own frames
are measured before its network runs -- the median frame's background over the lit area (10th percentile, median),
the spots' photons as 5 x 5 box sums less the ring's median in the frames less that median (`track_net.half_levels`;
without the ring the GFP halves' bleaching read as 7 000 - 9 800 photons a spot) -- and the lowest tier whose bottom
edges lie under them and whose tops are within 1.5 times of the medians is used (`choose_tier`), the nearest with a
word to train one where none holds.  On the M5 movies: every far-red half dim; GFP mid on movies 1, 2, 6 and 7, bright
on 3 - 5 (background 740 - 960), where the two scored alike; MotorPAINT mid and dim.  *Kinesin tracking (network)*
runs on auto, so the workflow needs nothing trained: movie 6 end to end in 150 s on gpuvm (mid and dim).

## 9. 2026-12-04 - 06: linking by the states, both ways

**The problem** (Nestor's 15 single-colour kinesin cells, the network's tracks paired with the Gaussian fit's
walkers).  The two layers broke a fitted walker into 3.5 pieces (21 % whole, 77 % split, none missed).  Of the
3 770 breaks between the layers, 93 % were the walker itself called still for a frame or two (`p_still` near the
0.4 threshold), 6 % a longer still piece of it, 1 % a stuck molecule; 88 % of the breaks inside a layer failed the
3-sigma gate on the offsets' heavy tails.  Linked in one layer by the offsets alone, the walkers stay whole but a
crowded field's stuck molecules are chained into false walks.

**How an arm was judged** (benchmarks/kinesin_sim/grid.py, the arms; the tests and their record outside the
repository, `kinesin_singlecolor_compare/judge.py` and its PLAN.md):

* *restore*: breaks cut into true walkers of the cells, the share an arm joins again;
* *cross*: two cells overlaid (one shifted), walkers made of both cells' molecules per 100 walkers, at *Classify
  tracks*' gate 0.3 / 0.5;
* *raw-present*: the frames an arm bridges inside a walker, the share where the raw movie shows a spot (0.10 at
  random places, 0.62 at localizations);
* Nestor's cells: the share of fitted walkers in one network track, pieces per walker;
* the simulations x1 / x2 / x4 (walker recall / precision) and movies 1 - 7 with their shuffled controls, as in §5.

**What was tried.**  Joining the pieces afterwards (`tracking/stitch.py`: one assignment of track ends to starts,
`stitch`; a straight line through both pieces, `stitch_lines`; the pieces' states' model, `stitch_segments`; gaps
filled by still localizations, `fill_gaps`): the best, joins between walkers only plus lines (C2), restored 48 % and
moved Nestor's whole share from 22 to 25 %.  A one-layer linker carrying each track's state (`tracking/states.py`,
`link_states`): restored 83 % and kept half the walkers whole, but crossed 15 walkers in 100 between overlaid cells.
Tuned (a still track waits 2 frames, not 10; the offset check 95 % Gaussian; cost at most 4) 8.3; looking two frames
ahead changed nothing; a veto where x(t), y(t) leave one line cut real walks (whole 0.18); run **both ways**, the
links both make kept (`link_states_both`), 4.7, and at a cost of 3 (O1):

| arm | restore | cross /100 .3 / .5 | raw-present | x1 GFP R/P .3 | x1 GFP R/P .5 | x4 GFP R/P .5 | m1-7 GFP (shuf) .3 / .5 | Nestor whole / pieces |
|---|---|---|---|---|---|---|---|---|
| two layers (A0) | 0.08 | 3.9 / 0.0 | - | 0.53 / 0.79 | 0.48 / 0.91 | 0.24 / 0.84 | 249 (2) / 169 (0) | 0.22 / 3.5 |
| + joins (C2) | 0.48 | 5.5 / 3.5 | 0.84 | 0.56 / 0.78 | 0.49 / 0.90 | 0.26 / 0.79 | 260 (2) / 179 (0) | 0.25 / 3.3 |
| states, forwards (T4, cost 4) | 0.82 | 8.3 / 5.3 | 0.36 | 0.57 / 0.64 | 0.45 / 0.84 | 0.20 / 0.63 | 328 (18) / 170 (0) | 0.54 / 2.1 |
| states, both ways (B1, cost 4) | 0.81 | 4.7 / 3.1 | 0.30 | 0.57 / 0.67 | 0.46 / 0.87 | 0.23 / 0.73 | 264 (10) / 162 (0) | 0.51 / 2.2 |
| **states, both ways, cost 3 (O1)** | 0.80 | 3.5 / 2.6 | 0.41 | 0.57 / 0.74 | 0.47 / 0.88 | 0.23 / 0.74 | 224 (2) / 163 (0) | 0.50 / 2.2 |

(the cross column with *Classify tracks*' gate over all of a track's rows, as measured for every arm -- with
the gate on its moving rows, shipped below, O1 3.9 / 3.0 and B1 5.5 / 3.5; Nestor on the 12 cells every arm has.)  One frame of
memory (gap 1) mixed a little less but restored 62 %; a looser veto still cut walkers (whole 0.32 - 0.41); C2's joins
on top of O1 restored 87 % at 3.1 crossings at gate 0.5.

**Shipped (2026-12-06): O1.**  *Fit moving spots (network)* and *Link tracks*' *predicted offsets* link by the states
both ways (*linker*, `track_net.LinkOptions.states` / ``states_both``, `StateOptions`' defaults), the two layers kept
as *offsets, two layers*.  *Classify tracks* gates on each track's moving rows (*gate on moving rows* on,
`ClassOptions.state_moving`): the states keep a walker's pauses in its track, whose low `p_walk` pulled it under the
gate; the gate stays 0.3, where O1's shuffled controls are as clean as the two layers'.  The cost: the called
walkers' precision on the simulations is 0.03 - 0.05 lower at the lowest density and 0.10 at the highest (gate
0.3: x4 GFP 0.59 against 0.69), where recall rises a little; and a bridged gap shows a spot in the raw movie less
often than C2's joins (0.41 against 0.84) -- some links still cross empty frames.  What is left to try: a check of
the raw movie at a bridged gap, and the states with a joiner as strict as C2's on what both directions leave.

