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
| **the cut** | `smappy/tracking/cut.py`, an option of *Link tracks* (*split at jumps and turns*) | any linker's tracks -- to be checked on *Fit moving spots*' too |
| **the classifier** | *Classify tracks*, a part *network state* shown only when `p_*` columns exist | per class gate and promotion (section 2.3); the still layer's tracks stuck |
| the kinesin chain | `Analysis/Tracking/Workflow/Kinesin tracking` | a second chain with the network fitter in place of *Fit moving spots* |

For a **diffusion project** (stuck and diffusing, one colour, simultaneous excitation): train with walking's share
0; *Fit moving spots (network)* on the whole chip; two-layer linking gives stuck and diffusing tracks; *Classify
tracks* gates them by state; *Tracking analysis* (jumps, D spectrum, HMM) reads `track_id` as it does now.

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
