# netfit with tracks: identity, motion and slots -- the plan (2026-11-30)

Jonas, 2026-11-30, after *Fit moving spots* (`docs/track-fit-plan.md`).  A network that knows which
localizations belong together could separate what a fitter and a linker cannot: a walker passing over a
stuck molecule, two walkers crossing, a molecule that goes dark for a frame -- and keep both tracks
continuous through the overlap.  The simulator knows the answer (`track_id_true`, `state_true`, every
molecule's position in every frame, lit or not), so it can be trained in.  Two or more slots per cell,
which such a network needs, might help DECODE on static data too; this plan tests both.

In the kinesin movies the linker is not where walkers are lost (`benchmarks/kinesin_sim/RESULTS.md` §6):
the fitter kept the density low, because high-density fitting broke down there.  This plan is for the
dense case, where spots within one PSF merge and split.

## 0. What exists, and what it says

* **The time model** (`docs/decode/poc-plan.md`, step 4, 2026-11-16 -- 18): GMN7C, a ConvGRU over 7
  frames, run forward and backward to the middle frame (`network.TimeGRU`), streamed, trained over
  on-times 1 - 3.  It found more close pairs than the frame stack (B7_l3, 100 - 200 nm: 31.7 % against
  18.0 %): time is where the information to separate a pair came from so far, through blinking.
* **Slots were tried and dropped** (poc-plan, "The matched loss: dropped", 2026-11-15): 2 slots per cell
  (`network`'s ``slots``) with SHOT's one-to-one matched loss (`loss.matched_terms`) and a threshold
  extraction (`extract.by_threshold`), 1 frame, static molecules placed at random.  The second slot did
  *not* find the second molecule of a close pair (100 - 200 nm: 5.0 % against 6.6 % for one slot), and
  the threshold extraction pixelated four to six times more (pixel_mod 0.12 against 0.02).  What was not
  tested: slots under the mixture loss alone, with time, on training data rich in close pairs, or with a
  target that tells the two apart.
* **The joint bound** (`training/joint_crlb.py`): the CRLB of every emitter with its overlapping
  neighbours and its frames, the same position shared over a window.  At 50 molecules per 40 x 40 px the
  bound, not the network, was most of the gap to the single-emitter bound.
* **The simulator's ground truth for moving molecules** (`simulate/molecules.py`): per molecule its
  displacement and state each frame, the blur sub-steps within the exposure, its dyes; drawn on the CPU
  in numpy.  netfit's training simulator (`netfit/simulate.py`) draws static, blinking emitters on the
  GPU, and its target is the middle frame's molecules only.

So the question for slots is not "one more output" but **whether the data hold what tells two close
molecules apart, and whether the target asks for it**.  A static pair at 150 nm in one frame may hold
too little; a walker over a stuck molecule holds its motion.

## 1. Is there anything to gain? The bounds first

Cheap, numpy, before any training.  It decides whether slots are worth trying for static DECODE at all,
and how much motion should help.

1. **Static pairs.**  On test set B's close pairs (the mutual nearest bright neighbours of the
   poc-plan's scoring), at 0 - 100, 100 - 200, 200 - 300 nm:
   * the joint bound of each molecule in 1 and in 7 frames (`joint_crlb`, ``context``);
   * an *oracle* two-emitter fit: Spline 3D's model with two emitters, started from the truth, the
     number known -- the share of pairs it finds both of (each within 100 nm of its own) is an upper
     bound on what any network can find.  A one-emitter fit on the same patch, and the likelihood ratio
     between them, says how often two can be told from one at all.
   * Against the network's 3.2 / 6.6 / 13.3 % (1 frame) and its time model's numbers.
2. **Moving pairs.**  The joint bound with a motion model shared over the window: a stuck molecule's
   position one parameter over its frames, a walker's a position and a velocity (and the blur its
   velocity makes), for a walker crossing a stuck molecule and two walkers crossing, at closest
   approaches of 0 - 300 nm, at 1 - 3 frames' on-time.  Against the same pair with no motion model (each
   frame's positions free), which is what a per-frame localizer has.

**Decision**: slots for static DECODE go on (step 6) only if the oracle finds clearly more pairs below
200 nm than the network -- at least twice as many in the 100 - 200 nm bin.  The track work goes on
(steps 2 - 5) if the motion model tightens the crossing pair's bound by at least ~30 % near closest
approach; if it barely does, a network cannot use motion to separate them either, and the plan stops
at step 3's baseline.

## 2. Moving molecules in netfit's simulator

`netfit/simulate.py`, on the GPU, beside the blinking emitters:

* **Kinds of motion**, a share of each per sample: stuck (as now), directed (a constant velocity along
  a random direction with pauses, the walkers' speeds of `molecules.py`'s presets), diffusing (a D per
  molecule).  Kept to these three; the kinetics ported from `molecules.py` in torch, not called from it.
* **Blur**: each spot the sum of K sub-exposure spots along its path (K ~ 5 - 10), as `molecules.py`
  draws it (`camera._draw_many`), through the renderer.
* **Crossings on purpose**: a share of the samples places a mover on a path through a stuck molecule or
  another mover, the closest approach uniform in 0 - 1.5 PSF widths at the window's middle.  Molecules
  placed at random cross rarely.
* **Targets for every frame of the window**, not only the middle: per molecule and frame its position,
  photons, *emitting* (lit, photons in the frame) and *alive* (the molecule there, lit or not), and its
  track id within the sample.  The middle frame's target as now, so every existing loss runs unchanged.
* **Test sets**: B7 and B7_l3 kept, so that nothing costs the static case; new sets M7 (moving,
  density 50) and X7 (crossings), 7 frames, on-times 1 and 3.

## 3. Baselines on moving data, nothing new in the network

Does memory plus moving data alone do it?

* **A**: GMN7C as trained (static), tested on M7 and X7.
* **B**: GMN7C trained on the moving simulation, the same per-frame loss.

Scored as step 4 was (precision 0.97 on bright molecules, 3 seeds, 6 M samples), plus at the crossings:
both molecules found, each within 3x its bound, in the frames of closest approach.  B against A says
whether moving training data is what the network lacked; B on B7 must not lose against GMN7C.

## 4. Offsets to the neighbouring frames

Each component (slot) gets, beside photons, x, y, z and their sigmas:

* **dx, dy to t - 1 and to t + 1**: where this molecule was and will be, each with a sigma -- the
  velocity, which a stuck and a moving molecule at one place do not share;
* **p_prev, p_next**: whether it was there (alive) in that frame.

In the loss these are more dimensions of the same mixture component (`loss.terms`, as the 4Pi phase is
one more factor): a true molecule is explained by a component whose position *and* offsets fit it, the
offset terms masked where the molecule did not exist in that frame, p_prev and p_next a Bernoulli term
each.  Two molecules at one place with different offsets can no longer both be explained by one
component.  This is CenterTrack's displacement (Zhou, Koltun, Krähenbühl 2020,
[arXiv:2004.01177](https://arxiv.org/abs/2004.01177)) inside DECODE's likelihood, no matching step.

Linking from them: greedy, each localization of frame t to the one of t - 1 nearest to its predicted
position, within its offset's sigma.  **C** = B + offsets.  Scored as step 3 and for identity: ID
switches and fragments per track, IDF1, separately at the crossings, against B's localizations linked by
*Link tracks*' linkers (`tracking/link.py`).

## 5. The window's anchor, and alive against emitting

* **Anchor**: each component also predicts its track's mean position over the window, with a sigma.  It
  is defined when the molecule is dark at the middle frame or merged with another, so it holds a track
  together through blinks and overlaps; two localizations belong together when their anchors agree.  A
  position, not an arbitrary id, so it is a regression target -- no pull / push embedding (Newell, Huang,
  Deng 2017) needed.  It needs the frames after t as well as before, which the ConvGRU already reads.
* **Alive and emitting**: the detection map stays *emitting* (what DECODE trains on, photons in the
  frame).  A second probability, *alive*, with a position and a sigma but no photons, lets the network
  carry a track through a dark frame or a merge without inventing a localization.  Downstream, an alive
  row is marked (a column) and kept out of precision and photon statistics.
* Offsets at lags 2 and 4 beside 1, as auxiliary terms: they make the shared features carry motion.

**D** = C + anchor + alive.  Scored as C.

### The motion state as a target (Jonas, 2026-11-30)

Each component also predicts the molecule's motion state -- still, walking, diffusing -- from
`state_true`, which the simulator has per molecule and frame.  Not needed for a track, but a target that
asks the network to tell a stuck molecule from a walker at one place, and to summarise the window's
motion (a steady direction against random steps), which an offset at one lag does not: the persistence
of a track, named.

* **One categorical factor of each component** in the same mixture, as the 4Pi phase is one: the
  component's probability of the true state times its Gaussian, so the component that explains a
  molecule learns its state.  A small weight, so that it shapes the features without competing with the
  positions.
* **The state of the frame, not of the track**: a walker that pauses is still for those frames.  A pause
  and a stuck molecule, and slow diffusion and stillness, may not be told apart within 7 frames; they
  are one class (*still*), or soft labels near the boundary, so the loss does not punish an ambiguity
  the window cannot resolve.
* **Arms**: **B + state** (no offsets: does the class alone give persistence? the cheapest form of the
  whole plan) and **D + state** against D, everything else equal.
* **Scored** on fragments and ID switches per track (the persistence it is for), the crossings, B7 and
  B7_l3 for no loss, and the states' calibration against the truth and against *Classify tracks*
  (`track_classes.classify`).
* **Watched**: (a) the simulation's mix of states and speeds becomes a prior -- detection on B7 and on a
  movie with another mix must not change with the head on or off; (b) positions pulled along the motion
  -- each localization's error autocorrelated along its true track, which biases precision from second
  differences (`track_classes.track_sigma`), compared with and without the head.

## 6. Slots again, with a reason

Only now does a second slot have something to hold: two molecules at one place whose offsets, anchors
or alive states differ.

* **E**: D with 2 slots per cell, under the **mixture** loss (not the matched one, whose threshold
  extraction pixelated), extracted per slot by the mixture's peak and joined by the position-consistency
  merge (poc-plan, 2026-11-15) -- extended to agree on offsets and anchors too, so that a stuck and a
  moving molecule at one place stay two.
* **Static DECODE**, if step 1 found room: GMN7C with 2 slots, mixture loss, on training data enriched in
  close pairs (a share of the samples with a second molecule 0 - 300 nm from a first), scored on B7 and
  B7_l3 by the poc-plan's pairs.

## 7. Into the fitter, only if E or D wins

* The DECODE fitter's `WindowEngine` hands back per localization the offsets, the anchor and *alive*;
  tracks are linked from them across blocks (the overlap of ``2 window`` frames already joins blocks),
  written as `track_id` and a region table, as *Fit moving spots* does (`Result.id_regions`).
* A *tracks* option in the training window's job (`gui/train_window.py`), its motion settings from the
  data (*Classify tracks*' speeds and D, or typed).
* The plugin pages (DECODE, the training window) and `docs/plugin-reference.md` for the new columns.

## 8. Real data

The kinesin movies (`benchmarks/kinesin_sim/RESULTS.md`): walkers per 100 µm² against shuffled frames, and
the blind kymograph test, against *Fit moving spots*.  Then a dense movie, where the fitter broke down --
which one is Jonas's choice (a denser kinesin acquisition, or sptPALM).

## Rules set before the runs

* Kept only if clearly better where it is aimed (crossings, close pairs) **and** no worse on B7 and
  B7_l3 than GMN7C beyond the seeds' spread -- recall, RMSE near focus, pixel_mod.
* pixel_mod under 0.053, the target of the poc-plan.
* 3 seeds, 6 M samples per arm, as step 4; one arm at a time per GPU (gpuvm, decodebox).
* Training time compared as epochs to a target times seconds per epoch on one idle GPU.

## SPTnet, for comparison

SPTnet (Bi, ..., Huang 2025, [bioRxiv 10.1101/2025.02.04.636521](https://doi.org/10.1101/2025.02.04.636521);
code MIT, [HuanglabPurdue/SPTnet](https://github.com/HuanglabPurdue/SPTnet); a Purdue patent application on
the principle) predicts whole tracks from raw frames: DETR-style queries over 30 frames of 64 x 64 px,
each a presence and a position per frame plus D and a Hurst exponent; Hungarian matching of whole
tracks, Euclidean position error, the D and H errors scaled by their CRLB; trained on fractional
Brownian motion with blur from sub-exposures.  It has no photometry (each video min-max normalised), no
per-localization uncertainty, positions regressed over the whole tile (`tanh`), and large movies tiled
and stitched.  Borrowed here: presence per frame within a window (*alive*), CRLB-scaled losses for any
motion head, the blur from sub-exposures (which `molecules.py` has).  Not borrowed: queries and tiles,
which do not scale to a dense, large field, and fBm as the only motion.  If E wins, SPTnet retrained on
our PSF and walkers is the published baseline to compare against.

## Status: the overnight run (2026-11-30 -- 12-01)

Jonas asked for the pilot to go on unattended, and for 2D throughout ("most data we use is 2D: molecules in
3D, no astigmatism, a Gaussian model").  Every arm is therefore run twice: 3D (astigmatic, `beads_pupil.h5`,
z +-800 nm, comparable with B7 and GMN7C) and 2D (`calibrate.gaussian_psf`, widths 100 - 220 nm on
117 x 127 nm pixels, z the width less 160 nm, +-60 nm; job names end in `g`).

**Built** (on `claude/netfit-tracks`):

* `netfit/motion.py`, step 2: tracked molecules beside the blinkers (15 alive per 40 x 40 px, alive 4 - 40
  frames, dark in a frame with p 0.1; still / walking 0.2 - 1.5 px a frame with pauses / diffusing 0.2 - 1.2 px
  a frame, 0.3 / 0.5 / 0.2), blurred over 5 substeps, crossings planted in half the movies; each target's
  track over the window in `Batch.motion` and the test sets.  The blinkers' density is lowered to 35 in the
  moving arms so the total stays about 50.
* `network`'s ``track`` and `loss`'s track factors, steps 4 - 5: offsets to t -+ 1 with sigmas, presence at
  t -+ 1, the motion state, offsets at lag 2, the window anchor -- channels after all the others, one slot.
  Not built yet: *alive* for dark molecules (needs dark targets in the simulator), slots with tracks (step 6).
* Test sets (2048 samples of 64 x 64, 7 frames): M7 (moving), X7 (3 - 5 planted crossings a movie), and
  B7g, M7g, X7g in 2D.  Their CRLB columns treat a blurred spot as still -- a reference, not a bound.
* `benchmarks/decode/tracks/`: `trk_eval.py` (recall and RMSE by state, close pairs with motion found both,
  association to t - 1 against the true t - 1 positions, offsets' RMSE, state confusion; at each model's
  best-Jaccard threshold on bright molecules -- precision 0.97 is out of reach on moving data for a static
  model), `crossing_bound.py`, `pair_oracle.py`.

**Step 1, the bounds** (2D, Gaussian PSF of 1.3 px):

* *Crossing pair* (`crossing_bound.py`; 2000 photons, background 50, a still molecule and a walker at 0.5 -
  1 px a frame, 7 frames): the lateral CRLB at the middle frame is 555 - 2200 nm at closest approach 0, 80 -
  98 nm at 100 nm and 30 nm at 200 nm for one frame alone; with the motion model (the still one a position,
  the walker a position and a velocity) 6 - 9 nm at every approach (4.3 nm isolated, the window's pooling).
  The rule (>= 30 % tighter) passes by orders of magnitude: steps 2 - 5 go on.  It assumes the motion
  model known exactly.
* *Static pairs* (`pair_oracle.py`; one frame, 2D, B's photons 7000 +- 3000, background 20 - 200, an isolated
  pair): a one- against two-emitter likelihood test with 0.5 % single molecules split finds both of
  30 / 79 / 92 % of pairs 0-100 / 100-200 / 200-300 nm apart -- from the truth and from a split search
  alike.  The network found 3 / 7 / 13 % (astigmatic 3D, density 50, poc-plan 2026-11-15).  The fair
  comparison, the 2D static network (`TRK_Ag_s0`) on B7g with the same pair rule, is queued; if it stays
  far below, slots have room in static DECODE (step 6's second half).

**Arm A** (GMN7C_s0, trained static, 3D), at its best-Jaccard threshold:

| | M7 | X7 |
|---|---|---|
| recall: blinkers / still tracked / walking / diffusing | 0.66 / 0.82 / 0.79 / 0.80 | 0.65 / 0.81 / 0.77 / 0.79 |
| lateral RMSE nm: still / walking / diffusing | 57 / 88 / 78 | 58 / 89 / 79 |
| close moving pairs found both, 0-100 / 100-200 / 200-300 nm | 19 / 25 / 32 % | 18 / 25 / 30 % |
| association to t - 1 (its position as the guess): all / moving / in close pairs | 0.96 / 0.92 / 0.86 | 0.95 / 0.90 / 0.84 |

*Static pairs in 3D* (`pair_oracle_3d.py`, the astigmatic spline, B's ranges, each molecule at its own z): the
split search finds both of 52 / 57 / 63 % (the oracle 58 / 68 / 72 %) -- different z separates many pairs
even below 100 nm.  Against the network's 3 / 7 / 13 % in one frame and GMN7C's 6 / 14 / 24 % in seven
(B7, the poc's rule): static DECODE has much room for close pairs in 3D too.

**Arms B and C** (3D, 1 seed), beside A:

| | A (static) | B (moving data) | C (+ offsets, presence; joint) |
|---|---|---|---|
| Jaccard B7 / M7 / X7 | 0.568 / 0.604 / 0.599 | 0.547 / 0.629 / 0.625 | 0.508 / 0.575 / 0.570 |
| lateral RMSE nm, M7: still / walking / diffusing | 57 / 88 / 78 | 56 / 67 / 67 | 58 / 67 / 68 |
| recall M7: still tracked / walking / diffusing | 0.82 / 0.79 / 0.80 | 0.83 / 0.81 / 0.82 | 0.79 / 0.77 / 0.77 |
| close moving pairs found both, M7: 0-100 / 100-200 / 200-300 | 19 / 25 / 32 % | 21 / 29 / 38 % | 16 / 22 / 31 % |
| association to t - 1, M7: moving / in close pairs | 0.92 / 0.86 | 0.93 / 0.88 | 0.95 / 0.91 |
| movie: Jaccard; links precision / recall; at encounters | 0.62; 0.90 / 0.91; 0.85 / 0.89 | 0.66; 0.91 / 0.96; 0.86 / 0.94 | 0.63; 0.91 / 0.95 (offsets 0.91 / 0.96); 0.86 / 0.93 |

* **Moving molecules in the training data are the gain**: the walkers' error 88 -> 67 nm, the diffusers'
  78 -> 67, more moving pairs found, link recall 0.91 -> 0.96 on the movies.  B7 drops 0.02 (B trains on 35
  blinkers per 40 x 40 px, not 50).
* **Joint track factors cost detection** (Jaccard -0.05 everywhere, as the training curve said) and buy
  better association to t - 1 (moving 0.93 -> 0.95, close pairs 0.88 -> 0.91), but on the movies linking by
  the offsets is no better than by nearest neighbour.  The offsets' error on moving molecules is 70 nm, as
  large as most steps.  By the rule set before, C is not kept.
* **The queues were changed** (20:20): the joint arms Cs, D, Dg, Csg, Bs dropped (Cs stopped at its start,
  `_stopped_TRK_Cs_s0`); now gpuvm Ag -> Bg -> Ddg -> Pg -> S2g -> Eg, decodebox Dd -> Dw -> E -> S2.
  Dd trains the same outputs as D on the position mixture's responsibilities held fixed (`loss`'s
  ``"joint": false``), so detection learns as in B; Dw keeps them joint at a tenth of the weight; E is D with
  two slots, joint (the slots need the factors in the mixture to tell two molecules apart).

**Dd stopped, the track sigmas' floor** (21:05): Dd (detached) stalled at Jaccard 0.44 by epoch 46 (B 0.61),
its axial RMSE 95 nm and its test loss rising.  The track sigmas had the positions' floor, 0.001 px; a still
molecule's offset is exactly 0, so their sigma went to the floor and every small error became a huge
gradient into the shared network -- likely C's cost too.  `network`'s ``sigma_floor_px`` (0.05 px, ~6 nm)
in the new arms Dd2, Dw2, E2 (and Dd2g, E2g); the queues now gpuvm Ag -> Bg -> Dd2g -> Pg -> S2g -> E2g,
decodebox Dd2 -> Dw2 -> E2 -> S2.

**Arm Ag** (2D, trained static, as GMN7C on the Gaussian PSF):

| | B7g | M7g | X7g |
|---|---|---|---|
| Jaccard / lateral RMSE nm / pixel_mod | 0.870 / 32.2 / 0.013 | 0.828 / 38.1 / 0.004 | 0.824 / 39.9 / 0.010 |

* On moving data: recall 0.93 - 0.97 in every state; lateral RMSE still 21, walking 55, diffusing 46 nm --
  blur costs more than in 3D, relatively; close moving pairs found both 37 / 58 / 69 %; association to t - 1
  moving 0.93, in close pairs 0.89; movie links 0.89 / 0.91, at encounters 0.84 / 0.90.
* **Static pairs on B7g by the poc's rule: 40 / 72 / 90 %**, singles split 1.8 % -- near the one-frame oracle
  (30 / 79 / 92 %, isolated pairs; the network reads 7 frames and so has blinking besides).  In 2D the network
  already separates close static pairs about as well as a fit can: slots have little room there.  The room
  is in 3D (6 / 14 / 24 % against 52 / 57 / 63 %), where z separates pairs the network does not.


**Arm Bg** (2D, moving data, no track outputs), beside Ag:

| 2D | Ag (static) | Bg (moving data) |
|---|---|---|
| Jaccard B7g / M7g / X7g | 0.870 / 0.828 / 0.824 | 0.862 / 0.904 / 0.899 |
| lateral RMSE nm, M7g: still / walking / diffusing | 21 / 55 / 46 | 18 / 26 / 27 |
| recall M7g: walking / diffusing | 0.94 / 0.95 | 0.97 / 0.97 |
| close moving pairs found both, M7g: 0-100 / 100-200 / 200-300 | 37 / 58 / 69 % | 48 / 70 / 81 % |
| movie: Jaccard; links precision / recall; at encounters | 0.84; 0.89 / 0.91; 0.84 / 0.90 | 0.91; 0.91 / 0.97; 0.87 / 0.95 |

In 2D the moving training data more than halve the walkers' error and cost the static set 0.008 in
Jaccard: the strongest result of the night so far, and with no new output at all.  **Dd2** (3D, detached,
the floor) learnt detection as B did (Jaccard 0.618 at the last epoch against B's 0.63): the floor was the
detached arm's problem.

**Arm Dd2** (3D; offsets, presence, state, lag 2, anchor; detached; floor 0.05 px), beside B:

| 3D | B | Dd2 |
|---|---|---|
| Jaccard B7 / M7 / X7 | 0.547 / 0.629 / 0.625 | 0.542 / 0.619 / 0.615 |
| lateral RMSE nm, M7: still / walking / diffusing | 56 / 67 / 67 | 57 / 65 / 68 |
| close moving pairs found both, M7 | 21 / 29 / 38 % | 19 / 27 / 36 % |
| association to t - 1, M7: moving / in close pairs | 0.93 / 0.88 | 0.96 / 0.92 |
| offsets' RMSE: moving / still; state accuracy | - | 61 / 13 nm; 0.89 |

* The track outputs now cost little detection (-0.01) and cut the association errors in close pairs by a
  third (12 -> 8 %).  The state is right for 89 %: a diffuser is mostly read as still (6243 of 14163 in M7)
  -- its 7-frame window cannot tell slow diffusion from stillness, as the plan expected.
* **On the movies the offsets do not link better than a well-chosen gate.**  Linking by nearest neighbour
  within 2.5 px: precision 0.912, recall 0.960; by the offsets 0.913 / 0.964; by the offsets within 3 of
  their predicted sigmas 0.958 / 0.867 -- and by nearest neighbour within 0.75 px 0.957 / 0.863, the same.
  Counting only detections within 60 nm of their molecule (matching noise out): 0.956 nearest, 0.958 offsets,
  0.985 sigma-gated.  At these speeds (walkers <= 1.5 px a frame, spacing larger) the links are limited by
  detection -- a partner missing at t - 1 -- not by where the molecule went, and a tight gate handles that
  as the sigmas do.  The offsets should matter where molecules move further than they are apart: **Dd2fg**
  (2D, walkers 0.5 - 3 px a frame, diffusion to 2 px) is queued to test that.


**Arm Dd2g** (2D, as Dd2), beside Bg -- **in 2D the track outputs pay**:

| 2D | Bg | Dd2g |
|---|---|---|
| Jaccard B7g / M7g / X7g | 0.862 / 0.904 / 0.899 | 0.861 / 0.905 / 0.900 |
| lateral RMSE nm, M7g: still / walking / diffusing | 18 / 26 / 27 | 18 / 24 / 28 |
| association to t - 1, M7g: moving / in close pairs | 0.935 / 0.905 | 0.973 / 0.950 |
| offsets' RMSE moving / still; state accuracy | - | 43 / 10 nm; 0.94 |
| movie links P / R: nearest 2.5 px | 0.909 / 0.971 | 0.908 / 0.971 |
| nearest 0.75 px (at encounters) | 0.966 / 0.883 (0.942 / 0.861) | 0.966 / 0.882 (0.943 / 0.859) |
| sigma-gated offsets (at encounters) | - | **0.968 / 0.935 (0.946 / 0.895)** |

Detection unchanged, association errors halved, and on the movies the sigma-gated offsets keep the tight
gate's precision with 5 points more recall (3.4 at encounters) -- where in 3D they only matched it.  The 2D
offsets are more exact (43 nm against 61 in 3D on moving molecules), so their sigmas say more.  The movie
table of every arm (rescored with the tight gate, 2026-12-01 00:30) is in `collect.py`'s output.

**Arm Dw2** (3D, joint at a tenth of the weights, floor 0.05 px): Jaccard B7 / M7 0.539 / 0.619 (Dd2 0.542 /
0.619), lateral RMSE still / walking / diffusing 55 / 65 / 66 nm (Dd2 57 / 65 / 68), association moving /
pairs 0.949 / 0.908 (Dd2 0.960 / 0.921), offsets' RMSE 70 nm (Dd2 61), state 0.86 (0.89); on the movies its
sigma gate keeps less recall (0.787 at precision 0.961).  With the floor, a light joint loss costs no
detection either; detached trains the track outputs better, so it stays the choice with one slot.  The
slots (E2) need the joint form: only factors inside the mixture can tell two molecules of one cell apart.

**Arm S2** (3D, static; 2 slots under the mixture, `slot_peak`; 30 % of the blinkers with a partner 0 - 300 nm
away, lit together), by the poc's pair rule on B7 (precision 0.97 on bright molecules):

| 3D, B7 | GMN7C | S2 | one-frame fit (search) |
|---|---|---|---|
| close pairs found both, 0-100 / 100-200 / 200-300 nm | 5.7 / 13.7 / 24.2 % | 10.9 / 18.1 / 27.4 % | 52 / 57 / 63 % |
| isolated molecules split | 0.70 % | 0.26 % | (0.5 % by its cut) |
| Jaccard / lateral RMSE / pixel_mod (standard score) | 0.568 / 60.5 / 0.020 | 0.557 / 58.8 / 0.042 | |

Twice the pairs below 100 nm, fewer false splits, 0.01 Jaccard and more pixelation for it -- the first
slots that find second molecules (the matched loss's found fewer, 2026-11-15) -- but far from the fit.
Whether the second slot or the pairs in the training did it: arm P (one slot, the same pairs) on decodebox.

**Arm Dd2fg** (2D, as Dd2g, trained on fast motion: walkers 0.5 - 3 px a frame, diffusion to 2 px; its movies
drawn with the same fast motion) -- **where molecules move further, the offsets win outright**:

| 2D fast movies | link precision / recall | at encounters |
|---|---|---|
| nearest within 2.5 px | 0.889 / 0.938 | 0.838 / 0.906 |
| nearest within 1 px | 0.953 / 0.851 | 0.923 / 0.822 |
| nearest within 0.75 px | 0.962 / 0.822 | 0.936 / 0.794 |
| offsets, within 2.5 px | **0.905 / 0.970** | **0.864 / 0.948** |
| offsets within 3 of their sigmas | **0.944 / 0.929** | **0.910 / 0.886** |

Ungated the offsets beat nearest neighbour in precision and recall at once; gated they keep 8 points more
recall than a 1 px gate for a point of precision.  On the standard (slow) sets the fast-trained network
costs little: Jaccard B7g / M7g 0.854 / 0.896 (Dd2g 0.861 / 0.905), association moving / pairs 0.973 / 0.948.

**Arm E2** (3D, D's outputs with two slots, joint at full weight, floor 0.05 px) -- **not kept**: Jaccard B7 /
M7 0.500 / 0.562 (Dd2 0.542 / 0.619), close moving pairs found both 14 / 22 / 30 % (Dd2 19 / 27 / 36 %),
association moving / pairs 0.954 / 0.912 (Dd2 0.960 / 0.921); its pixel_mod is low (0.005 - 0.008).  The
full-weight joint factors cost detection as C's did, and the second slot finds no crossing partner for it.
E2g (2D, the same) was stopped at its start (`_stopped_TRK_E2g_s0`) for **E2wg**: two slots, joint at a tenth
of the weights, which with one slot (Dw2) cost no detection.  The queues now: gpuvm E2wg -> Dd2g_s1;
decodebox P -> Bg_s1.

**Arm P** (3D, static, one slot, the same close pairs in the training as S2) -- **the pairs in the training did
it, not the second slot**:

| 3D, B7 (poc's pair rule) | pairs found both 0-100 / 100-200 / 200-300 nm | isolated split | Jaccard / pixel_mod |
|---|---|---|---|
| GMN7C | 5.7 / 13.7 / 24.2 % | 0.70 % | 0.568 / 0.029 (pairs scorer's) |
| P (1 slot, pairs) | 10.2 / 17.8 / 26.8 % | 0.67 % | 0.563 / 0.024 |
| S2 (2 slots, pairs) | 10.9 / 18.1 / 27.4 % | 0.26 % | 0.557 / 0.045 |

Close static pairs lit together in a share of the training samples (`SimulationSettings.pairs`: 30 % of the
blinkers, 0 - 300 nm) nearly double the pairs DECODE finds below 100 nm with no change to the network; the
second slot adds under a point and fewer false splits, and pixelates more.  A cheap step for DECODE itself
(to check in 2D and on real data) -- still far from what a fit finds (52 / 57 / 63 %).  **P_s1**: 8.8 / 16.3 /
25.5 %, isolated split 0.62 %, Jaccard 0.562; GMN7C_s2 6.3 / 14.9 / 25.5 %.  Over two seeds each, the pairs
in the training add 3 - 4 points below 100 nm and 2 - 3 at 100 - 200 nm, for -0.005 in Jaccard.  **S2_s1**:
12.3 / 19.8 / 29.2 %, isolated split 0.36 %, Jaccard 0.552, pixel_mod 0.041.  Over two seeds each the second
slot adds about 2 points in every bin (S2 11.6 / 19.0 / 28.3 % against P 9.5 / 17.1 / 26.2 %, more than the
seeds' spread of ~1.4) and halves the false splits (0.31 against 0.65 %), for -0.01 in Jaccard and more
pixelation.

**Arm E2wg** (2D, two slots, joint at a tenth of the weights, floor) beside Dd2g: Jaccard B7g / M7g 0.860 /
0.904 (0.861 / 0.905), lateral RMSE still / walking / diffusing 18 / 25 / 28 nm (18 / 24 / 28), close moving
pairs found both 49 / 71 / 81 % (49 / 71 / 81 %), association moving / pairs 0.962 / 0.939 (0.973 / 0.950),
offsets' RMSE 63 nm (43), movie sigma-gated links 0.969 / 0.925 (0.968 / 0.935).  With light weights two slots
cost no detection, but **the second slot finds no more crossing partners** -- as for static pairs (arm P), the
gain is not in the slot.  Its offsets are less exact than the detached arm's: joint training, even light,
trains them worse.

**Seeds**: Bg_s1 reproduces Bg_s0 -- Jaccard B7g / M7g 0.861 / 0.905 (0.862 / 0.904), walkers 26.0 nm (25.5),
close moving pairs 49 / 71 / 81 % (48 / 70 / 81 %), association 0.936 / 0.905 (0.935 / 0.905), movie links
identical to the third decimal.  Dd2g_s1 reproduces Dd2g_s0 -- M7g Jaccard 0.903 (0.905), association moving /
pairs 0.974 / 0.952 (0.973 / 0.950), state 0.942 (0.941), movie sigma-gated links 0.969 / 0.935 (0.968 / 0.935).
The spread between seeds is far below the effects reported here.

## Conclusions of the night (2026-12-01, 05:30; Bg and Dd2g on two seeds each)

1. **Moving molecules in the training data are the large, cheap gain.**  The same network trained on
   simulations with walkers and diffusers (arm B / Bg) localizes moving molecules far better -- walkers 88 ->
   67 nm in 3D, 55 -> 26 nm in 2D -- finds more close moving pairs, and links better on movies, at a small cost
   on static data (Jaccard -0.02 in 3D, -0.008 in 2D).  No new output is needed.  For tracking data, DECODE
   and netfit should be trained with motion (`SimulationSettings.motion`).
2. **Track outputs work once trained detached and with a floor on their sigmas** (Dd2, Dd2g): no cost in
   detection, association errors halved in 2D (a third in 3D), the motion state right for 89 - 94 %.  On
   movies the offsets link better than nearest neighbour in 2D (5 points of recall at equal precision) and
   clearly so for fast motion (Dd2fg: better precision and recall at once); in 3D at slow speeds a tight
   fixed gate does as well.
3. **What did not work**: track factors inside the mixture at full weight (C, E2: detection -0.05); without the
   floor on the track sigmas (Dd: stalled); two slots for crossings (E2, E2wg: no more partners found).
4. **Static close pairs**: training with close pairs lit together (`SimulationSettings.pairs`) nearly doubles
   the pairs found below 100 nm in 3D on one seed, +3 - 4 points over two (5.7 - 6.3 -> 8.8 - 10.2 %); the
   second slot adds about 2 points more in every bin and halves the false splits, for -0.01 Jaccard and more
   pixelation (two seeds each).  The fit it is compared with is optimistic (an isolated pair, one frame,
   started near the truth), so the gap to it is overstated.  In 2D the network
   is already near a two-emitter fit; in 3D it stays far below one (52 / 57 / 63 %) -- the room for slots, or
   for something else, is there.
5. **The bounds say much more is possible**: for a crossing pair a motion model holds the CRLB at 6 - 9 nm
   where one frame gives 80 - 2200 nm, and the offsets' error (43 nm in 2D, 61 nm in 3D on moving molecules)
   is far above that -- the network uses only a little of the motion.

**Proposed next steps** (for Jonas to choose): (a) real data -- the kinesin movies, Bg / Dd2g against *Fit
moving spots*; (b) a tracker from the outputs over whole movies (offsets plus the anchor to bridge gaps) and a
`track_id` from the DECODE fitter; (c) motion and close pairs as options of the training window, the pairs on
by default if a second seed and real data agree; (d) why the 3D offsets are worse, and longer windows for
the motion model; (e) *alive* for dark molecules, not built yet.

## Against Fit moving spots (2026-12-01, started 09:00)

Jonas: today's kinesin workflow (*Fit moving spots*, `plugins/fit_tracks.py`) is the baseline -- on simulations,
when and by how much does netfit beat it as the data get denser?  And netfit trained for the real movies.

* **Simulations**: the kinesin preset (`Kinesin tracking (two colours)`) with the walkers', stuck and diffusing
  molecules' densities x1, x2, x4 (`benchmarks/kinesin_sim/density_compare.py simulate`), seed 1.
* **Baseline**: Fit moving spots on each, two channels right-left mirrored, alternating excitation, beads none
  (each half where the chip has it).
* **netfit**: one model per half, trained for that half's colour in its own frames
  (`benchmarks/decode/tracks/kinesin/make_kin.py`): the Fusion BT's 0.24 e-/ADU, offset 100, read noise 5.6 e-,
  no EM; 105.6 nm pixels; a Gaussian PSF of 100 - 230 nm (half 0) / 105 - 240 nm (half 1), the defocused
  preset's; photons 200 - 8000 on 250 - 800 a pixel (half 0) and 30 - 600 on 5 - 30 (half 1), checked against
  movie 6's own frames inside the lit discs; the motion per own frame (100 ms) -- walkers 0.15 - 1.2 px, pauses
  0.03 / 0.1, diffusers 0.3 - 1.5 px, the exposure half the interval (`motion`'s ``exposure`` 0.5); 25 tracked and
  10 blinking molecules per 40 x 40 px.  KB (moving data) and KD (+ track outputs, detached, floor) per half.
* **Scored** by `score_baseline.score` per half in its own frames inside its lit disc: each method's own tracks
  (Fit moving spots' linker; netfit's offsets, gated by their sigmas), and both through the scorer's filter,
  `compare.walkers`' linker and walking test (the localizer alone).  On movie 6, `compare.real_stats`: walkers
  per 100 um^2 against the same with the frames shuffled.

**Fit moving spots at x1** (shared linking): GFP in-focus walker recall 0.32, precision 0.40; far-red 0.24, 0.49
-- as `RESULTS.md` found on its simulations.

**Fit moving spots across density** (`density_table.py`):

| density | method | how | GFP true / 100 um2 | GFP recall / precision / called | far-red true / 100 um2 | far-red recall / precision / called |
|---|---|---|---|---|---|---|
| x1 | fms | own tracks | 154 | 0.35 / 0.40 / 402 | 96 | 0.35 / 0.47 / 178 |
| x1 | fms | shared linking | 154 | 0.32 / 0.40 / 377 | 96 | 0.24 / 0.49 / 110 |
| x2 | fms | own tracks | 311 | 0.20 / 0.32 / 583 | 203 | 0.23 / 0.41 / 265 |
| x2 | fms | shared linking | 311 | 0.20 / 0.33 / 556 | 203 | 0.17 / 0.44 / 183 |
| x4 | fms | own tracks | 629 | 0.07 / 0.20 / 678 | 398 | 0.11 / 0.29 / 341 |
| x4 | fms | shared linking | 629 | 0.07 / 0.21 / 619 | 398 | 0.10 / 0.33 / 255 |

It falls off steeply: the GFP half's in-focus recall 0.35 -> 0.20 -> 0.07 and precision 0.40 -> 0.32 -> 0.20 from
x1 to x4.  On movie 6 (`compare.real_stats` on its localizations): GFP 58.1 walkers per 100 um^2 against 23.5 with
the frames shuffled, far-red 19.2 against 3.8.

**netfit KB (moving data, no track outputs) against Fit moving spots** -- both halves' models
(`KB0_s0`, `KB1_s0`), 6 M samples:

| density | method | how | GFP true / 100 um2 | GFP recall / precision / called | far-red true / 100 um2 | far-red recall / precision / called |
|---|---|---|---|---|---|---|
| x1 | fms | own tracks | 154 | 0.35 / 0.40 / 402 | 96 | 0.35 / 0.47 / 178 |
| x1 | fms | shared linking | 154 | 0.32 / 0.40 / 377 | 96 | 0.24 / 0.49 / 110 |
| x1 | netfit_KB0_s0 | shared linking | 154 | 0.46 / 0.39 / 574 | 96 | 0.31 / 0.51 / 142 |
| x2 | fms | own tracks | 311 | 0.20 / 0.32 / 583 | 203 | 0.23 / 0.41 / 265 |
| x2 | fms | shared linking | 311 | 0.20 / 0.33 / 556 | 203 | 0.17 / 0.44 / 183 |
| x2 | netfit_KB0_s0 | shared linking | 311 | 0.31 / 0.36 / 825 | 203 | 0.22 / 0.46 / 236 |
| x4 | fms | own tracks | 629 | 0.07 / 0.20 / 678 | 398 | 0.11 / 0.29 / 341 |
| x4 | fms | shared linking | 629 | 0.07 / 0.21 / 619 | 398 | 0.10 / 0.33 / 255 |
| x4 | netfit_KB0_s0 | shared linking | 629 | 0.14 / 0.25 / 1005 | 398 | 0.11 / 0.33 / 303 |

* **GFP half: netfit wins at every density, more as it gets denser.**  Through the same linking and walking
  test, in-focus recall 0.46 / 0.31 / 0.14 against 0.32 / 0.20 / 0.07 (x1 / x2 / x4) at equal or better precision;
  against Fit moving spots' own pipeline (0.35 / 0.20 / 0.07) +30 %, +55 %, x2.
* **Far-red half (~120 photons): level with Fit moving spots' own pipeline.**  netfit with the shared linker
  beats Fit moving spots' localizations through the same linker (0.31 / 0.22 / 0.11 against 0.24 / 0.17 / 0.10),
  but Fit moving spots' own motion filter and admission bring its end-to-end recall to 0.35 / 0.23 / 0.11.  The
  dim walkers are lost at linking, which netfit's offsets (KD, queued) or a motion-aware joiner should address.
* **Movie 6** (`compare.real_stats`, walkers per 100 um^2, frames shuffled in brackets): Fit moving spots GFP 58.1
  (23.5), far-red 19.2 (3.8); netfit GFP 126.4 (50.2), far-red 23.6 (3.2).  Above chance: GFP ~76 against ~35,
  far-red ~20 against ~15.  netfit returns 2.5 times the localizations in GFP (1.08 against 0.42 per frame and
  um^2), so its chance count rises too; the excess is the measure.
* Where netfit's walkers are lost (x1, GFP): most in-focus walkers it misses are localized and linked but not
  called walkers -- the linking and the walking test, not the localization, are now the limit.

**netfit KD (+ track outputs, detached, floor) -- its own tracks, linked by the predicted offsets** (each own
frame's detections to the previous own frame's, one to one within 3 of the offsets' sigmas, `density_compare.
_offset_tracks`), and through the shared linking:

| in-focus recall / precision | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red |
|---|---|---|---|---|---|---|
| Fit moving spots, own tracks | 0.35 / 0.40 | 0.35 / 0.47 | 0.20 / 0.32 | 0.23 / 0.41 | 0.07 / 0.20 | 0.11 / 0.29 |
| netfit KB, shared linking | 0.46 / 0.39 | 0.31 / 0.51 | 0.31 / 0.36 | 0.22 / 0.46 | 0.14 / 0.25 | 0.11 / 0.33 |
| netfit KD, shared linking | 0.49 / 0.42 | 0.34 / 0.52 | 0.32 / 0.37 | 0.26 / 0.50 | 0.14 / 0.27 | 0.14 / 0.39 |
| **netfit KD, own tracks** | **0.61 / 0.40** | **0.58 / 0.42** | **0.46 / 0.35** | **0.44 / 0.36** | **0.24 / 0.30** | **0.28 / 0.29** |

* **Linked by its own offsets, netfit finds 1.7 - 3.4 times as many in-focus walkers as Fit moving spots** in both
  halves at every density, at the same precision in GFP and 0.05 lower in far-red at x1 - x2 (equal at x4).  The
  far-red gap that KB left (dim walkers lost at the linking) closes: 0.58 against 0.35 at x1.
* The offsets matter more here than on netfit's own simulations: in these dim, crowded movies a walker's
  neighbours are within the nearest-neighbour gate in many frames, and its dim frames are kept by the sigma
  gate rather than lost.  Through the shared linker KD and KB are about the same (KD a little better).
* **Movie 6** by `compare.real_stats` (the shared linker): KD 126.6 (50.8) GFP, 23.2 (2.2) far-red, the same as KB.
  **With KD's own offset-linked tracks** (`density_compare.py real_own`: `score_baseline.walking_of` on the track
  ids in each lit disc; the control each half's own frames shuffled before the network reads them): GFP 186.4
  walkers per 100 um^2 (shuffled 102.0), far-red 67.4 (15.9).  Above chance ~84 and ~52 against Fit moving spots'
  ~35 and ~15: 2.4 and 3.4 times, as on the simulations.  But in GFP the control is high too -- a background of
  ~500 photons a pixel and a crowded field, where the offsets also chain chance spots -- so its movie / shuffled
  ratio is 1.8 against Fit moving spots' 2.5: many more walkers, less specific.  Worth a look by eye (kymographs of
  a sample) before the GFP number is trusted; far-red is clean (67 against 16).
* Caveats: one seed per model; own-track scoring counts every localization of a track (no quality filter), so
  the two methods' own-track numbers each carry their own pipeline's choices; the walking test is
  `score_baseline`'s for both.

**How long are the chance walkers?** (`real_lengths.py`; the walking test only, not *Classify tracks*; L the
localizations of a walker in its own frames):

| GFP, walkers per 100 um^2 | L >= 5 | 8 | 10 | 15 | 20 | median L |
|---|---|---|---|---|---|---|
| netfit own tracks | 186 | 150 | 119 | 61 | 34 | 11 |
| netfit, shuffled | 102 | 48 | 29 | 9 | 3 | 7 |
| Fit moving spots own tracks | 69 | 52 | 42 | 23 | 13 | 11 |
| netfit movie / shuffled | 1.8 | 3.1 | 4.2 | 6.4 | 11 | |

| far-red | L >= 5 | 8 | 10 | 15 | 20 | median L |
|---|---|---|---|---|---|---|
| netfit own tracks | 67 | 56 | 47 | 28 | 18 | 13 |
| netfit, shuffled | 16 | 7 | 4 | 1 | 0.4 | 7 |
| Fit moving spots own tracks | 28 | 20 | 16 | 10 | 4 | 10 |
| netfit movie / shuffled | 4.2 | 7.9 | 12 | 29 | 45 | |

The chance walkers are short (median 7): from L >= 10 the GFP control falls to 29 while netfit's excess stays ~90,
the ratio 1.8 -> 4.2 (far-red 4 -> 12); netfit still finds ~2.8 / 3 times Fit moving spots' count.  Open: a
shuffled control for Fit moving spots' own tracks, *Classify tracks* on both, and the length cut scored against the
truth on the simulations.

### The whole workflow through *Classify tracks* (experiment 1, 2026-12-01 afternoon)

Jonas: what counts is the entire workflow -- the fitter's localizations and outputs, a linker that uses them, and
*Classify tracks* classifying again; which parts sit in the linker and which in the classifier is ours to choose,
and the classifier may grow to join, split, and take localizations from other tracks at crossings.  Experiment 1:
each method's own tracks through *Classify tracks* version 3 (`density_compare.py classify`, `score_baseline`'s
``KINESIN_WALK_TEST=classify``) -- Fit moving spots' linker; netfit KB linked by *Link tracks*' linker with Fit moving
spots' settings; netfit KD's offset tracks -- the class walker scored against the truth:

| density | method | how | GFP true / 100 um2 | GFP recall / precision / called | far-red true / 100 um2 | far-red recall / precision / called |
|---|---|---|---|---|---|---|
| x1 | fms | own tracks, classified | 154 | 0.22 / 0.50 / 208 | 96 | 0.29 / 0.64 / 106 |
| x1 | netfit_KB0_s0 | own tracks, classified | 154 | 0.43 / 0.50 / 399 | 96 | 0.28 / 0.55 / 111 |
| x1 | netfit_KD0_s0 | own tracks, classified | 154 | 0.52 / 0.50 / 598 | 96 | 0.55 / 0.40 / 415 |
| x2 | fms | own tracks, classified | 311 | 0.14 / 0.36 / 330 | 203 | 0.20 / 0.54 / 167 |
| x2 | netfit_KB0_s0 | own tracks, classified | 311 | 0.27 / 0.44 / 591 | 203 | 0.20 / 0.60 / 166 |
| x2 | netfit_KD0_s0 | own tracks, classified | 311 | 0.41 / 0.46 / 981 | 203 | 0.43 / 0.38 / 672 |
| x4 | fms | own tracks, classified | 629 | 0.04 / 0.20 / 337 | 398 | 0.07 / 0.30 / 182 |
| x4 | netfit_KB0_s0 | own tracks, classified | 629 | 0.10 / 0.28 / 662 | 398 | 0.10 / 0.38 / 231 |
| x4 | netfit_KD0_s0 | own tracks, classified | 629 | 0.21 / 0.35 / 1207 | 398 | 0.24 / 0.28 / 929 |

* **GFP: netfit KD finds 2.4 / 2.9 / 5 times Fit moving spots' walkers at equal or better precision** (0.52 / 0.41 /
  0.21 against 0.22 / 0.14 / 0.04).  The classifier costs Fit moving spots more than netfit (its own-track recall
  0.35 -> 0.22 at x1, netfit KD's 0.61 -> 0.52) and raises both precisions to ~0.5 at x1.
* **Far-red: netfit KD finds twice the walkers at lower precision** (0.55 / 0.43 / 0.24 at 0.40 / 0.38 / 0.28,
  against 0.29 / 0.20 / 0.07 at 0.64 / 0.54 / 0.30): its offset tracks hand the classifier more false walkers.
  netfit KB with *Link tracks* matches Fit moving spots at x2 and beats it at x4.

**Movie 6**, each method's own tracks through *Classify tracks*, Fit moving spots now with its own control (the
movie with each laser's frames shuffled, `shuffled_movie`, `real_fms_own`), walkers per 100 um^2 (shuffled):

| | GFP, L >= 5 | GFP, L >= 15 | far-red, L >= 5 | far-red, L >= 15 |
|---|---|---|---|---|
| Fit moving spots | 29.8 (1.5) | 14.1 (0.5) | 14.3 (0.0) | 6.1 (0.0) |
| netfit KD | 127.5 (68.8) | 58.0 (14.2) | 55.3 (8.1) | 31.1 (2.2) |

(`real_classified_lengths.py`; the walking test alone gave Fit moving spots 69.2 (23.5) and 27.9 (1.4).)  Above
chance netfit has ~59 against ~28 in GFP and ~47 against ~14 in far-red, but **its GFP chance count stays high
through the classifier and is long** (52.9 at L >= 10): Fit moving spots works on the dynamic layer, where the
running median takes out the stuck molecules and the static background, while netfit localizes everything --
2.5 times the localizations in GFP -- and the offsets chain chance neighbours through that crowd into long walks.

**What it asks of the linker and the classifier** (next): (a) netfit's own motion state and the static spots used --
still localizations kept out of walker linking, or a static layer as Fit moving spots has (netfit on the dynamic
layer, or its still molecules as their own layer); (b) the classifier's thresholds for netfit's tracks, matched on
the simulations where precision is known; (c) the classifier taking a share of the joining (regluing pieces,
cutting at implausible class changes) and of the crossings (a localization shared by two tracks).

**Static context for netfit** (Jonas: give it the moving and static layers, or let it learn them?).  It has seen
the raw frames only.  It should learn what it can, but it reads 7 own frames (0.7 s) where Fit moving spots' static
layer is a median of +-40 own frames (~8 s); within 0.7 s a stuck molecule, a paused walker, a slow walker and a
static patch of autofluorescence look alike.  Three ways, cheapest first: (1) use the motion state it predicts
(still right for 98 %) -- still localizations kept out of walker linking (`density_compare.relinked`, ``max_still``),
no training; (2) the static layer as one more input map, as the field's u, v maps go in (`network`'s ``aux``),
drawn in training as background + the still molecules' spots with the noise a median of N frames leaves; (3) a
memory over the whole movie -- the ConvGRU streamed with its state carried -- so the network builds the static
picture itself (the "learn it" way; long training movies).  (1) is being tried first.

**(1) tried: still localizations left out of the walker linking** (`density_compare.py still`; KD's offset linking
redone on the rows whose still probability is at most a threshold, then *Classify tracks*; in-focus recall / precision):

| | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red |
|---|---|---|---|---|---|---|
| Fit moving spots | 0.22 / 0.50 | 0.29 / 0.64 | 0.14 / 0.36 | 0.20 / 0.54 | 0.04 / 0.20 | 0.07 / 0.30 |
| netfit KD, all | 0.52 / 0.50 | 0.55 / 0.40 | 0.41 / 0.46 | 0.43 / 0.38 | 0.21 / 0.35 | 0.24 / 0.28 |
| still <= 0.8 | 0.55 / 0.56 | 0.52 / 0.43 | 0.42 / 0.51 | 0.42 / 0.41 | 0.23 / 0.43 | 0.26 / 0.34 |
| still <= 0.6 | 0.52 / 0.61 | 0.45 / 0.56 | 0.41 / 0.57 | 0.34 / 0.51 | 0.22 / 0.49 | 0.22 / 0.45 |
| still <= 0.4 | 0.50 / 0.67 | 0.34 / 0.66 | 0.38 / 0.61 | 0.26 / 0.62 | 0.20 / 0.56 | 0.18 / 0.60 |

At 0.4 netfit beats Fit moving spots in recall and precision in every cell: GFP 2.3 / 2.7 / 5 times the walkers at
better precision, far-red 1.2 / 1.3 / 2.6 times at equal or better.  **Movie 6**, walkers per 100 um^2 (shuffled):
still <= 0.8 119.6 (60.7) | 49.8 (6.7); <= 0.6 105.6 (45.3) | 38.9 (4.8); <= 0.4 89.5 (28.0) | 24.0 (2.8), GFP |
far-red, against Fit moving spots' 29.8 (1.5) | 14.3 (0.0).  Above chance ~62 against ~28 (GFP) and ~21 against
~14 (far-red), the GFP control down from 69 to 28 -- but still far above Fit moving spots' 1.5.  The control may not
treat the two alike: shuffled frames make every spot jump, so few of netfit's read still and the cut removes little,
while Fit moving spots' running median loses most spots on a shuffled movie.  To settle by eye (kymographs of the
walkers netfit alone finds in GFP) or with the static layer as an input (2).

**Movie 6 by eye** (Jonas, 2026-12-01; `blind_netfit.py`, key and calls in `blind_netfit_movie6.json`): 16 GFP
walkers as *Classify tracks* calls them -- 10 only netfit finds (KD, offset tracks, still <= 0.4; a pool of 467),
3 both find (112), 3 only Fit moving spots finds (94) -- shuffled, each a kymograph along its line without fits
beside the track's position along the line against time:

| found by | n | calls | walkers (W, P) | unsure | not walkers |
|---|---|---|---|---|---|
| netfit only | 10 | P W W W W W ? ? W W | 8 | 2 | 0 |
| both | 3 | W P W | 3 | 0 | 0 |
| Fit moving spots only | 3 | ? P ? | 1 | 2 | 0 |

* **The walkers only netfit finds are walkers** -- 8 of 10, none called something else -- so the high GFP count in
  the shuffled control overstates netfit's chance walkers: the control is not fair to it (on a shuffled movie every
  spot jumps, few read still, and the offsets chain them), where Fit moving spots' running median loses most spots.
  With a pool of 467 netfit-only against 94 Fit-moving-spots-only, netfit finds several times the real GFP walkers.
* Jonas's remarks point at the linker and the classifier, not the localizations: #8 a walk with a strange curve and
  changing speed, perhaps static spots mislinked; #9 (Fit moving spots) mislinked at the start in a crowd, unclear
  at the end; #12 a short mislink near the end, a gap, or two walks stitched.  Cutting at implausible changes of
  direction or speed and regluing (the classifier taking a share of the joining) is the next lever.
* Small numbers: 10, 3, 3.

**Cut at jumps and turns, then reglue** (`cutglue.py`, after the blind test's remarks; netfit KD's offset tracks,
still <= 0.4, *Classify tracks*).  A track cut where a step exceeds 3x its median step and 2.5 sqrt(2) of its own
precision (a jump), or where the 4 localizations before and after a point both move clearly but turn by more than
90 degrees or change speed 3-fold (a turn); the pieces reglued by `joining.reglue` (photons term on):

| recall / precision | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red |
|---|---|---|---|---|---|---|
| as linked | 0.50 / 0.67 | 0.34 / 0.66 | 0.38 / 0.61 | 0.26 / 0.62 | 0.20 / 0.56 | 0.18 / 0.60 |
| **cut** | 0.50 / 0.74 | 0.33 / 0.66 | 0.38 / 0.68 | 0.26 / 0.63 | 0.20 / 0.63 | 0.17 / 0.64 |
| reglued (joining's defaults) | 0.54 / 0.63 | 0.36 / 0.67 | 0.39 / 0.53 | 0.31 / 0.64 | 0.18 / 0.41 | 0.18 / 0.55 |
| cut + reglued | 0.54 / 0.67 | 0.36 / 0.67 | 0.38 / 0.54 | 0.30 / 0.66 | 0.18 / 0.42 | 0.18 / 0.59 |
| cut + strict reglue (no-join 3, gaps <= 6) | | | 0.39 / 0.68 | 0.27 / 0.65 | | |

Movie 6, walkers per 100 um^2 (shuffled), GFP | far-red: as linked 89.5 (28.0) | 24.0 (2.8); cut 65.2 (18.7) | 21.6
(1.8); reglued 100.2 (83.0) | 24.8 (2.8); cut + strict reglue 67.7 (25.2) | 21.8 (1.6).

* **The cut is a clean gain**: GFP precision +0.07 at every density, recall unchanged; far-red the same or better.
* **Regluing has little to add to netfit's tracks** and, with the defaults set for Fit moving spots' sparser fits,
  harms the crowded GFP half (precision 0.61 -> 0.53 at x2, the movie's control 28 -> 83); made strict it is about
  neutral.  netfit's offsets already hold walkers together; the walkers still lost are lost elsewhere.
* So the workflow now is netfit KD -> offset linking without still localizations -> cut at jumps and turns ->
  *Classify tracks*: on the simulations GFP 0.50 / 0.74, 0.38 / 0.68, 0.20 / 0.63 and far-red 0.33 / 0.66, 0.26 /
  0.63, 0.17 / 0.64 against Fit moving spots' 0.22 / 0.50, 0.14 / 0.36, 0.04 / 0.20 and 0.29 / 0.64, 0.20 / 0.54,
  0.07 / 0.30.

**netfit's motion state in *Classify tracks*** (`stateclass.py`; after still <= 0.4 and the cut; a track's mean
walking probability over its localizations, `p_walk`): *gate* -- a walker stays one only at a mean of at least the
threshold; *promote* -- a track the classifier does not call a walker becomes one at a mean of at least the
threshold with >= 8 localizations and >= 400 nm displacement.

| recall / precision | x1 GFP | x1 far-red | x2 GFP | x2 far-red | x4 GFP | x4 far-red |
|---|---|---|---|---|---|---|
| Fit moving spots | 0.22 / 0.50 | 0.29 / 0.64 | 0.14 / 0.36 | 0.20 / 0.54 | 0.04 / 0.20 | 0.07 / 0.30 |
| netfit, cut, classify | 0.50 / 0.74 | 0.33 / 0.66 | 0.38 / 0.68 | 0.26 / 0.63 | 0.20 / 0.63 | 0.17 / 0.64 |
| gate 0.3 | 0.49 / 0.82 | 0.33 / 0.68 | 0.37 / 0.74 | 0.26 / 0.66 | 0.20 / 0.70 | 0.17 / 0.67 |
| gate 0.5 | 0.44 / 0.92 | 0.32 / 0.73 | 0.36 / 0.86 | 0.26 / 0.78 | 0.19 / 0.83 | 0.16 / 0.75 |
| gate 0.7 | 0.29 / 0.97 | 0.23 / 0.91 | 0.25 / 0.94 | 0.20 / 0.94 | 0.15 / 0.93 | 0.12 / 0.91 |
| promote 0.6 | 0.56 / 0.75 | 0.38 / 0.68 | 0.42 / 0.68 | 0.28 / 0.63 | 0.23 / 0.64 | 0.19 / 0.64 |
| **gate 0.3 + promote 0.6** | **0.55 / 0.82** | **0.38 / 0.70** | **0.41 / 0.74** | **0.28 / 0.65** | **0.23 / 0.70** | **0.19 / 0.66** |

Movie 6, walkers per 100 um^2 (shuffled), GFP | far-red: classify 65.2 (18.7) | 21.6 (1.8); gate 0.3 56.3 (0.0) |
20.8 (0.0); gate 0.5 41.7 (0.0) | 16.3 (0.0); promote 0.6 82.7 (18.7) | 26.4 (1.8); **gate 0.3 + promote 0.6 73.7
(0.0) | 25.6 (0.0)** -- against Fit moving spots' 29.8 (1.5) | 14.3 (0.0).

* **The state does what the static layer does for Fit moving spots, and more.**  Every chance chain on the shuffled
  movie carries a low walking probability: a gate of 0.3 takes the control to 0 in both halves, keeping most real
  walkers; promotion brings back walkers the segmentation misses.  On the simulations the combination is ahead of
  Fit moving spots in recall and precision in every cell -- GFP 2.5 / 2.9 / 6 times the walkers, far-red 1.3 / 1.4 /
  2.7 times -- and on movie 6 it finds 2.5 (GFP) and 1.8 (far-red) times Fit moving spots' walkers with no chance
  walkers at all.
* The gate is a dial: 0.5 gives precision 0.73 - 0.92 at a few points of recall; 0.7 precision > 0.9.
* **The workflow now**: netfit KD (its offsets and motion state) -> offset linking without localizations it calls
  still (0.4) -> cut at jumps and turns -> *Classify tracks* with the state as a gate (0.3) and a promotion (0.6).
  Next to move into SMAPpy proper: the DECODE fitter writing the cue columns, the linker and the cut as *Link
  tracks* options, the gate and promotion in `track_classes.classify`.
