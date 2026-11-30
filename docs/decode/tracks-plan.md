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
