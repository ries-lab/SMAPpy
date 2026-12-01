# Joining localizations into tracks where molecules pass close: a literature review (2026-12-01)

The question: a walker passes a stuck molecule, two walkers cross, a dim molecule is lost for a few
frames.  The fitter then gives one localization for two molecules, or none, or one too many, and the
linker splits a track or swaps two.  Is it better to push the network further (the netfit tracks
pilot, branch `claude/netfit-tracks`, `docs/decode/tracks-plan.md` there) or to accept split and wrong
tracks and join them more cleverly afterwards?  This review covers what the field has done about this
*linkage problem*, family by family, and ends in a recommendation and a minimal experiment.  Nothing
here is implemented.

## 0. Our data, and what SMAPpy has now

**The data.**  2D widefield, often dim and dense; the main case is kinesin walking on microtubules,
in two colours with alternating excitation.  The kinesin preset (`data/simulation_presets/Kinesin
tracking (two colours).yaml`) has a 50 ms frame, so each colour is seen every 100 ms; walkers go
0.55 +- 0.2 um/s (the slow movie 0.2 +- 0.1).  A walker therefore moves **20 - 55 nm per own frame**,
while a real track's scatter is **45 - 160 nm** per localization (`track_classes.py`, measured from
second differences on movie 6; the far-red half has ~190 photons on ~15 background).  This one ratio
steers most of what follows:

* **Between two frames, motion is below the noise.**  A one-frame displacement has a noise of
  sqrt(2) sigma, 60 - 230 nm, against 20 - 55 nm of travel: a velocity from one step, or from a few,
  says little.  A frame-to-frame motion model (a Kalman filter, a velocity prediction) can hardly
  help, and a loose one follows chance alignments -- which is what `motion_link.py` found
  (`benchmarks/kinesin_sim/RESULTS.md` §6: no clear gain; loose, it made walkers from shuffled frames).
* **Over a tracklet, motion is clear.**  A line through 10 localizations of sigma 80 nm spanning
  500 nm has a direction good to about 10 degrees (slope error sigma sqrt(12/n) / L) and a speed good
  to ~20 %.  Over a gap of a few frames the predicted travel (v dt) exceeds the noise.  So direction
  and speed are cues for **joining tracklets**, not for choosing the next localization.
* **What is lost where.**  At today's densities the linker is not where walkers are lost; detection
  is (RESULTS.md §6).  Jonas's blind reading of movie 6 (§7) named what the tracks do: walkers pause
  at a start or end, two run close together, some split or change brightness and speed.

**What SMAPpy has** (read for this review):

* `tracking/link.py`: candidates within a maximum jump and ``memory + 1`` frames from a C++ cell
  index; a *simple* greedy linker (nearest free pair first) and a *global* per-frame assignment
  (Crocker and Grier's criterion by `linear_sum_assignment`).  No motion model, no merge or split, no
  second pass over tracklets.  The docstring records why u-track was not used: on sparse fits the
  choice of next localization is rarely in doubt.
* *Fit moving spots* (`track_fit.py`): a static layer (running median) and a dynamic layer; each
  colour linked in its own frames (memory 3 own frames, max jump 300 nm by default); a dynamic fit
  within 150 nm of a static-layer spot in the frames where that layer is sampled (every 5th) is
  dropped as the same molecule seen twice (`duplicate_rows`).  That rule is already a decision about
  a shared localization: it gives it to the stuck molecule.
* `tracking/processive.py`: each track cut into walks, pauses and diffusion by exact dynamic
  programming over segment likelihoods, with soft continuity between segments -- per segment a
  velocity, a direction and a class.  This is the tracklet-level motion description a joiner needs.
* `dual_colour.link_traces`: joins whole traces of two colours by time overlap and distance, greedy,
  most matches first -- tracklet-to-tracklet matching already, across colours.
* `benchmarks/kinesin_sim/motion_link.py` (§6): a per-frame motion-aware linker (two predictions per
  end: where it was, and x + v dt), all links of a frame together.  No clear gain.
* The pilot's network outputs (Dd2g, 2D): per localization the offsets to t - 1 and t + 1 with
  sigmas (43 nm RMSE on moving molecules), presence there, a motion state (right for ~87 % of
  walkers, ~63 % of diffusers in 2D; diffusers mostly read as still), a window anchor.  Offsets link
  better than nearest neighbour in 2D (about 5 points of recall at equal precision) and clearly for
  fast motion; a second slot found no more crossing partners.  The bounds say a motion model could
  hold a crossing pair to 6 - 9 nm where one frame gives 80 - 2200 nm: the network uses little of it.

## 1. Summary

| family | examples | at a crossing or merge | motion assumed | code, licence | fit for our data |
| --- | --- | --- | --- | --- | --- |
| frame-to-frame assignment, then a global gap-closing / merge / split pass over tracklets | u-track, u-track3D, plusTipTracker, TrackMate LAP, LapTrack | a merged detection ends one track; the second pass merges that end into the other track and splits it out again, by distance and the intensity ratio; directed gap closing joins end to start inside a cone along the velocity | Brownian, directed, or a switch, per track; directed gap closing penalises the angle | u-track GPL-3; TrackMate GPL-3; **LapTrack BSD-3** (Python, custom metrics) | **good**: the two-step structure is the right one; motion and direction act on tracklets, where ours is measurable |
| detections that hold several objects | Henriques 2011, conservation tracking (ilastik / hytra), Magnusson's Viterbi tracker | a detection may carry 2+ objects; its count is part of the optimisation (flow conservation); a merger is resolved afterwards by refitting it with k objects | weak (distance, count classifier) | hytra MIT, ilastik GPL; Baxter Algorithms MIT | **the duplicated localization, done properly**: count from photons and width, then a two-emitter refit at the predicted places |
| recursive Bayesian filters and data association | Kalman, IMM (Genovesio 2006), particle filters (Smal 2008, 2010), JPDA (Godinez 2015), MHT (Chenouard 2013), labelled RFS (Rezatofighi 2015), MTT (Sergé 2008), multi-frame association (Jaiswal 2015) | the decision is softened (JPDA), deferred over frames (MHT) or carried as a distribution (RFS); several motion models compete (IMM) | explicit state-space models, often several | Icy (Spot Tracking, MHT) GPL-3 platform; most others MATLAB or none public | **weak frame by frame** (motion below noise per frame, §0); MHT's deferral is the principled crossing fix but costly; better replaced by tracklet-level hypotheses |
| global optimisation over tracklets | min-cost flow (Zhang 2008), k shortest paths (Berclaz 2011), ILP (motile, Ultrack, btrack's hypotheses), learned costs (Brasó 2020), ByteTrack's two-stage association | tracklets are nodes, joins are edges; the solver picks a consistent set; plain flow forbids sharing a detection, extensions allow it | in the costs: any tracklet feature | motile MIT; **Ultrack BSD-3**; **btrack MIT**; ByteTrack MIT | **good**: break uncertain links, reglue with tracklet features (velocity, class, photons, colour, network state) |
| learned linkers | Yao 2020, Spilger 2020 / 2021, MoTT 2023, MAGIK 2023, Trackastra 2024, SPTnet 2025, attention + Bayes (Mishra & Roudot 2025) | learned association scores over a window, sometimes with future frames and gap filling; SPTnet predicts whole tracks from pixels | learned from training data (mostly Brownian / fBm / PTC scenarios) | MAGIK (DeepTrack2) MIT; **Trackastra BSD-3**; SPTnet MIT (patent application); MoTT no licence; Yao non-commercial | **later**: our network already supplies per-localization cues; a learned tracklet scorer could follow once a hand-made joiner shows what matters |
| joint Bayesian inference from pixels | BNP-Track, Biggles | number of emitters and tracks inferred together; crossings handled by the joint posterior | Brownian (BNP-Track), sampled parameters (Biggles) | BNP-Track GPL-3; Biggles not checked | **no** for whole movies (small fields, slow); a reference for what is possible |
| kymographs along a known line | KymoButler, KymographClear / Direct, AMTraK, KymoAnalyzer, Smal 2010 | crossings become crossing lines in an x-t image: separated by slope (Fourier filtering into forward, backward, static) or followed by a network trained to continue straight | 1D motion along the line | KymoButler MIT; others not checked | **good once a walk's line is known**: re-track along it in 1D, where a walker and a stuck spot differ by slope |

## 2. The families in detail

### 2.1 Gap closing, merging and splitting: u-track, TrackMate, LapTrack

**u-track** (Jaqaman et al. 2008) is two steps.  First, frame-to-frame links by a linear assignment
problem (LAP) per frame pair, with each track's motion propagated by a Kalman filter (Brownian,
directed, or switching between them) and the expected search region scaled by it.  Second, one more
LAP over the resulting **track segments**: every segment end may join a later segment start (gap
closing), the middle of another segment (**merging**), or a segment start may come out of the
middle of another (**splitting**), or nothing; the "nothing" alternatives cost a percentile of the
link costs, so the solver only takes links better than typical ones.  The merge and split costs
include the intensity of the shared detection against the sum of the two particles' intensities:
a detection that is two particles should be about as bright as both.  For directed motion, gap
closing searches a cone along the segment's velocity and penalises the angle between the two
segments' directions -- which is exactly "walking in to walking out at a similar direction".
plusTipTracker (Applegate et al. 2011), the microtubule plus-end version, makes this explicit:
forward gaps within a cone along the growth direction, backward gaps (shrinkage) limited in
distance, both joining comets of the same microtubule across missed frames.  u-track3D (Roudot et
al. 2023) carries it to 3D and adds a per-track *trackability* score, the probability that each link
was right, which is a ready-made criterion for where to break and reglue.

*At a crossing*: a merged detection is recorded as merge then split; the shared detection belongs to
both tracks (the duplicated localization), decided by distance and intensity.  Which track out
belongs to which track in is **not** decided by merge and split: it is two events.  A direct gap
closure across the overlap (end before, start after) with the directed cone is what resolves it.

**TrackMate** (Tinevez et al. 2017; Ershov et al. 2022) re-implements the LAP framework in Java:
frame-to-frame LAP, then gap closing, merging and splitting in one LAP, costs the squared distance
times optional penalties on features (intensity, quality, any spot feature).  Its LAP has no motion
model; a separate Kalman tracker follows linear motion but has no merge or split.

**LapTrack** (Fukai and Kawaguchi 2023) is the same two-step LAP in Python with **any metric** for
each step (frame-to-frame, gap closing, splitting, merging), so a cost of tracklet direction,
speed, class or network state plugs in as a function; BSD-3, so its code may be read and reused
here.  **trackpy** (Crocker and Grier 1996's algorithm, BSD-3) has velocity predictors and an
adaptive search radius but no merging or splitting.

*Fit*: the two-step structure answers our §0: motion is useless frame to frame and useful over
tracklets, which is where u-track uses its directed-motion cone.  SMAPpy's linker is step 1 alone.
What SMAPpy rejected was u-track's *per-frame* motion models on sparse data; its *second pass* was
never tried here.

### 2.2 Shared detections: one localization for two molecules

Plain assignment and network-flow trackers forbid two tracks from using one detection (a
"non-overlap" constraint).  Three lines of work lift it:

* **Henriques, Caseiro and Batista (2011)** encode "several objects merged into one measurement" as
  extra nodes, so that a group can be tracked through the merge with a polynomial global solution;
  identities inside the group are recovered from a flow circulation around it, i.e. from the tracks
  entering and leaving.
* **Conservation tracking** (Schiegg et al. 2013; ilastik's tracking, its backend `hytra` MIT) lets
  each detection hold a **number of objects**, scored by a count classifier, with flow conservation
  (as many objects out as in, except appearance, disappearance and division).  After the optimum is
  found, every detection assigned k > 1 objects is **refitted with k components** (a Gaussian
  mixture on its pixels), initialised from where the tracks come from -- *merger resolving*.  That
  is the SMLM version of "duplicate the localization": decide the count globally, then refit the
  spot with two emitters near their predicted places.
* **Magnusson et al. (2015)**, the Viterbi tracker (Baxter Algorithms, MIT): tracks are added one
  at a time by a Viterbi path through all detections of the movie, each addition changing the costs
  of the others; detections can be occupied by more than one cell, with a cost from a cell-count
  score.

*How they decide*: by a count per detection (brightness and shape), by conservation (two in, two
out), and by global consistency.  *Ambiguity* (which in goes to which out) is resolved by the
motion of the incoming and outgoing tracks, or left as a group.

*For us*: a merged SMLM fit is biased (near the brightness-weighted centre of the two, with more
photons and a wider sigma), so copying it into both tracks keeps them continuous but puts both at a
wrong place.  Evidence for a merge is at hand: photons near the sum of the two tracks', sigma wider,
log-likelihood worse.  The cleaner option is the conservation-tracking one: mark the row shared,
then refit the patch with two emitters started at the two tracks' predicted positions (the spline or
Gaussian fitter can, as the pilot's pair oracle did).  The pilot found the 2D network already close
to a two-emitter fit for static pairs, so the refit matters mainly in 3D and for moving pairs.
**Ultrack** (Bragantini et al. 2025, BSD-3) generalises the same idea: many candidate segmentations
per frame, an ILP picks the subset that is consistent over time.  For localizations: offer the
one-emitter fit and the two-emitter refit as alternative hypotheses and let the tracks choose.

### 2.3 Motion-model filters and data association: Kalman, IMM, JPDA, MHT, RFS

Erik Meijering's, Karl Rohr's and Jean-Christophe Olivo-Marin's groups brought radar tracking to
microscopy:

* **IMM** (Genovesio et al. 2006): several Kalman filters (random walk, first- and second-order
  extrapolation) run in parallel and are mixed by their likelihoods; a particle switching between
  diffusing and directed motion is followed by whichever fits.
* **Particle filters** (Smal et al. 2008) for microtubule plus ends -- directed, fast, dim -- and
  **variable-rate particle filters on kymographs** (Smal et al. 2010) for growth and shrinkage.
* **Probabilistic data association** (Godinez and Rohr 2015): measurements near several tracks are
  shared by probability rather than assigned, avoiding a hard decision at a near-crossing.
* **Multiple hypothesis tracking** (Chenouard et al. 2013; the Icy plugin *Spot Tracking*): every
  plausible assignment is kept as a hypothesis for several frames and pruned once later frames make
  one clearly better, with several motion models per track -- **deferring the decision at a
  crossing until the molecules have separated**.
* **Labelled random finite sets** (Rezatofighi et al. 2015): the set of targets as a random set
  (a generalised labelled multi-Bernoulli filter) with clutter and detection probability varying in
  time -- the formal Bayesian answer, little used in practice.
* **Multi-frame association** (Jaiswal et al. 2015): reliable associations first, locally per
  particle, then a joint optimisation over several frames; **MTT** (Sergé et al. 2008): detection by
  deflation (fit, subtract, look again, which finds close pairs), linking by probabilities from each
  track's local diffusion and intensity, reconnection over blinks.

**The particle tracking challenge** (Chenouard et al. 2014) compared the methods of many teams on simulated
vesicles, receptors, microtubule tips and viruses at several densities and SNRs.  Its conclusion is
that no method was best everywhere: the ranking changed with the type of motion, the density and
the SNR, and methods whose motion model matched the scenario did better on it.  Its metrics (the
share of true tracks recovered, alpha and beta) are still the field's.

*Fit*: these methods pay off where a particle moves more per frame than it is mislocalized, and
where tracks are long and uninterrupted -- vesicles, microtubule tips at high SNR.  Ours move about
0.1 - 1 sigma per own frame, so a frame-level filter gains little (§0, and §6's result).  MHT's idea --
defer the decision until the tracks separate -- is the right one for crossings, but at tracklet
level it becomes cheap: cut at the ambiguous frames and decide the joins from the whole tracklets
before and after.

### 2.4 Break and reglue: global optimisation over tracklets

Computer vision's multi-object tracking settled on *tracking by detection, then association over
tracklets*:

* **Min-cost flow** (Zhang, Li and Nevatia 2008) maps the maximum a posteriori association to a
  flow network: entering, leaving and false detections are part of the model, the optimum is global
  and exact.  **k shortest paths** (Berclaz et al. 2011) solves the same flow fast.  Both forbid
  shared detections unless extended (§2.2).
* **Integer linear programs**: conservation tracking (§2.2); **motile** (Funke lab, MIT), a Python
  library where costs and constraints over a candidate graph are composed and handed to an ILP
  solver; **btrack** (Ulicna et al. 2021, MIT): a Bayesian frame-level tracker (Kalman motion model,
  a belief matrix of assignment probabilities) makes tracklets, then an ILP over **hypotheses** per
  tracklet (link to another, branch, initialise, terminate, false positive, ...) whose
  probabilities come from the tracklets' ends -- break and reglue with explicit hypotheses.
* **Learned costs**: a message-passing network on the flow graph learns the edge costs (Brasó and
  Leal-Taixé 2020); Trackastra (§2.5) learns pairwise associations in a window.
* **ByteTrack** (Zhang et al. 2022): associate confident detections first; then try the
  low-confidence ones only against the tracks left unmatched.  Dim detections that would be false
  positives on their own become useful when a track expects them -- the logic of SMAPpy's
  *admitted* dim fits near a motion-filter path (RESULTS.md §3).

*Fit*: this is where our cues live.  A tracklet has a class (walk, pause, diffusion), a velocity and
direction per walk segment (`segment_tracks`), photons, colour, start and end times, and, from the
network, an averaged motion state and offsets.  A join's cost can ask: is the gap consistent with
the speed and direction before and after (a chi^2 of the start against the end's extrapolation,
lateral and longitudinal apart, with the direction's uncertainty growing with the gap)?  Is the
class compatible (walk to walk, walk to pause at the same place)?  Are photons similar?  The no-join
alternative is u-track's percentile.  Where to break: links whose cost is close to an alternative
(two candidates within the gate), frames where a shared detection is suspected, and u-track3D's
trackability, all computable from the linker's own candidates.

### 2.5 Learned linkers and whole-track networks

* **Yao et al. (2020)**: CNN and LSTM features of a track's past predict its motion and the link
  cost; on the challenge comparable to the best classical methods.  Code for non-commercial use.
* **Spilger et al. (2020; 2021)**: a recurrent network using past *and future* frames, track
  hypotheses propagated forward so later frames resolve ambiguities, assignment probabilities over
  several detections jointly; the 2021 version gives uncertainties.  Trained on simulations only.
* **MoTT** (Zhang and Yang 2023): a transformer over past and hypothetical future tracklets scores
  matches, and fills a missing detection with its prediction where a track is likely to go on
  (*relinking*).  The repository has no licence (all rights reserved).
* **MAGIK** (Pineda et al. 2023): detections over frames as a graph, edges between nearby ones, a
  graph neural network classifies edges as same-track; DeepTrack2, MIT.
* **Trackastra** (Gallusser and Weigert 2024): a plain transformer over detections' positions and
  features in a time window predicts the pairwise association matrix, linked greedily or by an ILP;
  handles divisions; trained on annotated data including fluorescent particles; BSD-3.
* **SPTnet** (2025; see the tracks plan): whole tracks from raw frames by DETR-style queries, MIT,
  with a patent application on the principle.
* **Attention + Bayesian filtering** (Mishra and Roudot 2025): attention prunes hypotheses that a
  Bayesian filter then evaluates, for high clutter.

*Fit*: all learn motion from their training data, mostly Brownian, fBm or the challenge's
scenarios; none is trained on walkers passing stuck molecules at 0.5 sigma per frame.  Our network
already gives each localization learned cues; a learned *tracklet* scorer (Trackastra's idea on
tracklets rather than detections) is a later step, once a hand-made cost shows which cues carry the
decision.

### 2.6 Joint Bayesian inference

**BNP-Track** (Sgouralis et al. 2024, GPL-3) infers the number of emitters and their tracks from the
pixels together, with a posterior over both; its companion tests include criss-crossing tracks, and
it stays accurate at crowding beyond frame-by-frame tools -- on small fields and at a large cost.
**Biggles** (Hirsch et al. 2019) samples whole tracking solutions by Metropolis-Hastings, giving the
uncertainty of each link and propagating it to derived quantities such as D.  Neither scales to our
movies, but both say how much a joint model of pixels and motion holds -- the same message as the
pilot's crossing bound (6 - 9 nm with a motion model).

### 2.7 Kymographs: motors on a known line

When the track's line is known (a microtubule, or a walk segment's fitted line), tracking becomes
1D, and a crossing becomes two lines crossing in an x-t image:

* **KymographClear / KymographDirect** (Mangeol et al. 2016) split a kymograph by Fourier filtering
  into forward-moving, backward-moving and static parts: a walker and a stuck molecule at the same
  place no longer overlap, and opposite walkers separate.
* **KymoButler** (Jakobs et al. 2019, MIT): a U-Net segments the tracks of a kymograph, and a
  second network decides at each branch point which way a track goes on, trained to follow the
  likely continuation -- learned regluing at crossings in 1D.
* **AMTraK** (Chaphalkar et al. 2016) follows intensity peaks and detects branch points, so merges
  and splits are reported as such; **KymoAnalyzer** (Neumann et al. 2017) classifies trajectories
  and measures runs and pauses; **FIESTA** (Ruhnow et al. 2011) tracks single kinesins and
  filaments in vitro with nanometre precision.

*Fit*: SMAPpy's *Track view* already reads the movie along a track's line (`kymograph.py`).  For
regluing, the line of a walk segment is known; reading the dynamic layer along it and extending it
across a gap is a 1D problem, where the slope separates a walker from a stuck spot it passes.  This
is a check on a proposed join (does a line of that slope continue through the gap?), not a tracker
for the whole field: the cells' microtubules are not imaged.

## 3. Discussion

**Where the information is.**  Per own frame a walker moves less than its scatter; over ten frames
it moves several times its scatter.  Methods that use motion per frame -- Kalman, IMM, a velocity
prediction, the network's one-lag offsets -- see little of it at our speeds; methods that use motion
per tracklet -- u-track's directed gap closing, plusTipTracker's cone, btrack's hypotheses, flow
over tracklets -- see all of it.  The network's 7-frame window sits between: it sees 140 - 385 nm
of travel, enough for its state head (87 % of walkers right), not enough to carry an identity
through a crossing: a walker passing a stuck molecule head-on stays within 250 nm of it for up to
500 nm of path, 9 - 25 own frames at 0.55 - 0.2 um/s (half that for walkers in opposite directions).

**What the literature does at a crossing.**  Four answers, in order of cost: (1) let both tracks use
the shared detection (u-track's merge and split, conservation tracking's counts); (2) close the gap
across the overlap with the motion before and after (u-track's and plusTipTracker's cones, MHT's
deferral, btrack's hypotheses); (3) decide globally over the whole movie (flow, ILP, Viterbi); (4)
model pixels and tracks jointly (BNP-Track).  (1) keeps tracks continuous; (2) gets identities
right; (3) makes (1) and (2) consistent; (4) is out of reach for whole movies.

**Duplication, break and reglue, and the network.**  Jonas's three ideas map onto (1), (2) and (3):

* *Duplicate a localization at a crossing*: established (u-track's merging, conservation
  tracking's counts).  The literature's lesson is to decide it by brightness and conservation, and
  to refit rather than copy.  In the dynamic layer a walker over a stuck molecule is mostly alone
  (the median holds the stuck one), so duplication matters for walker-walker encounters and at the
  static-layer duplicate rule, which today gives the shared fit to the stuck spot.
* *Link walking-in to walking-out at a similar direction*: established for directed motion (u-track,
  plusTipTracker).  Our walk segments give direction and speed with their errors, so the cost is a
  chi^2, not a hand-set cone.
* *Break and reglue*: established in cell tracking and computer vision (btrack, flow, Ultrack).
  Where to break comes from the linker's own ambiguity.

**Pushing the network further** buys localizations that are better where molecules overlap and
per-localization cues; it does not reach across gaps longer than its window, nor make global
decisions.  The pilot's own numbers -- offsets 43 nm against the 6 - 9 nm bound, the second slot
finding no crossing partners -- say the next network gains are not cheap.  Its outputs are,
however, ideal *inputs* to a joiner: the motion state averaged over a tracklet is far surer than per
localization, and offsets with sigmas make a better frame-level gate (the pilot's sigma-gated links).

**Risks** a joiner must be checked against: (a) chance joins in clutter -- RESULTS.md §6 saw loose
motion linking create walkers from shuffled frames, so the shuffled-frame control is required;
(b) biased biology -- wrong joins lengthen runs and smooth speeds, missed joins shorten runs, so the
run-length and speed distributions against the truth are the readout that matters, not only
identity scores; (c) merged localizations' bias entering precision and step statistics -- shared
rows must be marked and left out of them, as the tracks plan proposes for *alive* rows.

## 4. Recommendation

**Try smarter joining of tracklets first, the network as a source of cues, not as the tracker.**  In
order:

1. **Break and reglue with tracklet motion** (u-track's second step, on our segments).  Link
   strictly (short memory, tight gate, or the network's sigma gate); break at ambiguous links; then
   one global assignment over tracklet ends and starts, with the costs of §2.4: the gap against the
   extrapolation of the last and first walk segments (lateral and longitudinal, uncertainty growing
   with the gap, gaps up to ~20 own frames), class compatibility, photon ratio; the no-join cost a
   percentile, as in u-track.  `link_global`'s `linear_sum_assignment` and `segment_tracks` do most
   of the work; LapTrack (BSD-3) shows a clean structure for the costs.
2. **Merge and split with shared rows**: a tracklet end may join the middle of another where the
   shared rows' photons are near the sum (u-track's intensity term), the rows marked `shared` and
   left out of precision and step statistics.  The two-emitter refit (conservation tracking's merger
   resolving) is a second stage, mainly for 3D and moving pairs.
3. **Network cues in the costs**: the tracklet-mean motion state, the offsets as the frame-level
   gate.  Only after 1 and 2 show where joins still fail is it worth asking the network for more
   (longer windows, crossing-rich training, a learned tracklet scorer).

The kymograph check (§2.7) is a cheap veto for doubtful joins, worth adding if chance joins appear.

## 5. A minimal experiment

On the simulations the pilot and RESULTS.md already use, with the truth (`track_id_true`,
`state_true`):

* **Data**: the kinesin preset (base1, base2, slow1), and movies with planted crossings as in the
  pilot (walker over stuck, walker over walker, at closest approaches 0 - 300 nm, same and opposite
  directions); 2D first, 3D after (`evaluate-2d-too`).  Localizations from *Fit moving spots* and
  from the pilot's Bg / Dd2g network.
* **Arms**, everything else equal:
  A. today: *Link tracks* simple, memory 3;
  B. strict linking, broken at ambiguous links (tracklets only);
  C. B + regluing by tracklet motion (§4.1);
  D. C + merge and split with shared rows (§4.2);
  E. C or D + the network's tracklet-mean state and sigma-gated frame links (Dd2g's outputs).
* **Scores**: per true walker the number of fragments and identity switches, at the planted
  crossings separately; IDF1 or HOTA (Luiten et al. 2021) over all tracks; walker recall and
  precision by the walking test (`compare.py`, `score_baseline.py`); **run length and speed
  distributions against the truth** (the biological readout); and on movie 6 the walkers per
  100 um^2 against the shuffled-frame control, which must not rise.
* **Decision**: keep C (and D) if fragments per walker drop clearly and run lengths approach the
  truth, with identity switches at crossings no worse and chance walkers on shuffled frames no
  higher.  If C gains little because tracks are mostly lost in detection, as RESULTS.md §6 suggests
  at today's densities, the effort goes to detection (the admitted dim fits, the network trained on
  motion) and the joiner waits for denser data.

A day's work for A - C on existing simulations; D and E a day more each.

**Run (2026-12-01), arms A - C: `benchmarks/kinesin_sim/RESULTS.md` §8.**  On planted encounters regluing
cuts identity switches 5 - 8 times; on the kinesin simulations it keeps more of each walker in one track (most
for far-red and slow walkers) but changes the walkers called little, and on movie 6 it does not beat today's
linker against the shuffled-frame control.  Detection and the walking test, not the linker, still decide the
counts at these densities.  Follow-ups in §8: stuck molecules are not a main cause of broken walkers (the truth, and
movie 6's track ends against stuck spots found in the static layer); judged by *Classify tracks*, regluing gains a
few far-red walkers and costs GFP precision; brightness in the cost helps a little.

## References

Checked in PubMed or at the publisher / arXiv (2026-12-01); code licences from the repositories'
GitHub metadata the same day.

* Applegate KT et al. (2011) plusTipTracker: quantitative image analysis software for the
  measurement of microtubule dynamics. J Struct Biol 176:168.
  [doi:10.1016/j.jsb.2011.07.009](https://doi.org/10.1016/j.jsb.2011.07.009) -- forward and
  backward gap closing in a cone along the growth direction.
* Berclaz J, Fleuret F, Türetken E, Fua P (2011) Multiple object tracking using k-shortest paths
  optimization. IEEE TPAMI 33:1806. [doi:10.1109/TPAMI.2011.21](https://doi.org/10.1109/TPAMI.2011.21)
* Bragantini J et al. (2025) Ultrack: pushing the limits of cell tracking across biological scales.
  Nat Methods. [doi:10.1038/s41592-025-02778-0](https://doi.org/10.1038/s41592-025-02778-0) -- code
  [royerlab/ultrack](https://github.com/royerlab/ultrack), BSD-3.
* Brasó G, Leal-Taixé L (2020) Learning a neural solver for multiple object tracking. CVPR.
  [arXiv:1912.07515](https://arxiv.org/abs/1912.07515) -- code MIT.
* Chaphalkar AR et al. (2016) Automated multi-peak tracking kymography (AMTraK). PLoS One
  11:e0167620. [doi:10.1371/journal.pone.0167620](https://doi.org/10.1371/journal.pone.0167620)
* Chenouard N, Bloch I, Olivo-Marin JC (2013) Multiple hypothesis tracking for cluttered biological
  image sequences. IEEE TPAMI 35:2736.
  [doi:10.1109/TPAMI.2013.97](https://doi.org/10.1109/TPAMI.2013.97)
* Chenouard N et al. (2014) Objective comparison of particle tracking methods. Nat Methods 11:281.
  [doi:10.1038/nmeth.2808](https://doi.org/10.1038/nmeth.2808)
* Crocker JC, Grier DG (1996) Methods of digital video microscopy for colloidal studies. J Colloid
  Interface Sci 179:298. [doi:10.1006/jcis.1996.0217](https://doi.org/10.1006/jcis.1996.0217) --
  trackpy's algorithm ([soft-matter/trackpy](https://github.com/soft-matter/trackpy), BSD-3).
* Ershov D et al. (2022) TrackMate 7: integrating state-of-the-art segmentation algorithms into
  tracking pipelines. Nat Methods 19:829.
  [doi:10.1038/s41592-022-01507-1](https://doi.org/10.1038/s41592-022-01507-1)
* Fukai YT, Kawaguchi K (2023) LapTrack: linear assignment particle tracking with tunable metrics.
  Bioinformatics 39:btac799. [doi:10.1093/bioinformatics/btac799](https://doi.org/10.1093/bioinformatics/btac799)
  -- code [yfukai/laptrack](https://github.com/yfukai/laptrack), BSD-3.
* Gallusser B, Weigert M (2024) Trackastra: transformer-based cell tracking for live-cell
  microscopy. ECCV. [doi:10.1007/978-3-031-73116-7_27](https://doi.org/10.1007/978-3-031-73116-7_27),
  [arXiv:2405.15700](https://arxiv.org/abs/2405.15700) -- code
  [weigertlab/trackastra](https://github.com/weigertlab/trackastra), BSD-3.
* Genovesio A et al. (2006) Multiple particle tracking in 3-D+t microscopy: method and application
  to the tracking of endocytosed quantum dots. IEEE Trans Image Process 15:1062.
  [doi:10.1109/TIP.2006.872323](https://doi.org/10.1109/TIP.2006.872323) -- IMM.
* Godinez WJ, Rohr K (2015) Tracking multiple particles in fluorescence time-lapse microscopy images
  via probabilistic data association. IEEE Trans Med Imaging 34:415.
  [doi:10.1109/TMI.2014.2359541](https://doi.org/10.1109/TMI.2014.2359541)
* Henriques JF, Caseiro R, Batista J (2011) Globally optimal solution to multi-object tracking with
  merged measurements. ICCV, 2470. [doi:10.1109/ICCV.2011.6126532](https://doi.org/10.1109/ICCV.2011.6126532)
* Hirsch M et al. (2019) A global sampler of single particle tracking solutions for single molecule
  microscopy. PLoS One 14:e0221865.
  [doi:10.1371/journal.pone.0221865](https://doi.org/10.1371/journal.pone.0221865) -- Biggles.
* Jakobs MAH, Dimitracopoulos A, Franze K (2019) KymoButler, a deep learning software for automated
  kymograph analysis. eLife 8:e42288. [doi:10.7554/eLife.42288](https://doi.org/10.7554/eLife.42288)
  -- code [MaxJakobs/KymoButler](https://github.com/MaxJakobs/KymoButler), MIT.
* Jaiswal A et al. (2015) Tracking virus particles in fluorescence microscopy images using
  multi-scale detection and multi-frame association. IEEE Trans Image Process 24:4122.
  [doi:10.1109/TIP.2015.2458174](https://doi.org/10.1109/TIP.2015.2458174)
* Jaqaman K et al. (2008) Robust single-particle tracking in live-cell time-lapse sequences. Nat
  Methods 5:695. [doi:10.1038/nmeth.1237](https://doi.org/10.1038/nmeth.1237) -- u-track; code
  [DanuserLab/u-track](https://github.com/DanuserLab/u-track), GPL-3 (re-implement from the paper only).
* Luiten J et al. (2021) HOTA: a higher order metric for evaluating multi-object tracking. Int J
  Comput Vis 129:548. [doi:10.1007/s11263-020-01375-2](https://doi.org/10.1007/s11263-020-01375-2)
* Magnusson KEG, Jaldén J, Gilbert PM, Blau HM (2015) Global linking of cell tracks using the
  Viterbi algorithm. IEEE Trans Med Imaging 34:911.
  [doi:10.1109/TMI.2014.2370951](https://doi.org/10.1109/TMI.2014.2370951) -- code
  [klasma/BaxterAlgorithms](https://github.com/klasma/BaxterAlgorithms), MIT.
* Mangeol P, Prevo B, Peterman EJG (2016) KymographClear and KymographDirect: two tools for the
  automated quantitative analysis of molecular and cellular dynamics using kymographs. Mol Biol Cell
  27:1948. [doi:10.1091/mbc.E15-06-0404](https://doi.org/10.1091/mbc.E15-06-0404)
* Mishra P, Roudot P (2025) Attention-Bayesian hybrid approach to modular multiple particle
  tracking. [arXiv:2506.09441](https://arxiv.org/abs/2506.09441)
* Neumann S et al. (2017) KymoAnalyzer: a software tool for the quantitative analysis of
  intracellular transport in neurons. Traffic 18:71. [doi:10.1111/tra.12456](https://doi.org/10.1111/tra.12456)
* Pineda J et al. (2023) Geometric deep learning reveals the spatiotemporal features of microscopic
  motion. Nat Mach Intell 5:71. [doi:10.1038/s42256-022-00595-0](https://doi.org/10.1038/s42256-022-00595-0)
  -- MAGIK, in [DeepTrackAI/DeepTrack2](https://github.com/DeepTrackAI/DeepTrack2), MIT.
* Rezatofighi SH et al. (2015) Multi-target tracking with time-varying clutter rate and detection
  profile: application to time-lapse cell microscopy sequences. IEEE Trans Med Imaging 34:1336.
  [doi:10.1109/TMI.2015.2390647](https://doi.org/10.1109/TMI.2015.2390647)
* Roudot P et al. (2023) u-track3D: measuring, navigating, and validating dense particle trajectories
  in three dimensions. Cell Rep Methods 3:100655.
  [doi:10.1016/j.crmeth.2023.100655](https://doi.org/10.1016/j.crmeth.2023.100655) -- trackability.
* Ruhnow F, Zwicker D, Diez S (2011) Tracking single particles and elongated filaments with
  nanometer precision. Biophys J 100:2820.
  [doi:10.1016/j.bpj.2011.04.023](https://doi.org/10.1016/j.bpj.2011.04.023) -- FIESTA.
* Schiegg M, Hanslovsky P, Kausler BX, Hufnagel L, Hamprecht FA (2013) Conservation tracking. ICCV,
  2928. [doi:10.1109/ICCV.2013.364](https://doi.org/10.1109/ICCV.2013.364) -- code
  [ilastik/hytra](https://github.com/ilastik/hytra), MIT (ilastik itself GPL).
* Sergé A, Bertaux N, Rigneault H, Marguet D (2008) Dynamic multiple-target tracing to probe
  spatiotemporal cartography of cell membranes. Nat Methods 5:687.
  [doi:10.1038/nmeth.1233](https://doi.org/10.1038/nmeth.1233) -- MTT.
* Sgouralis I et al. (2024) BNP-Track: a framework for superresolved tracking. Nat Methods 21:1716.
  [doi:10.1038/s41592-024-02349-9](https://doi.org/10.1038/s41592-024-02349-9) -- code
  [LabPresse/BNP-Track](https://github.com/LabPresse/BNP-Track), GPL-3.
* Smal I et al. (2008) Particle filtering for multiple object tracking in dynamic fluorescence
  microscopy images: application to microtubule growth analysis. IEEE Trans Med Imaging 27:789.
  [doi:10.1109/TMI.2008.916964](https://doi.org/10.1109/TMI.2008.916964)
* Smal I et al. (2010) Microtubule dynamics analysis using kymographs and variable-rate particle
  filters. IEEE Trans Image Process 19:1861.
  [doi:10.1109/TIP.2010.2045031](https://doi.org/10.1109/TIP.2010.2045031)
* Spilger R et al. (2020) A recurrent neural network for particle tracking in microscopy images
  using future information, track hypotheses, and multiple detections. IEEE Trans Image Process
  29. [doi:10.1109/TIP.2020.2964515](https://doi.org/10.1109/TIP.2020.2964515)
* Spilger R et al. (2021) Deep probabilistic tracking of particles in fluorescence microscopy images.
  Med Image Anal 72:102128. [doi:10.1016/j.media.2021.102128](https://doi.org/10.1016/j.media.2021.102128)
* Tinevez JY et al. (2017) TrackMate: an open and extensible platform for single-particle tracking.
  Methods 115:80. [doi:10.1016/j.ymeth.2016.09.016](https://doi.org/10.1016/j.ymeth.2016.09.016) --
  code [trackmate-sc/TrackMate](https://github.com/trackmate-sc/TrackMate), GPL-3.
* Ulicna K, Vallardi G, Charras G, Lowe AR (2021) Automated deep lineage tree analysis using a
  Bayesian single cell tracking approach. Front Comput Sci 3:734559.
  [doi:10.3389/fcomp.2021.734559](https://doi.org/10.3389/fcomp.2021.734559) -- btrack, code
  [quantumjot/btrack](https://github.com/quantumjot/btrack), MIT.
* Yao Y et al. (2020) Deep-learning method for data association in particle tracking.
  Bioinformatics 36:4935. [doi:10.1093/bioinformatics/btaa597](https://doi.org/10.1093/bioinformatics/btaa597)
  -- code for non-commercial use.
* Zhang L, Li Y, Nevatia R (2008) Global data association for multi-object tracking using network
  flows. CVPR. [doi:10.1109/CVPR.2008.4587584](https://doi.org/10.1109/CVPR.2008.4587584)
* Zhang Y et al. (2022) ByteTrack: multi-object tracking by associating every detection box. ECCV.
  [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) -- code MIT.
* Zhang Y, Yang G (2023) A motion transformer for single particle tracking in fluorescence
  microscopy images. MICCAI. [doi:10.1007/978-3-031-43993-3_49](https://doi.org/10.1007/978-3-031-43993-3_49)
  -- MoTT, code [imzhangyd/MoTT](https://github.com/imzhangyd/MoTT), no licence.
* SPTnet: see `docs/decode/tracks-plan.md` on `claude/netfit-tracks`
  ([doi:10.1101/2025.02.04.636521](https://doi.org/10.1101/2025.02.04.636521); code MIT).

**Licences, for SMAPpy (BSD-3)**: u-track, TrackMate, ilastik and BNP-Track are GPL-3 and MoTT has
no licence: re-implement from the papers, never copy.  LapTrack, Ultrack, Trackastra, trackpy (BSD-3),
btrack, motile, hytra, Baxter Algorithms, KymoButler, DeepTrack2, SPTnet, ByteTrack (MIT) may be read
and reused with their notices.  Not checked: Icy's Spot Tracking plugin (Icy is GPL), FIESTA, MTT,
plusTipTracker, KymographClear, AMTraK, KymoAnalyzer, Biggles, Spilger's code (none found public).
