---
version: "4"
covers: [smappy.plugins.fit_tracks_net.FitTracksNet, smappy.plugins.fit_tracks_net.TierChooser, smappy.track_net.half_levels, smappy.track_net.choose_tier, smappy.plugins.fit_tracks_net.FitTracksNet.finish, smappy.plugins.fit_tracks_net.FitTracksNet.preview, smappy.plugins.fit_tracks_net.track_states, smappy.plugins.fit_tracks_net.tracking_model_problem, smappy.track_net.NetTrackEngine, smappy.track_net.link_cues, smappy.track_net.link_table, smappy.track_net.link_options, smappy.tracking.states.link_states, smappy.tracking.states.link_states_both, smappy.tracking.offsets.link_by_offsets, smappy.tracking.offsets.link_layers, smappy.tracking.cut.cut_tracks, smappy.netfit.predict.Predictor, smappy.dynamic_layer.own_frames, smappy.track_fit.lit_mask, smappy.channel_overlay.overlay_table, smappy.region_runs.column_table]
---

## What it does

Kinesin walking on microtubules in a living cell, imaged on a widefield
microscope, is dim and crowded: stuck motors, diffusing ones and a haze of
fast molecules lie on top of the few that walk.
[Fit moving spots](plugin:Localize/Track fit) handles this with a Gaussian
fit, a motion filter and nearest-neighbour linking.  *Fit moving spots
(network)* does the same job with a
[neural network](plugin:Panels/Glossary) instead -- SMAPpy's
[DECODE](plugin:Localize/DECODE)-like network, trained on simulated movies in
which molecules move.

For each localization the network says three things beyond where the
molecule is:

* **where it was in the frame before** -- an *offset* in x and y, with an
  uncertainty (a sigma) for each;
* **how it moves** -- the probability that it is *still*, *walking* or
  *diffusing* (`p_still`, `p_walk`, `p_diff`);
* and it finds about **three times as many localizations** in the
  kinesin simulations as the Gaussian fit, because it reads seven frames at
  once and has learnt what a dim moving spot looks like.

The localizations are then linked into
[tracks](plugin:Panels/Glossary) by what the network said: each track
carries how likely it is to be still, walking or diffusing, and each of
these predicts where its next localization lies -- a walker on its own line
of travel, a stuck molecule where it was.  A localization joins the track
whose prediction, and its own offset back, fit it best.  In a crowded field
a walker's neighbours lie inside any fixed linking distance, but not on its
line.  The linking runs once forwards and once backwards in time, and only
the links both runs make are kept.

The result is what *Fit moving spots* gives: the localizations with
`track_id`, a `channel` per colour, `layer` 1 for the still ones, `lit` for
those in the lit part, and the tracks as a
[region table](plugin:Panels/Glossary).  So
[Classify tracks](plugin:Analysis/Tracking/Classify tracks),
[Track view](plugin:Analysis/Tracking/Track view) and
[Tracking summary](plugin:Analysis/Tracking/Tracking summary) work
unchanged.  *Classify tracks* also reads the network's state, which takes out
the chance walkers.

**On the kinesin simulations and movie 6** (docs/tracking-network-plan.md):
with *Classify tracks* after it, the network found 2.5 times (GFP) and 1.8
times (far-red) the walkers of *Fit moving spots* on movie 6, with no walkers
at all on the movie's shuffled control; on the simulations it was ahead in
both the share of true walkers found and the share of called walkers that
walk, at every density.  Stuck molecules land in the right class far more
often (55–72 % of their localizations against 30–34 %), and far fewer stuck
or diffusing molecules are called walkers.

**What it needs**: nothing but the movie, the camera and, for two colours,
the beads that register the halves.  *trained model* and *second colour's*
start empty, which is *auto* -- said in grey inside each field: SMAPpy ships
three tracking models that differ by how bright the spots are and how much
background they sit on, and each half of the movie gets the one its own
frames call for (see *The model on auto* below):

| model | photons a frame | background a pixel | for |
| --- | --- | --- | --- |
| *tracking dim* | 30 – 600 | 3 – 60 | far-red dyes |
| *tracking mid* | 150 – 3 000 | 20 – 600 | fluorescent proteins (GFP) |
| *tracking bright* | 200 – 8 000 | 100 – 3 000 | bright spots on a high background |

All three were trained on spots 75 – 250 nm wide (σ) at a pixel of
105.6 nm, with walkers, diffusing and stuck molecules mixed.  Each is
downloaded the first time a run uses it (about 10 MB), kept in the
configuration directory's `models` folder, and checked against the hash
SMAPpy lists before every use: a file that differs is refused.

**Your own model** for data none of them was trained for: *Train a
model...* opens the training window, where the part *molecules move* is on.
A split camera's halves each get their own model (*trained model* and
*second colour's*): the training window, opened from here, takes this
fitter's *channels* and writes a job per half, each prefitted on its half's
own frames; its *Use this model* puts each half's model back into this
fitter, the other half's into *second colour's*.  A model trained without
moving molecules is refused, and so is a model of the tracks pilot with
outputs no longer read.

**Shipped models by name**: the menu beside *trained model* and *second
colour's* lists *auto* (the field emptied) and each shipped model with what
it was trained for.
A chosen one reads `shipped: NAME`, which a saved workflow or batch keeps,
so it runs the same model on another computer.  A model trained on
Gaussians is not tied to a camera: it sees spots a range of pixels wide, so
on another pixel size `sigma_nm` is its width in the data's pixels times the
data's pixel.

**When not to use it**: for molecules that do not move (a DECODE or
Gaussian fit); for a live acquisition (it needs the whole movie).  The thresholds below were set on one kinesin preset and one
movie, so check a new kind of data against its shuffled control.

## How it works

```figure-setup
from smappy.track_net import LinkOptions, link_cues
rng = np.random.default_rng(3)
f = np.arange(30)
# a walker at 0.5 px a frame passing 0.4 px from a stuck molecule, and a slow diffuser
walker = np.c_[f * 0.5 + 4, np.full(30, 5.0)]
stuck = np.c_[np.full(30, 11.0), np.full(30, 5.4)]
diff = np.c_[np.cumsum(rng.normal(0, 0.25, 30)) + 6, np.cumsum(rng.normal(0, 0.25, 30)) + 9]
pos = np.r_[walker, stuck, diff] + rng.normal(0, 0.08, (90, 2))
frame = np.r_[f, f, f]
off = np.r_[np.tile([-0.5, 0.0], (30, 1)), np.zeros((30, 2)), np.r_[[[0, 0]], diff[:-1] - diff[1:]]]
p_still, p_walk = np.r_[np.zeros(30), np.ones(30), np.full(30, 0.2)], np.r_[np.ones(30), np.zeros(60)]
for k in (18, 19, 24):       # the walker called still, its offset lost: twice, then once
    p_still[k], p_walk[k], off[k] = 0.7, 0.25, 0.0
cue = {"off_dx_px": off[:, 0] + rng.normal(0, 0.05, 90), "off_dy_px": off[:, 1] + rng.normal(0, 0.05, 90),
       "off_sx_px": np.full(90, 0.15), "off_sy_px": np.full(90, 0.15),
       "p_still": p_still, "p_walk": p_walk, "p_diff": np.r_[np.zeros(60), np.full(30, 0.8)]}
tid, layer = link_cues(frame, pos[:, 0], pos[:, 1], cue, LinkOptions())
tid_layers, layer_layers = link_cues(frame, pos[:, 0], pos[:, 1], cue, LinkOptions(states=False))
from smappy.track_net import HalfLevels, choose_tier
from smappy.plugins.fit_tracks_net import tracking_tiers
tiers = tracking_tiers()
bg_grid, ph_grid = np.geomspace(1, 5000, 90), np.geomspace(20, 30000, 90)
chosen = [[choose_tier(HalfLevels(0.8 * b, b, p, 100), [t["trained_for"] for t in tiers]) for b in bg_grid]
          for p in ph_grid]
tier_map = np.array([[k for k, _ in row] for row in chosen])
held = np.array([[said.startswith("chosen") for _, said in row] for row in chosen])
```

**1. Each half in its own frames.**  The movie is held whole.  With a split
camera each half is cut from the chip (flipped where the camera's
arrangement mirrors it) and, under
[alternating excitation](plugin:Panels/Glossary), read only in the frames
its laser lit -- found from the halves' brightness as *Fit moving spots*
finds them.  A half's *own frames* are what the network reads and what the
linking counts in.

**2. The model.**  On *auto* each half is measured before its network runs
(see *The model on auto*) and given the lowest shipped model that holds its
background and spots; the run's text says which, and for what.

```figure Which shipped model *auto* gives a half, by its background (a pixel) and its spots' photons (a frame); the light area is held by none, where the nearest is taken and a model of your own is advised.  Far-red halves of the kinesin movies lie at 10 – 23 and 220 – 290, GFP halves at 520 – 960 and 1 200 – 8 000.
fig.set_size_inches(5.5, 3.6)
ax = fig.subplots()
colours = np.array([[0.85, 0.35, 0.25], [0.25, 0.55, 0.85], [0.95, 0.75, 0.2]])
img = colours[tier_map] * np.where(held, 1.0, 0.45)[..., None] + np.where(held, 0.0, 0.55)[..., None]
ax.imshow(img, origin="lower", aspect="auto", extent=(0, 1, 0, 1))
lx = lambda v: np.log(v / bg_grid[0]) / np.log(bg_grid[-1] / bg_grid[0])
ly = lambda v: np.log(v / ph_grid[0]) / np.log(ph_grid[-1] / ph_grid[0])
for k, t in enumerate(tiers):
    ax.text(lx(np.sqrt(np.prod(t["trained_for"]["background"]))), ly(np.sqrt(np.prod(t["trained_for"]["photons"]))),
            t["name"].split()[-1], ha="center", va="center", fontsize=9)
ticks = [1, 10, 100, 1000]
ax.set_xticks([lx(v) for v in ticks], [str(v) for v in ticks])
ax.set_yticks([ly(v) for v in (100, 1000, 10000)], ["100", "1000", "10000"])
ax.set(xlabel="background (photons a pixel)", ylabel="spots (photons a frame)")
```

**3. The network.**  Each half goes through its model.  The network reads 7
own frames around the one it localizes, so the first and last 3 own frames
of a half have no localizations.  Each localization keeps its offsets
(`off_dx_px`, `off_dy_px`, chip pixels) and their sigmas (`off_sx_px`,
`off_sy_px`), and its state's probabilities.  A half's lit area is measured
from its median frame, as *Fit moving spots* measures it, for the densities
*Classify tracks* reports.

**4. The halves overlaid** by the beads' registration, as in *Fit moving
spots*, and the *after the fit* steps (drift and the like) run.

**5. Linking by the states.**  Each colour on its own, own frame by own
frame.  Every open track predicts where its next localization lies, once
for each state, from its last 6 localizations: *still* at their mean,
*walking* on the straight line fitted to them, *diffusing* around the last
one, spread by the track's own diffusion.  How much each prediction counts
is the track's state probability, carried from frame to frame (a state is
kept with probability 0.95), times the network's call of the candidate.
The candidate's own offset back to the track's end is checked too.  One
optimal assignment per own frame then takes the links that cost less than
*link cost* (3); the rest start tracks.  A moving track waits *track
memory* own frames for its next localization (2: one missed frame
bridged), a still one *still track memory* (2).

So a walker the network calls still for a frame or two, which loses its
offset there, still lies where its walk predicts and stays one track; a
stuck molecule beside the walk lies where no walk goes and stays apart.

**6. Both directions.**  The same linking runs with time reversed, and only
the links both runs make are kept.  Forwards, a link is chosen before the
next frame can show that a neighbour continues better; backwards, that
neighbour is seen first.  A wrong link seldom wins both ways.  Each
localization's `layer` is 1 where the network calls it still (above *still
above*, 0.4), for the tracks' region table; it no longer decides the
linking.

```figure A walker passing a stuck molecule, called still for two frames and then one with its offset lost, and a slow diffuser.  Left: the two layers linked by the offsets alone break the walker at each still call into pieces (each a colour; still layer as squares).  Right: the states keep it one track and the stuck molecule apart.
fig.set_size_inches(9, 2.6)
axes = fig.subplots(1, 2, sharey=True)
for ax, t_, l_, title in ((axes[0], tid_layers, layer_layers, "offsets, two layers"),
                          (axes[1], tid, layer, "states, both ways")):
    for t in np.unique(t_[t_ >= 0]):
        m = t_ == t
        ax.plot(pos[m, 0], pos[m, 1], ("s" if l_[m][0] else "o") + "-", ms=3, lw=0.8)
    ax.set(xlabel="x (px)", title=title, aspect="equal")
axes[0].set_ylabel("y (px)")
```

The older linking is the *linker* *offsets, two layers*: each localization
joined to the track that ends where its offset says its molecule was, by
the distance in units of the offset's sigma, no link beyond *gate* (3)
sigmas, a moving track waiting *memory* own frames (1); the localizations
called still linked apart, with their own *still memory* (10) and *still
gate* (5 sigmas).

**7. The cut.**  Each track is cut where it jumps -- a step longer than 3
times its median step and 2.5 times its own precision, judged by its second
differences -- but not between two localizations the network calls
diffusing, whose steps are heavy-tailed; and where a walk turns sharply
(more than 90° or a threefold change of speed over 4 localizations each
side), judged only where both stretches walk.  A single localization is no
track.

**8. The region table**: per track its colour, length, first and last frame,
duration, displacement, speed, eccentricity, the walking test (as *Fit
moving spots*'), whether it is a still track (`layer`), and the mean of the
network's state probabilities (`p_still_mean`, `p_walk_mean`,
`p_diff_mean`).

## In detail

**The model on auto.**  Each half's own frames are sampled (at most 100,
spread over the movie).  Their median frame is the background; over the lit
part (the median frame's smooth level above the middle of its range, as for
the lit area) its 10th percentile and median are read.  The spots are the
local maxima of the frames less that median, smoothed by a Gaussian of one
pixel, each frame about its own level, more than 6 robust standard
deviations high; a spot's photons are the sum over 5 × 5 pixels less 25
times the median of the ring around them.  The ring matters: a bleaching
movie's first frames lie above its median frame everywhere, and summed over
the box that lift was read as photons -- the GFP halves of the kinesin
movies came to 7 000 – 9 800 photons a spot, their fits to 750 – 3 800.

The rule comes from scoring each model on data inside and outside its
ranges (docs/tracking-network-plan.md, §8).  A model on data above its tops
did as well as the one trained there: *tracking mid* on the GFP walkers, up
to 3 800 photons on 780 a pixel, found as many walkers as *tracking bright*
with a third of its chance walkers.  A model on data under its bottom edges
lost half to two thirds of the walkers: *tracking mid* on the far-red
walkers, on a background of 10 – 18.5 under its 20.  So the shipped model
chosen is the lowest whose bottom edges lie under the data -- its background
from at most 1.1 times the half's 10th percentile, its photons from at most
1.1 times the spots' median -- and whose tops are not far below them: the
half's median background and the spots' median photons at most 1.5 times
its tops.  Fewer than 20 spots say nothing about the photons, and the
background alone decides.  Where no model holds a half, the one nearest on
a log scale of background and photons is used, and the run says to train
one.

On the kinesin movies of the M5: every far-red half *tracking dim*; the
GFP halves *tracking mid* on four movies and *tracking bright* on three, on
backgrounds of 740 – 960 a pixel, where the two had scored alike; the
motorPAINT movies *tracking mid* and *tracking dim*.

**The offsets' units.**  The network predicts in the half's own pixels; a
flipped half's offsets are turned back with its positions, so `off_dx_px`
points along the chip's x.  The linking divides positions by the pixel size
and compares them with the offsets in pixels.

**The states' cost.**  A track holds its state probabilities $\pi$ (still,
walking, diffusing) and its last 6 localizations.  A candidate at $r$, $g$
own frames after the track's end $r_e$, with the network's call $q$ of its
states and precision $\sigma$, has under each state $k$ a Gaussian density
$N_k(r)$: still around the mean of the 6, with their precision and 0.05 px
of wobble; walking around the fitted line's position $g$ frames on, with
0.3 px a frame of jitter (while the track has fewer than 3 localizations,
the end's own offset is its velocity); diffusing around $r_e$ with variance
$2\sigma^2 + 2 D g$, $D$ the track's own diffusion from its diffusing
steps, weighted against a prior from the data's diffusing offsets over 3
steps.  The mixture

$$L = \sum_k \left(\pi T^g\right)_k\, q_k\, N_k(r)$$

with $T$ the transition matrix (0.95 on its diagonal), is multiplied by the
check of the candidate's offset $d$ back to the end, a Gaussian of
variance $g s^2 + \sigma_e^2 + \sigma^2$ in 95 % and uniform within
3 px in 5 % (an offset lost on a still call should not veto a link).  The
cost is $c = -\log(L \cdot O / u^2)$ with $u$ the uniform's density: how
much better the link explains the candidate than a localization scattered
at random.  No candidate farther than 8 px; the network's calls floored at
0.02; after a link the track's $\pi$ is the mixture's posterior.  Run
backwards, frames are negated and the offset checked is the track end's,
which points at the earlier candidate.

**Why both directions, and these numbers** (docs/tracking-network-plan.md
§9).  On Nestor's single-colour kinesin cells the two layers broke a fitted
walker into 3.5 pieces, and 93 % of the breaks between the layers were the
walker itself called still for a frame or two.  Linked by the states forwards only, those were bridged, but two cells
overlaid made 15 walkers in 100 of two cells' molecules (8.3 tuned); both
ways and at a cost of 3, 3.5 (gate 0.3 in *Classify tracks*, over all of a
track's rows; 3.9 over its moving ones), against 3.9 for the two layers and
5.5 for the best joins of their pieces.  Breaks cut into
true walkers were restored 80 % of the time (8 % with the two layers), a
fitted walker lay in one track twice as often, and the shuffled controls
of seven movies gave as few chance walkers as before.  On the kinesin
simulations more true walkers were found (GFP, gate 0.3: 57 % against 53 %
at the lowest density) and the called walkers' precision was lower, by 0.03
to 0.05 at the lowest density and 0.10 at the highest: a crowded field
still gives the states some wrong links.  Looking
two frames ahead changed little; a veto where a track leaves one straight
line in x(t), y(t) cut real walks, whose steps and pauses are no line.

**The offsets' cost** (*linker* *offsets, two layers*) of linking a
localization at own frame $t$, position $r$, offset $d$ and sigmas
$(s_x, s_y)$ to a track ending at $r_e$ in own frame $t - g$:

$$c = \sqrt{\left(\frac{x + g d_x - x_e}{g s_x}\right)^2 + \left(\frac{y + g d_y - y_e}{g s_y}\right)^2} + 0.5 (g - 1)$$

with each sigma at least 0.05 px (the network's floor), and no link where
the first term exceeds the gate.  The assignment is the Hungarian method
over every localization of the frame and every open end.

**Why the two layers' still layer has its own gate.**  Read from the simulation's truth,
a stuck molecule's track breaks most often where two consecutive
localizations lie just beyond the gate: their distance in sigmas has the
right median but a tail ten times heavier than a Gaussian's (11 % of
consecutive pairs beyond 3 sigmas, where 1 % would be expected).  A gate of
5 for the still layer raised the share of stuck localizations in *stopped*
tracks by 3–4 points at every density and changed nothing for the walkers.

**Why the offsets alone need two layers.**  Linked together with the
moving ones by the offsets alone, the chance neighbours of a crowded field
-- stuck molecules, static spots -- are chained into long false walks (the GFP half of movie 6: 69 chance walkers
per 100 µm² on the shuffled control); left out, they are lost.  For a
project of slowly diffusing molecules, which the network calls still half of
the time, the layers cut a diffuser at every flip: switch *still ones apart*
off there.

**Edge frames.**  The network reads 3 own frames on either side, so the
first and last 3 of each half are not localized.

## Parameters
### model.path
Empty (*auto*) unless the data fall outside every shipped model (the run
says so): then a job folder's `model.safetensors` from the training window
with *molecules move* on.  A model's header says whether it predicts offsets; a
model without them is refused before the movie is read.

### model.path_2
For a split camera whose dyes differ in brightness and background (GFP and
a far-red dye), a model trained for each half: the training window's
`_other` job.  Empty, the second half gets its own shipped model (*auto*),
whatever the first field holds; for one model on both halves, choose it in
both.

### model.threshold
Lower finds more dim molecules and more false ones; the linking and the
classes are robust to a few false localizations, which seldom link.

### tracks.linker
*states, both ways* for kinesin among stuck and diffusing molecules, where
it was measured.  *offsets, two layers* gives the tracks of SMAPpy before
2026-12, for a comparison; on a crowded simulation its called walkers were
the more precise.

### tracks.track_memory
1 cuts a walker at every missed frame: it mixed two overlaid cells a little
less but restored 62 % of breaks cut into true walkers, against 80 % at 2.
Blinking dyes want more.

### tracks.still_track_memory
At 10, a stuck molecule's track waited long enough to collect whatever
passed it later; 2 was the largest single gain in tuning the states.

### tracks.link_cost
Lower keeps fewer links: both ways, at 4 a cell overlaid on another made
4.7 wrong walkers in 100, at 3 3.5, with the same breaks restored.  In
units of the log of a density, so a change of 1 is a factor of 2.7 in how
much better a link must be than chance.

### tracks.layers
*offsets, two layers* only.  On for walkers among stuck molecules; off for
diffusing molecules (see *In detail*), with *memory* raised to 3.

### tracks.memory
*offsets, two layers* only: the largest step in own frames (1: consecutive
ones).  Each frame more added 2–3 points of the true walkers found and cost
3–6 points of the called walkers' precision on the simulations.

### tracks.still_memory
*offsets, two layers* only.  10 bridges a stuck molecule's dark frames; it
hardly changes how many pieces a stuck molecule is broken into, which the
gate does.

### tracks.cut
Off only to look at the tracks as linked.  The cut raised the walkers'
precision by 0.07 at every density on the simulations without losing any.

## Output

The localizations: each fit's position, photons, background, `prob`, the
cues (`off_dx_px`, `off_dy_px`, `off_sx_px`, `off_sy_px`, `p_still`,
`p_walk`, `p_diff`), `track_id` and its length, `layer` (1: called still -- with *offsets, two
layers*, linked in the still layer), `camera_channel` (the half) and `channel` (the colour) for
two colours, `lit`.  The fit's record (each colour's own frames, the lit
areas) goes into the table's metadata, where *Classify tracks* reads it;
on *auto* so does which shipped model each half was fitted with and the
levels it was chosen for (`network_tracks_models`), which the run's text
says too.

The region table *per track_id: Fit moving spots (network)* and a figure of
the walking tracks with their speeds.

A good result: few walkers on a shuffled copy of the movie after *Classify
tracks* (its frames in random order within each laser).  A bad one: walkers
on the shuffled copy -- the model was trained for other photons,
backgrounds or speeds; train one for these data.

## References

Speiser A, Müller LR, Hoess P, et al. (2021) Deep learning enables fast and
dense single-molecule localization with high accuracy. *Nat Methods* 18:
1082–1090. [doi:10.1038/s41592-021-01236-x](https://doi.org/10.1038/s41592-021-01236-x)
-- DECODE, the network this one descends from.
