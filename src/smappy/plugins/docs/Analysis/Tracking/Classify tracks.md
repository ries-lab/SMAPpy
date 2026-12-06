---
version: "6"
covers: [smappy.plugins.classify_tracks.ClassifyTracks.run, smappy.plugins.classify_tracks.own_frames_of, smappy.plugins.classify_tracks.colours_of, smappy.plugins.classify_tracks.draw_classes, smappy.track_classes.track_sigma, smappy.track_classes.classify, smappy.track_classes.pair_tracks, smappy.track_classes.chance_pairs, smappy.track_classes.classes_in_time, smappy.track_classes.own_index, smappy.tracking.processive.segment_tracks, smappy.dual_colour.link_traces, smappy.dual_colour.co_movement]
---

## What it does

A movie of kinesin in a cell, fitted and linked by
[Fit moving spots](plugin:Localize/Track fit), holds thousands of
[tracks](plugin:Panels/Glossary): motors that walk along a microtubule,
some that stop, molecules that diffuse, stuck ones, and many tracks too
short to tell.  *Classify tracks* says which is which, track by track, and
-- for a two-colour movie, one dye in each half of a split camera -- which
tracks of the two colours are one molecule.

Each track gets one **class**:

* **walker** -- it walks at least 400 nm in a straight line;
* **stopped** -- it stands still most of the time;
* **diffusing** -- it wanders most of the time;
* **unclear** -- none of these holds;
* **short** -- fewer than 8 localizations, or under 0.8 s: too little to
  say;
* **stuck** -- a molecule *Fit moving spots* found in the static layer (what
  stays put over many seconds), or one the network of
  [Fit moving spots (network)](plugin:Localize/Track fit network) called
  still (its still layer), that lasts at least 2 s.

With two colours, each track of one colour is joined to the track of the
other colour that goes with it.  Two levels are reported: **together** --
the two are close at the same times -- and **co-moving** -- they also move
the same way at the same speed.  A co-moving pair is a **dual** molecule.
To see how many pairs come by chance at this density, the same pairing is
run with the second colour shifted by 3 µm, and the count is reported
beside the real one.

The classes are counted per colour and, where an area is known, per 100 µm²:
the [ROI](plugin:Panels/Glossary) when one is drawn, else the part of each
half that was lit, which *Fit moving spots* measures.

Use it after *Fit moving spots*.  It works on any table of linked tracks --
from [Link tracks](plugin:Analysis/Tracking/Link tracks), say -- but then
there is no stuck class (no static layer), no lit area, and each colour's
own frames are found from the localizations.  On M5's movie 6 version 2
(pauses from 3 localizations) called 11 of 16 tracks Jonas judged by eye to walk walkers, and none of the 6 he
judged not to.  In simulations with a known truth, about half the walking
tracks were called walkers and three quarters of those called walkers
walked, for motors at 0.6 µm/s.  For slow motors (0.2 µm/s) it is poor:
a fifth were found.

**With the network's state.**  A table from *Fit moving spots (network)*
says for every localization how likely the network thinks its molecule is
still, walking or diffusing (`p_still`, `p_walk`, `p_diff`).  Then a part
*network state* appears, and the mean walking probability of each track
does two things: a track called a walker whose mean over its moving
localizations is below 0.3 is made *unclear* -- this took out every chance walker of movie 6's shuffled control
-- and a moving track that is no walker becomes one where its mean reaches
0.6, it holds 8 localizations and it ends at least 400 nm from where it
started -- walkers the segmentation missed.  On the kinesin simulations the
two together raised the share of true walkers found and the share of called
walkers that walk in every case (the GFP half at the lowest density: 0.50 to
0.55 and 0.74 to 0.82).

**Which layers it reads.**  With more than one localization
[layer](plugin:Panels/Glossary) visible, *layer* chooses: all visible layers
together, the default, or one of them -- what it acts on is what those
layers show.  With one layer visible the choice is not shown, and a hidden
layer is never read.  Before version 4 it read layer 1 alone, whichever
layers were shown.

## How it works

```figure-setup
from smappy import track_classes as TC
rng = np.random.default_rng(1)
own_s, noise = 0.1, 60.0
tid, own, x, y, kind = [], [], [], [], []
def add(i, o, xx, yy):
    tid.append(np.full(len(o), i)); own.append(o)
    x.append(xx + rng.normal(0, noise, len(o))); y.append(yy + rng.normal(0, noise, len(o)))
n = 40
o = np.arange(n)
for i in range(6):
    sx, sy = 3000.0 * i, 0.0
    a = rng.uniform(0, 2 * np.pi)
    if i < 2:      # walkers
        add(i + 1, o, sx + 600 * o * own_s * np.cos(a), sy + 600 * o * own_s * np.sin(a))
    elif i < 4:    # stopped
        add(i + 1, o, np.full(n, sx), np.full(n, sy))
    else:          # diffusing
        add(i + 1, o, sx + np.cumsum(rng.normal(0, 250, n)), sy + np.cumsum(rng.normal(0, 250, n)))
tid, own, x, y = (np.concatenate(v) for v in (tid, own, x, y))
err = np.full(len(tid), 10.0)
out = TC.classify(tid, own, x, y, err, own_s, 0.05)
```

**1. Each colour's own frames.**  Under
[alternating excitation](plugin:Panels/Glossary) each half of the chip is
lit every other frame, and a track lives in its colour's frames, 100 ms
apart at 50 ms per frame.  The spacing comes from *Fit moving spots*'
record; without it, a colour whose localizations keep to every other frame
is taken to be lit every other frame.

**2. Each track's own precision.**  The fit's
[localization precision](plugin:Panels/Glossary) (`xy_err_nm`) is far too
small for dim spots on a bright background: 8–16 nm reported, 45–160 nm of
real scatter in movie 6.  With the reported value every walker looks as if
it wandered.  So each track's precision is measured from the track itself:
three consecutive positions $\mathbf{r}_{k-1}, \mathbf{r}_k,
\mathbf{r}_{k+1}$ give a second difference $\mathbf{r}_{k+1} - 2
\mathbf{r}_k + \mathbf{r}_{k-1}$, in which a steady walk cancels and only
the scatter is left.

```figure Six simulated tracks scattering 60 nm, though the fit reports 10 nm: two walkers, two stopped, two diffusing.  Left: the tracks, coloured by the class each got.  Right: each track's precision measured from itself (dots) against the true scatter (line) and the reported value (dashed).  The diffusing tracks (5, 6) are off the scale: their own motion adds to the second differences.
hues = {"walker": "#1f77b4", "stopped": "#ff7f0e", "diffusing": "#2ca02c", "unclear": "#9467bd", "short": "#b0b0b0"}
fig.set_size_inches(7.5, 2.8)
a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.4, 1]})
for i, c in zip(out["id"], out["class"]):
    m = tid == i
    name = TC.CLASSES[c]
    a.plot(x[m] / 1000, y[m] / 1000, ".-", lw=0.6, ms=2, color=hues[name])
    a.text(x[m][0] / 1000, y[m][0] / 1000 + 1.3, name, fontsize=7, ha="center", color=hues[name])
a.set(xlabel="x (um)", ylabel="y (um)", aspect="equal")
b.plot(out["id"], out["sigma_nm"], "o", color="0.2")
b.axhline(noise, color="0.5")
b.axhline(10, color="0.5", ls="--")
b.set(xlabel="track", ylabel="precision (nm)", ylim=(0, 100))
fig.tight_layout()
```

**3. Walks, pauses and diffusion.**  Each track is cut into pieces --
walking in a straight line, paused, or diffusing -- by
`tracking.processive.segment_tracks`, with that precision: the number and
kinds of pieces that explain the track best, a penalty for each piece
keeping it from cutting too finely.  A pause must hold at least *pauses
from* (5) localizations: fewer go with the walk or the diffusion beside
them.  Walks are kept only where they explain the track much better than
any cutting without walks (a *walking score* of at least 6).

**4. The class.**  From the pieces: a walk of at least *walks* (400 nm)
makes a **walker**; else more than half of the localizations paused make it
**stopped**, more than half diffusing **diffusing**, and otherwise
**unclear**.  A track with fewer than *at least* localizations or lasting
less than *lasting* is **short** whatever its pieces.  A track of the
static layer's spots is not cut into pieces -- it stands still by
construction -- and is **stuck** when it lasts at least *stuck from*, else
short.

```figure One walker's pieces: its position along its direction against time (dots), the walk found (line) and the pause before it.  A walk of 400 nm or more makes the track a walker; the speed reported is the longest walk's.
from smappy.tracking.processive import segment_tracks
rng2 = np.random.default_rng(4)
t = np.arange(50) * own_s
pos = np.where(t < 1.5, 0.0, 600.0 * (t - 1.5)) + rng2.normal(0, noise, 50)
seg = segment_tracks(np.ones(50, np.int64), t, pos, rng2.normal(0, noise, 50), noise, exposure=0.05,
                     min_pause=5)
fig.set_size_inches(5.0, 2.6)
ax = fig.subplots()
ax.plot(t, pos, ".", color="0.5", ms=4)
s = seg.segments
for k in range(len(s["kind"])):
    lo, hi = s["start"][k], s["end"][k]
    ax.plot([lo, hi], [s["x_start_nm"][k], s["x_end_nm"][k]], lw=2,
            color="#1f77b4" if s["kind"][k] == 0 else "#ff7f0e")
ax.set(xlabel="time (s)", ylabel="along the track (nm)")
fig.tight_layout()
```

**5. Pairs** (two colours only).  A track of colour 1 and one of colour 2
are **together** when their localizations, taken within 60 ms of each other
(*matched within*: the two colours are one frame, 50 ms, apart under
alternating excitation), are within 200 nm (*together within*) for at least
half of at least 5 such matches.  This is
[MINFLUX dual colour](plugin:Analysis/MINFLUX/MINFLUX dual colour)'s
pairing, `dual_colour.link_traces`.  A pair is **co-moving** when the time
both are seen, cut into windows of 1 s, has windows where either moves at
100 nm/s or more, and in at least half of those the two colours' lines
agree: directions within 30°, speeds within a factor 1.5, and the lines
within 200 nm of each other at the window's centre.

**6. Chance.**  The pairing is run again with colour 2 shifted by 3 µm in x
and y.  Nothing is one molecule then, so what is found is what the density
of tracks gives by chance.

**7. Counts.**  Per colour, the tracks of each class -- only those starting
in the lit part when the area is the lit one -- and, divided by the area,
walkers and stuck molecules per 100 µm².

## In detail

**The precision** of a track is

$$\sigma = \frac{1.4826\ \mathrm{MAD}(d)}{\sqrt{6}}$$

over the second differences $d$ of x and of y, pooled, taken only where three
localizations come in consecutive own frames.  For independent errors of
$\sigma$ per axis, $r_{k+1} - 2 r_k + r_{k-1}$ has variance $(1 + 4 + 1)
\sigma^2$; a constant velocity cancels.  The median absolute deviation
(MAD), times 1.4826, is the standard deviation of a Gaussian that is not
moved by a jump or a turn.  A track needs three such triples; with fewer it
keeps the fit's own value.  The measured value is never less than the fit's
own `xy_err_nm` (NaN taken as 30 nm, at least 5 nm): a track scattering
less than its fits say does not get credit for it.  A diffusing track's
second differences hold its motion as well -- each step's variance $2 D
\Delta t$ per axis enters them -- so its measured precision is too large;
its positions are then explained more easily as a pause or as noise about
a line, and some diffusing molecules are called *stopped* or *unclear*.

**The segmentation** is the one `tracking.processive.segment_tracks` makes:
every stretch of a track scored by the maximum likelihood of a line (walk),
a point (pause) or a random walk with a diffusion coefficient along and one
across the track (diffusion, blurred by its motion over the *exposure*,
Berglund 2010), the best set of stretches found exactly by dynamic
programming, with a penalty of $2 \log n$ per parameter.  Its walking score
is how much worse, in $-2 \log L$, the best cutting without walks is.

**Why a pause needs 5 localizations.**  The segmentation holds a walker to
a continuous path: a pause after a walk starts where the walk ended, so its
place costs nothing.  A pause at a track's end therefore costs one unit of
penalty ($2 \log n$) more than the walk alone, a pause inside a walk four
(the walk after it pays for its speed again).  With the segmentation's own
3 localizations, the first or last few fits of a walk that happen to lie
close together read as a stop: straight walks with the scatter of movie 6
got a stop at an end in 10–14 % of tracks, inside in 1 %.  Compared with
the true motion in the kinesin simulation, a third of the walkers' stops at
their ends were such noise, a third another molecule the track carried on
onto, and a third the walker's own pause; 5 localizations take the walkers
with a stop from 45 to 24 % there and from 36 to 23 % on movie 6's GFP half,
and make 0.04–0.05 more of the called walkers true ones, at the cost of 1
in 100 walkers.  Pauses shorter than 0.5 s are no longer told apart.  The
times are own frames times their spacing, so a speed is in nm/s.

**Stuck** tracks last from their first static spot to their last plus one
spacing of the static layer (5 own frames by default): a spot stands for
the frames around it.  The static layer is a ±40 frame median, so a spot is
there only for a molecule present more than half of that window; *stuck
from* 2 s drops the ones seen once or twice.

**Pairing** in detail is `dual_colour.link_traces`: candidate pairs of
tracks overlapping in time, the more close matches first, joined greedily
so that a molecule never holds two tracks of one colour at once -- a
molecule can hold several tracks of a colour one after another.  Every
moving track belongs to a molecule, numbered `pair_id` 1, 2, ... in time
order: a pair's tracks share one, a track with no partner in the other
colour is a molecule of its own -- as [MINFLUX dual colour](plugin:Analysis/MINFLUX/MINFLUX dual colour)
numbers its molecules, so that an ROI of `pair_id` is one molecule, in one
colour or both.  The static layer's tracks have -1.  The time is the movie's frame times the
frame time, so the alternating colours stay 50 ms apart.

**Co-movement** is `dual_colour.co_movement`: in each window a straight
line $x(t), y(t)$ fitted to each colour by least squares.  A window is
judged only when the faster colour moves at *moving from* or more and each
colour is seen over a stretch that covers *travel* at that speed: a line
through a few localizations of a stepping motor says nothing about its
direction.

**The lit area** is *Fit moving spots*' (`track_fit.lit_mask`): its
pedestal -- the static layer's level without its spots -- above the middle
of its 2–98 % range.  A track counts toward a density when its first
localization is lit.  With an ROI drawn, the ROI's area is used and every
track in it counts.

**The network's state** (`track_classes.classify`'s `p_walk`): per track
the mean of `p_walk` over its localizations, `p_walk_mean` in the region
table.  The gate reads the mean over the localizations the network does not
call still (`p_still` below 0.5), `p_walk_moving_mean`, where a track has at
least 3 of them, else the mean over all: the fitter's linking keeps a
walker's pauses in its track, and their low `p_walk` would otherwise pull a
walker that pauses under the gate.  The promotion reads the mean over all.
The gate is applied after the classes above, the promotion after
the gate and after *short*, so a promoted track is a walker even if it lasts
less than *lasting*; the still layer's tracks are never promoted.  The
thresholds were set on one kinesin preset and one movie; a project of other
motors may want other values.

**The classes in time** count the tracks present in each window of *in
time per*: a track is present in a window when it has a localization there.

## Parameters

### id_column
*Fit moving spots* writes `track_id`; any linked table's track column works.

### timing.frame_time_ms
Needed for seconds.  *Fit moving spots* records it; a table from elsewhere
takes the file's.

### timing.exposure_ms
Only the diffusing pieces use it.  For most cameras the exposure is the
frame time; type it for a camera that is dark between frames.

### timing.excitation
*auto* takes the fit's record and, without it, alternating when each colour
keeps to every other frame.  Type it when a colour is too sparse to tell.

### classes.min_locs
8 localizations are the fewest the segmentation can cut into a walk and a
pause.  Raising it moves tracks to *short*.

### classes.min_span_s
0.8 s at 10 own frames a second is 8 frames.

### classes.min_walk_nm
400 nm separates the walkers from diffusion in movie 6.  250 nm, tried,
let diffusing molecules that went straight for a moment through.  For a
slow motor or a short field lower it, and check the result in
[Track view](plugin:Analysis/Tracking/Track view).

### classes.majority
At 0.5, a track half paused and half diffusing is unclear.

### classes.min_score
6 is the segmentation's own default.  Higher calls fewer walkers.

### classes.min_pause
5 at 10 own frames a second is half a second.  3, the segmentation's own
minimum, makes many short stops at the ends of walks that are noise or
another molecule (see *In detail*); raise it further only if pauses under
a second do not matter.

### classes.stuck_s
2 s: the static layer keeps only molecules present for about 4 s of its
±40-frame window, so most stuck tracks are far longer.

### network.on
Off to classify a network's tracks by their motion alone, as a table from
*Fit moving spots* is classified.

### network.gate
0.3 removed every chance walker on the shuffled control of movie 6.  It is a
dial: on the simulations 0.5 made 0.73–0.92 of the called walkers true ones
for a few points of the walkers found, 0.7 more than 0.9 for a third to a
half of them.

### network.moving_only
On for the tracks of *Fit moving spots (network)* since its linking by the
states (version 4), which keeps pauses inside walks.  Off reads every
localization, as before: a walker that pauses for half its track then
falls under the gate.

### network.promote
0.6 gave back the walkers the segmentation missed without taking diffusers;
lower promotes diffusers that the network calls walking for a while.

### pairing.on
Off for a two-colour table where only the classes are wanted.

### pairing.max_dt_ms
A little more than one frame under alternating excitation, so each
localization meets the other colour's in the next frame.  For colours
lit together, a fraction of a frame.

### pairing.max_distance_nm
About three times the tracks' precision.  Larger finds more pairs and more
chance pairs; watch the chance count.

### pairing.min_matched
5 matches are half a second of a pair under alternating excitation.

### pairing.window_s
1 s covers a few hundred nm of a walking motor.  Shorter windows are
judged less often (each colour must cover *travel*); longer ones bend with
a curved microtubule.

### pairing.min_speed_nm_s
A pair that never moves this fast says nothing about moving together, and
is not co-moving.

### pairing.comoving_share
Of the windows judged, the share that must match.  At 0.5 a pair that
moves together half the time is dual.

### pairing.chance_shift_nm
Much farther than *together within* and than a track's length, so that no
real partner is found.

### time_bin_s
For the figure of the classes over time; nothing else depends on it.

## Output

The **localization table** gains:

* `track_class` -- each localization's track's class: 0 short, 1 walker,
  2 stopped, 3 diffusing, 4 unclear, 5 stuck; -1 for no track.  The names
  are kept in the table (`track_classes` in its metadata).  A filter on it
  in the Render tab shows one class.
* `pair_id` -- two colours: the molecule the track belongs to, the same id
  for both colours' tracks of a pair, an id of its own for a track with no
  partner; -1 for the static layer's tracks.  An ROI of a `pair_id` is one
  molecule: [Kinesin tracking](plugin:Analysis/Tracking/Workflow/Kinesin tracking)
  makes one per walking molecule, and a track ROI over a `pair_id` shows
  both colours in [Track view](plugin:Analysis/Tracking/Track view).

With two colours the table also keeps the pair counts beside their chance
control, `track_pairs` in its metadata (together, co-moving, and the same by
chance, with the shift), so a later step or a saved file has them.

A **region table of the tracks**, *per track_id: Classify tracks*: `class`
(the code above), `walker` (1 for a walker: what
[Segment regions](plugin:Analysis/Regions/Segment regions)' *keep* reads,
`walker == 1`, to make an ROI of each), `n_locs`, `span_s`, `sigma_nm` (the track's own
precision), `walking_score`, `longest_walk_nm`, `walk_speed_nm_s` (the
longest walk's speed), `walking_share`, `paused_share`, `diffusing_share`,
`static` (1 for a static layer's track), `lit` (its first localization
lit), and for two colours `channel`, `pair` (its `pair_id`),
`together` (its molecule is seen in both colours), `comoving` and `dual`
(the same as `comoving`).
[Filter regions](plugin:Analysis/Regions/Filter regions) on `class` = 1
keeps the walkers' localizations.

A **region table of the molecules**, *per pair_id: Classify tracks*:
`both` and `together` (1 for a pair, seen in both colours), `walker` (1
when any of its tracks is a walker: *keep* `walker == 1` makes an ROI of
each walking molecule), `dual` (as `comoving`), `n_0`,
`n_1` (localizations per colour), `n_traces`, `n_matched`, `within`,
`separation_nm` (their median distance), `dx_nm`, `dy_nm`,
`comoving_share`, `windows` (windows judged), `angle_deg`, `speed_ratio`,
`line_distance_nm`, `comoving`, `track_0`, `track_1` (each colour's longest
track) and `class_0`, `class_1` (their classes); the co-movement's values
are NaN, and `comoving` 0, for a molecule of one colour.

The **text** gives each colour's class counts, walkers and stuck molecules
per 100 µm² of the lit area or the ROI, and the pairs together and
co-moving beside the chance counts.  On movie 6: 207 together and 78
co-moving, against 24 and 1 by chance; walkers 43 (GFP) and 19 (far-red),
stuck molecules 56 and 6 per 100 µm² lit.  A good result has far fewer
chance pairs than real ones; where they come close, the field is too dense
for *together within*.

The **figure**: the classes per colour; the share of each class among the
tracks present over time (short ones left out), colour 2 dashed; and, for
two colours, the pairs against chance.

## References

* Berglund AJ. Statistics of camera-based single-particle tracking.
  *Phys Rev E* 82, 011917 (2010) -- the motion blur of the diffusing
  pieces.
  [doi:10.1103/PhysRevE.82.011917](https://doi.org/10.1103/PhysRevE.82.011917)
