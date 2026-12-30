---
version: "3"
covers: [smappy.plugins.fit_tracks.FitTracks, smappy.plugins.fit_tracks.FitTracks.finish, smappy.plugins.fit_tracks.FitTracks.preview, smappy.plugins.fit_tracks.link_colours, smappy.plugins.fit_tracks.track_values, smappy.plugins.fit_tracks.options_of, smappy.track_fit.TrackEngine, smappy.track_fit.fit_half, smappy.track_fit.TieredFinder, smappy.track_fit.passes, smappy.track_fit.lit_mask, smappy.track_fit.duplicate_rows, smappy.track_fit.TrackEngine.record, smappy.dynamic_layer.own_frames, smappy.dynamic_layer.running_median, smappy.dynamic_layer.layers, smappy.motion_filter.walker_score, smappy.motion_filter.path_points, smappy.motion_filter.admit, smappy.motion_filter.motion_score, smappy.traces.walking, smappy.traces.steady, smappy.traces.line_velocity, smappy.channel_overlay.overlay_table, smappy.tracking.link.link_tracks, smappy.region_runs.column_table]
---

## What it does

Kinesin motors walking along microtubules in a living cell, imaged on a
widefield microscope, are hard to localize.  The movie is dense: stuck
motors, slowly diffusing ones, a haze of fast cytosolic molecules and the
cell's own glow all lie on top of the few that walk.  The walkers are dim --
a GFP walker gives a few hundred photons per frame, a far-red one a hundred
or two.  A standard fit
([Gaussian 2D](plugin:Localize/Gaussian 2D)) sees a walker passing a stuck
spot as one blob, and its threshold, set by the bright static spots, rejects
most of the dim walkers.

*Fit moving spots* is a fitter made for this.  It takes a movie of one
colour -- the whole camera chip -- or of two: a split camera with one dye in
each half (a [splitter](plugin:Panels/Glossary)), often lit by the two
lasers in turn ([alternating excitation](plugin:Panels/Glossary)), and the
beads that register the halves.  It gives back the localizations, linked
into [tracks](plugin:Panels/Glossary), and the tracks as
[regions](plugin:Panels/Glossary): a
[region table](plugin:Panels/Glossary) with a row per track that says its
length, speed and whether it walks.  Two colours add what only they have:
the overlay of the halves by the beads, and a colour per localization and
per track.  Everything else is the same for one colour and two.

It does three things a standard fit does not:

* it takes out what **stays put** before fitting -- each pixel's running
  median over time -- so the walkers are fitted on their own (the *dynamic
  layer*);
* it finds where something **moves steadily**, without localizing it first:
  a *motion filter* sums each stretch of frames shifted along a bank of
  velocities, so a walker too dim to see in one frame adds up over nine;
* it **keeps dim fits** that a usual threshold would drop, where the motion
  filter vouches for them: near a path it found, in that frame.

Use it for steady movers in dense, dim movies -- motors, transported
cargoes.  It is not for diffusing molecules (the motion filter vouches for
steady motion only, and the running median keeps a slowly diffusing
molecule) nor for a sparse movie of bright spots, where
[Gaussian 2D](plugin:Localize/Gaussian 2D) and
[Link tracks](plugin:Analysis/Tracking/Link tracks) do as well.  It needs the
whole movie in memory and fits no live acquisition: the median at each frame
needs the frames after it.

On movie 6 of M5's dual-colour kinesin data it finds about 70 GFP and 28
far-red walking tracks per 100 µm² of the lit field.  With the movie's frames
shuffled -- every spot kept, no motion -- the same counting finds 25 and 4:
chance alignments of spots that happen to line up.  What lies above that,
about 45 and 24 walkers per 100 µm², is what the method adds to chance.  By eye, nearly
all of the GFP walkers only the admitted dim fits find are walkers; in the
far-red half about half of what the walking test calls a walker is not one
-- that half needs a stricter test: [Classify tracks](plugin:Analysis/Tracking/Classify tracks),
run after this fit, sorts the tracks into walkers, stopped, diffusing and
stuck molecules and pairs the two colours.

It also fits the **static layer's spots** -- the stuck molecules the
running median holds -- and keeps them beside the moving ones, marked
`layer` 1, so that *Classify tracks* can count them.

## How it works

```figure-setup
import tempfile
from pathlib import Path
from smappy.plugins import Context, settings_from
from smappy.plugins.simulate import Simulate, SimulateSettings, preset_values
from smappy.io.tiff import open_stack
from smappy import dynamic_layer as dl, motion_filter as mf
from smappy.metadata import CameraMetadata
from smappy.pipeline import FitSettings, LocalizationEngine
from smappy.plugins.fit import DetectionSettings, GaussianModelSettings
from smappy.track_fit import TieredFinder, TrackOptions, fit_half
values = preset_values("Kinesin tracking (two colours)")
values.update({"n_frames": 140, "camera.size_px": 160, "field_um": 16.9, "cell.footprint_um": 10.0,
               "cell.filaments": 12, "cell.tubes": 20, "acquisition.blur_steps": 2,
               "camera.tiff": True})
sim = settings_from(SimulateSettings, values)
sim.seed = 3
folder = Path(tempfile.mkdtemp())
sim.camera.path = str(folder / "kinesin.sim.yaml")
Simulate().run(Context(), sim)
frames = np.concatenate([b for _, b in open_stack(str(folder / "kinesin.tif")).frames(chunk=200)])
photons = (frames.astype(np.float32) - 100.0) * 0.24
w = photons.shape[2] // 2
halves = [photons[:, :, :w], photons[:, :, w:][:, :, ::-1]]
own, said = dl.own_frames(dl.brightness(halves), "auto")
gfp = halves[0][own[0]]
static, dynamic, pedestal = dl.layers(gfp, 40, 5)
score = mf.walker_score(dynamic, mf.speeds_px(mf.SPEEDS_UM_S, 105.6, 0.1), 16, static_half_frames=0)
camera = CameraMetadata.from_dict({"conversion": 0.24, "offset": 100.0, "pixelsize_um": 0.1056,
                                   "em_on": False, "read_noise_e": 1.34})
finder = TieredFinder(DetectionSettings(cutoff=0.6).finder(), 1.2)
engine = LocalizationEngine(camera, finder, GaussianModelSettings().model(), FitSettings(roisize=7))
done = fit_half(gfp, engine, finder, camera, TrackOptions(), 0.1, score=score)
truth = open_stack(sim.camera.path).truth()
t = {k: np.asarray(truth[k]) for k in ("frame", "x_nm", "y_nm", "channel", "component", "state_true", "z_nm")}
walk = (t["channel"] == 1) & (t["component"] == 0) & (t["state_true"] == 0) & (np.abs(t["z_nm"]) < 300)
```

**1. Own frames.**  With alternating excitation each half of the chip is
lit every other frame, and only those frames are its *own*: the median, the
motion filter and the linking all count in them.  Which frames light which
half is read from the halves' brightness, never from the laser metadata,
which has been wrong.  The half whose lit frames stand out most decides;
the other half gets the other frames -- a dim far-red half is often brighter
under the GFP laser than under its own.

```figure Each half's mean brightness per frame of a simulated alternating movie.  The GFP half (left) decides: its own frames (dots) are the bright ones.  The far-red half (right) is brighter in the GFP frames than in its own, so it takes the other frames rather than its own vote.
bright = dl.brightness(halves)
fig.set_size_inches(7.5, 2.4)
axes = fig.subplots(1, 2)
for c, ax in enumerate(axes):
    ax.plot(bright[:, c], color="0.6", lw=0.8)
    ax.plot(own[c], bright[own[c], c], ".", color=("#3b8fd9", "#e0453a")[c], ms=4)
    ax.set(xlabel="frame", ylabel="mean photons per pixel", title=f"colour {c + 1}: {said[c]}")
    ax.title.set_fontsize(8)
fig.tight_layout()
```

**2. The static layer.**  Each pixel's median over the ±40 own frames
around each frame is what stays put there: stuck motors, aggregates, the
cell.  A walker crosses a pixel in a few frames and is not in the median.
The frames less the median, plus a smooth *pedestal* -- the static layer's
level without its spots, so the fitter sees each spot on the background it
would have seen there -- are the *dynamic layer*, which is fitted.  A molecule that leaves or
bleaches while the median still holds it leaves a dark hole; the peak
finder looks for bright spots and never fits a hole.

```figure One own frame of the GFP half: as recorded, its static layer, and the dynamic layer that is fitted -- the frame less the static layer, on the static layer's level without its spots.  The circles are the walkers in focus at that moment (the simulation's truth): the static spots around them are gone from the dynamic layer, the lit field's shape stays.
k = len(gfp) // 2
here = walk & (t["frame"] == own[0][k])
fig.set_size_inches(7.5, 2.7)
axes = fig.subplots(1, 3)
top = np.percentile(gfp[k], 99.8)
for ax, image, title in zip(axes, (gfp[k], static[k], dynamic[k]), ("raw", "static layer", "dynamic layer")):
    lo = np.percentile(image, 1) if title == "dynamic layer" else 0
    hi = np.percentile(image, 99.8) if title == "dynamic layer" else top
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
    ax.plot(t["x_nm"][here] / 105.6, t["y_nm"][here] / 105.6, "o", mfc="none", color="#e0453a", ms=9)
    ax.set(xlim=(-0.5, image.shape[1] - 0.5), ylim=(image.shape[0] - 0.5, -0.5))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
```

**3. The motion filter.**  For every frame and every velocity in a bank
(five speeds from 0.2 to 1 µm/s, 16 directions each, and standing still),
the nine own frames around it are shifted back along the velocity and
summed, so a spot moving at that velocity piles up in one place.  The nine
frames are summed as three parts of three, and the score is the *smallest*
of the three parts' z-scores: a spot must be there early, in the middle and
late, where the velocity puts it -- one bright frame cannot make a score.
The best velocity's score at each pixel and frame is kept.  Local maxima
above the *threshold* are linked into paths, and a path that walks -- it
gets at least 3 pixels from start to end, and the velocities found along it
point the way it goes -- gives its points: frame, place, score and the
velocity of a line fitted along the whole path.

```figure The motion filter on the dynamic layer: each pixel's best score over the movie, its colour the direction of the velocity it was found at.  Walkers draw lines of one colour along their microtubules.  Right: the walking paths' points at threshold 4 (dots) on the simulation's true walking positions in focus (grey).
points = mf.path_points(score, 4.0)
fig.set_size_inches(7.5, 3.4)
a, b = fig.subplots(1, 2)
a.imshow(mf.velocity_projection(score, 3.0, 10.0))
a.set_title("best score, hue = direction", fontsize=9)
inside = walk & np.isin(t["frame"], own[0])
b.plot(t["x_nm"][inside] / 105.6, t["y_nm"][inside] / 105.6, ".", color="0.8", ms=2)
b.scatter(points["x"], points["y"], c=points["path"] % 10, cmap="tab10", s=3)
b.set(xlim=(0, gfp.shape[2]), ylim=(gfp.shape[1], 0), aspect="equal")
b.set_title(f"{len(np.unique(points['path']))} walking paths", fontsize=9)
for ax in (a, b):
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
```

**4. Detection and fit.**  The dynamic layer's frames are searched for
candidate spots at a low cutoff (*cutoff value* 0.6 by default), and each is
fitted with a Gaussian in a small [fit box](plugin:Panels/Glossary) (7
pixels): a large box catches a neighbour in a dense field.  Each candidate
remembers whether the usual cutoff (1.2) would have found it too -- one
filtering of the frame, two thresholds on it.

**5. What is kept.**  A fit that passes the usual cutoff and the usual
quality filter (`xy_err_nm` at most 25, `logl_rel` at least −2,
`sigma_nm` at most 250) is kept.  The others -- dim, or of poor quality --
are kept only where the motion filter vouches for them: within 200 nm of a
walking path's point in their frame, and passing a loose filter
(`xy_err_nm` at most 60, `sigma_nm` at most 350).  These are *admitted*.
The filter never removes a fit; it only lets dim ones in.

```figure Every kept fit of the simulated GFP half over the movie: grey the usual ones, red those the motion filter admitted.  Most admitted fits lie on walkers' paths (the true walking positions in focus, light blue) and fill gaps between the usual fits there; the others are on walkers out of focus or on diffusers that moved straight for a while.
L = done["locs"]
adm = np.asarray(L["admitted"]) > 0
fig.set_size_inches(5.0, 4.6)
ax = fig.subplots()
inside = walk & np.isin(t["frame"], own[0])
ax.plot(t["x_nm"][inside] / 1000, t["y_nm"][inside] / 1000, ".", color="#9cc8ee", ms=3)
ax.plot(np.asarray(L["x_nm"])[~adm] / 1000, np.asarray(L["y_nm"])[~adm] / 1000, ".", color="0.6", ms=1.5)
ax.plot(np.asarray(L["x_nm"])[adm] / 1000, np.asarray(L["y_nm"])[adm] / 1000, ".", color="#e0453a", ms=3)
ax.set(xlabel="x (um)", ylabel="y (um)", aspect="equal",
       title=f"{int((~adm).sum())} usual fits, {int(adm.sum())} admitted")
ax.invert_yaxis()
ax.title.set_fontsize(9)
```

**6. The static layer's spots.**  The running median is fitted too, where
it was computed exactly: every 5th own frame (*computed every*).  Its spots
are the molecules that stay put -- stuck motors, aggregates -- and are kept
as the usual fits are (usual cutoff and filter), marked `layer` 1.  A
moving fit within 150 nm of a static spot in that frame (*same spot
within*) is the same molecule seen in both layers and is dropped.  Every
fit, moving or static, says whether it lies in the half's **lit part**
(`lit`): where the pedestal is above the middle of its 2–98 % range, so a
disc of illumination counts and the dark corners do not.  The lit part's
area is kept with the table, for densities per area lit.

**7. The halves overlaid.**  The second half's localizations are moved
onto the first by the beads' [registration](plugin:Panels/Glossary), as
[Overlay channels](plugin:Analysis/After fit/Overlay channels) does: from a
saved `_2ct.h5`, beads already fitted as two channels, or bead movies fitted
here (*beads*).  `channel` is written from the half, `camera_channel`.  Then
the steps of *after the fit* run -- drift correction and the like.

**8. Tracks.**  Each colour is linked on its own by
[Link tracks](plugin:Analysis/Tracking/Link tracks)' linker, counting in its
own frames: a [jump](plugin:Panels/Glossary) of at most 300 nm between two
own frames, a [memory](plugin:Panels/Glossary) of 3 own frames, at least 5
localizations per track.  A linker that predicts each track's next place
from its velocity was tried and found no more walkers, and on shuffled
frames made walkers from chance alignments, so the linker is today's.  The static spots are linked apart, in the
static layer's frames (150 nm, a memory of one of them, *spots linked
within* and *spots' memory*), and numbered after the moving tracks: a stuck
molecule is one track over the movie and never joins a walker's.

**9. The tracks as regions.**  Per track: its colour, its layer (static spots' tracks 1), number of
localizations, first and last frame, duration, displacement from the first
point to the last, speed (a straight line fitted to its positions against
time), eccentricity (the spread along its long axis over that across) and
the walking test.  A track **walks** when it gets at least 400 nm from its
first point to its last, its eccentricity is at least 3, and it progresses
steadily: its place along the line from its first to its last point rises
with time (a rank correlation of at least 0.8), and no single jump makes
more than half of the way.

## In detail

**Own frames.**  Each half's mean photons per frame, $b_t$.  For each half
the frame pairs $(2k, 2k+1)$ vote on which parity is brighter, and its
contrast is the median of its lit frames over that of its dark ones, both
less the half's darkest frame.  The half of largest contrast gives its
parity; the other half takes the other.  Below a contrast of 1.5 even for
that half, every frame is every half's (simultaneous excitation).  Typed,
*excitation* sets the parity: frame 0 lights colour 1 (the main half) or
colour 2.

**The running median** at own frame $t$ is the median of frames
$t - N \ldots t + N$ (all $2N + 1$ of them; reflected at the movie's ends),
computed exactly at every 5th frame and the last, and linearly
interpolated between: the exact median at every frame took 13 s per half of
a 150-frame movie, the sampled one 2.5 s, and the static layer changes
slowly.  The dynamic layer is $D_t = F_t - S_t + P$, with the pedestal $P$
the static layer's median over time, median-filtered over 15 × 15 pixels
and smoothed by a Gaussian of 5 pixels: a static spot covers a few pixels
and does not move it, and the smoothing takes out the median filter's
plateaus, which the peak finder would otherwise answer with maxima of their
own -- in the simulations they cost two thirds of the walkers' fits.  A single number --
the median of the whole half -- was tried first: where the lit disc covers
only part of the half, as in M5's movies (61 % of the GFP half outside it),
it lay far below the disc's level and the fit inside the disc got a noise
model 2.3 times too low.  The map gives each pixel its surroundings' level,
inside the disc, outside it and across its edge.  On movie 6 the honest
level lets more fits pass: about 70 GFP walkers per 100 µm² against 56 with
the single number, and 25 against 12 on shuffled frames -- the same number
above chance, with more chance alignments among the denser fits.  It is handed to the fit as camera counts again,
$D_t / g + o$ with the camera's gain $g$ and offset $o$, so the fit's noise
model is the usual one.  Under a static spot the noise is underestimated:
the pedestal stands in for the static spot's shot noise.

*N* must exceed the frames a walker takes to cross the PSF, about 250 nm
over its speed per own frame.  In the simulations with a known truth, $N =
10$ erased walkers at 0.2 µm/s; $N = 40$ kept them and cost the fast ones
nothing, and found about twice the in-focus walkers a fit of the raw frames
found, at the same precision.

**The motion filter** runs on the dynamic layer, less a smooth haze (a
Gaussian of 6 pixels, frame by frame), each pixel divided by its own noise
(the robust spread over time, smoothed by 8 pixels).  For a velocity
$\mathbf{v}$ and a part $[a, b)$ of the window the response is

$$R(t) = \mathcal{F}^{-1}\left[ \hat{P} \sum_{k=a}^{b-1} \hat{F}_{t+k}\, e^{2 \pi i\, \mathbf{f} \cdot \mathbf{v} k} \right]$$

with $\hat{F}$ the frames' Fourier transforms and $\hat{P}$ a Gaussian of
1.3 pixels, the PSF: the shift is a phase ramp, exact and without
interpolation.  Each part's response is made a z-score over the movie
(median and 1.4826 × the median absolute deviation), and the score is the
smallest of the three parts' (−4..−1, −1..2, 2..5 own frames).  The local
maxima of each frame's score (over 5 × 5 pixels) are joined by the linker into paths (jumps of 2.5
pixels, a memory of one frame, at least 5 peaks).  A path walks when it
moves at least 3 pixels and the median cosine of the filter's velocities
against its net motion is at least 0.7.  The speeds are pixels per own
frame: µm/s × 1000 / pixel size × the own frames' spacing × the frame time
-- the movie's frame time is needed.

**Admission** (step 5) looks for the nearest path point in the fit's frame
within *near a path*; the fit then carries that point's score
(`motion_score`) and its path's velocity (`vx_nm_s`, `vy_nm_s`), whether it
was admitted or passed alone.  A fit near no path has NaN there.

**The speed** of a track is $|\mathbf{v}|$ of the least-squares line
$\mathbf{r}(t) = \mathbf{r}_0 + \mathbf{v} t$ through all its points, in
nm/s from the frame time.  The displacement over the duration would take
its two ends alone.

## Parameters

### excitation.mode
*simultaneous* for one colour, and for two colours lit together.  For two
colours lit in turn choose *alternating (from brightness)*, which finds the
parity from the halves' brightness; type the parity only for a movie whose
halves are both too dim to tell (a contrast below 1.5, said in the run's
text), where *alternating* takes every frame as both halves'.

### channels.split
*whole chip* is one colour: no beads, no overlay, no colour columns.  *two
channels* is two colours, one in each half: the part's *layout* says where
the halves lie, and *beads* how the second is put onto the first.

### static.half_frames
Above the frames a walker takes to cross 250 nm: 40 own frames suits 0.2
µm/s at 10 own frames a second.  Longer keeps slower walkers and starts to
keep molecules that come and go; a pause longer than *N* becomes static and
is lost from the dynamic layer.

### detection.cutoff
Low on purpose: candidates down to it are fitted, and those below the usual
cutoff are kept only along the motion filter's paths.  Raising it to the
usual cutoff fits fewer and admits fewer.

### fit.roisize
7 pixels: in a dense field a larger box catches a neighbour.  The kinesin
benchmarks found more walkers with 7 than with 13.

### static.spots
Off saves a few seconds and gives no stuck count: *Classify tracks* then has
no stuck class.  On movie 6, 4520 static spots were fitted and 671 moving
fits dropped as their duplicates (5 % of the GFP half's, 1 % of the
far-red's).

### static.duplicate_nm
About a fit box's half width.  Larger drops moving fits that pass close by
a stuck molecule; smaller keeps a stuck molecule's flicker as moving fits.

### motion.threshold
4 to 6.  Lower admits more dim fits and more chance alignments -- false
paths are mostly diffusing molecules that happened to move straight for a
few frames.  The benchmarks admitted at 4.  The Preview draws a new
threshold at once, from the score it kept.

### motion.usual_cutoff
The cutoff of a standard fit: what is kept without the filter's word.

### beads.source
*none* for one colour, or to look at each half on its own; the tracks are
then in each half's own place on the chip.

### tracks.memory
In own frames: 3 own frames of an alternating movie are 6 frames of the
movie.

### tracks.max_jump_nm
300 nm suits motors up to 1 µm/s at 10 own frames a second with dim,
imprecise fits; raise it for faster movers or slower frame rates.

## Output

The **localization table**: every kept fit, on the chip -- for two
colours both, with the second half moved onto the first when there are
beads.  Besides a fitter's usual columns:

* `channel` -- two colours only: the colour, 0 the main half, 1 the other
  (`camera_channel`, the half it was seen in, is the same);
* `admitted` -- 1 for a dim fit the motion filter vouched for, 0 for one
  that passed the usual cutoff and filter;
* `motion_score`, `vx_nm_s`, `vy_nm_s` -- the nearest walking path point's
  score and its path's velocity, NaN away from paths;
* `layer` -- 0 a fit of the dynamic layer, 1 a spot of the static layer;
* `lit` -- 1 when the fit lies in its half's lit part, 0 outside it;
* `track_id`, `track_length` -- the track and its number of localizations;
  -1 is in no track.

The table also keeps the fit's **record** (`track_fit` in its metadata):
each half's own frames (the first and the spacing), its lit area in µm²,
the static layer's sampling and how many moving fits were dropped as
duplicates.  [Classify tracks](plugin:Analysis/Tracking/Classify tracks)
reads it.

The **tracks as regions**: a region table of `track_id`, *per track_id: Fit
moving spots*, with the columns `channel` (two colours only), `n_locs`, `frame_first`,
`frame_last`, `duration_s`, `displacement_nm`, `speed_nm_s`, `eccentricity`,
`admitted_share` (the share of its localizations that were admitted),
`layer` (1 for a static spots' track) and `walking` (1 or 0).  It is what the Regions tab, *Filter regions* and the
region summaries read: [Filter regions](plugin:Analysis/Regions/Filter regions)
on `walking` keeps the walkers' localizations.

The **text** says which frames each half was found to be lit in, how the
halves were registered, how many static spots were fitted and moving fits
dropped as their duplicates, and -- per colour, for two -- the tracks, how
many walk, how many fits were admitted and how many static spots' tracks
there are.  The **tracks** figure draws the walking tracks
over the field and their speeds.

The **Preview** shows one frame of each half with the frames the median
needs around it: the frame as recorded, its static layer, the dynamic layer
with the kept fits (+ usual, × admitted), and the motion score with the
paths' points.  A good result has the walkers' fits on the dynamic layer
where the raw frame shows a blur of static spots, and the paths' points on
spots that move from frame to frame.  The far-red half is drawn mirrored, as
its pixels are cut.

## References

* Smith CS, Joseph N, Rieger B, Lidke KA. Fast, single-molecule localization
  that achieves theoretically minimum uncertainty. *Nature Methods* 7, 373-375
  (2010).
  [doi:10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449)
  -- the maximum likelihood fit.
