---
version: "1"
covers: [smappy.plugins.track_summary.TrackSummary.run, smappy.plugins.track_summary.track_table, smappy.plugins.track_summary.dual_kinds, smappy.plugins.track_summary.summary_data, smappy.plugins.track_summary.to_photons, smappy.track_summary.frame_pairs, smappy.track_summary.colour_images, smappy.track_summary.scale_to_bytes, smappy.track_summary.static_layer, smappy.track_summary.cell_mask, smappy.track_summary.box_paths, smappy.track_summary.pair_boxes, smappy.track_summary.Movie, smappy.track_summary.auto_zoom, smappy.track_summary.run_lengths, smappy.track_summary.pool, smappy.track_summary.pool_batch]
---

## What it does

Sums up one movie of moving motors -- kinesins walking along microtubules,
say -- in a movie and a row of numbers.

The **movie** is the raw camera frames, with a box round every
[walker](plugin:Panels/Glossary) for as long as it walks.  A two-colour
movie from a split camera is shown with its two halves on top of each
other: the first colour (GFP on M5) green, the second (far-red) magenta,
white where both are bright.  A box is **green** round a walker seen in
the first colour alone, **magenta** in the second alone, and **white**
round a walker whose partner in the other colour moves with it.  The movie
plays in the result window and is written as a file on request.

The **numbers** describe the movie as one row:

* tracks per class per square micrometre of the cell and per minute;
* how many walkers move with a partner in the other colour (dual);
* the walkers' speeds and [run lengths](plugin:Panels/Glossary), per
  colour;
* the background brightness per colour, in photons per pixel.

Run as a step of a chain over many movies with
[smappy-batch](plugin:Panels/Batch window), each movie gives one row of
the batch's `summary.csv`.

It needs a table from [Fit moving spots](plugin:Localize/Track fit) --
localizations linked into [tracks](plugin:Panels/Glossary) (`track_id`),
with the half each was seen in (`camera_channel`) and, for two colours,
the halves overlaid by beads -- and the movie it was fitted from, found
from the path the table records or near the table, or chosen under *raw
frames*.  It reads the localizations, whatever the layer shows.

**Classes and pairs** come from
[Classify tracks](plugin:Analysis/Tracking/Classify tracks) when it ran
before: each track's class (`track_class`: short, walker,
stopped, diffusing, unclear, stuck), which walkers move with a partner in
the other colour (its region table's `dual`) and how many pairs one colour
shifted by 3 µm gives by chance (`track_pairs`).  Without it a track is a
walker when *Fit moving spots*' walking test says so, the others are
"other", and every walker is single: no box is white.

## How it works

```figure-setup
from smappy import kymograph as K
from smappy import track_summary as S
from smappy import traces as T
from smappy.plugins.track_summary import draw_summary, dual_kinds, summary_data
from smappy.simulate import ground_truth
from smappy.simulate.camera import camera_truth, render
from smappy.simulate.settings import (AcquisitionSettings, CameraOutputSettings,
                                      ComponentSettings, MoleculeSettings, OpticsSettings,
                                      SceneSettings, StructureSettings)
from pathlib import Path

# motors at 500 nm/s on one camera, the two lasers alternating; half carry a
# dye of each colour, the others one
m = MoleculeSettings(motion="walking", track="plane", speed_um_s=0.5, speed_std_um_s=0.1,
                     pause_rate_s=0.2, resume_rate_s=1.0, detach_rate_s=0.0,
                     detach_paused_rate_s=0.0, sites=2, photons_1=700.0, photons_2=700.0,
                     p_colour1=0.6, p_colour2=0.6, bleach_frames_1=1e9, bleach_frames_2=1e9)
scene = SceneSettings(n_frames=200, frame_time_ms=50.0, field_um=16.0, background=40.0, seed=5,
                      optics=OpticsSettings(pixelsize_nm=100.0, sigma_nm=130.0),
                      acquisition=AcquisitionSettings(excitation="alternating"),
                      camera=CameraOutputSettings(size_px=160, conversion=1.0, offset=0.0,
                                                  read_noise=1.0),
                      components=[ComponentSettings(name="walkers", structure=StructureSettings(
                          kind="molecules", density_um2=0.08), molecules=m)])
truth = ground_truth(scene)
spots = {k: np.asarray(v) for k, v in camera_truth(truth).columns.items()}
frames = render(truth).astype(np.float32)

# the true positions as the localizations, a track per motor and colour;
# the motors seen in both colours paired
colour = spots["channel"] - 1
ids = spots["track_id_true"] * 2 + colour
frame = spots["frame"].astype(np.int64)
x, y = spots["x_nm"], spots["y_nm"]
own = K.own_frames(frame, colour, [0, 1])
pairs = S.frame_pairs(len(frames), own)
gx, gy = np.meshgrid(np.arange(160), np.arange(160))
images = [S.colour_images(frames[pairs[c]], (gx, gy), lambda p: p) for c in (0, 1)]
r = T.runs(ids, frame)
t = frame[r.order] * 0.05
vx, vy = T.line_velocity(r, x[r.order], y[r.order], t)
walking = r.n >= 10
tracks = {"ids": r.ids, "colour": r.first(colour[r.order]), "walking": walking,
          "class": walking.astype(int), "names": ("other", "walker"),
          "speed": np.hypot(vx, vy), "run_length": S.run_lengths(ids, x, y, r.ids),
          "clock": True}
# a motor seen in both colours moves with its partner: dual
both = {m for m in np.unique(spots["track_id_true"])
        if len(np.unique(colour[spots["track_id_true"] == m])) == 2}
kinds = dual_kinds(tracks, {int(i): int(i) // 2 in both for i in r.ids})
boxes = S.box_paths(ids, S.movie_index(frame, own), x / 100, y / 100, kinds)
film = S.Movie([S.scale_to_bytes(im) for im in images], boxes, pixel_nm=100.0, zoom=3,
               box_nm=1000.0, frame_s=0.1)
```

**1. The frames.**  The raw movie is read whole.  On a split camera the
first half's pixels are taken as they are; the second half is read at the
places the bead [registration](plugin:Panels/Glossary) sends each of
them to -- the map *Fit moving spots* or *Overlay channels* moved the
localizations with, mirror included -- by interpolating between the
second half's pixels.  The points are mapped, not the image warped, so
the frames and the localizations agree to the precision of the map; *Track
view* reads its kymographs the same way.  Without a registration in the
table, choose it under *channel map*.

**2. Alternating excitation.**  With the lasers taking turns
([alternating excitation](plugin:Panels/Glossary)) each colour is lit in
every other frame, and which frames are whose is read from the
localizations: a colour of which at least 80 % keep to the even (or odd)
frames is alternating.  A movie frame is then a pair of camera frames,
each colour from its own: the movie has half as many frames, every one of
both colours, and nothing flickers.  Under simultaneous excitation a movie
frame is a camera frame.

**3. Contrast.**  Each colour is scaled once for the whole movie, between
the 1st and the 99.8th percentile of its frames (every fifth read): a dim
far-red dye shows beside a bright GFP, and brightness that changes over the
movie -- bleaching, a cell moving into focus -- shows as change.  With
*frames* set to *static layer removed*, each pixel's running median over
time (the [static layer](plugin:Panels/Glossary), 40 movie frames either
side) is subtracted first, and black is the median of what is left: what moves
or comes and goes is left on black,
walkers on a bright cell stand out, and molecules that do not move and the
cell itself vanish.

**4. The boxes.**  A walker's box is drawn in every movie frame from its
first localization to its last, centred where it is: between two
localizations its position is interpolated, so the box neither blinks nor
jumps where a fit is missing; two localizations in one movie frame are
averaged.  The movie is enlarged before the boxes are drawn (*enlarge*;
*auto* makes it about 900 pixels wide, by an even factor), so a box's line
is thinner than a camera pixel.

A co-moving pair is two tracks, one in each colour, but it gets one white
box: its path follows the mean of both colours' positions in each movie
frame, over every frame where either colour is seen.  A box per track
would draw two white boxes a little apart -- as far as the bead map leaves
the colours off, and as far as a walker moves in the half frame between
alternating lasers.  The pairs come from
[Classify tracks](plugin:Analysis/Tracking/Classify tracks)' region table
(`pair`).

```figure One movie frame of simulated motors on one camera, the two lasers alternating; the motors are walking at 0.5 µm/s. Each motor seen in both colours has a white box. A motor seen in one colour alone has a green box (first colour) or a magenta one (second).
fig.set_size_inches(5.0, 5.2)
ax = fig.subplots()
k = film.busiest()
ax.imshow(film.frame(k), interpolation="nearest")
ax.set_axis_off()
```

**5. The cell and the background.**  For each colour the static layer is
computed from its movie frames: each pixel's running median over 40 movie
frames either side, sampled every fifth frame.  Its median over time,
spread over 15 × 15 pixels and smoothed, is the *pedestal*: the level under
the static spots.  The cell is where the pedestal is above the midpoint
between its 2nd and 98th percentiles -- the lit cell against the dark
around it.  A half lit evenly, with no such edge (its percentiles less
than a quarter of its height above the camera offset apart), is all cell.
The background is the pedestal's median inside the cell, in photons per
pixel: cytosolic motors that do not resolve into spots, out-of-focus haze
and autofluorescence.  Cytosolic molecules are reported only this way for
now.

**6. The numbers.**  Each track's colour is that of its localizations,
its speed the slope of a straight line fitted to its positions against
time (`traces.line_velocity`, as *Fit moving spots* reports it), and its
run length the extent of its positions along its long axis.  Counts are
divided by the cell's area in µm² and the movie's length in minutes.

```figure The numbers of the simulated movie: the speeds of the walkers per colour, around the 0.5 µm/s they were simulated with, slower where they paused; their run lengths, cut short by the 10 s movie and the field's edge; and the walkers per µm² and minute (every simulated track walks).
fig.set_size_inches(10.0, 3.0)
masks = [S.cell_mask(S.static_layer(im)[2]) for im in images]
data = summary_data(tracks, kinds, masks, [0.0, 0.0], 200 * 0.05 / 60, 100.0, [0, 1],
                    Path("simulated.tif"), 200)
draw_summary(fig, data, [0, 1])
```

**7. Many movies.**  In a chain run by *smappy-batch* the step's numbers go
into the batch's `summary.csv`, one row per movie and a column per number
(`<step>.colour1.walker_per_um2_min`).  The walkers' speeds and run lengths
are kept as lists in each movie's `results.json`; `track_summary.pool_batch`
reads them all from the batch's output folder and describes them together
per colour -- the median, the quartiles and the count over every walker of
every movie -- beside the median over movies of each per-movie number.

## In detail

**The second half.**  The grid is the first half's chip pixels
$(u, v)$, at nanometres $(u s_x, v s_y)$ with pixel size $s$ -- the
coordinates the overlaid localizations are in.  The first colour's image is
the movie at $(u, v) - c$, $c$ the camera ROI's corner on the chip; the
second's at $T^{-1}(u, v) - c$, $T$ the registration from the second half
to the first, by bilinear interpolation, and 0 where that falls off the
frame.

**The photons.**  A level $L$ in camera counts is
$(L - o) \, g / G$ photons, with the offset $o$, the conversion $g$
(electrons per count) and, with EM gain on, the gain $G$, from the camera
the table records.

**The densities.**  For colour $c$ and class $k$,
$\rho_{c,k} = N_{c,k} / (A_c \, t)$, with $A_c$ colour $c$'s cell area in
µm² and $t$ the movie's length in minutes (its camera frames times the
frame time).  Without a frame time the densities are not a number, and
speeds are in nm per frame.

**The run length** of a track is $\max_i a_i - \min_i a_i$, with
$a_i = (p_i - \bar{p}) \cdot u$ its positions projected onto its first
principal axis $u$.

**Dual walkers.**  A walker is dual when *Classify tracks*' region table
of `track_id` says so (`dual`: paired with a track of the other colour,
and moving with it); the dual share is the dual walkers of a colour over
its walkers.  The chance counts are *Classify tracks*' own, kept in the
table's metadata, and given beside them as `pairs`.

## Parameters

### output.show
*raw frames* keeps the cell, its haze and the stuck molecules, which show
where the walkers are; *static layer removed* is clearer where walkers are
dim on a bright cell.  A motor paused for longer than about half the
median's window (40 movie frames) fades from it, as it becomes part of
the static layer.

### output.box_nm
About three times the spot's width: a box hugging the spot hides it, a wide
one crowds dense movies.

### output.zoom
Keep it even: an MP4 stores colour at half the resolution, and an odd
enlargement lets green and magenta pixels bleed into grey at their edges.
A large factor makes a large file.

### output.path
An MP4 plays anywhere but is compressed; at *high* quality and an even
enlargement the colours are kept to a few grey levels.  The TIFF is
lossless and opens in Fiji with its pixel size and frame interval; a GIF
loops in a slide.  The movie can also be saved from the player, at the
frame rate set there.

### excitation
*auto* reads it from the localizations, which is right unless a colour
has too few to tell; *alternating* insists and says so when the
localizations do not agree.

## Output

The **movie** is the result window's first figure: play it, scrub it with
the slider, set the frame rate and *Save movie...*.  Saved as a figure, or
on a batch's figure page, it is the frame with most walkers.

The **numbers** are in the text and, per colour (`colour1`, `colour2`):
`area_um2` (the cell), `background_photons`, `tracks`, `walkers`,
`dual_walkers` and `dual_share`, a `<class>_per_um2_min` per class
(`walker_per_um2_min`, `stuck_per_um2_min`, ...; without a classification
`walker` and `other`), `stuck` (the count, when classified), `speed_nm_s_median` and `run_length_nm_median`, and
the lists `speeds_nm_s` and `run_lengths_nm`; for the movie `frames`,
`minutes`, `classes`, and `pairs` (together, co-moving and their chance
counts) when the colours were paired.  The **table** figure holds the
ones to read first, a column per colour: the walking tracks, those moving
with a partner in the other colour and their share of the walkers, the
stuck tracks, each also per µm² and minute, all tracks, the background in
the cell (the median of the pedestal under the stuck spots -- the
cytosolic haze and the cell's own glow -- in photons per pixel and frame) and the cell's area; below them the pairs together and
co-moving, with their chance counts.  The **numbers** figure shows the
speeds, the run lengths and the densities.

A good result has walkers whose speed is the motor's -- around 0.5 to
1 µm/s for kinesin-1 -- and a cell area that matches the cell.  A cell
area of the whole field in a movie with a dark surround means the cell was
not found (a movie dim all over); speeds far above the motor's in short
tracks are false links between neighbouring spots.

## Differences from SMAP

Ported from SMAP's *Tracks_to_movie* (Ries 2020), for the movie.  SMAP
resamples the second half's image onto the first with the transformation;
here the second half is read at the points the map sends the first half's
pixels to, the inverse of the move the localizations had, so the frames and
the boxes cannot disagree.  SMAP marks the tracks' localizations in a third
colour; here boxes follow the walkers between fits, coloured by what they
are.  SMAP writes a TIFF only; here the movie plays in the window and is
written as TIFF, MP4 or GIF.  The numbers are new.

## References

* Ries J. SMAP: a modular super-resolution microscopy analysis platform
  for SMLM data. *Nat Methods* 17, 870–872 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
