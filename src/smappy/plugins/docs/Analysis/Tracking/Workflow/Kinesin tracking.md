---
version: "1"
covers: [smappy.chain.ChainPlugin.run, smappy.plugins.fit_tracks.FitTracks.run, smappy.plugins.classify_tracks.ClassifyTracks.run, smappy.plugins.track_summary.TrackSummary.run]
---

## What it does

Takes a widefield movie of kinesins -- one colour, or two on the halves of
a split camera -- from the raw frames to one row of numbers: how many
molecules walk, stop, diffuse or stay stuck per area and minute, how many
walk in both colours together, and how fast and how far they walk.

It is a [chain](plugin:Panels/Glossary) (also called a pipeline or
workflow): the plugins it runs, one after the other, each with its own
settings in a section of this panel, inside the folded *steps* section,
with a tick each to switch it on or off.  The settings shown at the top
are those that differ between data sets -- the movie, the microscope's
way of recording it, the motor and what counts as what -- not those that
tune the method, which stay in the steps.  Only those the settings as they
stand use are shown: one colour asks no registration, and two ask the
file or the bead movies, whichever *registration from* names.


* *movie* -- the raw movie to fit (a batch sets it to each of its files);
* *read* -- the whole chip (one colour), or *two channels*, a split
  camera's halves, each fitted on its own;
* *excitation* -- simultaneous, or alternating lasers (*auto* finds each
  colour's own frames from their brightness);
* *registration from*, *registration file* and *bead movies* -- how the
  two halves are put on top of each other: a saved channel map
  (`_2ct.h5`), or bead movies fitted for it;
* *speeds from* and *speeds to* -- the range of speeds the motor walks
  at, which the motion filter looks for: a motor slower than *speeds from*
  is found only where it is bright enough on its own;
* *walker walks* -- how far a track must walk in one stretch to count as
  a walker;
* *stuck from* -- how long a spot of the static layer must stay to count
  as stuck.

The split camera's arrangement (*layout*, *main channel*) is the
microscope's entry by default and set in the fit step where the
microscope has none.

The pages of the plugins explain the methods; this one what running them
together does.  Because it is a chain, it can be edited, saved under
another name, and run over a folder of movies in a batch, which gives one
row per movie in its `summary.csv`.

Run it on the movie itself; the camera and its pixel size are found as in any
fit, under the fitter's *microscope*.

## How it works

**1. Fit.**  [Fit moving spots](plugin:Localize/Track fit) fits the spots
that move on each frame less its static layer, and the static layer's own
spots beside them; with two channels it overlays the halves by the beads,
and it links each colour's fits into tracks (`track_id`).

**2. Every fit.**  The *layers* step shows the localizations with no
filter.  The fitter has already chosen its fits, and the default filter
(PSF width up to 180 nm) would drop the dim, wide fits it admits along
the motion filter's paths -- on the simulated kinesin movie, two walkers
of every three.

**3. Classes.**  [Classify tracks](plugin:Analysis/Tracking/Classify tracks)
sorts every track into short, walker, stopped, diffusing, unclear or
stuck (the static layer's long-lived spots), and pairs the two colours'
tracks that move together, against a chance control with one colour
shifted.

**4. Walkers as ROIs.**  [Segment regions](plugin:Analysis/Regions/Segment regions)
with *from an id attribute* makes an ROI of every walking molecule (*keep*
`walker == 1`), drawn as its track and turned along its long axis.  With
one colour a molecule is a track (`track_id`).  With two it is Classify
tracks' `pair_id` -- a track of one colour, or both colours' tracks found
together, one ROI for both, as
[MINFLUX dual colour](plugin:Analysis/MINFLUX/MINFLUX dual colour)'s
molecules are -- and it walks when either of its tracks does.  Each is
annotated in the keyword list *colours*: *dual* when its two colours move
together, *apart* when they are only near each other, *single* when it is
seen in one colour.  The ROI
manager then filters and sorts the walkers by it, and the per-region
steps -- [Track view](plugin:Analysis/Tracking/Track view)'s kymograph,
say -- run on each.

**5. Summary.**  [Tracking summary](plugin:Analysis/Tracking/Tracking summary)
boxes the walkers in the raw frames -- green and magenta for each colour,
white for one that walks in both -- and counts the classes per area of
the lit cell and per minute, with the walkers' speeds and run lengths and
the background.

**Nothing changes until the end.**  The chain runs on a copy of the
session; the table, the ROIs and the results reach the session only when the whole
chain has succeeded.

## Output

* **The text**: one line per step -- the fits and tracks, the classes and
  pairs, the summary's counts.
* **The figures** of each step, and the summary's movie, played in its
  result window and saved from there (or by the summary's *save as*).
* **The table**: the fits with `track_id`, `track_class` and, with two
  colours, `pair_id`.  The fitter saves it, as it does on its own, as
  `<acquisition>_locs.hdf5` next to the movie's folder.
* **The table** figure of the summary: the walking tracks per colour,
  those co-moving and their share, the stuck tracks, the background in the
  cell, and the pairs with their chance counts.
* **The ROIs**: one per walking molecule, with its *colours* keyword.
* **Per track**: Fit moving spots' and Classify tracks' region tables of
  `track_id`, and of `pair_id` for the molecules.
* **In a batch**: each step's numbers in `summary.csv`, one row per movie.
* **The log**: one entry for the chain, with every step's settings.
