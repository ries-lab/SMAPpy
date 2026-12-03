---
version: "1"
covers: [smappy.chain.ChainPlugin.run, smappy.plugins.fit_tracks_net.FitTracksNet.run, smappy.plugins.classify_tracks.ClassifyTracks.run, smappy.plugins.track_summary.TrackSummary.run]
---

## What it does

Takes a widefield movie of kinesins -- one colour, or two on the halves of
a split camera -- from the raw frames to one row of numbers, as
[Kinesin tracking](plugin:Analysis/Tracking/Workflow/Kinesin tracking)
does, but with a tracking network in place of the Gaussian fit and its
motion filter: how many molecules walk, stop, diffuse or stay stuck per area
and minute, how many walk in both colours together, and how fast and how far
they walk.

It is a [chain](plugin:Panels/Glossary): the plugins it runs, one after the
other, each with its own settings in a section of this panel, inside the
folded *steps* section.  The settings at the top are those that differ
between data sets:

* *movie* -- the raw movie (a batch sets it to each of its files);
* *read* -- the whole chip (one colour), or *two channels*, a split
  camera's halves;
* *excitation* -- simultaneous, or alternating lasers;
* *trained model* and *second colour's model* -- the network.  Left empty
  (*auto*, said in grey inside each field), as they start, each half gets the shipped tracking model that its own
  frames call for -- *tracking dim* for far-red dyes, *tracking mid* for
  fluorescent proteins, *tracking bright* for bright spots on a high
  background -- downloaded the first time (see
  [Fit moving spots (network)](plugin:Localize/Track fit network)), so the
  chain runs on a movie with nothing trained.  For data none of them holds
  (the run says so): *Train a model...*, below these settings, opens the
  training window with the movie, camera, halves and excitation filled in
  and *molecules move* on; its *Use this model* puts the model back here,
  the other half's job (`<folder>_other`) into *second colour's model*;
* *registration from*, *registration file* and *bead movies* -- how the two
  halves are put on top of each other;
* *walker walks* -- how far a track must walk in one stretch to count as a
  walker;
* *stuck from* -- how long a still track must last to count as stuck.

On the kinesin simulations and movie 6 of the M5 data the network found 2.5
(GFP) and 1.8 (far-red) times the walkers *Kinesin tracking* found, with no
walkers at all on the movie's shuffled control (docs/tracking-network-plan.md).

## How it works

**1. Fit.**  [Fit moving spots (network)](plugin:Localize/Track fit network)
gives each half its model (on *auto* the shipped one its brightness and
background call for), localizes each half in its own frames with it, overlays the halves
by the beads, and links each colour by the network's offsets -- the
localizations it calls still apart from the moving ones -- into tracks
(`track_id`, `layer` 1 for the still ones).

**2. Every localization.**  The *layers* step shows the localizations with
no filter: the network has chosen them.

**3. Classes.**  [Classify tracks](plugin:Analysis/Tracking/Classify tracks)
sorts every track into short, walker, stopped, diffusing, unclear or stuck
(the still tracks lasting at least *stuck from*), with the network's walking
probability as a gate on the walkers and a promotion of the tracks it calls
walking; with two colours it pairs the tracks that move together, against a
chance control.

**4. Walkers as ROIs** and **5. Summary** as in *Kinesin tracking*: an ROI
per walking molecule with its *colours* keyword, and the walkers boxed in
the raw frames and counted per area and minute.

**Nothing changes until the end.**  The chain runs on a copy of the session;
the table, the ROIs and the results reach the session only when the whole
chain has succeeded.

## Output

As *Kinesin tracking*'s: the text of each step, the figures and the
summary's movie, the table (with the network's cue columns beside
`track_id`, `track_class` and `pair_id`), one ROI per walking molecule, and
the region tables of `track_id` and `pair_id`.
