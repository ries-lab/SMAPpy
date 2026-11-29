# A fitter for moving spots: plan (2026-11-29)

What the kinesin benchmarks showed (`benchmarks/kinesin_sim/RESULTS.md`), made a fitter of its own -- not an
option of the standard fitters, which stay as they are.  It reuses their parts and engines, the motion filter
(`smappy/motion_filter.py`), *Overlay channels*' registration and *Link tracks*' linker, and bundles them (Jonas):

* **in**: the movie and the beads (a `_2ct.h5`, a bead table or bead movies, as *Overlay channels* takes them);
* **out**: the localization table -- both halves in one coordinate frame, `channel` the colour -- with a track id
  per localization, and the tracks as regions: a region table of the track id (`Result.id_regions`, through
  `region_runs.column_table`), one row per track with its colour, length, duration, displacement, speed and
  whether it passes the walking test.

Classification beyond the walking test (`tracking/processive`, the far-red half's stricter test), dual-colour
pairing (`dual_colour.link_traces`) and the rest of the analysis come after, as plugins on the regions.

## What it does, per half of the chip and in that half's own frames

1. **Own frames.**  Simultaneous excitation, or alternating: which frames light which half is found from each
   half's brightness, never from the laser metadata (its parity flips between movies, and it has been wrong).
2. **Static and dynamic layer.**  Each pixel's running median over +-N own frames (default 40: shorter erases
   walkers slower than ~0.2 um/s) is the static layer; the frames less it, plus a flat pedestal, the dynamic one.
   The median is computed at every 5th frame and interpolated (2.5 s per half and 150 frames, against 13 s exact).
   Holes -- a molecule gone while the median still holds it -- are never fitted.
3. **Motion filter** on the dynamic layer, as `motion_filter.detect_walkers` with the long window: its walking
   paths' points (frame, x, y, velocity, score).
4. **Detection and fit** on the dynamic layer with the Gaussian fitter's engine, a 7 px box by default, candidates
   found at a low cutoff (0.6) with each one's filtered peak kept.
5. **What is kept**: a fit whose peak passes the usual cutoff (1.2) and the usual quality filter; and a dim one
   (below the usual cutoff, or failing the usual filter but passing a loose one: xy_err <= 60 nm, sigma <= 350 nm)
   within 200 nm of a filter path's point in its frame -- *admitted*.  Columns besides the fitters': `admitted`
   (0/1), `motion_score`, `vx_nm_s`, `vy_nm_s` (the filter's at that point, NaN away from paths).

6. **Overlay**: the second half moved onto the first by the beads' registration (`overlay_channels.with_fitter`,
   `registration.register_table`, cached beside the beads as *Overlay channels* caches it), `channel` written from
   `camera_channel`.
7. **Link** each colour on its own with `tracking.link.link_tracks` (today's linker, its settings *Link tracks*'
   -- a motion-aware one was tried and gave nothing, `RESULTS.md` section 6): `track_id`, `track_length`.
8. **Tracks as regions**: per track its colour, n, first and last frame, duration, displacement, speed (a line
   fitted against time), eccentricity, and the walking test (`benchmarks/kinesin_sim/compare.py`'s, made a
   function in `smappy/traces.py`), as a region table of `track_id`.

## The form

The standard fitters' parts by name, as DECODE's form has them (`fit._Reading`, `_Writing`, `_Finishing`):
*source*, *microscope*, *channels* (two channels, the arrangement the microscope's), *detection* (the low cutoff),
*fit region*, *model* (Gaussian), *fit* (box 7 px), *output*, *after the fit* (drift and the like; *overlay
channels* is its own step here).  Five parts of its own:

* *excitation*: simultaneous / alternating (auto) / alternating, first frame colour 1 or 2.
* *static layer*: on/off, N own frames.
* *motion filter*: on/off, speeds (0.1-1 um/s), threshold (4), the usual cutoff and the loose filter for admitted
  fits (under *more*).
* *beads*: the registration -- a `_2ct.h5`, a bead table or bead movies (*Overlay channels*' fields); none for one
  colour.
* *tracks*: *Link tracks*' settings (max jump 300 nm, memory 3, min length 5) and the walking test's (400 nm,
  eccentricity 3, steady 0.8).

## Preview

One frame of each half, around it the +-N frames the median needs: raw, static, dynamic with the usual and the
admitted fits marked, and the motion score.  The threshold redraws from a score computed once (no new run), so it
can be tuned by eye; N needs a new run.

## Code

* `smappy/dynamic_layer.py`: the running median (fast), the dynamic frames, the own frames from brightness --
  array functions, tested on simulated movies.
* `smappy/motion_filter.py`: the long window as default where the fitter calls it; `admit(...)` (which fits are
  kept, from `benchmarks/kinesin_sim/admit.py`) as an array function.
* `plugins/fit_tracks.py`: `TrackFit(_FitPlugin)` and its settings; after the fit the overlay, the linking and the
  region table, then `Result(locs=..., id_regions={"track_id": ...})`; an engine that holds the frames a block needs
  around it (as `window_engine.WindowEngine` holds its context: +-N own frames and the filter's window), then per
  half runs 2-5 through `pipeline.LocalizationEngine` on the dynamic frames.  No live fitting (it needs later
  frames).
* Its page; the Tracking tab set (`data/workspaces/Tracking.gui.yaml`) gets it before *Link tracks*; not the
  default GUI.
* Tests: on a small kinesin simulation, the dynamic layer finds more in-focus walkers than the raw fit, and
  admitted fits come only near paths; the own frames found from brightness agree with the recipe's.

## Later

* The static layer as a known per-pixel background inside the fit (exact Poisson statistics; a small change in
  the C++ fitter like the per-pixel noise of `lm.hpp`), replacing the pedestal.
* The static layer's own tracks and the joining of pauses longer than N (the two-layer plan).
* Fit at the filter's path positions where no candidate was found.
* Jonas's notes: a kymograph per region in the ROI manager; walks with only their end stops.
