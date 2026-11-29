# The space-time motion filter as a walker detector (2026-11-29)

`smappy.motion_filter` finds steadily moving spots without localizing them: a bank of velocity-matched filters over
space and time, each window cut in three parts and the score the smallest part's z-score (see its docstring).  Here it
is scored against the kinesin simulator's truth, with the fit -> link baseline's definitions
(`benchmarks/kinesin_sim/score_baseline.py`; `score.py` uses its functions), on the same movies (base1, base2).

    KINESIN_MOTION_OUT=/some/folder python benchmarks/kinesin_motion/run.py      # ~25 min, all conditions
    python benchmarks/kinesin_motion/figure.py OUT.png

`probe/` is the probe the module came from (real movie 6), kept as it was.

## Setup

Preset "Kinesin tracking (two colours)", 300 frames alternating, each colour on its own 150 frames, its half of the
chip.  Speeds 0.2-1 um/s in 16 directions plus zero (81 velocities), PSF 1.3 px, parts (-4..-1, -1..2, 2..5), haze
subtracted (Gaussian 6 px), static removed (running median over +-10 own frames), each pixel divided by its noise;
per-frame maxima linked (2.5 px, memory 1, >= 5 peaks), kept when they move >= 3 px in the direction the filter's
velocities point (median cosine >= 0.7).  24 s per half on the CPU (the probe: ~50 s).

## Numbers (threshold 5; GFP | far-red)

| movie | true walkers (in focus) | recall in focus | recall all | precision | false paths /100 um2/min |
| --- | --- | --- | --- | --- | --- |
| base1 | 811/362 \| 561/239 | 0.17 \| 0.18 | 0.09 \| 0.08 | 0.79 \| 0.70 | 12 \| 17 |
| base2 | 833/335 \| 554/219 | 0.15 \| 0.17 | 0.07 \| 0.07 | 0.67 \| 0.65 | 19 \| 19 |
| fit -> link, base1/2 (cutoff 1.2) | | 0.13-0.14 \| 0.15-0.18 | 0.06 \| 0.06-0.09 | 0.63-0.64 \| 0.64-0.70 | |
| base1, frames shuffled | | | | | 0 \| 0.8 |
| no walkers | 0 | | | | 15 \| 26 |
| no haze | 811/362 \| 561/239 | 0.40 \| 0.49 | 0.21 \| 0.26 | 0.53 \| 0.58 | 103 \| 94 |
| walkers 0.25/um2 | | 0.11 \| 0.14 | | 0.43 \| 0.45 | 24 \| 17 |
| walkers 1/um2 | | 0.14 \| 0.17 | | 0.82 \| 0.77 | 15 \| 24 |
| walkers 2/um2 | | 0.09 \| 0.14 | | 0.81 \| 0.76 | 24 \| 39 |

Threshold 6: base1 in-focus recall 0.11 | 0.10 at precision 0.86 | 0.70; threshold 8: 0.05 | 0.04 at 0.95 | 0.85.
Speed of the right paths (line along the path against the truth's over the same frames): ratio 1.01-1.05, median
error 20-40 nm/s.

## What this says

* **On a par with fit -> link, not better**: the same in-focus recall at somewhat higher precision.  The two find
  partly different walkers (on movie 6: 19 of 147 / 52 in common), so seeding fits with the filter's paths is the next
  step (the briefing session does that).
* **The cytosolic haze is what limits recall.**  In-focus walkers score a median of 2 where shot noise alone would
  give ~10: the haze (10 molecules/um2, ~1000 | 140 photons, D = 5 um2/s) is a dense speckle as bright as a walker in
  every frame.  Without it recall doubles.  Longer parts (3 x 5, 3 x 7 frames) gained only a few percent.  Whether the
  real movies have this haze or a smooth background is Jonas's open question in the simulator's notes; this filter's
  recall depends on the answer.
* **The false paths are molecules diffusing along tubes**, in every condition.  Shuffled frames is no control for
  them (it finds almost nothing); the movie without walkers finds as many false paths as the real ones.  Without the
  haze the noise is lower and they pass in hundreds: the path test (3 px, alignment 0.7) is too weak, and needs the
  walking test's steadiness over a longer path.
* **Recall rises with speed** (0.0 at 200 nm/s, 0.3-0.4 at 1 um/s): a slow walker is partly taken out by the running
  median, and its window displacement is under the PSF.
* **Density** hardly matters between 0.25 and 2 walkers/um2; precision falls at low density only because the false
  paths stay while the walkers get fewer.
