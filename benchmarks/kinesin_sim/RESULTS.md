# Finding kinesin walkers: what was tried, and what it gave (2026-11-29)

Scored against the simulator's truth (`score_baseline.py`: a true walker walks >= 5 own frames and 400 nm,
*in focus* within 300 nm of the focal plane; recall = share of in-focus walkers called by the walking test of
`compare.py`) on three simulated movies: base1, base2 (preset, walkers 0.55 +- 0.2 um/s) and slow1 (0.2 +- 0.1 um/s).
On movie 6: walkers per 100 um^2 inside the lit circles, against the same count with the frames shuffled.
GFP | far-red throughout.

## 1. Fitting: a small box and the dynamic layer

The **dynamic layer** is each half's own frames less each pixel's running median over +-N own frames, plus a flat
pedestal (`dynamic.py`); negative holes (a molecule gone while the median still holds it) are not fitted.

| in-focus recall (precision) | base1 | base2 | slow1 |
| --- | --- | --- | --- |
| raw, 13 px box (today) | 0.13 \| 0.18 (0.64 \| 0.70) | 0.14 \| 0.15 | -- |
| raw, 7 px box | 0.16 \| 0.21 | 0.19 \| 0.16 | 0.16 \| 0.14 |
| dynamic N=10, 7 px | 0.26 \| 0.20 | 0.26 \| 0.18 | 0.03 \| 0.01 |
| dynamic N=40, 7 px | 0.27 \| 0.26 (0.63 \| 0.74) | 0.34 \| 0.23 (0.66 \| 0.67) | 0.19 \| 0.17 (0.36 \| 0.39) |
| dynamic N=40, 7 px, cutoff 0.6 | 0.33 \| 0.26 (0.63 \| 0.74) | 0.37 \| 0.23 (0.62 \| 0.65) | 0.25 \| 0.19 (0.36 \| 0.40) |
| raw + dynamic N=40 merged, linked once | 0.25 \| 0.28 | 0.30 \| 0.21 | 0.19 \| 0.20 |

* N must exceed the frames a walker takes to cross the PSF (~250 nm / v): N = 10 erases 0.2 um/s walkers, N = 40
  keeps them and costs fast ones nothing.  The exact median over 81 frames is 13 s per half; computed at every 5th
  frame and interpolated, 2.5 s.
* Merging raw fits into the same linking brings static spots back among the walkers: keep the layers apart.

## 2. The motion filter's background and noise (`kinesin_motion/variants.py --sweep`)

Recall in focus at a matched rate of false paths (per 100 um^2 per min), interpolated from thresholds 4-15:

| base1 | 15 | 30 | 60 |
| --- | --- | --- | --- |
| now (+-10 frames, measured noise) | 0.18 \| 0.15 | 0.21 \| 0.22 | >= 0.22 \| 0.28 |
| +-40, measured noise | 0.12 \| 0.11 | 0.18 \| 0.18 | 0.23 \| 0.26 |
| +-40, no per-pixel division | 0.12 \| 0.12 | 0.17 \| 0.20 | 0.21 \| 0.27 |
| +-40, shot noise from the static level | 0.13 \| 0.12 | 0.18 \| 0.20 | 0.21 \| 0.30 |

On slow1 the filter as it was finds 0.01-0.06 at any rate; +-40 finds 0.07-0.08 at ~20 false paths and up to 0.17-0.34
at 80-200.  At a matched false rate the noise normalisation hardly matters; the long window trades a few fast walkers
for the slow ones.  Its false paths are mostly tube diffusers.

## 3. The filter admitting dim fits (`admit.py`, `real_admit.py`)

Every dynamic-layer fit at cutoff 1.2 kept; of the fits at cutoff 0.6 besides, those within 200 nm of a filter path
point (N = 40, measured noise) admitted -- with the usual quality filter almost none pass (a dim fit's precision is
poor), so admitted fits pass a loose one (xy_err <= 60 nm, sigma <= 350 nm, no logl).

| | base1 | base2 | slow1 | movie 6 walkers /100 um^2 (shuffled) |
| --- | --- | --- | --- | --- |
| cutoff 1.2 only | 0.27 \| 0.26 | 0.34 \| 0.23 | 0.19 \| 0.17 | 33.5 (9.3) \| 24.0 (6.1) |
| all cutoff-0.6 fits (usual filter) | 0.33 \| 0.26 | 0.37 \| 0.23 | 0.25 \| 0.19 | 35.7 (12.4) \| 24.8 (6.7) |
| admitted by the filter, thr 4 | 0.29 \| 0.26 | 0.35 \| 0.23 | 0.18 \| 0.23 | **54.7 (13.1) \| 30.9 (7.5)** |

In the simulations the admission adds little; on movie 6 it adds ~20 | 6 walkers per 100 um^2 above the control,
and the kymographs of the longest of them (`real6_admit_kymo.png`, made by `real_admit.py`) are walkers whose
usual-cutoff fits were scattered pieces.  The simulation does not show this gain.

## 4. The simulation against movie 6 with the 7 px box

| raw 7 px, sim / real | locs/frame/um^2 | pass share | walkers | shuffled walkers |
| --- | --- | --- | --- | --- |
| GFP | 0.45 | 1.23 | 0.35 | 0.14 |
| far-red | 0.72 | 1.01 | 0.99 | 0.33 |

Far-red agrees; GFP does not: movie 6's GFP half has twice the passing localizations and many more chance walkers --
spots the simulation lacks (with the 13 px box they were rejected, so the calibration did not see them).  In the
dynamic layer the real GFP background is half the simulation's: more of the real background is static.  GFP
comparisons from the simulation need care until it is re-tuned; far-red ones hold better.

## 5. Movies 1-7 (`real_movies.py`)

Walkers per 100 um^2 (shuffled frames), dynamic layer N = 40, 7 px box, today's linker:

| movie | usual cutoff GFP \| far-red | all cutoff-0.6 fits | admitted by the filter (n40, 4) |
| --- | --- | --- | --- |
| 1 | 9.6 (1.4) \| 5.2 (1.4) | 11.3 (2.6) \| 5.7 (1.2) | 15.5 (1.9) \| 6.5 (1.8) |
| 2 | 10.0 (2.5) \| 2.8 (0.6) | 11.9 (3.7) \| 2.8 (0.6) | 13.3 (3.2) \| 3.6 (0.8) |
| 3 | 0.8 (0.2) \| 15.7 (7.1) | 1.7 (0.5) \| 16.1 (8.7) | 17.6 (0.6) \| 16.1 (8.7) |
| 4 | 2.3 (1.4) \| 8.9 (3.8) | 2.8 (1.5) \| 9.3 (4.2) | 14.5 (1.9) \| 10.5 (4.0) |
| 5 | 3.6 (1.7) \| 7.1 (2.4) | 4.2 (2.6) \| 7.1 (2.8) | 13.8 (2.5) \| 9.1 (3.2) |
| 6 | 33.5 (9.3) \| 24.0 (6.1) | 35.7 (12.4) \| 24.8 (6.7) | 54.7 (13.1) \| 30.9 (7.5) |
| 7 | 20.6 (3.9) \| 15.5 (5.0) | 21.6 (5.9) \| 16.3 (5.7) | 35.2 (5.6) \| 20.0 (5.6) |

The admission raises the GFP count in every movie with the chance count nearly unchanged; far-red a little.  In
movies 3-5 the usual fits find almost no GFP walkers and the admitted ones 14-18: to be checked by eye before it is
believed.  A blind kymograph test of movie 6 (16 walkers only the admission finds, 8 the usual fits find too,
shuffled; `blind_kymo.py`, key beside the figure) is for judging by eye.

## 6. A motion-aware linker (`motion_link.py`)

Each track end predicts x and x + v dt (v from its last 6 points), cost = distance to the nearer prediction over
the expected spread, all links of a frame chosen together.  In-focus recall (precision) against today's linker
(memory 3) on the dynamic layer's usual fits:

| | base1 | base2 | slow1 | movie 6 walkers (shuffled) |
| --- | --- | --- | --- | --- |
| today's linker | 0.27 \| 0.26 (0.63 \| 0.74) | 0.34 \| 0.23 (0.66 \| 0.67) | 0.19 \| 0.17 (0.36 \| 0.39) | 33.5 (9.3) \| 24.0 (6.1) |
| motion, unlinked cost 9, memory 5 | 0.30 \| 0.28 (0.56 \| 0.69) | 0.36 \| 0.22 (0.61 \| 0.60) | 0.22 \| 0.23 (0.33 \| 0.43) | 55.6 (42.5) \| 45.4 (32.7) |
| motion, unlinked cost 4, memory 5 | 0.27 \| 0.25 (0.72 \| 0.78) | 0.32 \| 0.21 (0.69 \| 0.69) | 0.16 \| 0.14 (0.32 \| 0.36) | 32.0 (6.8) \| 20.8 (3.0) |

No clear gain.  Loose, the velocity prediction follows chance alignments through the clutter: on movie 6 it makes
walkers from shuffled frames.  Strict, it gives today's count above chance with fewer chance walkers, and in the
simulation higher precision for slightly lower recall.  The linker is not where walkers are lost now.

## 7. The blind test on movie 6 (Jonas, by eye)

24 kymographs (`blind_kymo.py`, seed 1; key `movie6_blind_key.json`), shown one at a time without fits.  W walker,
P walker with a pause, S stuck, D diffusing, N nothing clear, ? unsure:

| | GFP | far-red |
| --- | --- | --- |
| found only with the admitted dim fits (8 each) | 7 W, 1 ? | 3 W, 2 N, 1 D, 1 S, 1 ? |
| found by the usual fits too (4 each) | 3 W, 1 P | 2 W, 2 N |

In GFP the walkers only the admission finds are walkers (7 of 8), as are the usual ones: the ~20 more GFP walkers
per 100 um^2 are real.  In far-red half of what either method calls a walker is not one, the admitted ones no better:
the walking test is too lenient for the far-red half's low signal (~190 photons on ~15 background), and the
shuffled-frame control does not show it.  Small numbers -- 8 and 4 per cell.  Jonas's remarks: several walkers
pause at a start or end (2, 23), two run close together (5), some split or change brightness and speed (3, 19, 23),
one may be out of focus (1).
