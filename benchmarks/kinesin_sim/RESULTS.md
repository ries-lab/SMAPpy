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
