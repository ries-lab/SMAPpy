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

## 8. Break and reglue (`joining.py`, 2026-12-01)

Arms A - C of `docs/tracking-joining-review.md` §5 on the dynamic layer's usual fits (N = 40, 7 px, cutoff 1.2),
the movies made again by `joining_data.py` (seeds as before).  **A** today's linker (300 nm, memory 3); **B** strict
linking with each ambiguous link cut (another candidate of the same lag within *margin* of the chosen distance);
**C** B's tracklets of at least *pieces* localizations reglued by one global assignment over ends and later starts
(gaps up to 20 own frames; cost the better of a *still* and a *walking* chi^2 -- the end's line carried on by the two
pieces' mean velocity -- plus their velocities' disagreement and 0.3 per skipped frame; no join 9); *+fill* puts
short pieces' points into a join's gap where one join alone claims them; *A + reglue* reglues A's tracks uncut.  A
does not reproduce §6's numbers (base1 GFP 0.34 recall at 0.38 precision against 0.27 at 0.63; movie 6 GFP
64.0 (21.5) walkers against 33.5 (9.3)): the simulator or preset has moved since; the arms share their fits.

**Planted encounters first** (`joining_toy.py`: 50 nm per frame, sigma 60 nm, 15 % missing): C, without fill, cuts
tracks per molecule from 1.9 - 2.7 to 1.4 - 1.9 and molecule switches 5 - 8 times (cross 131 -> 18, past a stuck
molecule 87 -> 24, overtaking 402 -> 55).  Joins of pieces of 3+ localizations are ~90 % right; the 1 - 2 point
fragments the cut leaves at the encounter are coin flips, so they are not joined, and filling gaps with them brings
the switches back (C + fill 128 at the crossing).

**On the simulations**, in-focus walkers called (out of) and precision, GFP | far-red:

| | base1 | base2 | slow1 |
| --- | --- | --- | --- |
| A, today | 126 (371) 0.38 \| 43 (182) 0.55 | 146 (434) 0.43 \| 40 (206) 0.42 | 44 (156) 0.21 \| 16 (76) 0.27 |
| B, memory 1, margin 100 | 121 0.41 \| 26 0.51 | 134 0.45 \| 31 0.51 | 37 0.19 \| 7 0.17 |
| C, memory 1, margin 100, pieces 3 | 120 0.42 \| 29 0.52 | 128 0.45 \| 38 0.52 | 43 0.20 \| 14 0.36 |
| C, memory 3, margin 50, pieces 2 | 120 0.38 \| 44 0.57 | 134 0.42 \| 45 0.47 | 46 0.22 \| 24 0.35 |
| A + reglue | 124 0.38 \| 43 0.54 | 131 0.41 \| 41 0.44 | 46 0.21 \| 21 0.32 |

Of a true walker's walking fits, the largest share in one track (median), A -> C (memory 3): base1 0.80 -> 0.88 |
0.37 -> 0.53, base2 0.80 -> 0.83 | 0.44 -> 0.67, slow1 0.78 -> 0.94 | 0.50 -> 0.88.  Molecule switches per 100
tracks rise 10 - 20 % (base1 GFP 259 -> 291), most of them in GFP's dense field, where the 200 nm matching itself is
unsure.  Speeds are unchanged (fit / true 0.99 - 1.05).

**On movie 6**, walkers per 100 um^2 (shuffled frames), GFP | far-red: A 64.0 (21.5) | 19.4 (4.8); B 54.4 (7.0) |
11.7 (2.4); C 47.4 (10.8) | 14.7 (2.4); C memory 3 51.6 (21.8) | 17.6 (7.7); A + reglue 55.5 (22.1) | 18.8 (6.1).

**What it says.**

* **Regluing joins the right pieces** -- the largest share of a walker in one track rises everywhere, most for the
  dim far-red half and slow walkers (0.50 -> 0.88 on slow1) -- but **walkers called hardly move**: GFP -6, -12, +2,
  far-red +1, +5, +8 of 182, 206, 76 (summed over the three movies 99 -> 113 far-red, 316 -> 300 GFP).  Where they
  are lost is detection (base1: 138 of 371 GFP and 104 of 182 far-red in-focus walkers never located) and the walking
  test (68 | 18 linked but not called), as §6 found.
* **Cutting at ambiguous links costs more than it saves** at these densities: with memory 1 the dim far-red half
  loses a third of its walkers (gaps of 2+ own frames are the rule there), and margins of 50 - 100 nm cut many
  right links in GFP.  Memory 3 with a small margin is the usable setting.
* **On movie 6 it does not pay**: fewer walkers and, with memory 3, more by chance (far-red 4.8 -> 7.7).  Joined
  tracks carry pauses and stretches of other motion that the walking test (steady progress, eccentricity) refuses,
  and with frames shuffled the regluing makes chance tracks longer.  A judgement by `segment_tracks`' walking score
  (*Classify tracks*), which allows pauses, would score joined tracks fairly; the walking test here does not.
* B with memory 1 is the only arm that cuts chance walkers on movie 6 (GFP 21.5 -> 7.0), at the cost of 15 % of
  them: tight linking as a precision knob, not a joiner.

**Pauses, and stuck molecules joined on** (Jonas, 2026-12-01: a walker's pauses, at its ends above all, belong in
its track; a walker passing stuck molecules must not become stuck - walk - stuck).  `score_baseline.py` now counts
both from the truth, where a walker's pause is its own fits in state *stuck*: *own pause* = its pause fits in the track
holding most of its walking fits, out of all its fitted pause fits; *stuck-on* = tracks holding 5+ walking fits of a
true walker that also hold 3+ stuck fits of another molecule, before or after the walker's fits (ends) or between
them (inside).  GFP | far-red:

| | own pause kept | stuck-on, ends + inside / walker tracks |
| --- | --- | --- |
| base1 A | 316/429 \| 62/74 | 20+20/252 \| 1+1/70 |
| base1 C (memory 3) | 343/439 \| 65/74 | 24+21/258 \| 3+1/79 |
| base2 A | 413/540 \| 52/74 | 24+28/297 \| 3+2/63 |
| base2 C | 389/543 \| 57/74 | 33+28/305 \| 4+2/67 |
| slow1 A | 136/187 \| 23/42 | 6+5/121 \| 0+1/39 |
| slow1 C | 145/187 \| 36/42 | 9+5/121 \| 0+1/41 |

Today's linker already keeps three quarters of the fitted pauses and already makes stuck - walk - stuck tracks: 16 -
18 % of GFP walker tracks hold another molecule's stuck fits, half of them at the ends.  Regluing keeps a few more
pauses (slow1 far-red 23 -> 36 of 42) and adds stuck molecules at the ends (GFP +4 to +9 tracks): its *still* join
cannot tell a walker's own pause from a stuck molecule on its path.  Two cautions: only pauses the dynamic layer kept
are counted (a pause longer than the running median's +-40 own frames goes into the static layer and is not fitted
there), and *stuck* fits of another molecule include other walkers' pauses.  What tells the two apart and is not
used yet: a stuck molecule was there before the walker came (the static layer's spot, `layer` 1 of *Fit moving
spots*, or its own earlier fits), a pause begins where the walk arrives; photons and colour.

**Do stuck molecules break walkers?** (Jonas, 2026-12-01: an end stop is more likely a bright stuck molecule hiding a
walker for a few frames than a walker landing on one -- if so, search those places and rejoin across them.)

*From the truth* (`joining_breaks.py`, arm A): each walking own frame of an in-focus true walker is kept (fitted, in
its main track), split (fitted, elsewhere) or missed (not fitted), against the distance to the nearest other molecule
in state stuck.  Kept / split / missed:

| | GFP, stuck < 150 nm | GFP, > 600 nm | far-red, < 150 nm | far-red, > 600 nm |
| --- | --- | --- | --- | --- |
| base1 | 0.25 / 0.07 / 0.68 | 0.30 / 0.09 / 0.61 | 0.19 / 0.12 / 0.69 | 0.16 / 0.09 / 0.76 |
| slow1 | 0.24 / 0.05 / 0.71 | 0.30 / 0.07 / 0.63 | 0.17 / 0.10 / 0.73 | 0.16 / 0.07 / 0.77 |

A stuck molecule close by adds 7 - 8 points of missed frames in GFP and none in far-red; its brightness changes
nothing.  Walkers are missed in 61 - 77 % of their walking frames wherever they are -- in this 2.5 um cell only 37 %
of a walker's spots are within 300 nm of focus -- and found but in another track in only 5 - 12 %.

*On movie 6* (`joining_ends.py`): stuck spots searched for explicitly -- the static layer (raw less dynamic, the
running median up to a constant) every 10th own frame, local maxima 6 robust sigmas above a 15 px median (0.24 | 0.18
per um^2 on movie 6; on base1 0.13 | 0.14 against 0.26 | 0.16 in-focus stuck molecules in the truth).  For arm A's
walker tracks, the share of track ends, of inner fits (3+ from an end) and of random places in the circle within
250 nm of a stuck spot:

| | GFP ends / inner / random | far-red ends / inner / random |
| --- | --- | --- |
| movie 6 | 0.09 / 0.15 / 0.04 | 0.13 / 0.20 / 0.04 |
| base1 | 0.05 / 0.06 / 0.02 | 0.07 / 0.12 / 0.03 |

(at 150 and 400 nm the same order).  Walkers run past stuck spots far more often than chance -- both sit on the
microtubules -- but **their tracks do not end there more often than they pass them**; ends are rarer near stuck spots
than inner fits.  So neither the simulation nor movie 6 shows stuck molecules as a main cause of end stops, and
bridging across them has little to win at these densities.  Not tested: a stuck spot dimmer than the search's
threshold, and end stops that are true pauses (a pause longer than +-40 own frames is in the static layer itself).

**Judged by *Classify tracks*, with brightness** (`KINESIN_WALK_TEST=classify`: a walker is a track `track_classes.classify`
calls one -- walks and pauses by `segment_tracks`, so a joined walk with pauses is not refused as the walking test
refuses it).  C with memory 3, margin 50, pieces 2; *C + photons* adds the pieces' median log photons to the join cost
(their spread per localization from consecutive points, plus 0.3 in log for focus and bleaching).  In-focus recall
(precision), GFP | far-red:

| | base1 | base2 | slow1 | movie 6, walkers /100 um^2 (shuffled) |
| --- | --- | --- | --- | --- |
| A | 0.26 (0.45) \| 0.16 (0.67) | 0.23 (0.48) \| 0.12 (0.55) | 0.27 (0.30) \| 0.09 (0.43) | 29.2 (2.3) \| 9.3 (0.4) |
| A + reglue | 0.26 (0.40) \| 0.18 (0.64) | 0.22 (0.43) \| 0.12 (0.52) | 0.28 (0.25) \| 0.14 (0.52) | 33.5 (7.6) \| 12.3 (2.4) |
| C | 0.26 (0.40) \| 0.18 (0.64) | 0.23 (0.44) \| 0.12 (0.52) | 0.29 (0.25) \| 0.14 (0.53) | 33.1 (7.9) \| 12.7 (2.0) |
| C + photons | 0.26 (0.41) \| 0.18 (0.64) | 0.24 (0.46) \| 0.13 (0.56) | 0.29 (0.26) \| 0.13 (0.52) | 32.6 (8.2) \| 11.9 (2.2) |

*Classify tracks* is far stricter about chance than the walking test (movie 6 shuffled 2.3 against 21.5 for A).
With it the picture holds: regluing gains far-red walkers (slow1 0.09 -> 0.14 at higher precision; movie 6 8.9 ->
10.7 above chance) and costs GFP precision (-0.04 to -0.05; movie 6 26.9 -> 25.2 above chance, the chance count
three times higher).  Brightness takes a few wrong joins out in GFP (switches base1 291 -> 284, slow1 288 -> 277;
precision +0.01 - 0.02), little in far-red, whose dim fits' photons scatter as much as they differ.  **The joiner is
not worth more work at these densities**: the walkers it could win back are few beside those never detected, and in
the dense GFP half its wrong joins make chance walkers.  It would matter for denser labelling, faster motors, or
once detection finds more of the out-of-focus frames.

**Next, if this goes on**: score the arms with *Classify tracks* instead of the walking test; restrict joins to
walk-to-walk and walk-to-pause at one place (the still model now joins diffusers too); add the network's motion state
and, for two colours, **co-movement with the other colour** (Jonas, 2026-12-01: a track of each colour moving
together vouches for both one's joins); and planted crossings in the simulator, where identity at an encounter can be
scored directly, as in the toy.  At today's densities the gain is in the far-red half and slow walkers, small in
numbers called.
