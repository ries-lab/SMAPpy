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

## 9. Walker tracks that start or end with a stop (`end_stops.py`, 2026-12-01)

Jonas sees many walker tracks that stand still at their start or end and doubts it is biology.  Arm A of §8 --
the dynamic layer's usual fits, *Link tracks*' linker (300 nm, memory 3 own frames), walkers called by *Classify
tracks* (`track_classes.classify`) -- and each walker's segments as `segment_tracks` cut them for the call.  A
walker *has a stop* when its first or last segment is a pause.  Per stop: its length, `progress` (its own slope
along the neighbouring walk over that walk's speed: 1 a walk misread, 0 standing), `evidence` (chi^2 of walk and
stop joined into one walk less apart, in the track's precision), photons and PSF width against the walk's.  In the
simulations each fit is the nearest true spot within 200 nm (`score_baseline`): a track is a *right* walker when most
of its fits are one molecule and most of those walk; a stop is the walker's own *pause* (its fits, state stuck),
*noise* (its fits while it walks on), *another molecule* or *unmatched*.  The shipped *Fit moving spots* differs in
what the benchmark leaves out: dim fits admitted near motion paths and moving fits near a static spot dropped.

**How often.**  Walker tracks with a stop at either end (start / end), and what straight walks on the same own frames
with the same noise make of it (`--null`: each track's frames and precision, positions a line at its speed):

| | movie 6 | base1 | base2 | slow1 |
| --- | --- | --- | --- | --- |
| GFP: with a stop | **68 / 189 = 0.36** (46 / 27) | 118 / 263 = 0.45 | 119 / 260 = 0.46 | 111 / 183 = 0.61 |
| straight walks | 0.12 | 0.14 | 0.10 | 0.14 |
| far-red: with a stop | **24 / 47 = 0.51** (15 / 13) | 22 / 51 = 0.43 | 17 / 49 = 0.35 | 10 / 23 = 0.43 |
| straight walks | 0.13 | 0.08 | 0.10 | 0.22 |

The stops are short -- a median of 4 localizations over 5 own frames (0.5 s), on walker tracks of a median 14 -- and
stand still: on movie 6 `progress` -0.01 | 0.09, evidence 32 | 32, photons 0.95 | 1.03 and PSF width 1.01 | 1.06
of the walk's.  The simulations have as many as movie 6, so what makes them is in the simulation too.

**What they are, from the truth.**  GFP, the three simulations pooled (far-red alike, a fifth the numbers):

| | tracks | with a stop | the stops |
| --- | --- | --- | --- |
| right walkers | 293 | 99 (0.34) | 111: **noise 43**, **another molecule 34**, the walker's own **pause 33**, unmatched 1 |
| false walkers | 413 | 249 (0.60) | 299: the molecule's own (a tube diffuser, standing) 173, another molecule 124, pause 2 |

* **Most tracks with a stop are not walkers** (249 of 348): tube diffusers whose short, fast stretch (~510 nm at
  730 - 810 nm/s) passes as a walk and whose wandering in place passes as a stop.  Their track precision gives them
  away -- 51 nm against 29 - 33 for right walkers, walking score 10 against 20.  On movie 6 the walkers with a stop
  have a GFP precision of 40 (start) and 48 (end) nm against 27 for those without; far-red 47 against 53, no
  difference.
* **Noise** (39 % of a right walker's stops): the walker walks on (true progress 0.99) while its last or first 3 - 5
  fits happen to lie close together.  Their rate is the straight walks' (10 - 14 % of tracks).
* **Another molecule** (31 %): the linker carries the track onto a neighbouring fit within 300 nm; the walker itself
  is absent in half those frames -- it landed or left there, and the track goes on onto a diffuser or a stuck
  molecule.  §8's stuck-on count is part of this.
* **The walker's own pause** (30 %): the simulator's (pauses at 0.3 /s for ~1 s, and a walker that detaches while
  paused ends with one -- many of these are followed by detachment).

**The candidate causes.**

* **The segmentation: an end pause costs a quarter of an inner one.**  `segment_tracks` charges a first segment
  (parameters + 1) u and a walk or pause after a walk or pause 2 u less (continuity), u = `PENALTY` log n.  One walk
  costs 5 u; pause - walk and walk - pause 6 u; walk - pause - walk 9 u.  So a stop at an end needs a chi^2 gain of
  1 u -- 5.3 at movie 6's 14 localizations -- where a stop inside needs 4 u, 21: straight walks get an end stop in
  10 - 14 % of tracks and an inner one in 1 %.  Held to the inner cost (evidence >= 4 u, post hoc), GFP
  straight walks keep 4 - 5 %, the simulations' right walkers 15 of 43 noise stops, 28 of 33 pauses and 26 of 34
  other molecules; on movie 6 72 | 64 % of the stops pass and 0.28 | 0.32 of the walkers keep one.
  `MAX_TURN_DEG` hardly matters (180 deg: movie 6 0.33 | 0.48 with a stop); without continuity stops fall to 0.22 | 0.22 but walkers to 146 | 32.
* **The linker gathering fits near a walker's first or last place**: yes, in the form above (another molecule,
  31 % of a right walker's stops); a residual of the dynamic layer hardly ever (1 unmatched stop of ~400).
  Tightening the linker does not change the share on movie 6 -- memory 1 or 200 nm: 0.33 - 0.37 | 0.46 - 0.51 with a
  stop -- and loses walkers (189 -> 130 GFP at memory 1, 200 nm).
* **The running median (+-40 own frames)**: no.  Of the walkers' own pauses that make a stop, 1 in 40 was longer than
  40 own frames (base1 far-red, 48); the rest end before the median could absorb them.  In the raw movie
  (`--raw`: the spot at the stop's place over own frames 4 - 40 beyond the track, less the same place on the track's
  other side in time, over the walker's own amplitude), a molecule staying on where the track stopped would read
  ~1: movie 6's stops read 0.02 | -0.04 (median), ends without a stop -0.003 | -0.004; above 0.3, start stops
  0.10 | 0.08 against 0.11 | 0.04, end stops 3 of 22 | 1 of 11 against 0.04 | 0.10.  At most 2 - 3 of movie 6's
  GFP end stops hide a molecule that stayed.
* **Focus**: no, in the simulation.  At a stop the walker's |z| is its |z| on the walk (GFP: pause 144 / 117 nm,
  noise 159 / 156, another molecule 112 / 128), beyond 300 nm in 7 - 15 %.  The preset's filaments lie flat (tilt 3
  deg), so a walker seldom leaves focus along its filament; on movie 6 the stops' photons and PSF width equal the
  walk's, which a walker leaving focus would not give.  A steeper cell is not ruled out.

**Not explained**: movie 6's GFP stops are at the start twice as often as at the end (46 / 27; with a 5-point pause
25 / 13), the simulations' not (pooled 197 / 213).  The raw movie shows nothing sitting at a start stop's place
before the track begins.  Landing and standing before walking, or a false-walker population the simulation lacks, are
open; the kymographs of the start stops (as `blind_kymo.py`) would tell.

**What changes it.**  A pause needing 5 localizations (`segment_tracks(min_pause=5)`, *Classify tracks*' call), per
molecule as `score_baseline` scores (in-focus recall, precision):

| | base1 GFP \| far-red | base2 | slow1 | movie 6 walkers /100 um^2 (shuffled) |
| --- | --- | --- | --- | --- |
| today (3) | 0.26 (0.45) \| 0.16 (0.67) | 0.23 (0.48) \| 0.12 (0.55) | 0.27 (0.30) \| 0.09 (0.43) | 29.2 (2.3) \| 9.3 (0.4) |
| min_pause 5 | 0.25 (0.50) \| 0.16 (0.71) | 0.23 (0.53) \| 0.13 (0.58) | 0.26 (0.34) \| 0.09 (0.43) | 25.5 (1.7) \| 8.3 (0.2) |
| min_pause 6 | 0.25 (0.51) \| 0.16 (0.69) | 0.22 (0.56) \| 0.12 (0.57) | 0.24 (0.35) \| 0.08 (0.43) | 24.7 (1.5) \| 7.9 (0.2) |
| min_pause 5, track sigma <= 40 nm | 0.21 (0.82) \| 0.16 (0.82) | -- | 0.21 (0.74) \| 0.07 (0.60) | 16.7 (0.5) \| 3.0 (0.0) |

With a 5-point pause the walkers with a stop fall to 0.24 | 0.17, 0.30 | 0.12, 0.39 | 0.22 (base1, base2, slow1) and
on movie 6 to **0.23 | 0.24**; right walkers lose 1 - 3 of 100 - 160, false walkers a fifth; the right walkers'
noise stops fall from 43 to 15, their own pauses kept as stops from 33 to 21 (those of 3 - 4 localizations).  With
the 40 nm bound as well, 0.16 | 0.10, 0.18 | 0.07, 0.30 | 0.20 in the simulations, where what is left is mostly the
walkers' own pauses (18 of 59 GFP stops), other molecules (17), noise (12) and diffusers (12), and on movie 6
**0.13 | 0.27** -- 14 of 108 GFP walkers, 12 of them start stops.

**Proposed fix** (1 made: *Classify tracks* version 3, *pauses from*; the rest not):

1. **`min_pause` 5 in *Classify tracks*' segmentation** -- `ClassOptions.min_pause`, passed to `segment_tracks`
   (the plugin's *pauses from*, under *more*).
   Takes movie 6's stops from 0.36 | 0.51 to 0.23 | 0.24 and raises GFP precision 0.04 - 0.05 at a recall cost of
   0.01; pauses under 0.5 s are
   no longer told apart, which the walker's own statistics (*Find steps*, dwell times) do not need from *Classify*.
2. **An end pause paying what an inner one pays** in `segment_tracks`: 3 u more for a pause that is a track's first
   or last segment (the walk it would interrupt), so continuity no longer makes ends the cheapest place for a stop.
   Measured here only post hoc (it removes the segmentation's own stops, 12 -> 4 % of straight walks, and keeps 28
   of 33 true pauses); after 1, test it in the search before shipping.
3. **Walkers' precision.**  The larger part of the stops is false walkers, and a bound on the track's own precision
   separates them in the simulation (0.45 -> 0.82 precision at 40 nm with 1).  A fixed bound does not transfer: movie
   6's far-red tracks are 47 - 53 nm, the bound keeps a third of its walkers.  A bound relative to each half's
   precision for its photons, or the walking score scaled by it, is the next test -- with Jonas's blind calls (§7) as
   the check on the real halves.
4. **Stops at a track's ends kept apart in what is reported**: a third of a right walker's end stops are another
   molecule, so they should not count as the walker's pauses (dwell times, paused share) unless the other colour moves
   with it (co-movement) or its brightness matches.

## 10. Are the stops at a walker track's ends walk-throughs? (`walk_through.py`, movie 6, 2026-12-01)

(§9 asks why tracks start or end with a stop; this asks whether those stops are walk-throughs.)  Jonas: a walker passing a spot that stays may
leave the track sitting on the spot while it walks on (an end stop), or be picked up as it leaves (a start stop).  On
the kinesin workflow's own fits of movie 6 (`..._6_kinesinworkflow_locs.hdf5` beside the movie: *Fit moving spots*
at its defaults; `_relaxed`: memory 5, 400 nm, motion threshold 3, speeds to 1.5 um/s), *Classify tracks* at its
defaults (version 3: a pause needs 5 localizations, §9; version 2 called more stops, GFP 98 against 67, and gave the
same answer), each walker's first and last segment as its segmentation cut them.  A stop is an end segment that is a
pause next to a walk.  Two signs of a walk-through:

* **brightness** -- the stop's photons and PSF width over the walk's (medians);
* **the path beyond** -- the walk's line carried on past the stop at the walk's speed: the share of own frames, up
  to 10 beyond the stop, with a fit of the colour (any track but this one, or none) within 150 nm of the line, at
  least 150 nm past the stop and within 200 nm + 0.3 v dt of where the walk would be (*continuation*).  Controls:
  the line turned by 90 degrees, and the same line 40 own frames earlier and later (walkers share filaments with
  other molecules).  Against walker tracks' ends that are walking, and against a **positive control** -- long walks
  (16+ fits) cut in the middle, the search run beyond the cut with the walker's own later fits as candidates.

Default workflow (relaxed in brackets where it differs):

| | GFP stops | GFP walking ends | far-red stops | far-red walking ends |
| --- | --- | --- | --- | --- |
| tracks' ends | 67 (74) | 260 (250) | 42 (47) | 101 (135) |
| continuation | 0.14 (0.13) | 0.10 | 0.07 (0.06) | 0.05 |
| line turned 90 deg | 0.10 | 0.07 (0.06) | 0.04 (0.06) | 0.04 |
| same line +-40 frames | 0.14 (0.12) | 0.10 (0.09) | 0.07 (0.06) | 0.04 (0.06) |
| strong (>= 0.3, 0.2 above both controls) | 0.07 (0.08) | 0.07 | 0.05 (0.04) | 0.02 (0.04) |
| stop / walk photons, median [quartiles] | start 0.99 [0.73 - 1.40], end 0.94 [0.75 - 1.63] | | start 0.80, end 1.20 | |
| stop / walk PSF width | 0.94 - 1.01 | | 0.97 - 1.01 | |

Positive control (track ends): continuation 0.61 | 0.58 (GFP | far-red), >= 0.3 in 92 | 91 % of cut walks (relaxed
0.43 | 0.57, 65 | 77 %).

**Starts and ends apart** -- a start stop is searched reversed in time: the frames before it, on its far side, where a
walker that passed the spot would have come from; the positive control reversed too (the cut walk's second half kept,
the search back into the first).  Default workflow; path | turned 90 deg | same line +-40 frames, strong share:

| | stops | tracks starting / ending walking | positive control |
| --- | --- | --- | --- |
| GFP start | 40: 0.13 \| 0.09 \| 0.12, 0.07 | 126: 0.10 \| 0.08 \| 0.08, 0.08 | 0.57, strong 0.85 |
| GFP end | 27: 0.16 \| 0.11 \| 0.17, 0.07 | 134: 0.09 \| 0.07 \| 0.13, 0.06 | 0.61, 0.92 |
| far-red start | 19: 0.10 \| 0.04 \| 0.06, 0.05 | 51: 0.06 \| 0.06 \| 0.03, 0.04 | 0.64, 1.00 |
| far-red end | 23: 0.05 \| 0.04 \| 0.07, 0.04 | 50: 0.04 \| 0.03 \| 0.05, 0.00 | 0.58, 0.91 |

Relaxed: GFP start stops strong 5 of 42 (0.12) against 0.07 of tracks starting walking, end stops 1 of 32; far-red 1
each.  Start stops are no more walk-throughs than end stops; the relaxed GFP starts' few extra are within the counts'
noise (5 against an expected ~3).  Brightness: start stops 0.99 | 0.80 of the walk (17 | 16 % above 1.5), end stops
0.94 | 1.20 (30 | 22 %).

* **The stops are not walk-throughs, as a population.**  A walker going on beyond the stop would show as the cut
  walks do (0.6, nine in ten above 0.3); the stops show 0.14 | 0.07, what the same line carries at other times, and
  are strong no more often than tracks that end walking (7 against 7 % in GFP).  The excess over the turned line is
  the filament, not the walker.
* **Brightness does not mark them either.**  Stops are as bright as their walks (median 0.8 - 1.2) and as wide.  A
  fifth to a third of stops are 1.5 times brighter or more, but those are the ones *without* continuation: none of
  the 15 bright GFP stops is strong (relaxed 1 of 16), 5 of 52 others.
* **By eye** (`--figure 8`, under version 2, kymographs of the raw movie along the walk's line for the 8 stops with most
  continuation): two or three are one walker split into two tracks -- the kymograph's line is continuous, the
  track begins or ends at a slow stretch or a pause and the walker's other part is another track (2047: walking
  before the track starts; 245: walking on after the end stop; 1553 maybe); the rest are another spot standing
  further along, not the walker.  So the few real cases are pause-then-walk splits that a still-to-walk join would
  mend, not a walker passing a stuck molecule.

What makes the stops then is §9's account (false walkers -- diffusers in tubes --, noise on a walk, another molecule
picked up at the end, and the segmentation's cheap end pauses), not hidden walk-throughs.
