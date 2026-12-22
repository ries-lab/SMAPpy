---
name: spherical-alignment
description: Measure and reduce a widefield microscope's spherical aberration from bead z stacks -- 1st, 2nd and higher order (Z11, Z22, Z37), the ring balance B -- and say where to set the correction collar and the camera (tube lens) position, for emitters on the coverslip or deeper in the sample. Gives the method, a script (fit a series, best setting per depth), the sign rules, the tests that tell oil, objective and camera position apart, and the pitfalls. Use when asked about spherical aberration, a correction collar, a ring on one side of focus and a spot on the other, an asymmetric or dim PSF, camera position or immersion oil as its cause, or to analyse a collar or camera series of bead stacks. For a scanning (confocal) microscope use scanned-beads.
---

# Spherical aberration: measure it, find its cause, set the collar

The method for any widefield microscope with a high-NA objective.  Worked out in December 2026 on one microscope (NA 1.49
oil, 100 nm beads in water, 19 stacks); numbers marked *example* are that microscope's: do not carry them to another.
Check what you rely on against the code, and correct this file when it is wrong.

## What the numbers are

- **Z11, Z22, Z37, Z56**: 1st to 4th spherical, Noll index, nm rms of optical path (Z40, Z60, Z80,
  Z100 on the PSF calibration window's help page; its bar chart gives the Noll index).  Learnt from a bead stack by the window's *pupil model*.
- **Ring balance B**: beside the peak height in the window's Summary (`uipsf.diagnostics.figures.ring_balance`).  Spherical
  aberration leaves a ring on one side of focus and a spot on the other; B = 0 where the two sides look alike.
  B > 0: ring below focus (objective too high); B < 0: ring above.  **More positive Z11 lowers B.**
- **Peak height**: the cost in brightness, without a direction.

**Use the window's Z11 and B, not a B measured in the raw frames.**  Raw B is the same measure, but single beads scatter by
0.1 or more and it read about 0.07 higher (*example*).  B from the fit follows theory to about 0.02.

## Three facts that are easily got wrong

1. **The best PSF is not at Z11 = 0.**  In water, light beyond the critical angle gets a phase at the glass, which alone makes
   the PSF asymmetric (an unaberrated bead has B about +0.2); a little positive Z11 offsets it, and more offsets
   the depth of the emitter.  The leftover higher orders shift it too.
2. **Set the collar on beads for the depth of the molecules.**  Beads on the coverslip should then look *wrong* by a known amount:
   Z11 more positive, B negative.  *Example*: best at Z11 8 for the coverslip, 26 (B -0.2) for 300 nm deep in blinking buffer.
3. **The collar and the camera position are nearly one knob.**  Both move mostly Z11, and Z22 with it in a fixed ratio (theory for the camera: Z22
   0.32, Z37 0.13, Z56 0.06 per Z11 at NA 1.49; the collar's is measured by the series, *example* 0.46).  Only the *difference* of
   the ratios can remove a Z22 left at Z11 = 0, so that takes a large camera move with the collar re-set, for a few
   percent of peak.  Simulate before moving anything.

## Measuring

- Beads of 100 nm on the coverslip, in the medium whose index you type.  One stack per setting: ±1 µm in 50 nm steps (±2 µm added nothing
  but Z37), five or more beads spread over the field, fixed exposure and laser power: the fit has a bleaching term.  A focus wrong by
  50 nm shifts B by 0.14, so a stack, never two single frames.
- Three settings or more, over 30 nm of Z11 at least; five are better.  Approach every collar setting from the same side, and repeat one
  at the end: the same label did not give the same Z11 hours later (*example*: 15-20 nm off).  So **set by B or Z11, not by the label.**
- Note the oil, temperature, coverslip, collar reading and camera position.  Emission wavelength, NA, pixel (x and y) and medium are the fit's
  inputs: check the recorded filter against what was used; a wrong one can be in the metadata.

## The script

    P=.claude/skills/spherical-alignment/spherical.py
    python $P fit --out series.jsonl --na 1.49 --wavelength 680 --pixel 102,108 0.17=a.ome.tif 0.18=b.ome.tif 0.19=c.ome.tif
    python $P targets series.jsonl --depths 0 300 --medium 1.345 --pdf series.pdf

`fit` is the window's own fit (`smappy.calibrate.pupil.run_calibration`), a line per stack: Z's, B, peak, coma, astigmatism.
`targets` fits the lines (Z22 against Z11, ...), simulates emitters at each depth along them with every other
aberration off, and prints the Z11 and B to see *on the beads*, the range within 1 % of the best peak, and the collar's
reading if labels were given.  Needs torch (`pip install -e .[uipsf]`).  One series per file: the same optics, and only the collar
turned -- a camera or oil change is a series of its own.

Read `targets` with its range: the peak is flat (*example*: within 1 % over 35 nm of Z11), so a compromise between two depths costs little.
Beyond |B| about 0.4 the curve flattens; only the sign helps there.  "AT THE EDGE" means the series does not reach the optimum: turn further.

## Which way to turn

From the series: the sign of Z11 against the label.  Without one, turn a little and see whether B rises or falls.  (*Example*: a lower
label raised Z11, 2.6 nm per 0.001.)  B above the target: raise Z11; B below it: lower Z11.

## Where a leftover comes from

Null Z11 with the collar, and look at what stays.  Change one thing at a time and compare the *lines*, not single stacks:

| suspect | what it does | test |
| --- | --- | --- |
| immersion oil (index, temperature, age), coverslip thickness | with Z11 nulled leaves Z22, Z37, Z56 of similar size | another oil, on a cleaned objective; an unchanged Z22 line clears that bottle, not an error both oils share |
| camera / tube lens position | shifts Z22 at a given Z11, by the difference of the ratios | the same collar series at another camera position |
| objective or relay optics | a leftover of another shape (mostly Z22), the same for every oil and day | the same slide on another microscope; swap objectives |

- **Collars correct temperature and thickness**, but only the order they are designed for; do not blame a cold room before Z56 agrees.
- Overlay earlier series: points on one line mean that nothing but the collar changed.
- **Coma and astigmatism** are not the collar's.  Compare size *and direction* over all stacks: a constant 2nd-order coma (Z16, Z17) points to
  a decentred element, 1st-order (Z7, Z8) to tilts.  Rotate the objective: what turns with it is the objective's.  They make the
  out-of-focus rings lopsided, at little cost in peak.

## Pitfalls

- A bead that disagrees with its neighbours (twice their misfit, brightness jumping) moves a stack's Z11 by several nm: look at the fit per bead.
- Compare fits only with the same settings: freeing Z56 raises Z11 and Z22 by up to 10 nm at large Z11.  Z79 is not determined.
- Say which numbers are measured and which simulated; a camera move predicted from theory needs a stack to confirm it.
- Peak heights at a depth are relative to an unaberrated PSF *at that depth*; the depth itself also costs light (*example*: 0.77 of the
  coverslip's at 300 nm in buffer).
