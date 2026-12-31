# The PSF model in the window and in the fitters: one set of parts

Agreed with Jonas on 2026-11-27; a plan, nothing built.  It continues `insitu-fitting-plan.md`
(the calibration inside the fitted file, in situ in Spline 3D), whose phases 0–3 are done, and
answers its question of how in situ learning can depend less on a start model, or need none.

## The principle

**The PSF window and the fitters are one workflow.**  By hand: the PSF window learns a model,
saves a calibration, the fitter uses it.  A fitter's in situ is the shortcut: the same algorithm,
the same settings, run before the fit on the movie being fitted, and saved with it.  So:

* the fitters run the window's algorithms (Spline 3D and 4Pi already do: `depth.insitu_focus` →
  `insitu_run.run_insitu`, `fourpi_insitu.run_insitu`; Spline 3D 2C's `insitu_dual` is the
  exception the window lacks, and becomes the window's dual in situ);
* a setting that means one thing has one name, one tooltip and one widget wherever it is shown;
* a fitter need not have a calibration: the microscope's optics are a start (*PSF model* =
  *microscope*, the kept pupil or, without one, the theory of its optics);
* everything runs headless: a chain, a batch, the assistant (`form_in_window` for the window).

## The parts

Small parts, each a settings dataclass, composed where they apply -- the code and the widgets
that exist (`OpticsSettings`, `SampleSettings`, `ChannelsSettings`, the move's `MOVE_FIELDS`),
regrouped, not rewritten.

| part | rows | is today |
| --- | --- | --- |
| **optics** | microscope, camera, NA, wavelength(s), immersion and coverslip index | `pupil.OpticsSettings` (the window) |
| **PSF model** | *PSF model*: *auto* / *file* / *microscope* | `SplineModelSettings.calibration`, the window's *start from* |
| **depth** | *focus*, *focus depth*, *sample index* | `depth.SampleSettings`, Spline 3D's own copy of its fields, `InSituModelSettings.focus_nm` / `focus_fit` / `coverslip` |
| **learn** | *learn*; under *more*: molecules, rounds, held-out share, *learn from* (batch) | Spline 3D's *learn*, the window's *hold*, `insitu.InSituSettings`, 4Pi's `FourPiInSituSettings` |
| **channels** | *map*, *learn map*, *move*, *over time* (and the move's fields) | `ChannelMoveSettings`, `ChannelTransformSettings`, `SplineTransformSettings`, `DualModelSettings.learn_registration`, `multichannel.measure_channel_drift` |
| **field** | *field dependence* (tiles) | `InSituSettings.field_tiles`, the window's field option |

Where each is shown:

| | optics | PSF model | depth | learn | channels | field |
| --- | --- | --- | --- | --- | --- | --- |
| PSF window, in situ | ✓ | ✓ (start) | ✓ | ✓ | dual, 4Pi | ✓ |
| PSF window, beads / molecule stacks (stage 2) | ✓ | ✓ (start) | sample index | -- | dual, 4Pi | ✓ |
| Spline 3D | (from the microscope) | ✓ | ✓ | ✓ | -- | ✓ |
| Spline 3D 2C | (") | ✓ | ✓ | ✓ | ✓ | ✓ (later) |
| Spline 4Pi | (") | ✓ | ✓ (later) | ✓ | ✓ (gains the move) | -- |
| Gaussian 2D 2C | -- | -- | -- | -- | ✓ | -- |
| DECODE fit / training | -- | ✓ | ✓ | -- | ✓ (gains *from this movie*) | -- |
| Simulate | -- | ✓ | ✓ | -- | -- | -- |

A fitter's optics come from the microscope database; shown only when the microscope is not in it.

## Names and tooltips

Settled once here, used everywhere; the tooltip is a short phrase, the page explains.

| row | choices: tooltip |
| --- | --- |
| *PSF model* | *auto*: the last calibration of this microscope in this state · *file*: a calibration, or a fitted file · *microscope*: its kept pupil, else the theory of its optics |
| *focus* | *beads' focus*: the calibration as measured, not drawn at a depth · *coverslip edge*: from the lowest molecules; refined when learning · *typed*: the focus depth as typed |
| *focus depth* | how far the objective moved into the sample from the coverslip |
| *sample index* | water / blinking buffer / index matched / typed (`calibrate/medium.py`) |
| *learn* | *nothing*: the model as it is · *focus and blur*: every aberration held · *phase*: the aberrations up to the order, the apodisation held · *phase and apodisation*: γ too; the focus then held at the edge or typed |
| *map* | *the model's* · *from this movie*: each channel fitted with its PSF, then registered · *file* |
| *learn map* | refine the map in situ with the PSF (on by default when learning) |
| *move* | *none* · *typed* · *measured*: the channels' shift in this movie against the map |
| *over time* | the move as a smooth curve over the frames, not one value |
| *learn from* (batch) | *each file* · *the first file* · *all files pooled* |

Renamed by this: the window's *hold* (*every aberration* / *the start's* / *nothing*) and Spline
3D's *learn* (*focus* / *aberrations* / *everything*, `depth.LEARN_HOLDS`) are one setting seen from
two sides; both become the one *learn*: *focus and blur* / *phase* / *phase and apodisation*, with
*nothing* for a fit without learning.  Whether the fitters offer *phase and apodisation*, or only the
window, is decided by the measurements below (it broke M2 August).

### The focus

One field, the same with or without learning; learning only refines it.

* ***beads' focus***: today's *as calibrated*: the beads' spline as it is.
* ***coverslip edge***: today's *auto* and *in situ* together.  The focus estimated from the lowest
  molecules' edge (`focus_from_data`); with *learn* = *nothing* that is the focus (today's *auto*);
  with *focus and blur* or *phase* it is the start, then learnt with the model (today's `focus_fit` = *learnt*); with
  *phase and apodisation* it is set by the edge each round and not fitted (`focus_fit` =
  *coverslip*, forced today in `run_insitu`).
* ***typed***: held at the *focus depth* -- an anchor as good as the edge, for a sample that does
  not touch the coverslip.

Nothing falls back silently.  The form's hint says what the focus resolved to ("edge 692 nm,
learnt 705 nm"), the fitted file records both (`sample_depth`), and **the depth guard** refuses a
pupil learnt that moved the focus more than 500 nm from the focus learnt alone
(`depth.DEPTH_GUARD_NM`, `judged`; the August failure: 692 → 1718 nm, kept; the right pupils on M2
moved it by 143--289 nm): the focus alone is kept, with a warning.  Measured against the focus
alone, not the edge, because that is what the M2 runs measured; a check of the edge after learning
is still open.  With no edge found (sparse near the
coverslip, a sample away from it) the run says so and asks for a typed focus; a fourth choice,
*from the PSF alone* (today's `coverslip=False`, the twin decided only by an index mismatch), is
under *more* if a measurement shows it is ever right.

### Two colours from a wrong map

Most users have a bead calibration whose map is wrong for today's sample (a large shift is
common).  `insitu_dual` pairs molecules within `PAIR_PX` = 2 px through the start's map, so it
fails then.  *map* = *from this movie*: each channel fitted on its own with its PSF from the model,
the localizations registered over the whole chip by `calibrate.transform.register_channels` (the
vote of Gaussian 2D 2C's `_measure_registration`, any shift), then in situ with *learn map*.  With a
map that is right (*the model's*, *file*) the *move* corrects what moved since the beads, constant
or *over time*.  For 4Pi the same part takes three maps; `measure_channel_drift` is its *move over
time*.

### Batch

In situ runs per item and is cached (`depth.keep` / `kept`); the preflight is skipped in a batch,
so learning never waits on a question (a test checks it).  *learn from* sets the scope: *each file*
(default), *the first file* (its model used for the rest), *all files pooled* (molecules drawn
from every file -- several fields of one sample at one focus).  *auto* never takes an in situ model
learnt at another focus.

## The alternative to keep in view: the window as the fitter's editor

Instead of the parts in the fitter's form, the fitter's model part could show its few key rows and
a button *Open in PSF window...* (`Plugin.part_windows`) that opens the window with the same
settings and hands them back (`PluginPanel.take_settings` with a `reply`, as the bead window does),
or hands back a calibration file.  It would remove a second interface to uiPSF.  The parts are what
makes this possible, so they come first.  It is mostly wiring, so stage 2 builds both -- the rows in
the fitter's form and the button to the window -- and Jonas decides by using them which stays, or
whether both do.  Either way a chain and a batch run the settings, not the window.

## Pros and cons of the parts, and how the costs are paid

* **Pros**: one code path, name, tooltip and page per setting; a feature added to a part reaches
  every place that shows it (the move for 4Pi, the depth for 4Pi and DECODE, *from this movie*
  for DECODE's two channels, *microscope* as a start everywhere); tests written once.
* **Cons and their remedy**: settings paths change (`model.sample.focus` → `model.focus`, the move's
  fields into `channels`) -- old saved settings, chains, batches, presets read through
  `__post_init__` migrations and `plugins.MOVED`-style rename maps, with a test per old path; the
  tutorials and the panel pages' label tests follow in the same change; the assistant's tool
  descriptions follow (`run_plugin`'s settings); visibility stays one rule per part
  (`FormState.shown`), never per combination.

## Stages

1. **The parts, the fitters and the window's in situ**: optics, PSF model (with *microscope* →
   theory), depth (the focus as above, the depth guard), learn, channels (*from this movie*, *learn
   map* on), batch's *learn from*.  Spline 3D, Spline 3D 2C, the window's in situ (single and,
   new, dual).  Migrations.
2. **The window's bead and molecule-stack methods** on the same parts (mostly relabelling); the
   *Open in PSF window* button beside the fitter's rows, both tried.
3. **The extensions the parts bring**: the move and *over time* for 4Pi, the depth for 4Pi, *from
   this movie* for DECODE's two channels, field dependence in situ for two colours.
4. **4Pi in situ without a bead model** (the closed-form `fourpi.model_calibration` as a start):
   last.

## How it is measured

| question | data | passes when |
| --- | --- | --- |
| does a theory start match a bead start? | simulations from M2's bead pupil, learnt from theory | z bias < 20 nm, MAD within 10 % of the bead-started fit |
| on real data | M2 Sep / Jan / Aug, `insitu_learn_m2.py --start theory` against `--start beads` (gpuvm) | same, and Aug no longer kept at 1718 nm (the guard) |
| *phase and apodisation*, in the fitters or not | the same runs | it gains on held-out molecules without moving the focus beyond the guard |
| coverslip edge: refined or held | simulations with a known focus, M2 | the refinement is closer to the truth than the edge, else it is held |
| two colours with a wrong map | DECODE-Plex Fig. 2a (Zenodo 21348704, next-day beads); a simulation with a 30 px shift | the map from this movie within 0.1 px of the beads' after learning |
| a showcase | uiPSF Zenodo `2ch_smlm_nup96_WGA` | Nup96 rings' diameter and z as with beads |
| 4Pi (stage 4) | the 2017 4Pi tubulin | the phase and z of the bead model's fit |

## Progress

* **2026-11-27, stage 1, first slice**: the focus and *learn* in one vocabulary in Spline 3D,
  Spline 3D 2C (its *learn* moved into the sample part), the DECODE training's and Simulate's
  sample part -- *focus* = coverslip edge / typed / beads' focus, *learn* = nothing / focus and blur
  / phase / phase and apodisation; a typed focus held while learning; the depth guard; settings
  saved in the old words read back to what they did (`depth.settled_focus`, `tests/test_focus_learn.py`).
* **2026-11-27, second slice**: the PSF window's in situ *hold* is *learn* in the same words (focus and
  blur / phase / phase and apodisation), a saved *hold* read back as its *learn*.
* **2026-11-27, third slice**: Spline 3D's *calibration* = *microscope* draws the microscope's optics in
  theory where it keeps no pupil (`microscope_psf.theory_pupil`: the entry's NA, its 3D lens's astigmatism,
  γ from the entry, a kept pupil or nominal), said in the menu, the form and the Run; *learn* starts from it.
* **2026-11-27, fourth slice**: the theory's astigmatism, where the entry gives none, from any earlier model of
  the microscope, camera and 3D lens state (`microscope_psf.earlier_astigmatism`), the PSF window's start too.
* **2026-11-27, fifth slice**: Spline 3D 2C's *map* = *from this movie*: Gaussian 2D 2C's measurement (each half
  fitted, the pairs registered over the chip, any shift), the calibration's halves and PSFs kept, the spline's
  *move* still on top.
* **2026-11-27, sixth slice**: that map measured with each half's own spline (`fit._ChannelSplines`: the split
  engine's halves, each with its spline turned as its pixels are), as this plan asked, not a Gaussian -- the first
  build took Gaussian 2D 2C's pass and left the offset to the move.  On PSFs lopsided the other way in each
  channel the Gaussian map was 1.05 px off, the splines' 0.03 px (0.05 mirrored)
  (`test_channel_move.py::test_spline_2c_measures_the_movie_map_with_each_channels_spline_not_a_gaussian`).
* **2026-11-27, seventh slice**: *Zernike order* beside *learn* (Spline 3D, the sample part), auto 6: in situ learns
  the phase up to the order asked, never the start model's -- a theory start had learnt only to order 2 (below).

## Measured: the theory start on M2 (2026-11-27)

`benchmarks/uipsf/real/insitu_theory_m2.py`, rows in `benchmarks/uipsf/results/insitu_theory_m2.jsonl`; 10000 frames
each on gpuvm.  *learn* = *phase* from the bead calibration of the day against the same from M2's optics in theory
(no pupil kept: NA 1.43, the entry's astigmatism for the camera, γ 0.20 from the far-red pupil it keeps) and from
the theory with a nominal γ; z of the localizations matched to the bead start's, its median difference (bias) and
robust sd; blink-pair z (1 = honest errors); the share more than 50 nm below the coverslip.

| data | run | focus (edge) nm | bias, sd vs beads nm | blink z | below |
| --- | --- | --- | --- | --- | --- |
| Jan, CLTA AF647, Evolve | beads/phase | 431 (478) | -- | 1.17 | 5.1 % |
| | theory/phase | 453 (517) | +21, 8 | 1.25 | 2.9 % |
| | nominal/phase | 457 (508) | +25, 9 | 1.26 | 3.0 % |
| | theory, nothing learnt | 498 (edge) | +54, 8 | 1.37 | 2.1 % |
| Sep, CLC Cy3B 590 nm | beads/phase | 568 (640) | -- | 1.34 | 3.6 % |
| | theory/phase | **163** (590), phase refused (-16 nats) | **-245**, 14 | 1.36 | **21.5 %** |
| | nominal/phase | **86** (568) | **-303**, 22 | 1.33 | **32 %** |
| | theory, nothing learnt | 590 (edge) | +64, 32 | 1.64 | 2.7 % |
| Aug, sun1 A647 | beads/phase | 654 (587), **the guard refused** a +2925 nm move | -- | 0.59 | 7.2 % |
| | theory/phase | 521 (604), phase refused (-0.7 nats) | -100, 20 | 0.76 | 7.9 % |
| | theory, nothing learnt | 604 (edge) | -43, 23 | 0.87 | 10 % |

* **Jan passes, just**: 21 nm against the 20 nm asked, the blink pairs 7 % worse than the bead start's.
* **Sep fails, and the guard does not see it**: the first stage, the focus and the blur learnt with the theory's
  pupil held, moved the focus from the edge's 590 to 163 nm (a theory pupil lacks the objective's spherical
  aberration, which the focus then makes up for), the phase learnt from there was refused, and the fit kept the bad
  focus.  The guard compares against that first stage, so it passed; a fifth of the localizations below the
  coverslip shows it at once.
* **Aug** has no reference: the bead start itself was refused by the guard (the phase moved the focus by 2.9 µm),
  as the plan's *everything* was in November.  The theory start lands 100 nm from the bead start's focus alone.
* **What it says for the design**: with a theory start the first stage (every aberration held) is not a safe
  reference -- the held pupil is wrong -- so (1) the phase should start from the edge's focus and fall back to the
  edge, not to a focus learnt with a wrong pupil; (2) the guard should also check the edge: a model that puts more
  than a share of the localizations below the coverslip (Sep 22--32 % against 3--7 % for every model kept) is
  refused.

**Built and measured again (the same day)**: with a theory start the first stage holds the focus at the edge's
and the phase starts there (`depth.insitu_focus`); and `judged` refuses a model whose final learning puts more
than 15 % of its molecules more than 50 nm under the coverslip (`depth.learnt_below`, `BELOW_SHARE`) -- the
learning's own heights (``emitter.xyz``): the rounds' heights are localised before the last learning, with the
model before, and read 19 % for Sep's good bead model, which a first try refused.  Rows appended to the jsonl:

| data | run | focus (edge) nm | guard's share under | bias, sd vs beads nm | blink z | below (fit) |
| --- | --- | --- | --- | --- | --- | --- |
| Sep | beads/phase | 568 (640), kept | 1.5 % | -- | 1.31 | 3.7 % |
| | theory/phase | 590 (590), phase refused: 27 % under | -- | +68, 29 | 1.42 | 2.1 % |
| | nominal/phase | 568 (568), phase refused: 32 % under | -- | +54, 32 | 1.42 | 2.5 % |
| Jan | beads/phase | 431 (478), kept | 2.4 % | -- | 1.15 | 4.7 % |
| | theory/phase | 455 (498), kept | 0.2 % | +22, 8 | 1.25 | 2.7 % |
| | nominal/phase | 458 (508), kept | 0.6 % | +26, 9 | 1.25 | 2.9 % |
| Aug | beads/phase | 654 (587), refused by the depth guard (+2925 nm) | -- | -- | 0.55 | 5.2 % |
| | theory/phase | 604 (604), phase refused (held out, -0.2 nats) | -- | -41, 22 | 0.80 | 12 % |

* No run fails badly any more: Sep from theory is +68 nm instead of -245, at the edge with the blur learnt.
* **But the phase is learnt from theory only on Jan** (+22 nm, just over the 20 nm asked).  On Sep the phase learnt
  from the theory puts a quarter of the molecules under the coverslip, where the beads' pupil learns it right; on
  Aug the held-out molecules refuse it.

**Why Sep failed: the order.**  The theory's description lists astigmatism alone, and uipsf reads a description's
order off the terms it lists (`export.from_description`: order 2); in situ learnt the phase up to the start's
order.  So the theory learnt only the two astigmatism terms, where the bead start learnt 24 -- among them Sep's
spherical aberration, Noll 11 = 0.32 rad -- and the focus made up for the missing spherical: 130 nm, the bead
start's 440 nm, both from the edge.  The astigmatism learnt agreed with the beads' (0.64 and 0.67 against 0.70 rad),
so neither the sign nor γ was the cause.  Fixed (Jonas: the order is the form's, with a sensible default): *Zernike
order* beside *learn*, auto 6, never the start model's (`depth._insitu`, `insitu_dual.run_insitu_dual`).

After the order fix (all kept results cleared; the bead and nominal rows as before where the phase was refused):

| data | run | focus (edge) nm | bias, sd vs beads nm | below (fit) |
| --- | --- | --- | --- | --- |
| Sep | beads/phase | 568 (640), kept | -- | 3.7 % |
| | theory/phase | 454 (590), **kept** | -72, 4 | 5.1 % |
| | nominal/phase | 568 (568), phase refused: 23 % under | +54, 32 | 2.5 % |
| Jan | beads/phase | 431 (478), kept | -- | 4.7 % |
| | theory/phase | 433 (498), kept | **+3, 3** | 4.8 % |
| | nominal/phase | 435 (508), kept | +44, 6 | 2.5 % |
| Aug | beads/phase | 654 (587), refused by the depth guard (+2925 nm) | -- | 5.2 % |
| | theory/phase | 604 (604), refused by the depth guard (+508 nm) | -41, 22 | 12 % |
| | nominal/phase | 611 (611), refused by the depth guard (+826 nm) | -37, 26 | 7.1 % |

* **Jan from theory is the beads' within 3 nm** (sd 3): the theory start, with γ from the microscope's kept pupil,
  stands in for a bead calibration there.
* **Sep from theory now learns the phase**, its z following the beads' closely (sd 4 nm) but 72 nm lower: the focus
  learnt is 454 nm, the bead start's 568.  Focus and spherical aberration still trade, with nothing in a cell
  movie to tell them apart but the coverslip's edge; the bead start moved its focus from its edge too (640 to 568).
  Open: whether holding the focus at the edge while the phase is learnt, or a guard on that trade, does better.
* **γ matters once the phase is learnt**: the nominal 0.36 is 44 nm off on Jan and refused on Sep.  The microscope's
  kept γ (here M2's far-red pupil's, 0.20, used at 590 nm too) is the start to use.
* Aug learns no phase from any start, beads included: the depth guard refuses every one.

## *PSF model*: one selector in the fitters (2026-12-30)

*calibration* stood for four things -- empty for *auto*, a path, a fitted file, the word `microscope` -- and in situ
was a level of *learn*, which the form hid when no calibration was found, though that is when it is wanted.  Now the
source is chosen first (`calibrate/psf_source.py`), alike in Spline 3D, Spline 3D 2C and Spline 4Pi, only the choices
differing: *auto*, *file*, *microscope* (not 4Pi), *in situ*.

* **Learning exists only in situ** (Jonas): *learn* has no *nothing*; refining a bead calibration is *in situ*,
  *start from* *file*.  *start from* on auto: a listed calibration with a pupil model, else the microscope's pupil,
  else its optics in theory.
* **Missing optics stop, a bad result warns.**  Without the NA, the pixel or the emission there is no start, and the
  form and the run say which is missing.  A theory start whose learnt aberrations are refused fits all the same, with
  a warning that its PSF is uncalibrated.
* **Nothing is learnt unasked**: *auto* with nothing listed offers in situ at Run; a batch stops.  A Preview never
  learns, in Spline 3D too.
* Settings saved before are not converted (Jonas): a path is still read as a file, *learn* and `microscope` have to
  be set again.
* **Two channels without beads (2026-12-31)**: *microscope* is a pupil per arm (`microscope_psf.dual_record`), each
  at its own emission, mirrored where the arm is, written as a dual calibration with the split's nominal map
  (`dual_calibration_path`); the map itself, which no microscope keeps, is then the movie's
  (`DualSplineFit.from_microscope`).  The focus holds until the phase is learnt, as in one channel.  The form names the
  file and never draws it (`_named`).
* **A start without astigmatism warns** that z may be upside down (`microscope_psf.sign_unknown`): the twin -- even
  aberrations turned over with z -- is not told apart by the molecules held out.
* Not done: keeping an in situ pupil with the microscope from the fitter (Jonas: not for now); the same selector in
  the DECODE training, which keeps `SampleSettings`' *learn*.

## Open

* The depth guard's threshold: the edge's uncertainty from the molecules' count, or a fixed
  distance; set from the M2 runs.
* Whether *from the PSF alone* is ever needed.
* The batch scope *the first file*: whether the first is the right one, or a chosen file.
