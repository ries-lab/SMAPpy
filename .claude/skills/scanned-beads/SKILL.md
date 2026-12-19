---
name: scanned-beads
description: Analyse bead z stacks from a scanning (confocal) microscope -- the PhaseFLUX confocal above all -- with uipsf's scanned-beam model, write one PDF report per scan and compare scans. Gives the instrument's constants, the file format, the commands per pattern (Gaussian, top-hat, half-moon), the pitfalls and how to read the results. Use when asked to fit, analyse, characterise or align from a bead scan, a confocal z stack, a PhaseFLUX file, a top-hat or half-moon pattern, or to make or update the scanned-PSF reports.  Also the way into the PhaseFLUX setup itself (its record is docs/phaseflux.md: the beam path, the SLM (Kopin M249 FLCoS) and its polarisation rotation, the vortex plate, the EOMs and wave plates, the alignment protocol) -- so use it too when asked to discuss, explain or change the setup, to draw or show its beam path, or to interpret a result in terms of it.
---

# Bead z stacks on a scanning microscope

What this is for: **characterising and aligning the excitation beam** -- its NA, where it enters the objective,
the SLM pattern's position, step and size, the aberrations, the detector's offset -- from one fluorescent bead
scanned in 3-D.  Not localisation.  The physics and the decisions behind the model are
`docs/uipsf/scanned-psfs.md` (§3-5: the model; §8a: what these scans asked of it and the plan), the instrument
`docs/phaseflux.md`; this file is the practical part.  It was
written on 2026-12-03 from four scans; check what you rely on against the scripts (the code wins) and correct
this file when it is wrong.

## In SMAPpy: the plugin and its window

*Localize > Scanned beam calibration* (`src/smappy/plugins/scanned_beam.py`) runs the same fit as
`confocal_gauss_stack.py` (both call `uipsf.workflows.scan_beads`).  What the files do not say -- scanner,
detector, iris, relays, objective -- is the microscope's entry in SMAPpy's microscope database
(`src/smappy/data/microscopes.json`, *PhaseFLUX* and *Abberior MINFLUX Vienna*; the microscope manager), the file's
microscope found by its SLM's serial (`KopinSLM-Device` 001368904 in every PhaseFLUX TIFF); a TIFF of another
microscope is not fitted with the PhaseFLUX's numbers.  A change to the instrument (a new pinhole, the iris
moved) is a change of that entry, and of `docs/phaseflux.md`.  Its
button opens a window (`calibrate/scanned_window.py`): the day's scans in a list, fitted only on *Fit*, a table
of their numbers, *Browse stacks*, *Open result* (a saved `<scan>_beam.json` drawn again).  Each beam and
pattern parameter is a field: empty, learnt; typed, held (`ScanOptions.fixed`).  The pattern comes from the
SLM label (a half-moon's rotation starts at 0° for `1Dx`, 90° for `1Dy`; its centre is the offset across the
step line, which replaced `--hold m_centre:0=0`).  *Beam from* (the window's *Hold this beam in the others*)
holds a Gaussian scan's NA, iris, fill and aberrations in the pattern scans' fits.  A vortex half-wave retarder
(Thorlabs WPV10L, m = 1; WPV10, m = 2; on the PhaseFLUX an m = 1 plate, a WPV10L-633, in a rotation mount in the SLM's bypass after a PBS passing H -- *setup* linear in, the light's angle known -- the plate removable for the
bypass's Gaussian scan, *SLM pattern* none) is the form's *vortex retarder* part (`ScanOptions.retarder`,
not in the scripts): its rotation, retardance and centre learnt, and the result says how much of the light is
azimuthal -- circular light through an m = 1 plate is half radial, its zero filled by E_z.  Its *setup* is
*linear in* (nothing after the plate) or *circular in, HWP after* (`ScanOptions.retarder_hwp`): the HWP makes the
zero dark for any input ellipse, but linear light four spots; a polarizer after the plate leaves linear light two
lobes.  The result's `zero_fill` is the fitted beam's zero over its peak.  Without the window --
`run_plugin`, a chain, a batch -- the plugin fits the one scan in *bead scan*.  **The PDF report is the
plugin's**: with *report* on (the default) every fit writes `<scan>_beam.pdf` beside its `_beam.json`, and the
window's *Save report...* writes one PDF of the selected rows (results reopened with *Open result...* too), the
comparison table first.  Without the window: `scanned_beam.write_report([open_saved(p) for p in results], out)`.
Every fit also appends a line to `scanned_beam_log.jsonl` (the configuration directory, or *log folder* under
*more*), and with *model file* (or the window's *Export model...*) writes `<scan>_beam.h5`, uipsf's model file
for a scanned beam: `uipsf.export.load_scanned_model(path)` reads it, `.fit()` and `.beam()` build it again,
and `/field` holds the input field at the back aperture for SimuFLUX (its library's pupil x is −u).

## The scripts (`benchmarks/uipsf/real/`)

| script | does |
| --- | --- |
| `confocal_gauss_stack.py` | the fit: one stack, one result line (JSON) to `--out`, figures and the parameters (`<tag>_params.pt`) to `--figures` |
| `confocal_report.py REPORT_DIR` | superseded by the plugin's report (above); kept for the old reports with hand-written observations |
| `confocal_aberrations.py REPORT_DIR PSF_DIR` | every fit's phase on common pupil discs (`SCANS` lists the scans), `aberrations.json` and a figure |
| `tophat_iris_study.py` | simulation: the top-hat's zero against the iris's distance from the SLM |
| `confocal_beam_path.py OUT.png` | the unfolded beam path with its magnifications |

They need the repository installed (`pip install -e .[uipsf]`: torch, tifffile).  Run them from the
repository's root, under **bash**, not zsh: zsh does not split `$OPTS`, and every flag then arrives as one
argument (`bash <<'EOF' ... EOF`).  A fit takes 2-8 minutes on a laptop CPU; run it `nice`, in the
background, one at a time.

## The instrument (PhaseFLUX confocal, Ries lab)

**The instrument's record is `docs/phaseflux.md`**: the beam path element by element and what each does, the SLM
(a Kopin M249 FLCoS that turns the polarisation by ~67°, not 90°) and the polarisation balance, the vortex
branch, the compensator after EOM 2, the alignment protocol with its troubleshooting table, what the bead scans
said about the instrument, the planned larger SLM aperture, what is open.  Read it before discussing the setup
or interpreting a scan in terms of it, and write a new fact about the setup there (not here).

What a fit needs from it, in short:

- Excitation 640 nm through a spatial filter, then either the **SLM branch** (motorised iris Ø ~1.1-1.2 mm,
  65 mm before the SLM; SLM; PBS H) or the **vortex branch / bypass** (PBS H, its own manual iris, the m = 1
  vortex plate, taken out for a Gaussian scan), joined before an f250-f500 relay, EOM 2 and the compensator,
  the xy piezo scanner, scan lens f100, tube lens f200, Olympus objective f1.8, NA 1.45 oil.  Detection
  descanned: f75 - pinhole wheel - f100 - f30 - APD Ø 180 µm.
- Magnifications: SLM to back aperture ×4 (1 NA unit = 0.45 mm at the SLM; back aperture radius 2.61 mm), sample
  to pinhole ×83.3, sample to APD ×25.  Pupil coordinates in the fits are **objective pupil radii** (1 = NA
  1.45): × 2610 µm at the back aperture, ÷ 4 at the SLM.
- **Not in the files**: the scanner's calibration, **1324 (x) / 1907 (y) nm per V** (`NM_PER_V` in the fit
  script, `scanner_nm_per_v` in the PhaseFLUX's database entry); the pinhole, **200 µm on 2026-11-27**, **2 mm (open) on 2026-12-02 and 2026-12-03**; the iris's
  diameter; **the flip mirror's position** -- the SLM's label stays at the last pattern, so take the branch
  from the file name ("Bypass", "gauss") or ask; **the compensating half-wave plate's setting** -- of its two,
  one gives a vortex a round donut, the other four lobes (the model's ``hwp_after``), so ask which was set
  before fitting a vortex scan.  What the files do record (`Confocal-StepX/Y` in volts, `z_pos`,
  `KopinSLM-Label`: `1Dx` half-moon, `1Dz29px` top-hat, `Black`; `Confocal-PhotonRate`) is in
  `docs/phaseflux.md` §1.  `PixelSizeUm` is 0; ignore `Confocal-Simulation`.

**Drawing the beam path.**  The drawing is `phaseflux_beam_path.svg` beside this file: the optics as they sit
on the table, not a flowchart of boxes -- lenses as teal ellipses, polarisation optics purple, irises and pinholes
as split bars, mirrors and the dichroic as diagonals, cubes with a diagonal for (N)PBS; excitation red, emission
amber, the vortex branch dashed; written for the chat's SVG widget (its classes `c-*`, `ts`, `box`).  To show it,
read the file and pass it to the widget unchanged.  When the setup changes, change `docs/phaseflux.md` §1 first,
then the drawing to match, element for element, and keep its labels clear of every line.

Data: `~/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/Phaseflux/` (iCloud; the older scans in
`PSF/`).  Never copy data into the repository.

**Abberior `.msr`** (a MINFLUX's bead z stacks; the first example, `Zstacks.msr`, is in Jonas's
`STRUCTBIO/RIES/Users/Jonas/msr_stacks_example` on the VBC share): read by `calibrate/scanned.py` --
only the stacks a laser lit (Ch2 there is PMT1 left on with no laser), step and planes from the axes
(20 nm, 100 planes over ±1 µm), the optics from Imspector's tree (MINFLUX640, DET4 650-685 nm, a 60 µm
pinhole at ×100 × 1.5 = ×150, the UPLXAPO100XO, NA 1.4), each field's beads found and cut
(`find_beads`), and the SLM's settings (`msr_slm_settings`, kept with the result as `slm_settings`): a
Hamamatsu used in its first order and split in two halves, a pattern per half (`pattern_generator_modes`
"0 1"; what each number draws is not in the file), a 3 mm beam, the pattern's radius 0.65 / 0.54,
vortex charges -2 / +2, and aberration corrections on (astigmatism x -0.2, y +0.1, coma x +0.05,
y -0.15, Imspector's units): what the fit finds is left after them.  *What sets the NA* on *auto* is a
disc for an .msr -- the SLM's own area, a hard edge in a pupil plane, no iris before it -- and the
first two beads (`xy {3}`, `Ch1 {16}` bead 2) came out at NA 1.41, the objective's: the SLM's area is wider
than the pupil.  Not in the file: whether the z piezo moves the objective or the sample (*stage moves the
sample*), and how Imspector counts its Airy units -- its 0.83 AU for the 60 µm pinhole needs ×130 at
640 nm, not the ×150 read (objective × `system_magnification`): a pinhole 15 % wider in the sample.  Ask
Jonas before reading the numbers as that instrument's.

**Reading**: the fit script reads through SMAPpy's `open_stack` -- tifffile's own Micro-Manager reader
follows a broken index map in these files ("MMStack is missing 1 pages") and can return planes with the
frames' JSON in their first rows.  The warning itself is harmless when the planes are read by SMAPpy.

## Fitting

The model: uipsf's `ScannedBeamPSF` -- a vectorial beam focused through `MinimalPupil` (Zernike phase, Noll
5-11, shared by excitation and detection), an iris setting the excitation NA (learnt), the iris's **Fresnel
shadow** from its distance before the SLM, a Gaussian fill, an elliptical polarisation, the SLM pattern, a
50 nm bead, the APD as an effective disc, a free photon count per plane (the script's; the plugin's *photons* is
a bleaching curve by default, or constant, or per slice), Poisson likelihood, L-BFGS.

Always (every pattern):

    --per-plane --iris --fill gauss --apd-um 90 --pinhole-mag 25 --iris-z-mm 65 --correlations \
    --fig-dpi 150 --figures REPORT_DIR/figures --out REPORT_DIR/fits.jsonl --tag TAG

Per pattern:

| pattern | add | start |
| --- | --- | --- |
| Gaussian (SLM bypassed) | nothing | `--na-start 1.0` (it learns ~0.95) |
| top-hat (`1Dz..`, z donut) | `--mask top-hat --mask-radius 0.7` | `--na-start 1.2` |
| half-moon (`1Dx`, x donut; `1Dy` y donut) | `--mask half-moon --polarisation linear` (`--mask-rotation 90` for `1Dy`) | `--na-start 1.2` |

Situational:
- `--line-background`: a background per plane and scan line plus a slope along x per plane, both turnaround
  columns masked.  **Use it when the planes show horizontal stripes or a background that changes between
  planes** (look first: `--figures` of a plain fit, or the raw planes).  Without it such a stack fails
  silently-badly: the bead runs off (z of microns), photons per plane explode, ½ deviance per position is
  tens.  The 2026-12-03 Gaussian scan needed it (background ~1500 counts, line to line 35× Poisson).
- `--edge-background N`: the background per line held from N columns at each end (past the turnarounds),
  linear in x, instead of learnt -- for when a free line background absorbs the bead.  `--z-max UM` drops the
  planes beyond ±UM.
- **An overfilled objective** (no iris in the beam): `--iris --na-fixed 1.455 --hold iris_centre:0=0 --hold
  iris_centre:1=0 --fill flat` (the objective's aperture cuts; a Gaussian fill went NaN here).  The report then
  shows the excitation NA as the objective's and skips the pupil map.
- `--apd-um`: what the detector is in the sample is `apd_um / pinhole_mag`.  90 at ×25 (3.6 µm) fitted
  the open-pinhole Gaussian best (profiled 30-180); why not the nominal 180 is open.  **With the 200 µm pinhole
  the pinhole (2.4 µm) is smaller**: model it as `--apd-um 200 --pinhole-mag 83.3`.  The 2026-11-27 scans
  were fitted at 3.6 µm, which should be checked.
- `--correlations`: the Hessian's errors and correlations; costs a gradient pair per free coordinate (the
  line background is left out of it).
- `--starts N`: more random starts (phase, fill); use 2-3 when a fit looks odd.
- `--redraw-pupil`, `--redraw-tilt` (with the fit's own options and `--figures`, `--tag`): redraw from
  `<tag>_params.pt` without fitting (`--redraw-tilt` redraws planes, side views and tilt).

## Judging a fit

Read the result line (`fits.jsonl`, the last line for the file):

- `half_deviance / pixels` -- ½ deviance per scan position.  ~0.7-1 is the noise; 1-4 good (bright scans show
  the model's small misses); **tens means the fit failed** -- look at the planes.
- `xyz` -- the bead within the scanned field and |z| well under the stack's range.  A bead at the edge or at
  z of microns is a failed start or an unmodelled background.
- `photons` per plane -- smooth, rising to the focus; jumps of orders of magnitude mean failure.  With a bleaching
  curve one count (at the middle plane) and `bleaching`'s two coefficients; constant, one count.
- `na` -- Gaussian ~0.95, top-hats ~1.20-1.21 (the iris; 1.22 expected), half-moon 1.10 (dim, less sure).
- `iris_centre` (pupil radii) -- the beam's entry into the objective: about (−0.04, +0.07); 0.17-0.22 mm at
  the back aperture, in y.  Values of 0.3 or more are suspect.
- `mask_params` -- top-hat: radius ~0.575 objective pupil radii (0.69 of the lit radius; design 0.71),
  `alpha` (step / π) 1.15-1.18; half-moon: step 0.94 π, rotation ~0.
- `lit` -- the aberration over the lit disc only (tilt, defocus and the iris's shadow removed): RMS waves,
  Strehl, modes.  **Compare aberrations between scans only on a common disc** (`confocal_aberrations.py`):
  outside its lit disc a fit's coefficients are unconstrained (the raw `phase` disagrees by factors).
- `tilt` -- nm of sideways focus shift per µm of z, from the beam's core (within 0.5 µm, over ±0.8 µm):
  data / model / model with the beam on axis.  Data and model agree within ~5 nm/µm on a good fit; the beam on
  axis removes most of it.  `tilt_whole` is the whole field's centre, pulled by the out-of-focus halo at the
  field's edge: not the tilt.
- `std` and `correlations` -- Poisson errors, a lower bound: the data are ~2× noisier than Poisson.

Then look at the figures: `<tag>_planes.png` (data, model, residual per plane), `<tag>_sections.png` (xz, yz),
`<tag>_tilt.png`, `<tag>_pupil.png`.  Residual structure that repeats across planes is something the model
misses; stripes along lines are background.

## The report

Fit the scans in the window (or `fit_one` with *report* on): each fit's `<scan>_beam.pdf` holds its name, date,
key numbers, warnings, the settings changed from the defaults and the five figures.  For a day's scans, select
their rows and press *Save report...* (or call `scanned_beam.write_report`): one PDF, the comparison table
first.  Render a page or two to PNG (`fitz`, 60-70 dpi) and look before sending.  What a scan says beyond the
numbers -- the observations the old reports had -- goes into the message that sends it, or into `docs/phaseflux.md`
when it changes what is known about the instrument.

The old reports (`REPORT_DIR` with `fits.jsonl`, `figures/` and a hand-written `observations.json`) are
`benchmarks/uipsf/real/confocal_report.py`'s; use it only to rebuild one of those.

## What is known

What the scans said about the instrument -- the tilt from a beam entering off axis (not coma), the iris's
shadow, the top-hat's step above π, the branches' aberrations, the APD's effective 3.6 µm, the top-hat after the
alignment -- is `docs/phaseflux.md` §4, and what is open there §6.  The pitfall to check first:

- **Fluorescent layers scanned with the bead.**  The 2026-12-03 overfilled Gaussian (`..._gauss_open_004.tif`,
  pinhole 2 mm) did not fit: a field-wide glow rose and fell with the bead's focus and again at z ≈ +1.7 µm,
  with the file's `Confocal-PhotonRate`.  The fit bent the beam to explain it (spherical −4.65 rad, photons
  jumping).  Plot the line ends' light and the photon rate against z; if they follow the bead, ask for a
  cleaner scan (488 off, a clean area, the 200 µm pinhole) rather than fitting.
- The iris at 65 mm (measured) against the old 45 mm estimate fits alike (≤ 1.4 % of the peak); what moves is
  the NA, 1.21 → 1.26, and the aberration RMS, 0.020 → 0.025 waves -- compare numbers only at one distance.

## Working habits

- One fit at a time, `nice`, in the background; leave the machine room to work.
- What a new scan says about the instrument goes into `docs/phaseflux.md`; what it asks of the model, into
  `docs/uipsf/scanned-psfs.md` §8a.
- Changes to the scripts: keep `ruff check` clean, commit by name, never data or PDFs.
