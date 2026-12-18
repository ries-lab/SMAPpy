---
name: scanned-beads
description: Analyse bead z stacks from a scanning (confocal) microscope -- the PhaseFLUX confocal above all -- with uipsf's scanned-beam model, write one PDF report per scan and compare scans. Gives the instrument's constants, the file format, the commands per pattern (Gaussian, top-hat, half-moon), the pitfalls and how to read the results. Use when asked to fit, analyse, characterise or align from a bead scan, a confocal z stack, a PhaseFLUX file, a top-hat or half-moon pattern, or to make or update the scanned-PSF reports.  Also the record of the PhaseFLUX setup itself -- its beam path, the SLM (Kopin M249 FLCoS) and its polarisation rotation, the vortex plate, the EOMs and wave plates, the alignment protocol -- so use it too when asked to discuss, explain or change the setup, or to interpret a result in terms of it.
---

# Bead z stacks on a scanning microscope

What this is for: **characterising and aligning the excitation beam** -- its NA, where it enters the objective,
the SLM pattern's position, step and size, the aberrations, the detector's offset -- from one fluorescent bead
scanned in 3-D.  Not localisation.  The physics and the decisions behind the model are
`docs/uipsf/scanned-psfs.md` (§8a: these data; §3-5: the model); this file is the practical part.  It was
written on 2026-12-03 from four scans; check what you rely on against the scripts (the code wins) and correct
this file when it is wrong.

## In SMAPpy: the plugin and its window

*Localize > Scanned beam calibration* (`src/smappy/plugins/scanned_beam.py`) runs the same fit as
`confocal_gauss_stack.py` (both call `uipsf.workflows.scan_beads`), its defaults the PhaseFLUX's below.  Its
button opens a window (`calibrate/scanned_window.py`): the day's scans in a list, fitted only on *Fit*, a table
of their numbers, *Browse stacks*, *Open result* (a saved `<scan>_beam.json` drawn again).  Each beam and
pattern parameter is a field: empty, learnt; typed, held (`ScanOptions.fixed`).  The pattern comes from the
SLM label (a half-moon's rotation starts at 0° for `1Dx`, 90° for `1Dy`; its centre is the offset across the
step line, which replaced `--hold m_centre:0=0`).  *Beam from* (the window's *Hold this beam in the others*)
holds a Gaussian scan's NA, iris, fill and aberrations in the pattern scans' fits.  A vortex half-wave retarder
(Thorlabs WPV10L, m = 1; WPV10, m = 2; on the PhaseFLUX an m = 1 plate (WPV10L-633 or AWPV10L-550, to be
looked up) in a rotation mount in the SLM's bypass after a PBS passing H -- *setup* linear in, the light's angle known -- the plate removable for the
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

Where the setup is written down, in full: this section (the path, element by element, and what each does);
`docs/uipsf/scanned-psfs.md` §8a (what the scans showed, the plan, and "Polarisation, the vortex and the alignment":
the q-plate, the s/p retardance and its compensator, the alignment protocol step by step with its troubleshooting
table, the larger SLM aperture planned); `docs/microscope-database.md` (how its branches would be entered).  The
SLM's manuals are in the lab's OneDrive, `Projects/MINFLUXexcitation/hardware/4D_M249_Dec 2018/Documents`
(AN0009 for the polarisation).  A new fact about the setup goes into these, not only into a session's answer.

The lab's record of the beam path is a Google sheet, "Beam Path - Optical Components" (`docs/uipsf/scanned-psfs.md`
§8a, step 1, has its link and what it says).  In short:

Excitation, 640 nm: Toptica iChrome MLE laser engine (405-640 nm) - one polarisation-maintaining single-mode fibre
for every line (Coherent PM-S405-XP+: mode field 3.5 µm at 405 nm, 7.5 µm at 630 nm) - collimator f 15 mm (NA 0.16) - Glan-Taylor polariser at 45° - EOM 1 (axis 0°; sets the PhaseFLUX phase) - half-wave plate (balancing the two
polarisations, since the SLM's on pixels turn it by less than 90°) -
spatial filter (the mode cleaner) f75, 30 µm pinhole, f150 (×2; ~80 % passed at 640 nm, where the pinhole cuts the
~38 µm spot and flattens the beam over the iris) - motorised iris Ø ~1.1-1.2 mm
(approximate; the motor's reading, not yet in the files) **65 mm before the SLM (measured; 45 mm was an estimate)**
in the collimated beam - SLM (Kopin SXGA 0.88″ M249, a binary ferroelectric LCoS: it modulates the polarisation,
its on pixels a half-wave plate (a quarter wave at 555 nm per pass) with the axis at ≈ 33.5° instead of 45°, so
they turn it by ≈ 67°, the angle falling with the display's temperature -- Forth Dimension's AN0009 §2.3; 1280 × 1024 pixels
of 13.62 µm, 430-700 nm) - PBS (H, the SLM branch's) - f250 - f500 - EOM 2 (45°; its sweep gives x, y and circular at the sample) - half-wave
plate (θ) - quarter-wave plate (45°) (the two the compensator of the later optics' s/p retardance; the old bias
quarter-wave plate before EOM 2 is gone) - NPBS 90:10 (the 10 % reflected to a low-NA camera) - dichroic
(the excitation transmitted, in the collimated beam) - scanner (an xy piezo scanner, not galvos, in
the scan lens's focus, aligned conjugate to the back focal plane so the scan does not vignette) - scan lens f100 - tube lens f200 - objective (Olympus, f1.8, NA 1.45 oil).  After the SLM a PBS passes horizontal
light (the SLM's branch only).  The bypass -- the vortex-plate branch -- leaves the path after the spatial filter
through a flip mirror: a PBS passing H, a manual iris (~20 mm before the plate; its diameter only estimated, so
the bypass Gaussian's NA, ~0.95, is not the SLM branch's), the vortex plate (m = 1: a Thorlabs WPV10L-633 or
AWPV10L-550, which is still to be looked up; in a rotation mount, in a plane conjugate to the back focal plane, as the SLM is; taken out for a Gaussian scan), and it joins the SLM's path after the PBS, before the f250 (the
f250 and f500 shared).  **The mirror's position is in no file** -- the SLM's label stays at the last pattern --
so take it from the file name ("Bypass", "gauss") or ask.

Polarisation and the vortex (`docs/uipsf/scanned-psfs.md` §8a, "Polarisation, the vortex and the alignment"): the
plate's rotation is the one knob that fills the zero; the compensating half-wave plate has two good settings 45°
apart, which for the vortex give a round donut (identity) or four lobes (a mirror, the model's ``hwp_after``) --
which one is right is decided on beads, so ask which was set before fitting a vortex scan.

Detection: objective - tube lens - scan lens - scanner, dichroic - f75 - pinhole (a wheel of sizes, in the f75's
focus) - f100 - f30 - APD Ø 180 µm.

| from | to | magnification | so |
| --- | --- | --- | --- |
| SLM | back focal plane | ×4 (500/250 · 200/100) | 1 NA unit = 0.45 mm at the SLM; the back aperture's radius 2.61 mm (1.8 × 1.45) |
| SLM | scanner plane | ×2 | |
| sample | pinhole | ×83.3 (200/1.8 · 75/100) | a 200 µm pinhole is 2.4 µm in the sample; 2 mm is 24 µm (open) |
| sample | APD | ×25 (× 30/100) | the APD's 180 µm is 7.2 µm in the sample |

Pupil coordinates in the fits are **objective pupil radii** (1 = NA 1.45).  To report alignment: × 2610 µm at
the back aperture, ÷ 4 at the SLM.

**What the files record** (Micro-Manager TIFF written by "PhaseFLUX"; per frame `MicroManagerMetadata`):
the scan step and range in volts (`Confocal-StepX/Y`, `Confocal-RangeX/Y`), dwell and settling time, each
plane's stage z (`Event` → `z_pos`, µm; also `z-step_um` and OME `PhysicalSizeZ`), the SLM's state and label
(`KopinSLM-Active`, `KopinSLM-Label`: `1Dx` half-moon, `1Dz29px` top-hat, `Black`), the lasers' levels
(`iChrome-MLE-TCP-Laser n: 3. Level %`), the XY stage position.  `PixelSizeUm` is 0.  `Confocal-Simulation`
is a device setting present in real scans: ignore it.

**What they do not record**, taken from `PSF/20261127_meta.txt` in the data folder and the user:
- the scanner's calibration, **1324 (x) / 1907 (y) nm per V** (`NM_PER_V` in the fit script);
- the pinhole: **200 µm on 2026-11-27** (the SLM scans), **2 mm (open) on 2026-12-02 and 2026-12-03**;
- the iris: ~1.1 mm, 65 mm before the SLM; the objective, NA 1.45 oil; the bypass mirror's position.

Data: `~/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/Phaseflux/` (iCloud; the older scans in
`PSF/`).  Never copy data into the repository.

**Reading**: the fit script reads through SMAPpy's `open_stack` -- tifffile's own Micro-Manager reader
follows a broken index map in these files ("MMStack is missing 1 pages") and can return planes with the
frames' JSON in their first rows.  The warning itself is harmless when the planes are read by SMAPpy.

## Fitting

The model: uipsf's `ScannedBeamPSF` -- a vectorial beam focused through `MinimalPupil` (Zernike phase, Noll
5-11, shared by excitation and detection), an iris setting the excitation NA (learnt), the iris's **Fresnel
shadow** from its distance before the SLM, a Gaussian fill, an elliptical polarisation, the SLM pattern, a
50 nm bead, the APD as an effective disc, a free photon count per plane, Poisson likelihood, L-BFGS.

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
- `photons` per plane -- smooth, rising to the focus; jumps of orders of magnitude mean failure.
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
numbers -- the observations the old reports had -- goes into the message that sends it, or into §8a when it
changes what is known.

The old reports (`REPORT_DIR` with `fits.jsonl`, `figures/` and a hand-written `observations.json`) are
`benchmarks/uipsf/real/confocal_report.py`'s; use it only to rebuild one of those.

## What is known (2026-12-03)

- The focus tilts in y because the beam enters the objective 0.17-0.22 mm off axis; not coma.
- The iris acts through its Fresnel shadow, 65 mm before the SLM (measured; the fits used the estimate 45 mm until
  2026-12-09, which fitted a little better but invisibly: the models differ by ≤ 1.4 % of the peak, ≤ 0.5 Poisson
  sd per pixel; what moves is the NA, 1.21 → 1.26, and the aberration RMS, 0.020 → 0.025 waves).  −45 or a hard
  disc fit clearly worse; its phase is
  0.015 waves, mostly defocus -- left out it would be read as aberration.
- The top-hat's step is above π on both beads (1.15-1.18 π): the SLM's phase calibration at 640 nm.
- Top-hat and iris are co-centred within 0.03 pupil radii.
- SLM scans agree among themselves in aberrations (astig 0 −4 nm, coma y +3-4 nm on the Gaussian's disc);
  the bypass Gaussian differs (coma y +12, coma x −7, astig 45 +6).  Coma y's difference fits a different
  spherical (+35-46 nm) about the objective's axis seen by the off-centre beam; astig 45 and part of coma x
  are the path's own.
- The 2026-12-03 overfilled Gaussian (`..._gauss_open_004.tif`, pinhole 2 mm) did not fit: a field-wide glow
  up to ~1600 counts rose and fell with the bead's focus (z ≈ 0) and again at z ≈ +1.7 µm, with the file's
  `Confocal-PhotonRate` (100× over the stack) -- fluorescent layers scanned by the beam, not a background the
  model has.  The fit bent the beam to explain it (spherical −4.65 rad, photons jumping).  **Check for this
  first**: plot the line ends' light and the photon rate against z; if they follow the bead, ask for a cleaner
  scan (488 off, a clean area, the 200 µm pinhole) rather than fitting.
- Open: the APD's effective 3.6 µm; patx's NA 1.10; patx's x tilt; the halo at the field's edge; the 27 Nov
  scans' detector (200 µm pinhole).

## Working habits

- One fit at a time, `nice`, in the background; leave the machine room to work.
- Write what a new scan says into `observations.json` and, when it changes what is known, into
  `docs/uipsf/scanned-psfs.md` §8a and the list above.
- Changes to the scripts: keep `ruff check` clean, commit by name, never data or PDFs.
