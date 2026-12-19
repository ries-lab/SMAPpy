# The PhaseFLUX confocal

The Ries lab's custom confocal for PhaseFLUX: excitation patterns (a Gaussian, a top-hat, a half-moon, a vortex)
made by an SLM or a vortex plate, scanned over a bead by an xy piezo scanner, detected on an APD behind a
pinhole.  This file is the **instrument's record**: its beam path, what each element does, how it is aligned,
what the bead scans said about it, and what is planned and open.  Read it before discussing the setup, changing
it, or interpreting a bead scan in terms of it, and write a new fact about the setup here.

Elsewhere:

- the scanned-beam model and the software plan: `docs/uipsf/scanned-psfs.md` (§3-5 the physics, §8a what these
  scans asked of the model and the plan, steps 1-7);
- fitting a scan, the commands and the pitfalls: the `scanned-beads` skill (`.claude/skills/scanned-beads/`) and
  the plugin *Scanned beam calibration* (`plugins/scanned_beam.py`, its page under `plugins/docs/Localize/`);
- how the instrument would be entered as an optical path: `docs/microscope-database.md`, "Optical paths".

Sources outside the repository:

- the lab's sheet "Beam Path - Optical Components"
  (docs.google.com/spreadsheets/d/1K72mXO9I2PiCWsO9Mr2S2Vu95V2Mc1r4JY1Vgz1wLHc): a column per excitation branch
  (the SLM's, the vortex plate's) and the detection path, elements in order with their numbers.  It is the
  information a database entry is filled from; the entry, once made, is the record;
- the SLM's manuals: the lab's OneDrive, `Projects/MINFLUXexcitation/hardware/4D_M249_Dec 2018/Documents`
  (AN0009 "Introduction to Microdisplay Optics" for its polarisation; "Commercial in Confidence", so summarised
  here, never copied);
- the alignment protocol "Vortex & PhaseFLUX polarization alignment" (a PDF of 2026-12-10 Jonas keeps; its
  content is §3 below);
- the data: `~/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/Phaseflux/` (iCloud; the older scans in
  `PSF/`, with `PSF/20261127_meta.txt`).  Never in git.

## 1. The beam path

A drawing of it, kept to this section: `.claude/skills/scanned-beads/phaseflux_beam_path.svg`.

The excitation at 640 nm, in order.  Two branches, split after the spatial filter by a flip mirror and joined
before the f250: the **SLM branch** and the **vortex branch** (also called the bypass: with the plate taken out it
gives the plain Gaussian).

### The source and the spatial filter

- **Laser**: Toptica iChrome MLE laser engine (405-640 nm).
- **Fibre**: one polarisation-maintaining single-mode fibre for every line, Coherent/Nufern PM-S405-XP+ (by the
  iChrome MLE's listing): 400-680 nm, core NA 0.11, mode field diameter 3.5 ± 0.5 µm at 405 nm and 7.5 ± 1.0 µm
  at 630 nm.
- **Collimator** f 15 mm (NA 0.16).
- **Glan-Taylor polariser** at 45°, **EOM 1** at 0° (it sets the PhaseFLUX phase), **half-wave plate** (balances
  the two polarisations for the SLM, §2) -- all before the spatial filter.
- **Spatial filter** f75 / 30 µm pinhole / f150 (×2; the mode cleaner, no other is planned).  It images the mode
  ×5 (f75 / f15) onto its pinhole: a 17.5 µm spot (1/e² diameter) at 405 nm, ~38 µm at 640 nm.  So it passes
  99.7 % at 405 nm and, centred, 71 % at 640 nm at the nominal mode (63-82 % over its tolerance; the lab measures
  ~80 %, a mode near 6.5 µm).  At 640 nm it is a cut more than a filter: it flattens the beam over a 1.1 mm iris
  to ~94 % at the edge (79 % without the cut; the beam ~3.2 mm wide after the filter), leaves the light flat in
  phase whatever came before it (0.1 waves RMS each of astigmatism and coma before it leave 1.5 mλ over the iris;
  a ripple of 0.4 mm period, nothing), and turns pointing drift before it into power, not beam walk.  A pinhole
  off centre only loses light (the far field of a real field is symmetric), and the f150 1 mm out of
  collimation is 7 nm of wavefront at the iris's edge (computed 2026-12-09).  Both branches leave it filtered
  (the vortex branch was once thought to split before it, a ~2.8 mm beam; it does not).  So the beam's width at
  the iris, the fill, can be predicted from these numbers rather than learnt.
- **Flip mirror**: chooses the branch.  **Its position is in no file** (the SLM's label stays at the last
  pattern), so take it from the file name ("Bypass", "gauss") or ask.

### The SLM branch

- **Motorised iris** Ø ~1.1-1.2 mm (the motor's reading, to be written into the files later), **65 mm before the
  SLM, measured** (45 mm was an estimate, and the fits' default until 2026-12-09), in the collimated beam.  It
  sets the excitation NA; it acts through its Fresnel shadow (§4).
- **SLM**: Kopin (Forth Dimension Displays) SXGA 0.88″ M249, a binary ferroelectric LCoS (FLCoS); §2.  1280 ×
  1024 pixels of 13.62 µm (17.4 × 13.9 mm), fill factor > 96 %, 430-700 nm, binary amplitude or phase,
  switching ~40 µs, up to 3.2 kHz binary frames (Kopin's page).  At 0.45 mm per NA unit an NA unit is ~33
  pixels, the 1.1 mm iris ~81 pixels across.  In a plane conjugate to the back focal plane.
- **PBS** passing H, on the SLM branch only: turns the SLM's polarisation pattern into the intensity/phase
  pattern.

### The vortex branch

- **PBS** passing H.
- **Manual iris**, ~20 mm before the plate; its diameter only estimated, so the bypass Gaussian's NA (~0.95) is
  its own, not the SLM branch's.
- **Vortex plate**, m = 1 (a q-plate, q = ½): a **Thorlabs WPV10L-633** (Jonas, 2026-12-18; designed for 633 nm,
  so at 640 nm its leakage floor is ≈ 8×10⁻⁴, §3 D2), in a rotation mount, in a plane conjugate to the back focal plane (as the SLM is); taken out for a Gaussian
  scan.
- It joins the SLM branch after the SLM's PBS, before the f250, so both share the f250, the f500 and everything
  after.

### The shared path

- **f250 - f500** (the relay, SLM to scanner ×2).
- **EOM 2** at 45°: its sweep gives x, y and circular light at the sample.
- **Half-wave plate** at θ and **quarter-wave plate** at 45°: the compensator of the later optics' s/p
  retardance (§3; since 2026-12-18 -- the quarter-wave plate that stood before EOM 2 as its bias is gone).
- **NPBS 90:10**: the 10 % reflected to a low-NA camera (alignment of the pattern and the plate).
- **Dichroic**: the excitation transmitted, the emission from the objective reflected to detection; in the
  collimated beam, so it adds no aberration, only its retardance to the polarisation.
- **xy piezo scanner** (not galvos), in the scan lens's focus, aligned conjugate to the back focal plane, so the
  beam does not walk across the pupil as it scans and one pupil serves every scan position.
- **Scan lens** f100, **tube lens** f200, **objective** Olympus (180 mm tube-lens system: f 1.8 mm), NA 1.45 oil.

### Detection

Objective - tube lens - scan lens - scanner (descanned) - dichroic (reflected) - f75 - pinhole (a wheel of
sizes, in the f75's focus) - f100 - f30 - APD Ø 180 µm.

### Magnifications

| from | to | magnification | so |
| --- | --- | --- | --- |
| SLM | back focal plane | ×4 (500/250 · 200/100) | 1 NA unit = 0.45 mm at the SLM; the back aperture's radius 2.61 mm (1.8 × 1.45) |
| SLM | scanner plane | ×2 | |
| sample | pinhole | ×83.3 (200/1.8 · 75/100) | a 200 µm pinhole is 2.4 µm in the sample; 2 mm is 24 µm (open) |
| sample | APD | ×25 (× 30/100) | the APD's 180 µm is 7.2 µm in the sample |

Pupil coordinates in the fits are objective pupil radii (1 = NA 1.45): × 2610 µm at the back aperture, ÷ 4 at the
SLM, after the f250-f500 relay ÷ 2.

### What the files record, and what not

Micro-Manager TIFFs written by "PhaseFLUX", per frame `MicroManagerMetadata`: the scan step and range in volts
(`Confocal-StepX/Y`, `Confocal-RangeX/Y`), dwell and settling time, each plane's stage z (`Event` → `z_pos`, µm;
also `z-step_um` and OME `PhysicalSizeZ`), the SLM's state and label (`KopinSLM-Active`, `KopinSLM-Label`: `1Dx`
half-moon, `1Dz29px` top-hat, `Black`), the lasers' levels (`iChrome-MLE-TCP-Laser n: 3. Level %`), the XY stage
position, `Confocal-PhotonRate`.  `PixelSizeUm` is 0; `Confocal-Simulation` is a device setting present in real
scans.

Not recorded (from `PSF/20261127_meta.txt` and Jonas): the scanner's calibration, **1324 (x) / 1907 (y) nm per
V**; the pinhole, **200 µm on 2026-11-27** (the SLM scans), **2 mm (open) on 2026-12-02 and 2026-12-03**; the
iris's diameter; the objective; the flip mirror's position; the wave plates' settings.  What SMAPpy's
*Scanned beam calibration* needs of these is the PhaseFLUX's entry in the microscope database
(`src/smappy/data/microscopes.json`, since 2026-12-19), recognised by the SLM's serial in every file
(`KopinSLM-Device` 001368904): change it there (the microscope manager) when the instrument changes.

## 2. The SLM and the polarisation balance

The SLM modulates the **polarisation**.  An on pixel acts as a half-wave plate whose axis stands at the wrong
angle, so it turns the polarisation by less than 90°; the PBS (H) after it turns that into the pattern.  The
half-wave plate before the spatial filter balances the two polarisations for it (Jonas, 2026-12-18).

From the manufacturer's note (Forth Dimension Displays, AN0009 rev. BB, "Introduction to Microdisplay Optics",
2018, §2.2-2.3.5):

- the FLC layer, ~0.8 µm, is a quarter-wave plate at 555 nm in one pass, so a half-wave plate through the pixel
  mirror;
- the off state's optic axis lies along the display's short edge; the on state's is turned by the dynamic
  switching angle -- ideally 45°, in fact ≈ 33.5° at the 40 °C the display is optimised for -- so the on state
  turns the polarisation by ≈ 67°, not 90° (85 % through a crossed polariser);
- the angle falls with temperature, ≈ 34.9° at 15 °C to ≈ 32.3° at 50 °C, so the SLM's temperature moves the
  balance;
- input light goes in parallel or perpendicular to the off state's axis;
- away from 555 nm the retardance is not a quarter wave, so at 640 nm the on state's output is slightly
  elliptical (roughly 555/640 of a quarter wave per pass without the LC's dispersion -- an estimate, not the
  note's).

The top-hat's fitted step, 1.15-1.18 π (§4), is the SLM's phase calibration at 640 nm.

## 3. Polarisation, the vortex and the alignment (December 2026)

What the alignment of the polarisation taught, from another session's summary that Jonas passed on (2026-12-18),
and the protocol it followed.

1. **The vortex plate is a q-plate** (q = ½, m = 1).  Linear light in gives a vector beam, azimuthal when the
   plate is turned right, and that is the tightest donut.  The low-NA camera cannot tell radial, azimuthal and
   spiral beams apart; only high-NA bead scans can.  The plate's rotation is the one knob that fills the zero:
   5° off fills it to 5×10⁻² (the model, uipsf's `RetarderSpec`: δ against the light's angle, 2δ − ψ).
2. **The optics after the quarter-wave plate have an s/p retardance with H/V axes.**  It leaves H and V as they
   are but turns circular light elliptical (13° ellipticity measured before the compensator).  It can only be
   compensated after EOM 2: the half-wave plate at θ and the quarter-wave plate at 45° do it, so that EOM 2's
   sweep gives x, y and circular light at the sample.
3. **The half-wave plate has two good settings, 45° apart.**  Both give the same voltages for x and y; only the
   two circular voltages swap handedness.  For the vortex one acts as the identity (a round donut) and the other
   as a mirror (four lobes round a dark zero): the model's `hwp_after` case.  Which is right is picked on beads
   -- so ask which was set before fitting a vortex scan.

### The alignment protocol

Goals: EOM 2's sweep gives x, y and circular light at the sample, and at the x voltage V_x the whole train after
the plate is the identity, so the azimuthal vortex reaches the pupil unchanged.  Tools: a polarisation analyser
(PA) in place of the objective, the scanners centred; the low-NA camera; high-NA bead scans with EOM 2 at V_x; a
spare PBS and half-wave plate.

- *A, the shared path* (on the SLM branch, whose PBS sets H).
  - A0: take out the old bias quarter-wave plate, mount the half-wave and quarter-wave plates after EOM 2, before
    the NPBS, the half-wave plate left out for now; EOM 1 at its PhaseFLUX setting.
  - A1: align the PA to H/V (H stays H through the s/p optics, so its azimuth offset is 0° there) and measure the
    retardance Γ: a PBS after the quarter-wave plate, a half-wave plate after it turned until the major axis is
    at 45°, the ellipticity χ read there; |Γ| = 2|χ| or 180° − 2|χ|, either sign -- it only covers the optics
    between that PBS and the PA, and only sets A3's start.
  - A2: sweep EOM 2 and turn the quarter-wave plate until the trace on the Poincaré sphere is a great circle
    through H and V (its fast or slow axis at 45°, either).
  - A3: insert the half-wave plate at θ = (45° − Γ/4) mod 90° for one candidate Γ, find V_x (H out) and V_y (V
    out), turn it until the mid state is circular; iterate to x/y ellipticity < 1° and circular ≥ 44°, else
    start from another candidate.
  - A4: record Γ, V_x, V_y, V_circ of both handednesses, the quarter-wave plate's angle and both half-wave
    angles, θ1 from A3 and θ2 = θ1 + 45°.
- *B, the vortex branch.*  B1: flip mirror to it, EOM 1 at maximum transmission through its PBS, EOM 2 at V_x.
  B2: centre the iris on the beam (camera).
- *C, the plate on the camera.*
  - C1: no polariser; move the plate (xy and rotation mount) until the ring is symmetric with the dark centre in
    the middle.
  - C2: a polariser at H before the camera (without it every spiral between radial and azimuthal gives the same
    donut at low NA): azimuthal is two lobes across the polariser, radial along it; turn the plate until the
    lobes are vertical, using H or V settings only.
  - C3: re-centre after each turn, two or three rounds; if the zero wanders strongly, a half-wave plate before
    the plate is turned instead.
- *D, on beads, EOM 2 at V_x.*
  - D1: four lobes in a square is the mirror class -- switch θ1 ↔ θ2, nothing else; a round donut, keep.
  - D2: turn the plate in steps ≤ 0.5°, re-centring, to the darkest zero: only the plate's rotation fills it (the
    model's fill 5×10⁻² at 5°, ~5×10⁻⁴ at 0.5°; 5° errors of the half-wave plate or EOM 2 leave it dark); the
    floor of the 633 nm plate (the PhaseFLUX's WPV10L-633) at 640 nm ≈ 8×10⁻⁴, a slight tilt of the plate tuning its retardance.
  - D3: a slightly square donut with a dark zero is s/p retardance between the plate and EOM 2 (silver mirrors,
    the combiner) -- if it matters, an optional quarter-wave plate after the plate, with a small vortex-only
    trim of V_x.
  - D4: back on the SLM branch, check the PhaseFLUX patterns at V_x, V_y, V_circ, and after a θ1 ↔ θ2 switch
    which V_circ has which handedness.

Troubleshooting:

| what the beads show | cause | step |
| --- | --- | --- |
| four lobes, dark zero | the mirror class, or EOM 2 not at V_x | D1 |
| slightly square, dark zero | s/p retardance after the plate | D3 |
| round, filled zero | the plate's rotation, or its leakage floor | D2 |
| lopsided ring, zero off centre | plate or iris not centred | C1, B2 |
| the zero moving as the plate turns | the rotation axis off the singularity | C3 |

The model behind the protocol's numbers: Jones calculus (EOM 2 at 45°, half-wave plate θ, quarter-wave plate 45°,
a downstream linear retarder with s/p axes) and Debye-Richards-Wolf focusing (NA 1.45, n 1.518, 640 nm, an ideal
WPV10L, a uniform pupil, Γ = 64° as an example); θ1 and θ2 give the same V_x, V_y for any Γ.  Not modelled: the
NPBS's and dichroic's diattenuation, scanner folds with axes other than H/V, the real fill.

Settled against the summary and the protocol (Jonas, 2026-12-18), where they differ from the instrument: the
scanner is an xy piezo scanner, not galvos; the vortex branch is PBS (H), iris, plate (the protocol's drawing
adds an optional quarter-wave plate after the plate, D3); the Glan-Taylor polariser at 45° and the half-wave
plate before the spatial filter, which they leave out, are there.  The plate is the protocol's, a WPV10L-633.

## 4. What the bead scans said about the instrument

### December 2026, four scans

One bead per scan (fitted with uipsf's scanned-beam model; what the model needed for them is
`docs/uipsf/scanned-psfs.md` §8a):

| scan | pattern | planes | ½ deviance per position | NA (the iris) | lit aberration |
| --- | --- | --- | --- | --- | --- |
| gauss | bypass, Gaussian beam | 41, ±2 µm | 3.54 | 0.946 | 17 nm RMS, Strehl 0.97 |
| patx | half-moon (x donut) | 21, ±1 µm | 0.65 | 1.101 | 10 nm, 0.99 |
| zpat29px | top-hat (z donut) | 21, ±1 µm | 1.05 | 1.210 | 13 nm, 0.98 |
| patz | top-hat, another bead | 11, ±1 µm | 0.68 | 1.204 | 12 nm, 0.99 |

- **The focus tilts because the beam enters the objective off axis**: the iris sits 0.17-0.22 mm off the
  objective's axis at the back aperture (in y).  The tilt measured from the beam's core (within 0.5 µm, slopes
  over ±0.8 µm) agrees with the model within 4 nm/µm (gauss +96 against +92 nm/µm in y) and falls to −4 to +16
  with the beam put on the axis in the model: not coma.  The whole field's centre is pulled by the out-of-focus
  halo 0.5-1 µm from the beam, at the scan field's edge, where data and model differ by a few per cent of the
  halo -- pixel by pixel within the noise (½ deviance 0.7 in every plane), 20 nm in a centroid.
- **The iris acts through its Fresnel shadow**, not as a hard disc in the pupil (Fresnel number ≈ 7-10).  Its
  phase is 0.015 waves RMS, mostly defocus -- left out of the model it would be read as aberration.  At the
  measured 65 mm the fits differ from the earlier 45 mm invisibly (≤ 1.4 % of the peak, ≤ 0.5 Poisson sd per
  pixel); what moves is the NA, 1.21 → 1.26, and the aberration RMS, 0.020 → 0.025 waves.
- **The top-hat's step is 1.15-1.18 π on both beads**, above π: the SLM's phase calibration at 640 nm.  A step
  above π moves the zero along z (about −100 nm per 0.1 π) rather than filling it.
- **Top-hat and iris are centred on each other** within 0.03 pupil radii (0.08 mm at the back aperture, 20 µm at
  the SLM).  The top-hat's radius is 0.69 of the lit radius against the design's 0.71.
- **The iris away from the SLM** (`benchmarks/uipsf/real/tophat_iris_study.py`, an ideal objective): with the
  top-hat's radius retuned the zero stays at ~0.01 % to 800 mm; untuned it costs 0.2 % at 45 mm and 5 % at
  800 mm, and the tolerance is ±0.005 pupil radii for < 0.1 %.  The low-NA camera in the first image plane can
  tune the radius, with a bias of 0.2-0.5 % at the objective.
- **The aberrations** on a common disc (gauss's lit disc, NA 0.95; `confocal_aberrations.py`): the three SLM
  scans agree (astig 0 −4 nm, coma y +3 to +4, coma x +1 to +3, spherical +2.7, trefoils ~0); gauss differs
  (coma y +12, coma x −7, astig 45 +6, astig 0 0).  Coma y's difference is explained by a different spherical
  (+35 to +46 nm over the whole pupil) about the objective's axis seen by the off-centre lit disc -- a
  collimation or depth that differs between the bypass and the SLM path, or the days; not by where the beam
  enters (that would need 0.3-0.6 mm, against 0.04 mm between the fitted irises).  Astig 45 and half of coma x
  stay a path's own.
- **The APD acts as a disc of 3.6 µm in the sample** (90 µm at ×25), not its nominal 7.2: why is open (the APD
  out of focus behind the relay, a relay not quite ×0.3, a smaller sensitive area).
- **The overfilled Gaussian of 2026-12-03** (`..._gauss_open_004.tif`, pinhole 2 mm) did not fit: a field-wide
  glow up to ~1600 counts rose and fell with the bead's focus (z ≈ 0) and again at z ≈ +1.7 µm, with the file's
  `Confocal-PhotonRate` (100× over the stack) -- fluorescent layers scanned by the beam.  Cleaner scans: 488 off,
  a clean area, the 200 µm pinhole.

### After the polarisation alignment (2026-12-11)

The top-hat had its second ring brighter.  Not the polarisation (model and EOM 2 sweep agree); the aberrations
small (Strehl 0.95; spherical 11 nm, astigmatism 0° 14 nm); the fitted NA up from ~1.21 to 1.26, so the top-hat's
radius is now 0.65 of the lit disc instead of 0.71; the beam entering the pupil off axis (y −0.08 pupil radii,
the opposite sign to before).  Suspects: the iris's diameter, a clipping removed, the beam's position.  (Fitted
with the iris at 65 mm.)

## 5. Planned: a larger SLM aperture

An iris of ~1.7-2.5 mm at the same NA.  The relay at a fixed 1500 mm from the SLM to the scanner:

- recommended, a 500 + 1000 pair (f ≈ 334) and an f400: iris 1.84 mm, the lenses almost where they are;
- Edmund's 350 mm achromat (2″ only, as far as found) and an f400: an exact 4f, iris 1.93 mm;
- a 750 + 750 pair for each lens, 1:1: iris 2.2 mm.

What it costs: a less flat fill (expand the beam before the iris), and the vortex branch shares the relay, so its
iris scales too.  Astigmatism from a bent SLM grows with the square of the aperture: the top-hat's zero at NA
1.32 goes from 5.6×10⁻⁴ today to 5.5×10⁻² at twice the aperture.  A cylindrical lens of f ≈ 2.3 m corrects it at
any aperture, placed after the SLM (where its squeeze is harmless), not before.  First, a bypass Gaussian scan
says whether the astigmatism is the SLM's at all.

## 6. Open

- Why the APD acts as 3.6 µm; patx's NA 1.10 against the top-hats' 1.21; patx's x tilt, which no alignment in
  the model explains; the halo at the field's edge (the scan's distortion at the edge, or the shadow's detail); the
  2026-11-27 scans' detector (the 200 µm pinhole).
- The top-hat's brighter second ring after the alignment (§4).
- Needed from the lab for the optical path: the elements' positions along each path and their clear apertures,
  roughly to start; the motorised iris's diameter in the files.
