# uipsf roadmap: what is done, what is next, what could come

October 2026.  The short version of `docs/uipsf/plan.md`: the plan holds the reasoning, the decisions and the
milestones' detail, `docs/uipsf/architecture.md` what is built and measured, and
`docs/uipsf/report-2026-10.md` the study of what the learnt blur and pupil magnitude are.  Update this page
when a milestone lands or an item moves.

## Status at a glance

| milestone | what | state |
| --- | --- | --- |
| M0 | scaffold | done |
| M1 | forward model (vectorial, matrix DFT) | done: matches uiPSF v1 and the TU Delft model |
| M2 | likelihood and solver | done: synthetic beads to their CRLB without settings |
| M3 | data, camera, rejection, residual atlas | done |
| M4 | several channels | done: transform to 0.025 px of SMAPpy's and v1's |
| M7 | speed | done: Zenodo 1ch (84 beads, order 8) in 45 s on a Mac GPU, 2ch in 1.4 min |
| M6 | SMAPpy integration and release | mostly done: window, adapter, spline, acceptance tests; open below |
| M5 | in situ (blinking molecules) | designed (plan §9, M5); steps 1–6 done: the fit on cut regions, the twin test, linked blinks, simulated movies, detection and selection, the rounds and the coverslip edge, the window's *in situ* method |
| M8 | physics where the atlas asks for it | ongoing: measured, not yet modelled |
| M9 | molecules on the coverslip in a z stack | single channel and dual colour done (`molecule-stacks.md`): the window's *sample*, `CoverslipStackGeometry`, the rounds with a z check; 4Pi open |

## Done

- **In SMAPpy's repository** (plan §7.4): `src/uipsf/`, torch as the extra `smappy-smlm[uipsf]`; the v1
  bridge (TensorFlow, subprocess) is gone.
- **smappy reads, uipsf fits** (`smappy.calibrate.pupil`): stacks, camera from the database, photons,
  bead detection and pairing are SMAPpy's; uipsf takes a `Batch`.  Bead picking ignores faint specks and
  judges a pair by its light in both channels.
- **The *PSF calibration* window** (`Localize/PSF calibration`): a *method* switch, bead average or pupil
  model; *start from* a previous model; *save model*; the spline (or dual calibration) with the model
  inside it saved beside the stacks; fit quality by Spline 3D (2C for pairs) with z-against-frame curves that select
  a bead; *Install PyTorch* when torch is missing.  The headless path is `pupil.run_calibration`.
- **The window in two steps** (October 2026): the stacks shown on load (file and plane sliders); *Detect
  beads* rings them and estimates the learning time (`pupil.estimate_seconds`, one Gauss–Newton matrix
  timed); *Calibrate* with a progress bar and the time left; the fit quality and *Model vs data*
  (`calibrate.model_views`: the beads aligned onto the model by their fitted geometry, data, model and
  residual on one scale) after every run, for both methods; Zernikes named by short abbreviations.
- **How a bead fit starts** (October 2026, plan §10, 5): measured; a previous model starts stage 1, a
  pair's transform starts from the beads' Gaussian positions (`model/astig.py`).
- **M6 acceptance:** z slope 0.999 through the whole chain, photons 0.2 % from the bead average's; Spline
  3D and uipsf's own localisation 0.6 nm rms apart on Zenodo.
- **Studies** (report-2026-10.md): the model choices measured; σ and the magnitude on Zenodo and on the
  lab's M2 and M5; pixel sampling against integration; a comparison with Chromatix.

## To do, in order

1. **Decide the model choices** (measured in plan §10, 7): Zernike order 8, magnitude free only, no blur
   choice, bleaching of order 2 after the first fit, slice thinning 100 nm.  Then apply them to
   `BeadSettings` and the form.
2. **Microscope database** (plan §7.5): optics per microscope chosen by the file's metadata; the pixel
   size following the 3D lens (`camera_db` can map a tag already); read noise per readout mode; M2's
   iXon filed under M2; M5's pixel settled.  Needs the lab's metadata (`docs/uipsf/microscopes.md`).
   `docs/microscope-database.md`: built and wired in (`microscope_db`, the EMU importer, M2 and M5
   shipped, cameras named for themselves in the same file; the lens-tied pixel over the file's,
   *PSF calibration*'s optics on *auto*, a calibration's microscope state and the fit's warning);
   next, the found-settings line where files are opened, manual elements (the splitting dichroic),
   then the manager from the menu.
3. **Done: *Bead calibration* retired** (November 2026): the plugin, its window (`calibrate/qt_gui.py`) and
   its pages are gone; the bead average is *PSF calibration*'s, its method explained on the help page
   *Bead average*, and `smappy-calibrate` opens the PSF calibration window.
4. **Done: the 2ch stall** (architecture.md, "Why Zenodo 2ch stalled").  Not the indices: the start put
   50 of 88 dim channel-0 backgrounds at softplus' 10⁻³ floor, the saturation guard then shortened every
   parameter's step for three of them (α = 2·10⁻⁴) until the step test stopped stage 1, and `torch.polar`'s
   backward gave a wrong gradient wherever the pupil magnitude is negative.  Fixed in the start (a floor
   of one photon), the guard (only the saturating components are shortened) and the pupil; every start
   now reaches 2.98239 M, 52 000 nats below the old "best", cold in 66 s.  n_med 1.33 fits 31 000 nats
   better than 1.35.
5. **Drift per stack and file** in the bead model (plan §10, 7): a block per file.
6. **Explain the blur σ** (report: 40–83 nm on M2, 0–32 on M5, cause open): where a blur-free model misses
   (core, wings, rings); a one-sided transfer trail on EMCCDs; at M2, beads at several clock settings.
7. **Model the magnitude physically:** done for beads (November 2026): the minimal pupil, cos θ^γ, the
   supercritical ring from a height h and the aperture held at the NA (`model.MinimalPupil`), with the
   pixel's blur under a round σ, is the bead calibration's default (architecture, "The minimal model").
   **One PSF model** (November 2026, architecture "One PSF model"): one settings section
   (`PSFModelSettings`), one builder (`model.build`), one point-emitter view (`VectorPSF.for_emitters`) and
   one hand-over (`VectorPSF.describe`); in situ holds a bead model's γ and the phase above the order, and a
   round blur is the default there too.  4Pi learns the minimal pupil, one γ for both objectives (`docs/4pi.md` §23):
   as good as the symmetric Zernikes with an effective NA (0.976 of nominal), 9 700 nats behind at the nominal
   one; the NA is typed by default, *learn NA* (`MinimalPupil.learn_na`) an option, and why the aperture is
   that small is open: learning the sample's index (n_med) does not explain it, and on M5 the learnt NA ran to
   the grid's edge, so it is no fixed ratio.  **The sample's index learnt** (November 2026, architecture "The
   sample's index learnt", `docs/4pi.md` §24): ``optics.n_med`` in every model, *learn sample index* a diagnostic,
   off; the 4Pi buffer typed or index-matched on *auto*.  The 4Pi beads push n_med up to 1.427 (624 nats) and
   refuse water's by 22 000; M5's beads keep PBS's within 0.01.  Next: in situ's full minimal workflow; field
   dependence built through the builder; why M5's 40 nm beads learn a lower γ than its 100 nm beads.
   To revisit: γ is learnt per channel in a dual calibration and kept per colour -- if the channels' γ come
   out alike, one shared γ; in situ's blur round by default, *free* kept as an option until in situ is
   optimised.  The study scripts in `benchmarks/uipsf` were ported to the section and the builder (their pupil
   patches now replace `model.build.ZernikePupil`) but not run again.
8. **The z slope of 1.011** against the stage on Zenodo 1ch: model or stage.
9. **In situ (M5), designed** (plan §9, M5, with a review of v1's): inclusive detection at several widths
   on absolute significance; an elliptical Gaussian on every candidate for photons and a z proxy; overlaps
   by the spot's size, rejected or masked; blinks linked; per z bin a random draw from a brightness window
   a factor 3 wide below the pairs' tail; ~10 % held out; v2's fit with the focus depth under a loose
   prior and the coverslip's edge; rounds from the whole pool until stable; the sign explicit > data (twin
   test) > database.  Astigmatic and 2D first; the window's *source* switch.  **Step 1 done**
   (`InSituGeometry`, `workflows/insitu.py`, architecture.md): the fit on cut regions and the twin test.
   **Step 2 done:** linked blinks, 1.2–3× as many emitters placed 300–1000 nm from focus.  Next simulated
   movies, detection and selection, the rounds, the window.  **Step 3 done:** blinking movies imaged with
   the model (`uipsf/movie.py`), SMAPpy's blinking, a truth table; next detection and selection.  To
   revisit: the molecules' places from the simulation plugin's ground truth (`smappy.simulate.ground_truth`:
   structures, labelling, linkage, drift) and its camera, instead of the movie's uniform placement.
   **Step 4 done:** detection and selection (`smappy/calibrate/insitu.py`): from a simulated movie to a
   pupil within its CRLB.  Frames are fitted, summing a blink's frames an option.  **Step 5 done:** the rounds
   and the coverslip edge (`workflows/insitu_rounds.py`): a focus started 250 nm off back within a few nm
   with molecules on the coverslip, ~25 nm without.  **Step 6 done:** *in situ (blinking molecules)*, the PSF
   calibration window's third method (movies, the section *in situ*, the focus typed or from the data, its
   pages, the spline above focus or above the coverslip).  **Zenodo `1ch_smlm_tubulin` against v1:** every
   mode within 0.05 rad, 0.018 rad rms, in 4 min on Apple's GPU (v1: 39 min on the CPU); the blur σ twice
   v1's, open: measured to be in the in-focus spots, not aliasing, the sample index, our learning or the
   wings; next an NA scan (architecture.md, "Why in situ's blur σ is twice v1's").  Detection on dense
   real data: false detections on background still count as neighbours, and a faint patch splits into
   several detections that reject each other.  A neighbour now counts only with a fifth of the molecule's
   light: 9 % fewer overlap rejections on tubulin, a third more candidates, the pupil unchanged.  **M2 with the
   same day's beads** (architecture.md, "In situ on M2"), a mismatched pair: the movie was taken without the
   cylindrical lens (its metadata: 3DA out, the beads' in), its bright spots round (log₂(σx/σy) −0.08 to +0.13,
   beads −0.57 to +0.70); to be repeated on 260821's 3D movie and beads, both with the lens in.  As measured: the beads' whole magnitude held costs 1–2 nats per
   molecule, its symmetric part nothing, neither brings σ to the beads'; a free magnitude trades its
   astigmatism with the phase's; the focus is barely determined.  **Matched M2 pairs** (architecture.md, "In situ on matched M2
   pairs"): on clean astigmatic data in situ is robust (starts within ~0.5 nats per molecule, the focus
   settles) and beats the bead model by 2–7 nats per molecule; the beads' symmetric magnitude (stable across
   days and colours, what keeps z straight on beads) held in situ is the steadiest choice; phase order 6 by
   default, order 8 only where disjoint molecule sets agree (cross-validated); DNA-PAINT's free-imager haze
   breaks the flat background, a stricter shape test after round 1 steadies it.  **The region size**
   (architecture.md, "The region size, the blur and the background"): 15 px put January on a second, nearly
   equal solution with 0.3 rad more astigmatism and a round blur; 25 px (3 µm, now *auto*) with σ free finds the
   beads' astigmatism and an anisotropic blur from both starts; a large region needs care on high, uneven
   backgrounds (haze rejection or a planar background).  In the window since: the start's magnitude held
   (*hold*) and order 6 on *auto* (*Zernike order*, which includes secondary spherical, Noll 22); the twin test
   fair with held modes and heights below the coverslip not chosen (November 2026).  A sloped background
   (`background.Planar`) and a stricter shape test after round 1 only after a benchmark on real data: each adds
   freedom to an already noisy fit.  Later: summed blinks against frames; a sparse pile-up on the coverslip, where the
   edge is weak; speed (a round ~2 min).  Zenodo `1ch_smlm_tubulin`
   and simulations.  **On the minimal model** (November 2026, architecture.md, "In situ on the minimal model"):
   γ held from the microscope (`microscope_db.gamma_of`; a nominal 0.36 only as a warned last resort), no SAF
   damping, order 6 with the beads' modes above held.  σ stays round: at 25 px both M2 pairs land within
   0.03–0.05 rad of their beads' astigmatism from either start, round or free; free gains nothing on M2 or
   tubulin, and on an anisotropic simulated truth round costs 0.01 rad.  Depth, n_med and spherical: with the
   coverslip's edge the focus is found to 4–6 nm whether γ is held or learnt; a wrong index goes into σ, Noll 11
   and the z scale with γ held, partly into γ when it is learnt.  The twin test and the edge work on the minimal
   pupil; Spline 3D's *focus in situ* is stable to 12 nm from three starts.  Open: γ decides January's astigmatism
   (its beads' 0.08 gives theirs, the 0.36 its molecules learn gives 0.25 rad more and fits them better, the dual
   channel prefers its beads' γ by 2 nats per molecule) -- which γ M2's objective has; the dual channel's focus.
   **In situ against molecule stacks on M2** (12 November 2026, architecture.md, "In situ against molecule stacks
   on M2"): the stack and the beads agree, in situ in the nucleus puts 15–57 nm more into astigmatism, spherical
   and x coma, each model wins on its own held-out molecules; a sample tilt takes most of it.  **Follow-up**
   (15 November, "Follow-up (November 2026)" there): the difference depends on depth -- the stack's pupil fits
   better below ~400 nm, in situ's above, more the deeper; the stack's h (5 or 75 nm) is not part of it; M2
   holds a slide level to 0.04°, while the movie's few glass tiles slope 1.3–1.7° along y (the pupil's tilt is
   along x); no focus drift beyond ±20 nm over the last 50 000 frames, the first 18 000 undetermined.  The
   stage's direction is as the code reads it (16 November, "The stage's direction").  **The twin test's
   preference** (16 November, "What the twin test's preference is"): it does not survive a refit of the saved
   models.  At n 1.345 the twin loses (+539 to +1102 nats) even with 28-41 % of its heights below the glass; at
   n 1.33 it wins on the learnt units but not on unseen ones, and wins only deep in every model.  It is not a
   better pupil.  `twin_fit` needs the coverslip bound and the run's focus prior (proposed there).  Next: a
   focus per time block, a tilt held at the edge's, the index by depth, the twin test's bound.
10. **Release (M6):** the real benchmark against tuned v1 with no per-dataset settings, CUDA and Windows GPU
    runs, uipsf documentation, 2.0.

## Ideas: what could come

### Excitation PSFs (uiPSF review §C)

The pupil, Zernikes, Fresnel terms, bead kernel, Poisson likelihood, nuisance parameters and the
multi-channel machinery carry over; the forward model and the data's geometry change.

- **Built (November 2026, S2 of scanned-psfs.md):** the focused excitation field, `model/excitation.py` --
  reciprocity from the detection's fields, the input beam's fill, centre and polarisation, the masks of S1,
  power-normalised; checked against Leutenegger's library (whose E_z is n_m too small).  Next the scan (S3).
- **Built (November 2026, S3's start):** the scan of a beam over an emitter with an open detector,
  `model/scanned.py` -- the widefield PSF with the beam's spectrum mirrored, so the forward model, fitting and
  CRLBs are the bead pipeline's; what dyes, fluorescent beads and gold make of E_z; a bead's size in one plane.
  The single-plane study (scanned-psfs.md §7a): a known circular handedness breaks the twin, linear light keeps
  it, a 40 nm bead fills a vortex's zero beyond SimuFLUX's ε.  Next: real bead and gold scans (reading them,
  the scanner's geometry, dead time), then single molecules (S4).
- **Built (November 2026, C1):** the confocal scan, `model/confocal.py` -- the open-detector scan times the
  emission PSF at λ_em through a pinhole (diameter in Airy units, offset learnable), one optical path for both
  wavelengths, fitted by JVPs through the whole model.  For beam characterisation (scanned-psfs.md §9); next
  reading scans with typed settings (C2).
- **Built (December 2026, C2-C3 on the PhaseFLUX):** one bead scanned in 3-D, `workflows/scan_beads.py` -- the
  iris and its Fresnel shadow (`model/iris.py`), the SLM pattern, each parameter learnt or held, a Gaussian
  scan's beam held in the pattern scans' fits, a vortex retarder (a q-plate) in the beam -- and SMAPpy's
  *Scanned beam calibration* with its window.
  The report, a log line per fit and the model file (version 8, `export/scanned_model.py`, the input field for
  SimuFLUX) followed (December 2026).  Next (scanned-psfs.md §8a): the optical path in the microscope database,
  several scans in one fit.
- **Confocal and ISM:** the focused excitation field (reversed apodisation; the input beam's fill,
  decentration and polarisation; a known phase mask such as a vortex, a top-hat or the SLM pattern; an
  incoherent floor ε), times detection convolved with the pinhole.  For SPAD-array ISM and ISM-FLUX each
  detector element has its own pinhole offset: uipsf's multi-channel model with a shared excitation.
- **MINFLUX and STED beams from bead scans:** 20–40 nm beads scanned through focus give an (x, y, z)
  raster, the bead pipeline's own data.  New: scan pixels (no pixel integration, motion blur along the fast
  axis), scanner distortion, SPAD dead time.  The bead size matters far more: a 100 nm bead fills the
  donut's zero.  Gold beads in scattering are the alignment standard; with a pinhole they need a coherent
  model.
- **MINFLUX in situ:** the beam's Zernikes, ε, polarisation, fill and beam-steering calibration fitted
  jointly with the molecules from the photon counts at the targeted beam positions.  No published in-situ
  phase retrieval for MINFLUX or STED beams was found: the most novel item here.
- **What to design for:** fit raw counts (the zero carries the information); take a z-scan (Φ and −Φ(−k)
  look alike without it); top-hat donuts are very sensitive to depth and spherical aberration; saturation at
  the beam's crest.
- Related work in the lab: `MINFLUXexcitation`, `SimuFLUX` (Marin & Ries 2025, the ε model).

### Other modalities

- **4Pi:** from beads, done (October 2026): `model/fourpi.py`, `workflows/fourpi.py`, exported as SMAPpy's
  IAB calibration with the fringe period measured from the model (`docs/4pi.md` §8, its M5; architecture.md,
  "4Pi from beads").  The vectorial forward model is in (`kind="vector"`, the quarter-wave plates and the s
  and p channels, `docs/4pi.md` §17): it fits better at no more cost and is the window's default.  The
  Jacobian is linearised, 9-12× less per iteration (§19).  The learning's start reaches one optimum (§20):
  the misalignment free from an offset in the first stage, and in the window's vectorial model a
  rotationally symmetric pupil magnitude.  In situ from a movie's own molecules (`workflows/fourpi_insitu.py`,
  `docs/4pi.md` §27, 2026-11-24): works on simulations; on `4pi_smlm_nup96` it fits held-out molecules better
  than the bead model but measures the pores no better; in the PSF window as the in-situ sample's 4Pi
  mode, beside the beads, with a held-out comparison against the bead model.  Next: D9's sample
  geometry, and the tubulin data with few beads (§25).
- **Lattice light-sheet:** a voxel model as the baseline (Zenodo `1ch_LLS_bead`).
- **Polarisation:** a Jones pupil (2 × 2) for birefringence and a dichroic's s/p transmission.

### Phase masks in the pupil (engineered PSFs, donuts)

Masks with phase jumps cannot be written as Zernikes, so they are a pupil component of their own: the pupil
phase is the mask's, placed on the pupil by a few fitted parameters, plus the Zernikes learnt on top of it as
the system's aberrations (noted October 2026).  **Built in part (November 2026, `model/mask.py`, architecture.md
"Phase masks in the pupil"):** analytic vortex, top-hat, half-moon, double helix and Zernike designs, their
placement held and freed by name, fitted on real double-helix beads; paused there, out of the GUI, until better data and real plate designs (scanned-psfs.md, §9).  The same component serves detection (engineered PSFs for 3D)
and excitation (the donuts of MINFLUX and STED, above).

- **Shipped, pre-calculated:** the double helix, the 2D vortex (e^{iφ}, charge 1) and the 3D top-hat vortex
  (a π step at a radius r_th); the tetrapod and saddle point are smooth enough for Zernikes but come as masks
  too, since they need high orders.
- **The user's own:** a phase image (PNG, TIFF or NumPy, with its scale relative to the pupil) or a formula
  Φ(ρ, φ), stored with the model file and with the microscope's entry in the database, so every calibration
  of that microscope starts from it.
- **Fitted parameters:**
  - its centre (x, y) on the pupil: the mask's misalignment;
  - its rotation, which turns a double helix;
  - a phase factor α (Φ → αΦ): a mask made for another wavelength does not delay by exactly π;
  - a scale: the mask's size against the pupil's.  Not for the vortex, which looks the same at any size.  For
    the others it can be calibrated carefully, so it is fixed by default and freed as a diagnostic: a fitted
    scale far from the calibrated one says the relay or the mask is not what it should be;
  - for the top-hat, its step radius r_th.
- **To work out:**
  - *Gradients through a jump.* The derivative of a step with respect to its position is a line, not a
    number on a grid: the mask's edges are drawn anti-aliased (each pupil sample takes the area-weighted
    mean of exp(iΦ)), so centre, scale and rotation get finite derivatives.  The pupil grid may need more
    than 64 samples to place an edge to a fraction of the aperture.
  - *Phase wraps.* Written as a transmission exp(iαΦ), a vortex is smooth except at its centre; with α ≠ 1
    its 2π wrap line becomes a real step, which is what an SLM's wrap does.
  - *What trades with what.* A decentred mask looks like coma, a scale error like defocus and spherical
    aberration, α like a share of the light left in the zero.  **Separate them by taking two calibrations:**
    one with the mask out, which gives the microscope's own aberrations, then one with the mask in, started
    from the first with its Zernikes held fixed, fitting only the mask's parameters (centre, rotation, α,
    and the scale as a diagnostic).  The window's *start from* gets a *keep its aberrations* tick for this.
    Without a mask-free calibration: fit the mask's parameters with the low Zernikes first, then free the
    rest (the two-stage fit of beads, generalised); the covariance shows what is left entangled.
  - *A mask off the pupil plane* (a relay not quite conjugate) is a propagation, not a phase: out of scope
    until data ask for it.
  - *SMAPpy:* the double helix's large, rotating spot needs a wider bead box and spline; the window's
    *model* section gets a *phase mask* choice, from the microscope database once it exists.

### Data and scope

- **In situ with several channels**: done on simulated movies (November 2026, architecture.md "In situ on a
  split chip"; Spline 3D 2C's *in situ*); next on real data (Zenodo `2ch_smlm_nup96_WGA`, M2's two colours),
  then field dependent (`1ch_FD_smlm_nup96`).
- **In situ, after M5:** an initial pupil model as the first fit, for PSFs a Gaussian cannot sort by z
  (double helix, tetrapod: Zenodo `1ch_smlm_TP`); the number of emitters per bin from the CRLB; selection
  stratified in the field too; splines at other depths; stage tilt (`FocalSurface`).
- **Field dependence:** `NodalPolynomial` (the NAT term table, Droste et al. 2025), a B-spline residual, the
  axis centre and the focal surface; Zenodo `1ch_FD_bead`.  The study and the choice of representation and fitter:
  `docs/uipsf/field-dependence.md`.  **Done in part (November 2026):** beads, one channel: astigmatism and
  coma as polynomials of the chip position (`FieldPolynomial`), its report, node splines over the chip
  blended per spot in Spline 3D (`docs/uipsf/architecture.md`, "Field dependence"); molecules on the
  coverslip in z sweeps, with the focal surface's curvature; two channels, a field each, blended per
  channel in Spline 3D 2C; in situ, the molecules drawn evenly over the field (study §13).  Next: the gridded
  residual, the focal surface for large bead fields.  (uiPSF v1's map export to FD-DeepLoc is
  misregistered by n/(n−1), review §E.)

### Physics (M8 and this session's studies)

- Depth-integrated bead; the polystyrene bead's own index near the coverslip.
- Full Gibson–Lanni with a coverslip offset.  **Done in part (October 2026):** the layered model with a
  tilted coverslip (`optics/layers.py`, architecture.md, "The layered model"): immersion, coverslip of its own
  index and thickness, sample, the interfaces tilted by a learnt `geometry.tilt`.  A tilt is coma, not
  astigmatism: it does not explain M2's in situ astigmatism.  In SMAPpy too (October 2026,
  `docs/uipsf/microscopes.md`, "The coverslip"): `n_coverslip` and `coverslip_design_um` per objective in the
  microscope database, the thickness a setting of the calibration, *learn coverslip tilt* a model choice of
  the PSF calibration window, in situ and (through another glass) for beads.  Next: the coverslip over the
  field (`FocalSurface`).
- Polychromatic emission (5–11 nm of σ measured).
- Single molecules on the coverslip as the objective's calibration (November 2026,
  `benchmarks/uipsf/real/m5_molecules.py`): the physics alone describes their supercritical light, and beads
  of the same day take their γ with an effective height of 70 nm (`m5_transfer.py`), but not their phase
  (Z5, Z8, Z11, Z22 differ by 4–10 nm; not the field).  To try: stricter shape and z filters after round 1,
  a third round if needed, then the transfer again; and the dyes' emission (photoselection by polarised
  excitation, flat-lying dipoles) as the reason the phases differ.
- The aperture edge done properly: anti-aliased, or a fitted soft cut-off.
- Saturation I/(1 + I/I_sat); a per-slice background; exact EMCCD noise.
- A one-sided charge-transfer kernel for EMCCDs.

### SMAPpy uses of a model

- Fitting with the pupil model directly, or per-tile splines chosen by field position (plan §7.3), for field
  dependence and in situ.
- sCMOS per-pixel noise maps, in uipsf's likelihood and SMAPpy's fitter.
- A microscope's history: each calibration's model kept in the microscope database, the Zernikes drawn
  against earlier ones, for diagnosis over time.

### Infrastructure

- A standalone uipsf: a `smappy-core` package without PySide6.

### Considered and set aside

- FD-DeepLoc export (dropped).
- Learning without Zernikes: the real-space voxel PSF and the pixel ("image") pupil (to revisit).
