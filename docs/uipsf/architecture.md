# Architecture, as built

What exists in the code now, module by module, with the APIs as they are. The plan (`docs/uipsf/plan.md`) says where
this is going; this file says where it is. Update it with every milestone.

## Milestone M1: the forward model

```
src/uipsf/
├── device.py         default_device(), resolve(device, dtype), complex_dtype(), to_cpu64()
├── params.py         ParamSpec, Params; transforms Identity, Softplus, Exp, Bounded; prior Gaussian
├── optics/           no parameters, no fitting
│   ├── system.py     Optics(NA, wavelength_nm, n_imm, n_med, pixel_size_nm=(x, y), n_cov=None)
│   │                 choose_pupil_size(optics, z_max_nm, max_phase_step=π/2)
│   ├── grid.py       PupilGrid.build(optics, size, device, dtype): k-space, aperture, k_z, Fresnel, apodisation
│   ├── zernike.py    noll_to_nm, nm_to_noll, zernike_modes(n_max, exclude), zernike_basis(grid, modes, high_na)
│   ├── vectorial.py  dipole_fields(grid, analyser=None) -> [6|3, P, P]; scalar_field(grid) -> [1, P, P]
│   ├── mdft.py       MatrixDFT(grid, (Y, X), spacing_nm)(field, x0, y0) -> [..., Y, X]
│   └── kernels.py    gaussian_otf, sphere_otf, bin_pixels
└── model/
    ├── pupil.py      ZernikePupil(grid, n_max, …)(p) -> (magnitude, phase); PixelPupil
    └── psf.py        VectorPSF(grid, pupil, roi, upsample, kind, analyser, bead_radius_nm)
                      (p, xyz [E, K, 3], depth_nm=None, z_step_nm=None) -> [E, K, Y, X]
```

### How a PSF is computed

```python
optics = uipsf.Optics(NA=1.43, wavelength_nm=680, n_imm=1.516, n_med=1.335, pixel_size_nm=(127, 116))
grid = uipsf.PupilGrid.build(optics, size=64)                 # default device, float32
pupil = uipsf.ZernikePupil(grid, n_max=6)                     # phase: Noll 5–28, magnitude: Noll 2–28
psf = uipsf.VectorPSF(grid, pupil, roi=(21, 21), bead_radius_nm=20)
p = uipsf.Params(psf.specs()).physical()                      # {"pupil.phase", "pupil.magnitude", "psf.sigma"}
I = psf(p, xyz, z_step_nm=50)                                 # expected photons per pixel per photon
```

1. `pupil_field(p)`: magnitude × exp(i·phase), with the magnitude rescaled to the reference energy.
2. `intensity(p, xyz)`:
   - multiply by the defocus wave `exp(2πi k_z,imm z)` (and `exp(2πi k_z,med d)` for depth);
   - multiply by the six dipole fields;
   - take the matrix DFT, which also places the emitter laterally;
   - sum `|E|²` over the fields.
   Shape `[E, K, F, P, P]` before the DFT.
3. `__call__`: Gaussian blur in 2-D, or blur × bead kernel in 3-D along a padded stack; then sum the upsampled samples of each pixel.

Pupil coefficients with a leading emitter axis give one pupil per emitter. That is the slot field dependence will use.

### Contracts the tests hold

- Emitter independence: a tangent on one emitter's parameters changes no other emitter's pixels (`test_psf.py`). The solver's block structure (M2) relies on it.
- Exact gradients for every parameter, including xyz, depth and σ, in float64 (`gradcheck`).
- v1 and vecfit agreement (`test_oracles.py`); conventions in `docs/uipsf/conventions.md`.

### Parameters

- `ParamSpec(name, shape, scope="shared"|"emitter", init, transform, prior, fixed)`.
- `Params(specs, n_emitters)` keeps unconstrained values:
  - `physical()` gives what components see;
  - `shared_vector()` and `emitter_matrix()` pack the free ones for the solver;
  - `replace(shared=, emitter=)` unpacks them;
  - `fix()` and `free()` change which parameters are free;
  - `prior_penalty()` adds the Gaussian priors.
- Components declare specs. In M1 that is `pupil.phase`, `pupil.magnitude` and `psf.sigma`; emitters, photons and background come with the forward model of M2.

### Measured (benchmarks/uipsf/speed.py, float32, torch 2.14)

| Beads × 41 slices | Mac GPU (MPS) | Mac CPU, 8 threads | Linux CPU, 4 cores (cloud) |
|---|---|---|---|
| 6 | 0.015 s | 0.052 s | 0.090 s |
| 20 | 0.044 s | 0.160 s | 0.31 s |
| 40 | 0.091 s | 0.31 s | 0.70 s |

- On the Mac the GPU is 3.5× faster than its own CPU, more than the review's 2.5× for its prototype on the M1 Pro.
- For comparison, the review measured 0.73 s for 6 beads with v1 (TF, eager, 4 CPU cores).
- No CUDA numbers yet.
- The gpu tier (`tests/uipsf_tests/test_gpu.py --gpu`) passes on an Apple-silicon Mac (MPS): the same PSF and gradient as on the CPU. It first found one float64 tensor built on the device, which MPS refuses; the bead kernel is now built on the CPU. Not yet run on CUDA.

## Milestone M2: likelihood and solver

```
src/uipsf/
├── data/dataset.py   Batch(data [E, C, K, Y, X] photons, z_nm [K] | [E, K], s, mask); subset(), to()
│                     Batch.z_from_objective(objective_nm): SMAPpy's z sign, written once
├── model/
│   ├── geometry.py   BeadStackGeometry(drift=False, z_scale=False): xyz[e, k] = xyz_e + (δx_k, δy_k, s·z_k + δz_k)
│   ├── intensity.py  Bleaching(order=1) (default), PerSliceFactor(order, prior_sigma),
│   │                 PerFrameFactor(order, prior_sigma) (a factor per frame of each stack, `Batch.frame`), PerObservation()
│   ├── background.py Constant() (default), Planar(pixel_size_nm)
│   ├── start.py      rough_start(batch, pixel_size_nm): position, photons, background from the data
│   └── forward.py    ForwardModel(psf, geometry, intensity, background)
│                     .specs(batch, start=None) -> [ParamSpec];  (p, batch) -> μ [E, 1, K, Y, X]
├── noise.py          ShiftedPoisson(excess=1), Poisson(), EMCCD(); Camera(conversion, offset, em_gain, read_noise_e)
│                     .deviance(μ, d, s, mask), .derivatives(μ, d, s, mask) -> (∂(½D)/∂μ, Fisher weight)
├── solve/
│   ├── problem.py    Problem(model, noise, batch, chunk_size=None, tangents=None, device=None)
│   │                 .objective(params), .normal_equations(params) -> Normal, .deviance(params), .expected(params)
│   ├── lm.py         LevenbergMarquardt(max_iter=100, tol=1e-3, xtol=1e-3, damping=1e-3).solve(problem, params,
│   │                 progress, cancel) -> FitResult;  schur_solve(normal, λ, D_s, D_e)
│   └── result.py     FitResult: params, history, stop_reason, converged, objective, covariance_shared,
│                     std (CRLB per parameter, physical), condition, remaining, clamped
├── workflows/beads.py fit_beads(model, batch, noise=None, start=None, first_order=4, …) -> FitResult
└── simulate.py       template(E, z_nm, roi), parameters(model, batch, values), simulate(model, params, batch, seed)
```

### How a bead fit runs

```python
model = uipsf.ForwardModel(uipsf.VectorPSF(grid, uipsf.ZernikePupil(grid, n_max=6), (21, 21), upsample=2,
                                           sigma_nm=(30, 30)))
batch = uipsf.Batch(data=photons[:, None], z_nm=uipsf.Batch.z_from_objective(objective_nm))
result = uipsf.workflows.fit_beads(model, batch)          # Poisson; the start comes from the data
result.params.physical()["pupil.phase"], result.std["pupil.phase"]
```

1. `ForwardModel.specs(batch)` collects every component's `ParamSpec`s, emitter ones started by
   `rough_start`.  Defaults: `emitter.xyz`, `emitter.photons` (softplus), `emitter.bleaching`,
   `emitter.background` (softplus) per bead; `pupil.phase`, `pupil.magnitude`, `psf.sigma` shared;
   `geometry.drift` and `geometry.z_scale` declared but fixed.
2. `Problem.normal_equations` takes each chunk of emitters, computes μ, one JVP per emitter parameter
   (a unit tangent on that parameter of every emitter at once) and one per shared parameter (vmapped),
   and adds JᵀWJ and Jᵀg per emitter in float64 on the CPU.  Priors add their exact least-squares terms.
   A parameter the model sees only squared (`Transform.squared`: the blur σ, `Magnitude`) also gets the
   curvature Gauss–Newton drops, max(g_i / u_i, 0): without it σ → 0 had no curvature and was stepped
   by ∝ 1/σ (`_squared_curvature`, docs/4pi.md §21).
3. `LevenbergMarquardt` solves (H + λD)δ = −g by the Schur complement of the emitter blocks,
   Jacobi-scaled, with D Moré's running maximum of diag(H); accepts only decreases; adapts λ by the gain
   ratio; stops on decrease, step, gradient, no decrease, max_iter or cancel.  At the end the block
   inverse gives the CRLBs.
4. `fit_beads` runs it twice: Zernikes up to n = 4, then all of them, starting from the first stage.

### Contracts the tests hold

- The deviance is 0 at μ = d, its gradient is that of ½D, its weight the Fisher information (exact sum
  over Poisson counts), its mean ≈ 1 on Poisson data (`test_noise.py`).
- LM solves linear least squares in one undamped step; the Schur solve equals the dense one; priors add
  exactly (`test_solve.py`).
- Rescaling parameters by 10⁻³–10³ leaves every iterate unchanged to 10⁻⁸ (float64); chunk sizes 1–5
  change no sum beyond 10⁻¹¹ and no float32 fit beyond 1 % of a standard error.
- The CRLB matches the spread of 200 simulated localisations within 10 %; a matched fit's deviance is
  1 per degree of freedom.
- Emitter independence through the whole forward model (`test_forward.py`).
- The review's bright, dim and very dim beads are learned to their CRLB without settings
  (`test_benchmark.py`, slow).

### Measured

The review's beads (`benchmarks/uipsf/synthetic/beads.py`; 6 beads + 2 held out, 41 slices, 21 × 21 px, bin 2,
n_max 6; Linux CPU, 4 cores, float32), default settings, one run each:

| Scenario | Iterations | Time | Phase RMS error (CRLB) | z spread (CRLB) | Deviance (held out) |
|---|---|---|---|---|---|
| bright | 13 | 71 s | 0.0008 rad (0.0008) | 0.8 nm (0.7) | 1.004 (1.011) |
| dim | 30 | 80 s | 0.0085 rad (0.0084) | 3.8 nm (5.2) | 1.002 (1.010) |
| very dim | 25 | 122 s | 0.021 rad (0.024) | 15 nm (15) | 1.003 (1.013) |

- For comparison, v1 on the dim beads: 0.059 rad and 61 nm by default, 0.0146 rad and 5.3 nm with the
  best hand-set weights (review, 8 beads, 200 iterations, ~170 s).
- Rewriting photons, background and the pupil in other units (×0.1 … ×10) gives the same dim fit to
  < 0.05 standard errors.
- One iteration of the 6-bead problem costs ~8 s on 4 CPU cores: 59 JVPs at ~0.12 s each, two to three
  forwards' worth.  Each JVP propagates only its own block; a zero tangent on the other block cost as
  much as a real one.  Speed is M7.
- Without the two stages, the dim fit stopped in a local minimum 50 nats up (`workflows/beads.py`).


### First look at real data: Zenodo `1ch_40nm_bead`

The ROIs v1 fitted (`rois/psf_data`, 19 beads × 39 slices × 25 × 25), with v1's optics and n_max 8, fitted
by `fit_beads` (`benchmarks/uipsf/real/zenodo_1ch_beads.py`; rows in `benchmarks/uipsf/results/zenodo_1ch_beads.jsonl`):

| Photons | Iterations | Time (4 CPU cores) | Mean deviance, v2 / v1 | Blur σ, v2 / v1 (nm) |
|---|---|---|---|---|
| bleaching (default) | 23 | 9 min | 0.303 / 0.281 | (75.1, 66.3) / (74.8, 66.6) |
| per observation (v1's) | 23 | 13 min | 0.2813 / 0.2813 | (75.2, 66.3) / (74.8, 66.6) |

- **Zernikes:** with v1's photon model, 40 of 41 phase modes agree with v1 within 2 CRLB (median 0.2).
  The exception is spherical, Noll 11 (v2 −0.001, v1 −0.012 rad): v1 also fits defocus, Z4 = −0.10 rad,
  which v2 leaves out, and Z11 trades against it.  The magnitude agrees to ~0.002.
- **Photons per slice matter here:** bleaching leaves 0.022 more deviance per pixel than a free count per
  slice, so these beads' brightness varies from slice to slice beyond a smooth curve.  Which option, and
  whether a shared `PerSliceFactor` suffices, is for the residual atlas (M3).
- **v1's camera conversion is wrong.** In v1's photons ((ADU − 400)·0.22) the residual variance is only
  0.13–0.36 of the model, hence the mean deviance of 0.28 for both programs.  SMAPpy's camera database
  identifies the camera from the stacks' tags as the Evolve 512 (normal port): 4.7 e⁻/ADU, offset 398.6.
  v1's 0.22 is about 1/4.7, so its photons are ~21× too few, and its likelihood weights and CRLBs are off
  by that factor; the fitted shape is not (a common count scale does not move the maximum-likelihood
  point).  In the right units the variance of the spots' pixels is still 3–5× Poisson, model mismatch or extra noise
  for the residual atlas (M3) to show.  M3 reruns this in SMAPpy's photons (plan §5.7).

## Milestone M3: data, camera, rejection, diagnostics

*Since October 2026 (plan §7.5) the reader, the finder, the pairing and `noise.Camera` below are gone: smappy
reads, converts, finds and pairs (`smappy.calibrate.pupil`, `tests/uipsf_tests/test_bead_rois.py`), and uipsf
takes the `Batch`.  What follows records them as they were built; the measurements stand.*

```
src/uipsf/data/
├── io.py        read_stack(path, camera: noise.Camera, dz_nm=None, mirror=None) -> BeadStack (Micro-Manager TIFF)
│                BeadStack(photons, z_objective_nm, read_noise_var, chip_origin, saturated, source, camera)
│                BeadStack.from_adu(adu, z, Camera): photons and saturation; .mirrored(axis)
├── rois.py      find_beads(stacks, roi_size, detection_sigma_px=2, detection_threshold_sigma=6,
│                min_distance_px=25, padding=5) -> Beads: SMAPpy's detect_beads convention
│                extract_rois(stacks, beads, roi_size, slices=slice(1, None)) -> Batch: the first slice dropped
└── dataset.py   Batch gains field_xy [E, 2] (chip pixels) and stack_id [E]
src/uipsf/diagnostics/camera.py  noise_transfer(data, mu) -> NoiseTransfer(slope, intercept, …): camera check
```

- **Camera:** given by the caller (`noise.Camera`); inside SMAPpy its camera database supplies it.
  `test_camera.py` holds the conversion and read noise to SMAPpy's `CameraMetadata` on the same ADU
  (skips without SMAPpy).  An earlier version read SMAPpy's camera database format itself; it was
  dropped for simplicity (plan §5.7).
- **Bead finding:** SMAPpy's convention; `test_rois.py` checks it against SMAPpy's `detect_beads`.
- **Zenodo `1ch_40nm_bead`:** SMAPpy's database gives 4.7 e⁻/ADU and offset 398.6 for its Evolve 512;
  v1's ROIs are exactly transpose((ADU − 389)·0.22) (docs/uipsf/data.md).  The finder of the time kept 72
  isolated beads in the 31 stacks (the runs below used it); v1 kept 19 of its 20.  The photon-model test is closed too: with the right option
  (`PerSliceFactor` for a laser, `PerObservation` for speckle) the pupil comes back within 4 CRLB and the
  atlas is quiet; with the default the error is larger (`test_atlas.py`).
- **The same 19 beads from the raw stacks**, camera frame, SMAPpy's photons, defaults otherwise
  (`zenodo_1ch_beads.py --source raw`; rows in `benchmarks/uipsf/results/zenodo_1ch_beads.jsonl`):

  | Pixels x × y (nm) | Read noise | Mean deviance | Iterations / time | Blur σ (nm) |
  |---|---|---|---|---|
  | 127 × 116 | 1 e⁻ (SMAPpy's default) | 12.71 | 41 / 15 min | (86.9, 55.2) |
  | 116 × 127 | 1 e⁻ | 12.65 | 47 / 11 min | (66.4, 75.1) |
  | 116 × 127 | 21 e⁻ | **1.390** | 42 / 13 min | (65.9, 74.1) |
  | 127 × 116 | 21 e⁻ | 1.416 | 36 / 13 min | (85.8, 54.0) |

  - **Read noise is what was wrong.** The residuals' variance at zero signal is 20 ADU² (4.5 ADU, ≈ 21 e⁻
    at 4.7 e⁻/ADU), the normal-port read noise of this EMCCD; SMAPpy's default of 1 e⁻ is an sCMOS value
    and its camera database carries none.  With 21 e⁻ the deviance falls from 12.7 to 1.39.
    `diagnostics.noise_transfer` makes this check after every fit.
  - **The pixels are 116 nm in x and 127 nm in y** in the camera's frame: v1's 127 × 116 through its
    transpose.  The deviance prefers it by 0.026 per pixel, ~6000 nats over the 19 beads, and the blur
    then matches v1's.
  - **Zernikes are v1's, transposed:** Noll 6 changes sign (−0.558, v1 +0.558), x and y coma swap
    (0.035 / −0.099, v1 −0.099 / 0.036).
  - The remaining excess, 0.39 per pixel, is for the residual atlas; photons per slice are the first
    suspect (with v1's ROIs, a free count per slice removed 0.022 of 0.30).

### Bead rejection and the bead table

```
src/uipsf/workflows/
├── beads.py      learn_beads(model, batch, noise=None, decisions=None, warm_start=None, rejection=None,
│                 heldout=0.2, first_order=4, …) -> Calibration(model, result, beads, scores, heldout, first)
│                 first_stage(…): stage 1 alone; fit_beads: both stages, every bead
├── scoring.py    score_beads(model, shared, batch, noise) -> BeadScores(deviance, z_bias_nm, photons,
│                 xy_offset_px, masked, fit); localise(…), slice_z(…)
└── rejection.py  RejectionSettings(k=3, floors, max_xy_offset_px=3, max_masked=0.01, min_beads=5)
                  decide(scores, settings, heldout, decisions) -> BeadTable(rows, thresholds); held_out(…)
```

1. Stage 1 on every bead not held out or excluded by hand (skipped after a warm start).
2. Every bead localised on that pupil, shared parameters fixed, and scored: deviance per pixel, z bias
   (each slice localised alone against the stack fit, the median over beads removed: v1's `msez` in nm),
   photons against the median, offset from the ROI centre, masked fraction.
3. `decide`: median + 3·1.4826·MAD per relative score, with floors (deviance 5 % of the median, z bias
   5 nm, photons a factor 1.5) so a tight set is not thinned by its noise; absolute limits for the
   offset and the masked fraction.  Manual decisions win.
4. Stage 2 on the used beads, from stage 1 and their localisations.
5. Every bead scored again on the final pupil (`BeadRow.final`), so the table shows whether leaving a
   bead out was right.

**For the GUI:** `Calibration.beads.as_dicts()` is one row per bead (state, reason, manual decision, every
score and its final value); `learn_beads(..., decisions={bead: "include" | "exclude"}, warm_start=cal)`
is the window's *Calibrate* pressed again with only the marks changed.  The window applies no rule of its own.

Tested (`test_rejection.py`): each planted outlier (a double bead, a 300 nm jump in z, 3× the photons,
3 % saturated pixels) is rejected for its own reason and the fit then reaches its CRLB; 20 matched beads
lose at most one; a warm run with manual decisions equals a cold fit of the same beads.

**On Zenodo `1ch_40nm_bead`** (v1's 20 candidates, camera frame, 21 e⁻, 116 × 127 nm, nothing held out;
`benchmarks/uipsf/real/zenodo_1ch_rejection.py`, 18 min, rows in `benchmarks/uipsf/results/zenodo_1ch_rejection.jsonl`):
- v2 rejects one bead, in Pos10 (stage-1 deviance 2.96 > 2.53).  On the final pupil it is still the worst
  of the 20 (2.18; the others 1.14–1.66).  v1 kept it.
- v1's one rejection, in Pos13 at (178, 32), looks ordinary to v2: final deviance 1.23, z bias 9.6 nm,
  photons within the spread.  v1's reason is not recorded; its photon ratio or a non-positive photon count
  in one slice (`Fitter.relearn`) are the candidates.
- Stage-1 deviances (1.2–3.0) are higher than the final ones (1.1–1.7): stage 1 has modes up to n = 4
  only.  The thresholds are relative, so this shifts them, not the decisions.

### Residual atlas, likelihood-ratio probes, held-out report

```
src/uipsf/diagnostics/
├── atlas.py     residual_atlas(model, params, batch, noise) -> Atlas(mean_deviance, groups, checks, findings)
├── probes.py    probe_terms(model, params, batch, noise, p=1e-6) -> [Probe]; select_terms(…) -> (model, params, added)
└── heldout.py   heldout_report(model, shared, batch, noise) -> HeldOutReport (z-bias curve, CRLB vs spread)
```

- **Atlas:** deviance and signed residuals grouped by slice, |z|, radius, bead and field, each with a
  heterogeneity chi²/dof; and three specific checks, each ≈ 1 on matched data: photons per slice shared
  by all beads (a laser; measured against the per-observation scatter so speckle does not raise it),
  photons per bead and slice (speckle), a plane in the signed residuals (a background ramp).  Thresholds:
  4 null standard errors for the specific checks, 8 for the generic groups (their pixels share fitted
  parameters; matched fits reached 3.8 where 4 would allow 3.3).
- **Probes:** some physics leaves no pattern at all.  A 5 % piezo scale over ±1 µm left the deviance at
  matched level and no group flagged, yet freeing the z scale recovered 1.052 ± 0.002 and gained 355 nats
  (matched: 0.5).  Each optional term (z scale, planar background, per-slice photons) is refitted from the
  fit and flagged when its gain exceeds the χ² quantile at p = 10⁻⁶; `select_terms` adds the largest and
  probes again, since a wrong term can borrow a little of a missing one (a ramp lent the z scale 44 nats,
  its own probe 6876).
- **Held out:** the held-out beads localised stack by stack and slice by slice on the learned pupil: the
  z-bias curve per slice, lateral bias, spread over beads against the CRLB, held-out deviance.
  `learn_beads` attaches the atlas and this report to every `Calibration`.

Tested (`test_atlas.py`, slow): a background ramp, a fluctuating laser and speckle are each named by their
own check and no other specific one; forward selection adds the z scale (recovering 1.05), the planar
background and the per-slice factor first for their own mismatch; 16 matched beads raise no flag, select
no term, and their 4 held-out beads have deviance ≈ 1, no z bias beyond the noise and spread ≈ CRLB.
Not yet covered: polychromatic emission, which needs a model the code does not have (M8).

### The whole pipeline on Zenodo `1ch_40nm_bead` (first run)

`benchmarks/uipsf/real/zenodo_1ch_full.py`: raw stacks, SMAPpy's camera with 21 e⁻, 116 × 127 nm pixels, all 41
slices, 72 beads found, `learn_beads` defaults (n_max 8, 20 % held out), 4 CPU cores:
- **Beads:** 46 used, 14 held out, 12 rejected.  Nine of the rejected are 12–60× dimmer than the median
  bead with a deviance ≈ 1 (faint spots the finder took); two fit badly (deviance 4–5).
- **Time:** stage 1 in 29 min (53 iterations), scoring, stage 2 in 8 iterations; 90 min in all.
- **Held out** (re-judged from the saved fit with the current rules, `zenodo_1ch_resume.py`): two held-out
  "beads" fail them (one with no photons, one faint) and are dropped; the 12 left give a z bias of
  3.9 nm RMS over the central slices (the curve within ±7 nm), lateral 1.5 nm, and a spread over beads
  2.5× the CRLB: on these beads the CRLB is optimistic by that factor, as the deviance of 1.47 implies.
- **Atlas:** mean deviance 1.48; the largest excess is in the spot's shape (radius chi² 4155, |z| 1054,
  slice 608) and over the field (345), then the photons per observation (93) and a background ramp
  (28); a shared per-slice photon pattern is marginal (2.5 against 1.9).
- **Probes** (16 of the used beads, refits capped at 8 iterations, so the gains are lower bounds; the
  full run's own probes were lost to a container restart):

  | Term | Gain (nats) | Threshold | Fitted |
  |---|---|---|---|
  | per-slice photons | 10 410 | 50 | 0.96–1.22 |
  | z scale | 2 193 | 12 | 0.968 |
  | planar background | 1 594 | 43 | slopes ≤ 0.002 photons/px/nm |

  The per-slice factors are not a laser: **the first slice is 22 % brighter** (an artefact of the first
  frame; v1's settings drop the first and last slice for this reason), and the rest follow a smooth
  U of ±4 % over z, shared by all beads, with ~1 % scatter.  Together with a 3 % z scale, the model's z
  dependence is off: the stage, or the depth and index part of the optics.  Field dependence (the
  field chi² of 345) is the other large term, and arrives later as a whole.
- **Defaults changed from this** (decided October 2026): `extract_rois` drops the first slice of every
  stack.  The z scale stays fixed until its cause is understood (plan, "To investigate").

### Bead finders compared (`compare_finders.py`, removed with uipsf's finder)

Since this comparison uipsf's finder follows SMAPpy's convention, and on these stacks both find the same
84 beads.  What the first finder did differently, on the 31 Zenodo `1ch_40nm_bead` stacks, ROI 25 px:
- uipsf's `find_beads` keeps 72; SMAPpy's `detect_beads` finds 84 and keeps 54 after its brightness range
  of 6; 67 are common.  Of v1's 20 beads uipsf keeps all 20; SMAPpy detects 19 and accepts 16.
- SMAPpy alone (17): all below uipsf's threshold (10 robust σ of the background-free projection;
  SMAPpy's is 6 σ after a 2-px smooth): faint spots.
- uipsf alone (5): 4 have another spot within 25 px, which SMAPpy drops in pairs whatever the
  neighbour's brightness (uipsf drops a bead only for a neighbour at least 10 % as bright); 1 lies within
  SMAPpy's 5-px padding of the edge.
- Of the beads SMAPpy's brightness range drops, uipsf's rejection also rejects the faint ones (z bias and
  photons) and two that fit badly, but uses 5 and holds out 4 that fit well.

## Next in M3

- Camera tests against SMAPpy, with the camera from SMAPpy's database; data readers, ROI extraction,
  held-out split, residual atlas.
- `learn_beads`: bead scoring and rejection between the two stages, the bead table `Calibration.beads`,
  manual decisions and warm starts (plan §5.7).
- The Zenodo `1ch_40nm_bead` comparison with v1 in full.

## Milestone M7, in progress: speed

```
src/uipsf/
├── solve/problem.py   Problem(..., linearise=True); .value_and_grad(params) -> (F, g_s, g_e): one backward pass
├── solve/lbfgs.py     GaussNewtonLBFGS(max_iter=300, refresh=10, memory=10, tol, xtol, damping).solve(problem,
│                      params) -> FitResult: L-BFGS whose initial matrix is the damped Gauss–Newton matrix
├── model/psf.py       VectorPSF.pupil_linearisation(p, xyz, …) -> apply(dA [T, P, P]) -> [T, E, K, Y, X]
├── model/forward.py   ForwardModel.pupil_linearisation(p, batch) -> (names, field, apply)
├── optics/mdft.py     MatrixDFT.matrices(x0, y0), .apply(field, Ax, Ay); .real_matrices(x0, y0) -> (By, Bx),
│                      .apply_wide(f [..., 2P, N, P], By, Bx) -> [..., N, Y, 2, X]; wide_product(f, By, Bx)
├── optics/kernels.py  blur_bin_matrices(shape, spacing, sigma, factor) -> (M_y, M_x): blur + binning, no FFT
├── solve/problem.py   TANGENT_BUDGET[device]: output values per batch of Jacobian columns
└── device.py          compiled(fn, device): torch.compile on MPS only (UIPSF_COMPILE=0/1 overrides)
benchmarks/uipsf/profile_lm.py          where an LM iteration's time goes, in forward + backward passes
benchmarks/uipsf/synthetic/solvers.py   the bead benchmark per solver (rows in benchmarks/uipsf/results/solvers.jsonl)
scripts/uipsf/time_v1_zenodo.py         uiPSF v1 timed on Zenodo 1ch_40nm_bead (TensorFlow environment)
```

**Profile** (dim beads, 6 × 41 slices, n_max 6, 4 CPU cores): one LM iteration costs 61 forward + backward
passes, 57 of them the shared Jacobian (53 JVPs at 2.7 forward passes each), 9 the emitter Jacobian; the
sums and the Schur solve are negligible.  In a forward pass: the matrix DFT 31 %, elementwise products
25 %, the complex exp of the defocus waves 18 %, copies 10 %.

**v1 on the same data** (`scripts/uipsf/time_v1_zenodo.py`, the demo's settings, 4 CPU cores, TF 2.20): 17
beads, 7.6 min of learning: L-BFGS-B ran 126 iterations (159 evaluations), then 55 (95) after its
rejection, both stopping on their relative-reduction test; ~1.9 s per evaluation.  v2 took 11–15 min on
v1's 19 ROIs (M3).  So v1 was faster, about 1.7× per bead.

**The pupil's Jacobian, linearised (candidate A).**  The PSF depends on the pupil field A only through
|DFT(A·waves·fields)|², so a column of the Jacobian for a pupil coefficient is 2·Re(E*·DFT(dA·W)) with E
and W computed once; dA comes from a JVP of the small pupil function.  Same normal equations to 10⁻¹⁶
in float64, with and without a bead kernel (`test_solve.py`); 2.5× cheaper than the JVPs for six beads.
Used by default wherever the model offers it (`Problem(linearise=True)`).

**Gauss–Newton L-BFGS (candidates B and D).**  L-BFGS with the damped Gauss–Newton matrix as its initial
matrix, applied by LM's Schur solve; one `value_and_grad` per iteration, the matrix rebuilt every 10
iterations or when the line search fails.  Stopping is decided only at a rebuild, so the CRLBs are LM's.
It stays unit-free: rescaled parameters give the same iterates to 10⁻⁸ (`test_solve.py`).

The dim benchmark (`benchmarks/uipsf/synthetic/solvers.py`, 6 beads, default two-stage `fit_beads`, 4 CPU cores):

| Seed | LM, JVPs | LM, linearised | GN-L-BFGS, linearised | memory 0 (chord) |
|---|---|---|---|---|
| 0 | 117 s, 12 Jacobians | 62 s | 36 s, 6 Jacobians | 36 s |
| 1 | 102 s, 15 | 59 s | 38 s, 6 | 35 s |
| 2 | 562 s, 63: **local minimum**, +100 nats, phase error 0.10 rad | 326 s, same | 37 s, 6: 0.012 rad | 45 s |

On seeds 0 and 1 all solvers end within 0.003 nats of each other, with the same phase error and z spread.
On seed 2 LM wanders for 80 iterations into a minimum 100 nats worse; the L-BFGS solvers do not.

**On Apple's GPU (MPS)** (M1 Pro, 32 GB, torch 2.14.1; `benchmarks/uipsf/results/profile.jsonl`).  The first
profile found MPS only 1.8× faster than the same Mac's CPU: the linearised columns cost as much per
tangent as a whole forward pass, because the matrix DFT ran as 1 476 small complex products per tangent
(6 beads), a few per cent of the GPU's peak, and the blur's FFTs of 42-sample regions were as slow as
the DFT.  Changed, all with the same numbers (the tests unchanged, the normal equations of the compiled
and the eager path identical to the bit):
- *Real, wide matrix DFT* (`MatrixDFT.apply_wide`): real and imaginary parts stacked as [Re; Im], one
  real product instead of four, and every dipole field (and tangent) of an emitter and slice side by
  side in one wide product.  Forward pass 2× faster on both devices; the pupil columns 3.4× on MPS.
- *Blur and binning as two small real matrices* (`blur_bin_matrices`) when there is no bead kernel: the
  Gaussian's transfer function is separable, so the circular blur is a circulant matrix per axis, exact
  to 10⁻¹⁴.  With a bead kernel the 3-D FFT stays.
- *MPS pitfalls*, each a comment where it was avoided: strided `.real`/`.imag` views of a complex tensor
  made a product 3.5× slower; a sum over two non-adjacent axes 150× slower than two sums; and
  `.to("cpu", torch.float64)` from MPS returns **wrong values** (every element, off by up to the data's
  range), which corrupted every simulation on MPS until `simulate` copied first and cast after
  (`test_gpu.py`).
- *Tangent batches per device* (`TANGENT_BUDGET`): 2²¹ output values per batch, at most 16 tangents.
  The old 2¹⁹ gave one tangent at 20 beads; twice the new budget swaps on MPS (4.5 s instead of 1.6 s).
  The same budget is best on both devices; smaller chunks than all beads were never faster.
  On CUDA the budget is what the card has room for, half of its free memory at 6 kB per value
  (`_cuda_budget`), a caller's chunk size capped by it too: 2²¹ took 9.4 GB for 56 beads of 40 × 27²,
  and a full 8 GB card on Windows spills into system memory and crawls instead of failing.
- *`torch.compile` on MPS* for the per-tangent part (`device.compiled`; batches padded to the first one's
  width, so one shape compiles): 1.7× on that part after 4 s of compiling (1.7 s warm), 12 % off the
  normal equations at 20 beads.  On the CPU only 1.2× after 12 s and a C++ compiler, so off there.
- *Tried and dropped:* a shared z grid of pupil fields (the defocus waves are 4 % of a forward pass on
  MPS, and interpolation would change the numbers); caching the DFT matrices across calls (≈ 8 ms of a
  1.2 s normal-equations call, and hidden state).  Building them from cos and sin directly, without
  complex numbers, took 20 % off their cost.

One `normal_equations` (dim beads, 41 slices, n_max 6), before → after:

| Device | 6 beads | 20 beads | forward + backward, 20 beads |
|---|---|---|---|
| MPS | 1.59 s → 0.41 s | 5.7 s → 1.21 s | 0.118 s → 0.081 s |
| CPU, 8 cores | 2.87 s → 1.02 s | 10.2 s → 3.38 s | 0.279 s → 0.118 s |

The dim benchmark on MPS (`solvers.py --device mps`, 6 beads; the first fit includes compiling):

| Seed | LM | GN-L-BFGS | chord |
|---|---|---|---|
| 0 | 6.3 s, 13 Jacobians | 4.7 s, 6 | 3.8 s, 6 |
| 1 | 4.8 s, 13 | 4.3 s, 6 | 3.9 s, 6 |
| 2 | 25.7 s, 62: the same local minimum, phase error 0.10 rad | 3.8 s, 6: 0.012 rad | 5.4 s, 8 |

Objectives, phase errors and z spreads as on the CPU (within 0.003 nats).  So six dim beads fit in
4–5 s on a laptop GPU, 8× faster than the cloud CPU's 36 s.

With 20 beads (`--beads 20`), every solver reaches the same optimum (within 0.003 nats, phase error at
the CRLB, 0.004–0.005 rad):

| Seed | LM | GN-L-BFGS | chord |
|---|---|---|---|
| 0 | 15.7 s, 14 Jacobians | 12.6 s, 6 | 276 s, 6: **323 iterations**, stopped at max_iter |
| 1 | 13.7 s, 13 | 10.9 s, 6 | 259 s, 7: 305 iterations |
| 2 | 15.4 s, 15 | 10.7 s, 6 | 10.2 s, 6 |

So a 20-bead calibration takes ~11 s with GN-L-BFGS on the Mac's GPU.  Without its memory (chord) the
fit crawls on two seeds of three: the curvature the Gauss–Newton matrix misses between rebuilds grows
with the beads.

**The CPU comparison, continued** (cloud, 4 x86 cores; `benchmarks/uipsf/results/solvers.jsonl`,
`zenodo_1ch_solvers.jsonl`, `z_spacing.jsonl`).

*Two fixes to GN-L-BFGS from Zenodo (41bb693).* Its first Zenodo fit ended 1852 nats above LM's.  Not a
minimum of the physics: one step drove two beads' softplus backgrounds (11 and 8 photons) deep into the
flat tail, where d(background)/du ≈ 0, so no solver could bring them back (their emitter blocks turned
singular).  The line search now refuses a step that shrinks any transform's derivative by more than
100× (`lbfgs._saturates`).  It then reached LM's optimum but kept "accepting" steps of α ≈ 0 at the
float32 floor, each followed by a rebuild; LM's step test now stops it there.  (Since December 2026 only
where a fresh matrix predicts no more than a nat to gain: otherwise the fit has stalled, see *A short step is
not convergence* below.)

*Zenodo `1ch_40nm_bead`*, v1's 19 beads, raw stacks, 21 e⁻, 116 × 127 nm, n_max 8 (`zenodo_1ch_beads.py
--solver`):

| | v1 (17 beads) | LM, M3 | LM, linearised | GN-L-BFGS | GN-L-BFGS, after the MPS merge |
|---|---|---|---|---|---|
| Time | 7.6 min | 13 min | 343 s | 98 s | **88 s** |
| Objective | | | 321971.3 | 321971.3 | 321971.3 |

Both v2 solvers end at the same Zernikes to the 10⁻⁴ rad printed, mean deviance 1.3904.

*The synthetic matrix* (6 beads unless said, two-stage `fit_beads`, before the MPS merge):

| Scenario | Seeds | LM | GN-L-BFGS | Note |
|---|---|---|---|---|
| bright | 0, 1, 2 | 51–54 s | 17–24 s | same optimum |
| dim | 0, 1 | 61–62 s | 33–37 s | same optimum |
| dim | 2 | 338 s | 29 s | LM: +100 nats, phase error 0.10 rad |
| very dim | 0, 2 | 86–92 s | 29–32 s | same optimum |
| very dim | 1 | 395 s | 56 s | LM: +14 nats, phase error 0.15 rad (CRLB 0.03) |
| dim, rescaled units | 0 | 56 s | 34 s | same optimum as unscaled |
| dim, n_max 8 | 0 | 76 s | 43 s | same optimum |
| dim, 20 beads | 0 | 251 s | 116 s | same optimum |
| dim, 20 beads | 1, 2 | | 98 s; chord 107–117 s | chord converges in 26 iterations |

GN-L-BFGS reached the best optimum in every case, 1.7–12× faster; LM fell into a worse minimum in 2 of
9 seeded fits.  The chord's crawl at 20 beads on MPS was with the solver before 41bb693; with the fixes
it converges, a little slower than GN-L-BFGS.

*Tangents per batch on x86.* The merged default (up to 16) made a Jacobian build 20 % slower on these
cores (6.4–7.2 s against 5.7 s before the merge, alternating runs).  Best of 3: 2 tangents 5.0 s, 4:
5.6 s, 8: 5.9 s, 16: 6.5 s (6 beads); flat at 20 beads.  `TANGENT_MAX` is 2 on x86 CPUs, 16 elsewhere;
with it the merged code takes 4.7 s.

*z sampling* (`benchmarks/uipsf/synthetic/z_spacing.py`: dim beads acquired at 10 nm over ±1 µm, fitted thinned
by `Batch.thinned`, 4 held-out beads localised with every slice):

| Max spacing | Slices | Time | Phase error (CRLB), rad | z spread (CRLB), nm | Held-out deviance |
|---|---|---|---|---|---|
| 10 nm | 201 | 143 s | 0.0047 (0.0044) | 2.3 (2.7) | 1.0019 |
| 20 nm | 101 | 67 s | 0.0062 (0.0062) | 5.4 (3.8) | 1.0022 |
| 50 nm | 41 | 24 s | 0.0077 (0.0097) | 4.0 (6.0) | 1.0025 |
| 100 nm | 21 | 29 s | 0.0101 (0.0135) | 6.3 (8.3) | 1.0030 |
| 200 nm | 11 | 7 s | 0.0168 (0.0185) | 9.0 (11.5) | 1.0039 |

Thinning loses precision as the CRLB says, for the photons left out, and adds no bias: errors stay at
their CRLB and the held-out beads localise within theirs at every spacing.  Time falls with the slices.
The default is not decided yet (plan §9 M7).

**Defaults since M7 (decided October 2026).** `fit_beads` and `learn_beads` use `GaussNewtonLBFGS` and
thin the slices to at most 50 nm apart (`max_dz_nm=50`; None keeps every slice); LM stays available as
``solver=LevenbergMarquardt()`` and is still what localises single beads in `scoring`.  The blur σ is
reported as a magnitude (`params.Magnitude`): the model sees only σ², and a warm and a cold fit gave
±40.8 nm at the same objective.  `--slow -n auto`: 122 passed, 4 skipped.

**After the merge: where a fit's time goes, and candidate C.**  At n_max 8 (87 shared parameters, 4
x86 cores) one Jacobian build costs 8.4 s for 6 beads and 30 s for 20, of which the pupil's columns
are 76–81 % and the beads' 19 %; a gradient costs 0.19 / 0.79 s.  In the Zenodo fit about 75 % of the
time is its 6 builds.
- *A smaller pupil grid* would cut every cost by ~(P/64)², but 56 saves only 14 %, and the model is not
  converged in P anyway: against 128 samples, 64 differs by χ² ≈ 60 per bright bead stack (50 000
  photons per slice) and 80 and 96 do no better (41, 52), so the error is the pixelated aperture edge,
  not the sampling density.  For M8, not M7.
- *Matrix-free Gauss–Newton* (`solve/cg.py`, `GaussNewtonCG`; `Problem.gauss_newton_operator`: H·v
  for 0.8 of a gradient after a 1.8 s `torch.func.linearize` trace, or 2.3 untraced): each step solves
  for the current H by CG, preconditioned by the last built one.  The preconditioner is so good that a
  step needs about one product, so each step costs ~3 gradients against ~1 for GN-L-BFGS: dim beads 41 s
  untraced, 62 s traced, against 33 s, same optimum.  Kept, tested and not the default: it is the start
  for models whose shared block is too large to build, which will need a preconditioner that does not
  need H either.

**The emitter block linearised, a looser stage 1, and localising first.**
- *Emitter columns* (`ForwardModel.emitter_linearisation`): a bead's position enters the pupil only as a
  factor (−2πi k_x, −2πi k_y through the DFT, 2πi k_z through the defocus wave), so ∂I/∂(x, y, z) are
  three tangents of `pupil_linearisation`; photons, bleaching and background act through μ = N·I + b,
  JVPs of the small components.  Exact against the JVPs for every intensity and background model
  (`test_solve.py`).  Emitter block, n_max 8: 2.2 → 0.52 s (6 beads), 8.5 → 1.6 s (20); a build at 20
  beads 29.9 → 25.1 s; on Zenodo's 19 beads with the bead kernel 23.7 → 19.8 s.
- *Stage 1 stops at 1 nat or 0.1 standard error* (`workflows.beads.STAGE1_TOL`): it is a start for
  stage 2.  On Zenodo the end of stage 1 had spent ~26 s confirming an unchanged objective.  Zenodo
  111 → 96 s at the same optimum (+0.2 nats); dim seeds 0–2 25–33 s, same optima; 20 beads 107 s.
- *Localising every bead on the starting pupil before stage 1* (`localise_first`, off): fewer
  iterations but no faster on dim beads (29–33 s against 28–29 s), 11 % on Zenodo.  Kept as an option.
- *Very dim, seed 1* now ends in the worse of two minima (54125.7, phase error 0.080 rad, against
  54114.9 and 0.023 before the MPS merge).  Bisected to the merge: the faster DFT's float32 rounding
  alone picks the basin; stage 1's tolerance does not.  For the local-minima item (plan §10).

**The full calibration, and scoring without a fit.**  The 84-bead Zenodo calibration (`learn_beads`
defaults, `zenodo_1ch_full.py`, rows in `benchmarks/uipsf/results/zenodo_1ch_full_m7.jsonl`) took 64 min, of
which 9 were the two fitting stages; ~55 min were bead scoring, twice: every bead localised again on the
fixed pupil (829 s per scoring; one shared damping kept all 84 iterating to max_iter) and every slice
localised alone for the z bias (419 s).
- `BlockLM` (`solve/blocks.py`): LM with one damping, acceptance and stop per emitter, for problems whose
  shared parameters are fixed; the same localisations to 1 % of a standard error; 829 → 180 s, 419 → 86 s.
- `SplineFrames` (`workflows/spline.py`): the slice fits with SMAPpy's cubic-spline fitter on a voxel PSF
  sampled from the whole model; agrees with the pupil-model fits to 0.5 CRLB; optional, needs SMAPpy.
- Then decided (October 2026): **scoring takes no fit.**  A bead in a fit is scored from it (deviance,
  photons, xy offset, saturation); the planted 300 nm z jump shows in its deviance (1.42 against
  0.99–1.08).  The z bias is gone (on Zenodo it rejected 2 of 27 beads on its own); per-slice
  consistency is SMAPpy's to show.  Excluded and held-out beads are not scored; no beads are held out by
  default; the held-out report, which localises, is a diagnostic.  `BlockLM`, `slice_fits` and
  `SplineFrames` stay for it and for later tests of fit-based rejection (plan §10).

**On the Mac after the cloud's M7 work** (M1 Pro, 32 GB, torch 2.14.1; merged at 003ac89).  Tests:
`--slow -n auto` 132 passed (SMAPpy installed; without it the three SMAPpy tests skip), `test_gpu.py
--gpu` 2 passed.  Fixed for MPS, no test changed: the residual atlas, bead scoring and `SplineFrames`
cast device tensors to float64 for NumPy (MPS has none), and `zenodo_1ch_full.py` ran only on the CPU
(now `--device`).

One `normal_equations` at n_max 8 (87 shared parameters; `profile.jsonl`):

| | MPS, 6 beads | MPS, 20 | CPU, 6 | CPU, 20 |
|---|---|---|---|---|
| Emitter block, JVPs | 0.104 s | 0.381 s | 0.207 s | 0.781 s |
| Emitter block, linearised | **0.034 s** | **0.097 s** | 0.081 s | 0.248 s |
| Pupil block, linearised | 0.332 s | 1.038 s | 1.169 s | 3.638 s |
| Whole build | 0.40 s | 1.16 s | 1.26 s | 3.95 s |

The synthetic matrix (`solvers.py dim "very dim" --seeds 0,1,2 --solvers lm,gnl`, 6 beads), on both of
the Mac's devices:

| Scenario | Seed | LM, MPS / CPU | GN-L-BFGS, MPS / CPU | Optimum |
|---|---|---|---|---|
| dim | 0, 1 | 3.4–4.7 s / 8.7–9.1 s | 3.1 s / 5.2–6.1 s | the same on both devices |
| dim | 2 | 18.0 s / 47.4 s | 2.9 s / 5.2 s | LM: the +100 nats minimum on both |
| very dim | 0, 2 | 4.3 s / 10.7–11.0 s | 2.5–3.4 s / 4.3–4.9 s | the same on both devices |
| very dim | 1 | 8.8 s / 23.1 s | 13.4 s / 16.5 s | GN-L-BFGS: the worse basin on both, 54124.5 (MPS), 54125.1 (CPU) |

GN-L-BFGS reaches the CPU's optimum on MPS to 0.01 nats in five cases of six; in the sixth, very dim
seed 1, both devices end in the worse basin noted above, 0.6 nats apart within it (the cloud: 54125.7).

*The full Zenodo calibration* (`zenodo_1ch_full.py --no-probes`, 84 beads, `learn_beads` defaults;
`zenodo_1ch_full_mps.jsonl`):

| | MPS | CPU, 8 cores |
|---|---|---|
| Wall time, reading the stacks included | **45 s** | 113 s |
| Stage 1 / stage 2 | 29 s (35 iterations) / 13 s (15) | 52 s (29) / 58 s (25) |
| Beads used | 59 | 60 (bead 30 kept) |

The two agree on the Zernikes to 1.2·10⁻⁴ rad (half a CRLB), on σ to 0.003 nm, atlas deviance 1.377 and
1.371; bead 30 lies on the rejection threshold, where float32 rounding decides.  So the plan's target, a
bead calibration in about a minute on a laptop GPU, is met for 84 beads at n_max 8.

**The cloud's 4 x86 cores, after the merge** (`zenodo_1ch_full_cpu.jsonl`): the same calibration in
7.5 min (stage 1 starts after 42 s of reading, stage 2 after 57 s), 59 beads used and 25 rejected as on
MPS, atlas deviance 1.377, σ (66.96, 74.81) nm.  `--slow -n auto`: 132 passed, 2 skipped.

### M7 in one table: the full Zenodo `1ch_40nm_bead` calibration (84 beads, n_max 8, rejection included)

| | Time |
|---|---|
| uiPSF v1 (17 beads, its own finder; 4 cloud cores) | 7.6 min |
| v2 at the end of M3 (4 cloud cores) | 90 min |
| v2 during M7, before scoring took no fit (4 cloud cores) | 64 min |
| v2 now, 4 cloud x86 cores | 7.5 min |
| v2 now, M1 Pro CPU (8 cores) | 113 s |
| v2 now, M1 Pro GPU (MPS) | **45 s** |


## The model file (`export/model_file.py`, plan §5.8)

- `save_model(cal, path, group=None)` writes one HDF5 file, `format = "uipsf-model"`, `version = 1` --
  or, with `group`, the same layout into a group of another file, which SMAPpy uses to keep the model inside
  its spline calibration (`EMBEDDED`, "uipsf"); `load_model` finds it in either (`model_group`):
  - `/model`: the components as JSON (`describe`; `build` makes the same `ForwardModel` again), the
    optics, every shared parameter in physical units (`/model/params/<name>`) and its CRLB
    (`/model/crlb/<name>`); the Noll indices are in the description, in the coefficients' order;
  - `/fit`: objective, stop reason, iterations, condition, history, the shared covariance and its
    layout, the used beads' own parameters and CRLBs;
  - `/beads`: the bead table, its thresholds, the rejection settings, the held-out beads;
  - `/diagnostics`: the residual atlas and the held-out report.
  No data: the stacks are the user's files, and the file stays small.
- `load_model(path)` (a model file, or a calibration that carries one) returns a `LearnedPSF` (model, shared values, CRLBs and the record), not a
  `Calibration`: what SMAPpy needs is the PSF, and a `Calibration` would need the stacks back.
  `LearnedPSF.zernikes()` lists (Noll, coefficient, CRLB).
- `LearnedPSF.psf(xyz_nm, roi_px, depth_nm, include_bead, upsample)` and `Calibration.psf` sample the
  learned PSF, [N, Y, X] photons per pixel for one photon: the learned blur included; the bead's
  size left out unless asked (a point emitter has none); the stage's z scale not applied (z is the
  emitter's height above focus). Pixels are integrated over `upsample`² sub-samples, the model's by
  default; a spline should be sampled with more. Tests: `tests/uipsf_tests/test_model_file.py` (round trip, the
  same model from the description for every component, the sampled PSF is the model's, one photon
  over a wide region, x along columns, sub-sampling converges, the bead only on request).
- **A scanned beam's model file** (December 2026, `export/scanned_model.py`, version 8): the same family,
  told apart by the root's `modality = "scanned beam"`, which `model_group` and so `has_model` and `load_model`
  refuse.  `save_scanned_model(fit, path)` writes a `scan_beads.ScanFit`: `/model` its `ScanOptions` and the
  scan's description (planes' z, step, shape), every parameter in physical units and its σ from the Hessian
  (`scan_beads.physical_std`); `/fit` the result row; `/field` the input field Ex, Ey at the back aperture on
  the pupil grid's axes (NA and objective pupil radii), real and imaginary parts apart for MATLAB's `h5read`;
  `/focus` the excitation intensity on a 3-D grid.  `load_scanned_model` returns a `ScannedBeamModel`, whose
  `fit()` builds the model again (`model_for`) and `beam()` its `ExcitationBeam`.  Tests:
  `tests/uipsf_tests/test_scan_beads.py` (the same scan and focus from the file, the field inside the iris).
- `from_description(description, optics, roi_px, ...)` (November 2026) is a `LearnedPSF` without a file:
  the one-channel model a PSF's hand-over description (`VectorPSF.describe`, what SMAPpy keeps with a
  microscope) stands for, with the optics it is drawn in -- the emission, the pixel, the immersion, the
  sample's index.  Every value is the description's: the phase through nm, so it draws at another
  emission; γ and a learnt NA, or a Zernike magnitude; the blur.  SMAPpy draws it into a spline
  (`smappy/calibrate/microscope_psf.py`), and Spline 3D's focus at depth.  It reproduces the model it was
  described from to the description's rounding, about 3e-6 of the peak on the same pupil grid; its own
  grid is chosen for defocus up to 2 µm.  Tests: `tests/uipsf_tests/test_microscope_psf.py`.

## What a free pupil magnitude absorbs (`benchmarks/uipsf/synthetic/magnitude.py`, plan §10, 2)

Each candidate error is the truth; the fit is always uipsf's default model (NA 1.43, apodisation as in
`optics/grid.py`, beads in water, n_med 1.335), once with the magnitude free and once flat. 12 beads,
31 slices over ±750 nm, 5000 photons per slice, background 20, blur 35 nm. Zernikes to n = 6, three
seeds (ranges below), and one seed with n = 8 (`benchmarks/uipsf/results/magnitude.jsonl`). *Gain* is what the
free magnitude gains in likelihood over the flat one; by chance it exceeds 39 nats (n = 6, 24 magnitude
modes) or 52 (n = 8) with p = 10⁻⁶. *Radial* is the share of the magnitude's power in m = 0 modes.
*Phase bias* is the largest |fit − truth| / CRLB over the phase modes.

| truth | gain (nats) | radial | largest modes | phase bias, free / flat | σ (nm), free / flat | n = 8: gain, bias free / flat |
|---|---|---|---|---|---|---|
| matched | 9–17 | 0.02–0.27 | — | 2–3 / 2–3 | (35, 34) / (35, 34) | 22, 3 / 3 |
| NA 1.40 | 1160–1220 | 0.98 | Z4, Z11, Z22 < 0 | 14–16 / 15–16 | (37, 37) / (31, 34) | 1211, 10 / 39 |
| soft edge, outer 10 % | 3510–3610 | 1.00 | Z4, Z11, Z22 < 0 | 2–4 / 31–34 | (35, 35) / (26, 33) | 2530, 2 / 102 |
| apodisation × √cos θ | 3200–3370 | 0.99 | Z4 < 0 | 2 / 28–36 | (34, 35) / (25, 33) | 2778, 2 / 87 |
| dichroic, \|t_y\|² = 0.8 | 16–19 | 0.25–0.43 | — | 3–5 / 3–4 | **(43, 24)** / (43, 24) | 27, 4 / 4 |
| phase modes above n_max | 155–190 | 0.05–0.11 | Z24, Z8, Z12 | 15–18 / 11–16 | (38, 35) / (38, 35) | 113, 13 / 12 |
| astigmatism ±0.15 rad over the field | 9–22 | 0.20–0.46 | — | 2 / 2 | (36, 37) / (36, 38) | 33, 2 / 2 |
| n_med 1.40 (mounting medium) | 187–207 | 0.88–0.90 | Z4, Z22, Z6 | 17–19 / 25–29 | **(24, 15)** / (20, 16) | 227, 13 / 26 |
| n_med 1.00 (dried beads) | 1080–1130 | 0.85–0.87 | Z11, Z22, Z12 | 46–49 / 56–60 | **(83, 83)** / (84, 82) | 1067, 35 / 59 |

What it says (the same for every seed, and at n = 8):

- **Amplitude errors make a radial magnitude, and a free one is then right to be there.** A lower NA,
  a soft edge or a different aplanatic factor give an almost purely rotationally symmetric magnitude
  falling to the edge (Z4, Z11, Z22 negative), thousands of nats better than flat. Freed, the magnitude
  takes the error and the phase stays unbiased; kept flat, the phase's spherical modes are biased by
  30 CRLBs at n = 6 and by about 100 at n = 8 (more modes, more to absorb with), and σ shrinks to
  narrow the spot. The NA is the exception: it also changes the defocus (k_z), which no magnitude
  repairs, and the phase stays biased (less at n = 8).
- **The only strongly asymmetric magnitude comes from phase the model lacks.** Modes above n_max give
  a magnitude with only 5–13 % radial power, 110–190 nats over flat, and the phase biased by 13–18
  CRLBs either way. A strong asymmetric magnitude is first a sign to raise n_max, not a property of
  the optics.
- **A wrong sample medium is the costliest error, and σ takes much of it.** n_med enters the Fresnel
  transmission and the apodisation above NA = n_med, where most of the light of a high-NA objective
  is. Fitted as water, dried beads (n = 1.00) bias the phase by ~50 CRLBs whatever the magnitude does,
  raise σ from 35 to 83 nm and leave a deviance far above the matched fit (≈ 59 000 against 54 000
  nats). Beads in a mounting medium (1.40) narrow σ to (24, 15) nm. A radial magnitude appears in both,
  but repairs little. So the medium must be right before the magnitude or σ can be read.
- **A dichroic does not show in the magnitude; it shows in σ.** A scalar magnitude multiplies Ex and
  Ey alike; the free magnitude gains nothing. The fit widens the blur along x and narrows it along y
  instead: (43, 24) nm from (35, 35). σx ≠ σy is a candidate signature of t_s ≠ t_p (or of n_med), worth
  a probe before reading it as motion or pixel crosstalk.
- **Field-dependent aberrations show in neither:** the gain stays under threshold and the mean phase
  unbiased; the cost is in the deviance (≈ 2000 nats over matched), where the atlas's field group sees it.

**For reading a real fit:** a radial magnitude falling to the edge is expected (NA, edge, apodisation)
and should be kept, or replaced by a physical edge model; an asymmetric one points at n_max; a large
or anisotropic σ points at n_med or polarisation before anything else. Next: t_s/t_p and n_med as
likelihood-ratio probes (`diagnostics/probes.py`), then on Zenodo.

## How finely SMAPpy's spline must sample a uipsf model (`benchmarks/uipsf/synthetic/spline_step.py`, plan §6)

The truth is a uipsf model (astigmatic, 0.8 rad Noll 6, with coma and spherical; 110 nm pixels, σ 30
nm) at 400 random positions (±½ px, z ±600 nm). Splines are made as SMAPpy makes them: knots at pixel
centres over 27 px, each the PSF integrated over its pixel (8 × 8 sub-samples), z steps of 10–100 nm,
normalised to a maximum plane sum of 1. SMAPpy's Spline 3D fits the noise-free images (the spline's
systematic error alone) and Poisson ones (`benchmarks/uipsf/results/spline_step.jsonl`).

| z step | bias rms x, y, z (nm) | bias max x, y, z (nm) | bias / CRLB rms at 10⁴ photons | noisy RMSE / CRLB |
|---|---|---|---|---|
| 10 nm | 1.0, 1.1, 0.4 | 4.4, 3.5, 1.5 | 0.10, 0.19, 0.05 | 1.00, 1.03, 0.99 |
| 50 nm | the same | the same | the same | the same |
| 100 nm | 1.0, 1.1, 0.4 | 4.4, 3.5, 1.5 | 0.10, 0.19, 0.05 | 1.00, 1.03, 0.99 |

- **The z step does not matter from 10 to 100 nm:** the PSF changes slowly along z, and a cubic
  interpolates it far below the CRLB. The stacks' own step will do; a finer one only makes the file
  larger.
- **The lateral knots set the error.** Knots at pixel centres hold the right quantity, the PSF
  convolved with the pixel, as a function of the emitter's position; between them the spline
  interpolates it, at one pixel's spacing. The error pulls positions towards pixel centres, up to 4.4 nm
  at the pixel edges, and is largest where the PSF is narrowest (x below focus, y above: the astigmatic
  focal lines). At 10⁴ photons it is 0.1–0.2 of the CRLB (rms); at 10³, 0.02–0.03. Photons are right to
  0.05 %. A finer lateral grid would need a change to SMAPpy's spline format and fitter.

## Every fit on the fastest device (October 2026)

The model is built on `default_device()` (CUDA, then MPS, then the CPU; `UIPSF_DEVICE` overrides), but
readers cut the stacks on the CPU and the solver works where the batch is: a `learn_beads` on
`extract_rois`' batch ran on the CPU unless the caller moved it (`zenodo_1ch_full.py --device` did).
Now `fit_beads`, `learn_beads`, scoring, the probes, the atlas and the held-out report move the batch to
the model's device first (`device.on_model_device`); `tests/uipsf_tests/test_gpu.py` checks it with `--gpu`.
Held-out beads still failed on MPS, found by the model-choice study (October 2026): the held-out report met
the CPU's deviance with the device's mask, and the slice fits gave their frames a z on the CPU.  Both fixed;
`test_held_out_beads_with_masked_pixels_are_reported_on_the_gpu`.

## Milestone M4: several channels

```
src/uipsf/
├── model/channels.py  Channel(psf, transform=None, share=None, dz_nm=None, name=None, fit_transform=True)
│                      prefix(c), view(p, c), unpack_transform, map_points, inverse_map (adjugate, no inverse)
├── model/forward.py   ForwardModel(psf | [Channel, …], geometry, intensity, background) -> μ [E, C, K, Y, X]
│                      .positions(p, batch, xyz, c), .share(p, c), .psf_names(); the linearisations per channel
├── model/background.py emitter.background [E, C] with several channels; Planar per channel
├── model/start.py     rough_start: photons summed, shares and biplane offset from the data
├── model/psf.py       VectorPSF(analyser="unpolarised" | "x" | "y"), unpolarised by default (review F1)
├── data/dataset.py    Batch.roi_xy [E, C, 2]: each channel's ROI centre in chip pixels
├── data/pairing.py    pair_beads(stacks, roi_size, layout="auto") -> Pairs (SMAPpy's convention);
│                      detect_layout, fit_projective, extract_pair_rois(stacks, pairs, roi) -> Batch [E, 2, …]
├── export/model_file  version 2: a "channels" list; reads version 1.  sample_psf(…, channel=c);
│                      LearnedPSF.psf(…, channel), .shares(), .transform(c), .dz_nm(c), .zernikes(which, channel)
└── workflows          learn_beads / fit_beads / scoring / atlas: a bead is a pair, every channel staged and scored
benchmarks/uipsf/real/zenodo_2ch_beads.py     Zenodo 2ch_40nm_bead against SMAPpy's dual calibration and v1
benchmarks/uipsf/synthetic/channels_speed.py  two channels against one
```

**The model.**  μ_c = f_c·N·I_c(xyz_c) + b_c.  Each channel has its own PSF (optics, pupil, blur, analyser);
the emitter (x, y, z, photons, bleaching) is shared; each channel has its own background per emitter.
Channel c ≥ 1 adds a projective transform to the main channel's chip pixels (SMAPpy's
`DualColorCalibration.transformation`, 8 parameters with H₂₂ = 1), a photon share f_c (Σ f_c = 1, so N is
the emitter's total, SMAPpy's convention) and a defocus offset δz_c.  The emitter's position in channel c
is H⁻¹ of its main-channel chip position, exactly.  Conventions in `docs/uipsf/conventions.md`, "Channels".
Emitter independence holds per emitter across channels (`test_channels.py`).

**The speed paths per channel** (M7).  The pupil columns of channel c come from that channel's
linearisation and fill only its pixels; the emitter columns take three PSF tangents per channel.  New:
shared parameters that act only through where the emitter is and how bright (the transform, share and
offset; also a per-slice factor) take their columns from the emitter linearisation the emitter block
builds anyway, JVPs of the small components instead of the whole model.  With a bead kernel a slice
depends on its neighbours' positions, so only columns that move every slice alike qualify there (the
drift and z scale fall back to JVPs, checked per column).  All equal the JVPs' normal equations to 10⁻¹⁰
in float64, mirrored, with a bead kernel and drift, and planar background (`test_channels.py`).

**Pairing** (`data/pairing.py`, since replaced by SMAPpy's own through `smappy.calibrate.pupil.dual_rois`) followed SMAPpy's `collect_dual_beads`: the layout by the vote over every
within-stack bead pair (DoG-scored histograms of differences and of sums for a mirror), the cut at the
middle, beads per half by `find_beads`, the offset by a histogram vote after the mirror, mutual nearest
neighbours within 12 px, then a projective fit to the centroids as the start.  On Zenodo `2ch_40nm_bead`
it finds SMAPpy's layout (up–down mirrored), split (256) and the same 84 pairs, each within 0.18 px of
SMAPpy's position (`test_pairing.py`, with SMAPpy and the data).

**Synthetic recovery** (`test_multichannel.py`, slow; 12 beads, 21 slices over ±1 µm, 17 × 17 px,
20 000 photons): biplane (350 nm, half the light each) at n_max 4 and a mirrored ratiometric pair (30 nm
redder, 40 nm focal shift, 30 % of the light) at n_max 6 come back within 3.3 CRLB for every parameter
(the transform's 8, share, offset, both pupils' phase and magnitude, both blurs; the largest of ~60
values), atlas quiet, 14–19 s each on 4 cores.  The transform starts from a projective fit to the
centroids (0.37 px off).  A start 2.2 px off by a translation, or 1.4 px at the field's edge by a 0.4°
rotation, reaches the same optimum; a translation alone (rotation, scale and perspective left out, ~3 px
at the edge) stopped in a wrong minimum, the secondary pupil bent to take the misplacement.  A better
start of the transform is in plan §10 ("To investigate", 5).

**Zenodo `2ch_40nm_bead`** (`zenodo_2ch_beads.py`; rows in `benchmarks/uipsf/results/zenodo_2ch_beads.jsonl`):
14 stacks, SMAPpy's camera (4.7 e⁻/ADU, offset 398.6, 21 e⁻), 116 × 127 nm, v1's optics (680 nm in both
channels, n_med 1.35), 20 nm bead, n_max 8, 25 × 25 px, `learn_beads` defaults; 28 min on 4 cloud cores.
- **Beads:** 84 pairs, 70 used, 14 rejected.  Atlas deviance 1.36 in the main channel (the 1ch data: 1.38)
  and 1.89 in the secondary, which has five times the light; the atlas flags the spot's shape, z, field
  and photons per slice as on 1ch, and the channel group (the secondary fits worse).
- **The transform** agrees with SMAPpy's dual calibration of the same stacks to 0.025 px RMS (0.032 max)
  where the used beads are, and with v1's (`res/T`, converted to chip pixels) to 0.025 px (0.048 max).  On
  SMAPpy's own bead positions the three leave residuals of 0.036 (uipsf), 0.027 (SMAPpy, its own fit to
  those points) and 0.037 px (v1).
- **v1's frame**, found from its 74 ROI centres (all on beads uipsf detects): arrays transposed, and v1's
  channel 0, its reference, is the camera's lower half with y reversed: v1's reference is SMAPpy's
  secondary.  Zernikes compared through that frame (a signed permutation found on the pupil grid):
  secondary channel correlation 0.9998 with v1's, RMS difference 0.0017 rad over Noll 5–45; main channel
  0.997 and 0.007 rad, most of it spherical (Noll 11: −0.023 against v1's −0.003), the trade with v1's
  fitted defocus seen on the 1ch data too.
- **Photons:** the shares are 0.164 / 0.836 (± 0.0001); SMAPpy's dual calibration of the same stacks
  stores `photon_normalization` 0.160 / 0.840, the same split to 0.004.  On the data, the light
  summed over the stack in SMAPpy's 37-px box after its background gives a ratio of 5.20 (quartiles
  4.9–5.5 over beads), uipsf 5.10.  SMAPpy's *brightness ratio* (4.2), the median of each pair's
  brightest planes, is a different statistic and not what its splines are normalised by.  Inside the
  fitted ROI the model's light equals the data's to 0.1 % in each channel; beyond it the model's wings
  are heavier than the data's by ~2 % of each channel's light, so the ratio is unaffected.  v1's
  intensity ratio (2.3) is not a photon split: v1 normalises each channel's model in its own ROI.
  The background is fitted per bead and channel (μ = f·N·I + b), as SMAPpy subtracts one per channel.
- **Defocus offset** 35.5 ± 0.15 nm (a chromatic focal shift); blur (75.6, 61.0) and (57.9, 75.7) nm.

**Into SMAPpy's global fitter** (`tests/uipsf_tests/test_smappy_dual.py`, with SMAPpy): a two-channel model sampled
per channel on one z grid (`sample_psf(…, channel=c)`), normalised by SMAPpy's `positive_pair_models`
(its `photon_normalization` comes back as the share, 0.30), with the model's transform and the split's
geometry (`Pairs.geometry`, stored in the model file: `LearnedPSF.geometry`), saved and reloaded as a
`DualColorCalibration`.  Split frames drawn from uipsf's forward model (mirrored layout, 0.5° turn,
ratiometric, 20 000 photons) fitted by Spline 3D 2C's engine (`MultiChannelEngine`, `detection="pairs"`): x and y within 0.005 px, z within 3 nm,
ratio 0.295–0.298; photons are the light in the spline's box around focus (82 %), as with SMAPpy's own
bead calibrations.  On Zenodo the stored geometry equals SMAPpy's field for field (`test_pairing.py`).

**Cost** (`channels_speed.py`, 6 dim beads, 41 slices of 21², n_max 6, 4 cloud cores;
`benchmarks/uipsf/results/channels_speed.jsonl`): one Jacobian build 2.9 s for one channel, 6.5 s for two (116
shared parameters against 53); a gradient 0.18 / 0.32 s; the default fit 10 / 32 s (15 / 22 iterations).
So a channel costs what a single-channel model costs.

## The calibration's entry point (`workflows/calibrate.py`, `diagnostics/figures.py`, plan §7.5)

What SMAPpy's *PSF calibration* window will call; step 1 of §7.5's order of work.

- **`BeadSettings`**: the choices shown in the form, as SMAPpy `param` fields (`smappy.plugins` imports no
  Qt), so the window builds its form as it does a plugin's: *Zernike order* (auto: 6, with coma 3 and Z80 for
  beads and molecule stacks, "Which Zernike modes" below), *pupil magnitude*
  (free; symmetric, the m = 0 modes, Noll 4, 11, 22 …; fixed, the apodisation only), *blur* (free or
  fixed) and *blur σ* (its start, or its value), *bead diameter*, and under *more* the rejection's k
  and the held-out fraction.  Choices, not flags, so an option added while plan §10, 2–3 is
  investigated, or taken out once it is settled, is one line.  The instrument is not a setting: it
  arrives as `Optics`.
- **`bead_model(optics, settings, roi_shape, transforms, z_max_nm)`**: one channel per `Optics`, the pupil
  sampled by `choose_pupil_size` for the stacks' z range.  A fixed blur is `VectorPSF(fit_sigma=False)`,
  a fixed `psf.sigma` spec; the model file records it (`fit_sigma`, read as True from older files).
- **`calibrate_beads(batch, optics, settings, transforms, geometry, start, …)`** builds that model and
  runs `learn_beads`; the `Calibration` keeps the settings (`options`), and the model file writes them
  (`/model` attribute `options`, `LearnedPSF.options`).
- **A start from a previous model** (`start=`, a `LearnedPSF` or `Calibration`): `start_values` places its
  coefficients by Noll index, so a model of another order or magnitude choice starts the new one; a free
  blur, the channel transforms, shares and offsets carry over, a fixed blur keeps the settings' value.
  `calibrate_beads` takes it into stage 1 (`learn_beads(start_stage1=True)`, since October 2026: "How a
  bead fit starts" below); `learn_beads(start=)` alone still replaces stage 1, every bead localised on
  that pupil (`scoring.localise`), which is what a richer model started from a simpler one's solution
  wants.  On simulated beads (10 beads, 21 slices, n_max 4 → 6) replacing stage 1 reached the truth to
  0.002 rad in 1.9 s against 3.1 s from the data, on the CPU.
- **A pair's transform** starts from the beads' Gaussian positions (`gaussian_transforms`,
  `model.astig.gaussian_start`) when at least `GAUSS_MIN_PAIRS` beads give one in both channels and they
  fit it to `GAUSS_MAX_RMS_PX`, else from the pairing's; `Calibration.transform_start` says which.
- **Figures** (`diagnostics.figures`): `draw_pupil`, `draw_zernikes` (with CRLBs, beside a reference
  model mode by mode), `draw_atlas`, `draw_beads`, each drawing on a figure it is given; `figures(cal,
  reference)` gives them as {title: draw}, for tabs that draw lazily.  They read a `Calibration` or a
  `LearnedPSF` alike through `zernikes` and `pupil_maps`.  The phase is drawn in rad, waves or nm
  (`PHASE_UNITS`, `phase_scale`), nm unless told otherwise: `PHASE_UNIT` is the one switch for every
  learning's figures and tables, SMAPpy's 4Pi pupils too (`phase_factor`); the model and its files stay
  in rad.  With a `HalfSplits` the half-split uncertainty is drawn beside the CRLB.  Every other number of
  the model -- learnt with its CRLB, or held -- is `model_values` (labels and units in `VALUES`; a parameter
  it does not know under its own name, so none is left out): the *Pupil and Zernikes* line names each one
  learnt (`model_text`), and `zernike_table` puts them all below the modes, in columns of their own.
- **Half-split uncertainty** (`diagnostics.halves`): `half_splits` learns the calibration again on K
  complementary random halves of its used beads, each cold from the run's own start with every bead of
  the half pinned in by a decision, and estimates the full fit's standard deviation as the root mean
  square of (A − B)/2 (`half_spread`); at least `MIN_BEADS` = 8 used beads.  It sees bead-to-bead
  differences and an optimiser that does not land in one place, which the CRLB cannot; on simulated
  beads with an exact model it agrees with the CRLB (median ratio 0.8–0.9 at 3–5 splits).  Kept on the
  `Calibration` (``halves``) and in the model file (``/model/halves``).
- Tests: `tests/uipsf_tests/test_calibrate.py`.
- **smappy makes the batch** (`smappy.calibrate.pupil`, step 2 of §7.5): `read_bead_stacks`, the camera as
  a fit resolves it (`camera_for`), `camera.to_photons`, the read noise and EM excess from `CameraMetadata`
  (`BeadROIs.noise`), beads by `detect_beads`, pairs, layout and the start transform by
  `collect_dual_beads` and `fit_dual_transform`.  Raw ROIs around the detection's whole pixel, saturated
  pixels masked, the first slice dropped, stacks cut to the shortest about their middles; `rois_at` cuts
  around centres given by hand.  uipsf's own reader, finder, pairing and `noise.Camera` are removed.  End to
  end, simulated ADU stacks read this way give back the aberrations to 0.02 rad
  (`tests/uipsf_tests/test_bead_rois.py`).
- **One *find* for both calibrations** (step 3): `core.find_stack_beads` (the beads of one stack and their
  records: whole pixel, border background, brightness, peak, saturation) and `core.classify_brightness`
  (*saturated*, *too dim*, *too bright*, *accepted*) are what `collect_beads` used inline; it calls them now,
  and so does `pupil.single_rois`, so both calibrations list the same beads with the same verdicts.  The
  bead average drops what is not *accepted*; the pupil model shows the verdict and judges by its fit.
- **The spline from the model** (`pupil.spline_calibration`, `dual_calibration`, `save`): `sample` gives
  the learnt PSF of a point emitter on the central pixel, each pixel as the model was learnt (M6, below), on
  `z_grid(dz, range)` (z = −(index − z0)·dz, plane 0 the highest emitter), the learnt blur kept and the
  bead's size left out.  One channel: clipped at zero, the brightest plane summing to one, no smoothing,
  as `_single_model`.  Two: `positive_pair_models` with smoothing off, the model's transform and split,
  so `photon_normalization` is each channel's learnt share.  `parameters` records `method = "uipsf2_pupil"`,
  every channel's Zernikes with CRLBs, the settings and the sampling.  `save` writes `x_3dcal.h5` with the
  model inside it, in the group `uipsf` (until November 2026 a model file `x_3dcal.uipsf.h5` beside it,
  named by `model_file`, which is still read); a loaded model re-samples without learning.  On 12 simulated astigmatic beads (`tests/uipsf_tests/test_pupil_spline.py`, the
  pixels integrated 8 × 8 as a camera records them), Spline 3D with the learnt model's spline fits frames
  of the true PSF with z bias 0.1 nm and spread 11.1 nm (the bead average of the same stack: −4.2 and
  13.7 nm, the same way up), photons within 0.2 % of the bead average's.
- **Two channels on Apple's GPU** failed in the solver, not the data: on MPS a Python number meeting a
  0-d tensor under `vmap(jvp)` becomes a float64 tensor, which MPS refuses, and the photon share is a 0-d
  parameter.  `params.Bounded` and `Softplus` now make their constants tensors of the parameter's dtype
  (`test_device.py`).
- **Zenodo through smappy's adapter** (19 October 2026, a Mac's GPU, `--no-probes` for 1ch): the results
  stand as recorded before the port.  `1ch_40nm_bead`: 84 beads, 59 used and 25 rejected, 43 s with reading.
  `2ch_40nm_bead`: 84 pairs, up–down mirrored, split 256; 70 used, 14 rejected; share 0.836, defocus offset
  35.4 nm, blur (75.6, 61.0) and (57.9, 75.8) nm; the transform 0.025 px RMS from SMAPpy's; the Zernikes
  against v1's, correlation 0.997 (main) and 0.9998 (secondary).  1.4 min on MPS, where it had failed
  (above), against 28 min on 4 cloud cores.

## M6: the chain's acceptance (October 2026, plan §6.5 and §9 M6)

- **Simulated beads → uipsf → spline → Spline 3D** (`test_pupil_spline.py`): 12 astigmatic beads drawn into
  an ADU stack with their pixels integrated 8 × 8, cut by `single_rois`, learnt by `calibrate_beads`,
  sampled by `spline_calibration`; 1000 frames over ±600 nm at 5000 photons.  The fitted z against the true
  z: slope 0.9986 (three seeds 0.998–1.000), intercept −0.1 nm; the photons 0.2 % above the bead average's
  of the same stack.
- **Spline 3D and uipsf's localisation on the same ROIs**: every slice of every bead fitted by
  `scoring.slice_fits` (the pupil model, from the beads' stack fits) and by Spline 3D on the exported spline
  (4 px larger than the ROI, so both see the same pixels).  Over ±600 nm: z 0.07 nm apart in the median and
  2.8 nm rms, against a CRLB of 3.4 nm at 40 000 photons; the photons in a constant ratio (the spline counts
  the light its box holds) to 0.6 %.  On beads drawn with the model's own pixel centres the two agree to
  1.6 nm rms and 0.4 nm in x, with no spline step from 10 to 50 nm making a difference: what is left is the
  lateral interpolation of the knots, a pixel apart (above, "How finely").
- **The sampling was wrong, and this found it.**  The spline sampled each pixel integrated over 4 × 4.  But
  the learning samples pixel centres (`VectorPSF(upsample=1)`, v1's default), so on a camera's integrated
  pixels the learnt blur takes the pixel's width: σ 35 nm learnt as 47.3, and √(35² + 110²/12) = 47.4.
  Integrating that model again counted the pixel twice: z slope 0.992, photons 1.2 % high, and 6.1 nm rms
  from uipsf's localisation with a ±7 nm bend in z.  `pupil.UPSAMPLE` is now the model's own sampling;
  "How finely" above still holds for a model whose blur does not hold the pixel.  On Zenodo `1ch_40nm_bead`
  (56 beads, 52 used, a Mac's GPU, σ learnt as 68 and 75 nm), the same comparison: at the model's own
  sampling Spline 3D and `slice_fits` agree to 0.6 nm rms (CRLB 2.5) with slope 0.9999 and the photon ratio
  constant to 0.02 %; integrated 4 × 4, 5.0 nm rms, a ±7 nm bend and slope 0.989.  Against the stage both
  localisers find a slope of 1.011, uipsf's own too: that is the model or the stage, not the spline (the
  4 × 4 spline's 0.999 was two errors cancelling).  The fit quality's median |centred error| there is 6.5 nm.  Learning with the pixels
  integrated (upsample ≥ 2) would make the blur the optics' own, at the cost of 4× the pixels per fit: not
  done.
- **Dual colour: the fit quality is the global fit** (`pupil.fit_quality`): each slice of a pair fitted
  by `GlobalSplinePSF` with x, y and z shared (`LINK_XYZ`), the photons free per channel, the link built
  from each ROI's centre and the learnt transform, as Spline 3D 2C builds it (`multichannel.build_link`).
  Before, each channel was fitted alone with its own half of the calibration, which never tried the
  transform or whether the two splines agree on z.  On 8 simulated ratiometric pairs (mirrored, ±600 nm,
  `test_smappy_dual.py`): z −0.2 nm from the truth in the median, 6.6 nm rms after each bead's offset, the
  ratio 0.297 for a share of 0.3, flat in z.  A biplane pair (350 nm apart) gives a ratio of 0.471 for a
  learnt share of 0.501, also flat in z: `positive_pair_models` takes each channel's share as the light
  its box holds at the main channel's focus, where the defocused secondary holds less.  That is the dual
  calibration's convention, the bead average's too, and not changed here.  On Zenodo `2ch_40nm_bead` (88
  pairs, 71 used, learnt in 70 s on a Mac's GPU, fit quality 3 s): median |centred error| 4.5 nm, 6.5 nm rms
  over ±600 nm, the ratio 0.837 for a learnt share of 0.838.  The global z is 1.0 nm rms from the bright
  secondary channel's alone (84 % of the light); the dim main channel alone wandered by 32 nm rms, which
  the former per-channel page showed as a second row of curves the data never meet.

## Which model choices can be fixed (`benchmarks/uipsf/real/model_choices.py`, plan §7.5 and §10)

Every variant is one bead calibration of the same ROIs (SMAPpy's adapter, `pupil.bead_rois`, 25 px),
with one choice changed from **base**: the form's defaults (`BeadSettings()`: order 6, magnitude free,
blur free), the z scale fixed at 1, bleaching of order 1 per bead, stage 1 to order 4, slices thinned to
50 nm, 20 % held out (`rejection.held_out`, the same beads for every variant).  Base runs the rejection;
every other variant gets its bead states as decisions, so all fit the same beads.  On a Mac's GPU (M-series,
MPS, torch 2.14), October 2026; `benchmarks/uipsf/results/model_choices.jsonl`, and
`model_choices.py --summary` prints the full table.  Base reproduces to the nat between invocations.

- *Δ train*: the training objective (nats) against base, the same beads.  A nested model can only lower
  it at its optimum: a positive value for a model that contains base means the fit ended in a worse basin.
- *Δ held out*: the held-out beads localised on the learnt pupil with every slice (`heldout_report`), the
  deviance in nats over all their pixels.  It does not reward parameters, only a better pupil.
- *z bias*: the held-out report's, the pupil model's slice fits against its stack fit (RMS over the central
  60 % of the range, nm).  *Spline*: Spline 3D on the exported spline (`pupil.fit_quality`), per slice the
  median over beads of the centred z error; RMS over the central slices for the held-out beads / the used
  ones.  The spline leaves the bead's size out, so on 40 nm beads a narrower model scores better here
  than it should (on the simulation the true model scores 5–7 nm, a blur fixed at 0 2.5–4).
- Data: Zenodo `1ch_40nm_bead` (56 beads after the dim specks: 43 used, 2 rejected, 11 held out; ~70 000
  photons per slice) and `2ch_40nm_bead` (88 pairs: 57, 13, 18), NA 1.43, n_imm 1.516, beads in water
  1.33, 600 nm (1ch) and 680 nm (2ch) as v1 ran them, 40 nm beads, `zenodo_camera.py`.  *sim*: 36
  astigmatic beads in three stacks drawn by uipsf's model through the adapter (Zenodo's camera, pixels
  and 50 nm slices; phase to n = 6, a radial magnitude Noll 4 = −0.15, σ 30 nm; 20 000 photons per
  slice, background 40), two seeds; the phase is compared with the truth (0.001 rad RMS for base).

| variant | 1ch Δ train / Δ held out | 1ch z bias, spline held/used | 2ch Δ train / Δ held out | 2ch z bias, spline held/used | sim Δ held out (2 seeds), z bias | σ 1ch (nm) |
|---|---|---|---|---|---|---|
| base | 0 / 0 | 5.4, 3.6 / 3.1 | 0 / 0 | 3.3, 6.6 / 5.1 | 0, 0; 2.8, 3.2 | (66, 73) |
| order 8 | −35 300 / −10 400 | **3.4**, 3.5 / 2.6 | −132 500 / −68 900 | **2.6**, 7.1 / 4.9 | +5.5, +3.8; same | (65, 73) |
| magnitude symmetric | +46 400 / +16 200 | 5.2, 4.6 / 4.3 | +297 800 / +162 200 | 4.0, 7.1 / 5.7 | 0, −2; same | (64, 75) |
| magnitude fixed | +243 200 / +92 100 | **21.3**, 23.7 / 23.2 | +2.05 M / +1.10 M | **30.2**, 20.4 / 20.3 | +6200, +5400; 22 | (62, 78) |
| order 8, symmetric | −6 100 / −900 | 3.5, 3.6 / 2.7 | +83 600 / +53 700 | 3.5, 7.0 / 5.2 | +3, −1; same | (64, 75) |
| blur fixed 0 nm | +429 700 / +157 000 | 20.5, 13.1 / 13.6 | — | — | +420, +380; 5.0 | (0, 0) |
| blur fixed 20 nm | +345 500 / +125 900 | 18.7, 11.7 / 12.2 | +1.03 M / +659 300 | 16.3, 13.6 / 13.6 | +130, +120; 3.5 | (20, 20) |
| blur fixed 40 nm | +162 900 / +58 700 | 14.1, 7.9 / 8.4 | +465 400 / +332 000 | 12.5, 11.0 / 11.0 | +190, +160; 4.7–5.3 | (40, 40) |
| z scale free | −5 300 / −3 300, s = 0.962 | 6.3, 13.4 / 13.2 (slope −0.037) | **+623 500** / +246 600, s = 0.957 | 9.8, 9.1 / 9.0 | 0, 0; s = 1.000, 1.001 | (65, 72) |
| λ +10 / +20 / +30 nm | −400 / +500 / +2700; held −900 / −1300 / −1200 | 5.6–6.0, 3.5 / 3.0 | — | — | +32…+400; σ falls to 0–9 nm at +30 | (64…59, 71…68) |
| NA −0.007 / −0.013 / −0.020 | −1900 / −2700 / −2300; held −700 / −900 / −600 | 5.5–6.0, 3.2–3.3 / 3.0–3.6 | — | — | +13…+220 | (66, 73) |
| bleaching order 2 | −38 100 / −26 700 | **3.9**, 4.4 / 4.2 | −123 700 / −29 000 | **2.2**, 5.8 / 3.7 | −4, −6; same | (65, 72) |
| per-slice photon factor | −10 800 / **+6 600** | 4.3, 4.2 / 4.1 | **+27.0 M** / +8.7 M | **80.5**, 80.0 / 79.1 | +1, +8; same | (65, 72) |
| photons free per slice | fails: `score_beads` reads `emitter.photons` | | fails | | fails | |
| order 8, bleaching 2 | −68 100 / −38 600 | **2.8**, 4.0 / 3.4 | **+170 000** / +84 900 | 7.9, 5.8 / 5.8 | +2, −2; same | (64, 73) |
| no stage 1 | 0 / 0 | the same | 0 / −8 | the same | 0; same | |
| stage 1 to order 2 | 0 / 0 | the same | **+27.8 M** / +9.1 M | 81, 430 / 431 | 0; same | |
| `max_dz` 100 nm | (fewer pixels) / −7 | 5.3, 3.5 / 3.1 | / +340 | 3.0, 6.4 / 4.7 | +3, −5; same | |
| `max_dz` 200 nm | / +120 | 5.2, 3.5 / 3.2 | / +1550 | 2.8, 6.4 / 4.7 | +6, +3; same | |

Times (MPS, after the first fit of a process, which compiles): base 12–14 s for 1ch and 57 s for 2ch;
order 8 about the same; `max_dz` 100 / 200 nm 8 / 9 s and 36 / 22 s.

What it says:

- **Order 8 is better on both real datasets, by far**: 10 000 and 69 000 nats on held-out beads, the
  pupil's z bias 5.4 → 3.4 and 3.3 → 2.6 nm, at no cost in time.  On the simulation, whose truth stops at
  n = 6, the extra modes cost 4–6 nats on the held-out beads and nothing in z.  The default 6 leaves real
  aberrations out.
- **The magnitude must be free, and asymmetric.**  *Fixed* is the worst choice everywhere: the z bias goes
  to 21–30 nm (22 nm on the simulation, where the truth has a radial magnitude and the phase is then off by
  0.026 rad).  *Symmetric* loses 16 000 / 162 000 nats on held-out beads at order 6, and at order 8 still
  29 000 / 216 000 against the free magnitude: the Zenodo data want the non-symmetric modes, which the
  dictionary (above) ties to phase above n_max or to the field.  Freeing them moves the phase by 0.014 rad
  RMS (2ch).  On the simulation free and symmetric agree, as they should.
- **No fixed blur reproduces the data.**  σ fits to (65, 73) nm on 1ch and (73, 59) on 2ch's main channel,
  and fixing it at 0, 20 or 40 nm costs 59 000–157 000 nats (1ch) and 0.33–0.66 M (2ch) on held-out beads
  and raises the z bias to 12–20 nm.  On the simulation the free σ comes back at the true 30 nm.  Whatever
  the 70 nm stand for (plan §10, 3), the model needs them.
- **The z scale: neither the NA nor the wavelength explains it.**  Freed on 1ch it goes to 0.962, gaining
  5300 nats (3300 held out); then the spline's z is 3.7 % shorter than the stage's (the slope).  A lower
  NA recovers at most 2700 of the 5300 (at −0.013, with s fixed), a redder emission 400 (+10 nm) and less
  beyond; on the held-out beads both give ~900–1300.  So neither is the cause alone.  On 2ch the free z
  scale also goes to 0.957, but the fit ends 624 000 nats *worse* than base, a model that contains it:
  the solver did not find its optimum (plan §10, 4).  On the simulation (true s = 1) the free s stays at
  1.000 and gains nothing: no false alarm.
- **Bleaching of order 2 helps real beads and costs simulated ones nothing**: 27 000 / 29 000 nats held
  out, z bias 3.9 and 2.2 nm.  The per-slice photon factor overfits on 1ch (better in training, 6600
  nats worse held out) and wrecks 2ch (σ 33 nm, z bias 80 nm: a trap).  A free count per bead and slice
  (`PerObservation`) cannot run in `learn_beads` at all: the bead scores read `emitter.photons`.
- **Combinations are where 2ch breaks.**  Order 8 with bleaching 2 adds up on 1ch (−68 000 / −38 600, the
  best z bias, 2.8 nm) but on 2ch ends 170 000 nats worse than base, though each alone gains over
  120 000.  Three of the richer 2ch models (this one, the free z scale, the slice factor) landed in worse
  basins; every 1ch and simulated fit was consistent.
- **The first stage is not needed on these data, and order 2 is a trap.**  No stage 1, or stage 1 to
  order 4, give the same fit to the nat on all four datasets; to order 2 on 2ch it ends with z off by 430 nm.
- **Thinning to 100 nm costs nothing measurable**: on the held-out beads (judged with every slice) −7 and
  +340 nats of 0.23 M and 0.92 M, the z bias the same or lower, 1.6× faster on 2ch; 200 nm costs 120 and
  1550 nats, still the same z bias, 2.6× faster on 2ch.
- Not tested here: rejection's k, the held-out fraction, the bead diameter, upsampling, and n_med (the dictionary
  above covers it on simulations).

### The z scale and the magnitude, drift and the blur, and fits started from a simpler one

Three questions the table above left (October 2026, the same script, the same beads; the fits marked *from*
start at another variant's solution through `start_values`, past stage 1).

| variant | 1ch Δ train / Δ held out | 1ch s, σ (nm), z bias | 2ch Δ train / Δ held out | 2ch s, σ, z bias | sim (true s = 1): s, Δ held out |
|---|---|---|---|---|---|
| s free, magnitude fixed | +68 400 / +22 800 (−174 800 against fixed s) | **0.920**, (61, 72), 5.4 | +579 900 / +272 900 | **0.897**, (70, 64), 4.8 | **0.929**, +3400 |
| s free, magnitude symmetric | +44 000 / +13 800 | 0.968, (64, 75), 6.0 | +293 400 / +154 600 | 0.964, (72, 64), 4.5 | 1.000, 0 |
| s free, magnitude free, from base | −5 300 / −3 300 | 0.962, (65, 72), 6.3 | −43 100 / −27 400 | 0.948, (72, 57), 4.3 | 1.000, 0 |
| order 8, s free, from order 8 | −36 300 / −11 100 (−1 000 against order 8) | 0.977, (64, 73), 3.9 | −143 100 / −75 000 (−10 600) | 0.966, (72, 58), 2.7 | 0.999, +5 |
| order 8 + bleaching 2, from base | −68 100 / −38 600 | 1, (64, 73), 2.8 | **−243 500 / −91 600** | 1, (72, 59), **1.9** | 1, +2 |
| drift shared, from base | −17 900 / −4 800 | 1, **(62, 71)**, 2.9; drift (10, 15) nm | −99 200 / −53 300 | 1, **(71, 57)**, 1.9; drift (7, 17) | 1, +13; drift (1.4, 1.1) |
| drift per bead | −7 600 / −4 000 | 1, (65, 73), 5.3; drift (5.6, 4.5) | −50 300 / −24 800 | 1, (73, 59), 3.2; drift (8.7, 8.5) | 1, −197; drift (2.1, 2.1) |
| drift per bead, σ fixed 20 nm | +335 400 / +120 400 | 1, (20, 20), 18.6 | +966 000 / +627 200 | 1, (20, 20), 16.1 | 1, −71 |

*Drift shared*: uipsf's `geometry.drift`, one lateral and axial shift per slice for every bead.  *Drift per
bead*: `BeadDrift` in the script, a lateral shift per bead and slice with the same 5 nm prior, which bounds
what any drift between frames can do (one per file, the physical one, is 1440 shared parameters for 1ch,
more than MPS takes in one Jacobian; plan §10, 7).  Fresh, the shared drift ended 70 000 (1ch) and 428 000
(2ch) nats *worse* than base, as did 2ch's free s (+624 000) and order 8 with s free (+669 000); from the
simpler fit each gains.

- **A magnitude the model lacks makes a z scale.**  On simulated beads whose truth has s = 1 and a radial
  magnitude, a fit with the magnitude fixed asks for s = 0.929; with it free, 1.000.  On Zenodo s follows
  the magnitude the same way: 0.920 / 0.897 fixed, 0.968 / 0.964 symmetric, 0.962 / 0.948 free at order
  6, 0.977 / 0.966 free at order 8, where 1ch gains only 1000 nats from it.  So most of the z scale is the
  pupil's amplitude, not the piezo; what 2ch still asks for at order 8 is 10 600 nats.
- **Drift between frames is not the blur.**  A drift per bead and slice fits 5–9 nm and leaves σ where it
  was; with σ held at 20 nm the drift cannot take its place (16–19 nm z bias).  The shared drift, started
  from base, fits 10–17 nm per slice, takes σ down by 2–4 nm and gives the lowest z bias of any single
  change (2.9 and 1.9 nm): a real stage motion common to the beads of a frame, but not 70 nm of blur.  On
  the simulation (no drift) the drifts stay at 1–2 nm.  What is left is blur within the exposure or a
  mismatch of the model (plan §10, 3).
- **Richer models need the simpler one's fit as their start.**  Every fresh 2ch fit that ended worse than
  a model it contains reached the expected gain when started from that model's solution; on 1ch and the
  simulation the start changes nothing.  Order 8 with bleaching of order 2, from base, is the best fit
  measured on 2ch: −91 600 nats held out, z bias 1.9 nm.

## Is the blur the microscope's?  The lab's own beads, M2 and M5 (October 2026, plan §10, 2 and 3)

On Zenodo the model learns an extra blur σ ≈ (67, 75) nm and a free pupil magnitude; whether they belong
to the microscope or soak up model mismatch was open.  `benchmarks/uipsf/real/lab_beads.py` learns nine of
the lab's 2026 bead calibrations, five from M2 and four from M5 (no M6 stacks exist), through SMAPpy's
headless path: `pupil.run_calibration`, the camera as `camera_for` resolves it, the beads `single_rois`
finds, `BeadSettings(zernike_order=8, magnitude="free", blur="free")` with 100 nm beads; then
`pupil.fit_quality` and the z-scale probe on the used beads.  Optics from the user: M2 NA 1.43, oil 1.516,
116 × 127 nm; M5 NA 1.50, oil 1.518, 105.6 nm; TetraSpeck in water at 676 nm.  The stacks and their
metadata: `docs/uipsf/microscopes.md`.  Results: `benchmarks/uipsf/results/lab_beads.jsonl`; the figure:
`lab_beads_figure.py`.  Each run took 7–15 s on a Mac's GPU for M2 and 0.3–1.1 min for M5, whose pupil
(NA 1.50 under oil of 1.518) needs 128 samples where M2's needs 64 and only fits 10 GB with the solver
chunked one bead at a time (`--chunk 1`; the headless path does not chunk).

**The pixel first.**  M2's astigmatic path has 116 × 127 nm pixels, and the camera changed in July from the
Evolve to an iXon mounted 90° turned: with the same beads the likelihood picks 116 × 127 for the Evolve and
127 × 116 for the iXon, by 28 000 and 38 000 nats, and the square 127 nm SMAPpy's database gives moves σ by
21 nm along the wrong axis (`lab_beads_pixel.jsonl`).  The runs below use each camera's own orientation.

σ as learnt (± CRLB), with the pixel's share taken out (√(σ² − p²/12): uipsf learns at pixel centres, so the
blur holds the pixel's width; 0 where σ is below it), and the same with the z scale free; the magnitude's
RMS over the radial (m = 0) and the other modes, with the z scale fixed / free; phase in rad (CRLBs ≤ 0.001);
the atlas's mean deviance; the probe's z scale and its gain in nats (threshold 12); the fit quality's median
| RMS centred error (nm) over ±600 nm.

| | acquisition | camera | beads | σx, σy learnt (nm) | pixel out | z free | magnitude radial | other | Z(2,2) | Z(2,−2) | Z(4,0) | Z(6,0) | deviance | z scale (gain) | fit quality |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M2 | 260622_AA_BeadsCalZ_638 | Evolve | 14/15 | 75.8 ± 0.1, 74.0 ± 0.1 | 68, 64 | 67, 63 | 0.18 / 0.12 | 0.03 / 0.03 | −0.67 | +0.02 | −0.08 | −0.06 | 2.05 | 0.958 (4325) | 3.9 / 7.2 |
| M2 | 260829_AA_BeadsCalZ_638_SingleMode | iXon | 11/11 | 67.2 ± 0.1, 53.5 ± 0.1 | 56, 42 | 56, 41 | 0.16 / 0.11 | 0.04 / 0.05 | +0.55 | −0.04 | +0.19 | +0.03 | 2.43 | 0.967 (3211) | 4.2 / 6.7 |
| M2 | 260904_AA_BeadsCalZ_638_SingleMode | iXon | 11/12 | 64.4 ± 0.1, 52.4 ± 0.1 | 53, 40 | 52, 39 | 0.18 / 0.12 | 0.06 / 0.07 | +0.54 | −0.02 | +0.15 | +0.01 | 2.23 | 0.957 (4152) | 4.4 / 7.8 |
| M2 | 260915_AASJ_BeadsCalZ_638_665LP | iXon | 18/24 | 85.3 ± 0.1, 59.6 ± 0.1 | 77, 49 | 76, 48 | 0.15 / 0.09 | 0.05 / 0.05 | +0.56 | −0.04 | +0.20 | +0.04 | 2.29 | 0.966 (5481) | 6.4 / 9.8 |
| M2 | 261012_FF_beadscalib | iXon | 22/23 | 91.2 ± 0.1, 65.7 ± 0.1 | 83, 57 | 83, 56 | 0.10 / 0.07 | 0.04 / 0.04 | +0.54 | −0.05 | +0.26 | +0.06 | 2.28 | 0.984 (2249) | 4.4 / 8.7 |
| M5 | 260205_HL_beatcalibration_z_640 | Fusion | 8/9 | 30.5 ± 0.2, 26.1 ± 0.2 | 1, 0 | 9, 0 | 0.26 / 0.20 | 0.05 / 0.05 | +0.37 | −0.03 | +0.41 | +0.25 | 2.60 | 0.943 (6121) | 8.6 / 13.6 |
| M5 | 260818_PM_beadsCal | Fusion | 19/20 | 42.9 ± 0.1, 30.9 ± 0.1 | 30, 5 | 31, 6 | 0.28 / 0.15 | 0.09 / 0.09 | +0.55 | −0.12 | +0.19 | +0.16 | 3.60 | 0.893 (39300) | 8.5 / 15.6 |
| M5 | 260826_AA_beadsCalZ_640_new | Fusion | 16/17 | 44.4 ± 0.1, 30.9 ± 0.1 | 32, 5 | 32, 4 | 0.32 / 0.31 | 0.12 / 0.15 | +0.71 | −0.17 | +0.43 | +0.32 | 5.43 | 0.975 (6740) | 12.1 / 22.4 |
| M5 | 260901_MA_BeadsCalZ_20nm_-1to1 | Fusion | 22/22 | 38.0 ± 0.1, 29.6 ± 0.1 | 23, 0 | 24, 0 | 0.22 / 0.16 | 0.04 / 0.04 | +0.64 | −0.23 | +0.15 | +0.15 | 4.22 | 0.945 (19910) | 8.9 / 14.9 |

**σ is the microscope's.**  With the pixel taken out, M2 blurs by 40–83 nm, M5 by
0–32: the two never overlap, while on one microscope the acquisitions spread by up to 30 nm.  The Evolve on
M2 learns (76, 74) nm, as on Zenodo's (68, 75) from the same microscope and camera.  The iXon's blur is
anisotropic, 53–83 nm along x against 40–57 along y; the Evolve's on the same microscope is not, but it was
recorded before July's realignment (below), so camera and optics changed together and these stacks cannot
tell which made the difference.  M5's sCMOS is anisotropic along x too: 23–32 nm (1 in February, 8 beads), against y at or below
the pixel's own share, so an EMCCD's charge spread cannot be the whole story; a dichroic's σx ≠ σy (the
simulations of §10, 2) can.  The CRLBs (≤ 0.2 nm) are far below the spread between acquisitions, so
that spread is not noise: what varies is the sample or the day.  Freeing the z scale leaves σ within 1 nm (one M5 run, 8 nm): σ does
not trade with it.

**The magnitude is larger on M5 and mostly radial on both.**  Radial RMS 0.10–0.18 on M2, 0.22–0.32 on M5;
the non-symmetric part 0.03–0.06 on M2, 0.04–0.12 on M5.  The maps (the figure) are bright in the centre
and fall to the rim, M5's more strongly: the pattern the dictionary of §10, 2 gives to an amplitude error
(an NA lower in effect than nominal, a soft edge, the aplanatic factor), not to missing phase.  It does
trade with the z scale: freed, the radial RMS drops by 23–46 % (M5 260826: 3 %), so part of the radial
magnitude stands in for the z scale, as on Zenodo.

**Every stack asks for a z scale, and the model does not fit at the noise.**  The probe's z scale is
0.89–0.98 with gains of 2 000–39 000 nats (threshold 12), and the atlas flags every group, at a mean
deviance of 2.0–2.4 on M2 and 2.6–5.4 on M5 (Zenodo: 1.4).  An effective NA below nominal acts as a z
scale (§10, To investigate, 1) and makes the magnitude fall off radially; on M5, NA 1.50 within 0.018 of
the oil's index is the likeliest candidate, and it would also explain M5's worse fit quality (8.5–12 nm
median against 3.9–6.4).  Not tested here: an NA scan is the next run.

**Phase.**  Astigmatism Z(2, 2) is +0.54 to +0.56 rad on M2's iXon (−0.67 on the Evolve, turned 90°) and
+0.37 to +0.71 on M5, with oblique astigmatism Z(2, −2) up to −0.23 on M5 only.  Spherical Z(4, 0) is +0.15
to +0.26 on M2 since July and −0.08 before; M2 was realigned then (folders `260720_FR_spherical_M2`,
`260727_FR_sphericalAdj_M2`, with the camera change).  M5 has the most spherical, Z(4, 0) up to +0.43 and
Z(6, 0) up to +0.32, as a high NA into water would give.

**Answer.**  σ differs between M2 and M5 by more than between acquisitions on either; it is specific to
the microscope (on M2, to its state since July's camera change and realignment), and not a sink for
the z scale.  Its anisotropy, along x on both, is the next thing to explain.  The magnitude differs too (M5's
radial part is about twice M2's), but its radial part partly absorbs the z scale and the effective NA,
which the model does not yet separate: a physical magnitude needs the NA probe of §10, 2 first.

## How a bead fit starts (October 2026, plan §10, 5; `benchmarks/uipsf/real/starts.py`)

Today's start is the pupil at zero, each bead at its brightest slice and the transform from the pairing's
centroids.  The study first gave fits pieces of their own answer, to bound what a better start could buy,
then tried the two candidates: a previous model of the same microscope and elliptical Gaussians per slice
(`model/astig.py`).  Every start ran on the cold fit's bead states, so objectives compare; rows in
`benchmarks/uipsf/results/starts.jsonl` (sim, Zenodo, M2) and `starts_sim2.jsonl` (two simulated channels).

**One channel never needed a better start.**  The cold fit reached the best optimum on 5 simulated
datasets (`model_choices.simulated`), Zenodo 1ch and all five M2 acquisitions.  Its own final values as the
start (the ideal previous model) take 35–50 % off the time, the stage-1 part of it; the astigmatism alone
(the cold fit's or the truth's Noll 5 and 6) and the Gaussian start (`gauss`: z, x, y and Noll 5/6) take
nothing off: stage 1 still needs 12–14 iterations to place the beads and the low modes together.

**A previous model: into stage 1, not instead of it.**  Each M2 acquisition from each of the other four
(the 665LP one among the 676/37: the filter change made no difference):

| previous model | same camera (12) | across July's camera change (8, 0.26 rad apart) |
| --- | --- | --- |
| replacing stage 1 (`learn_beads(start=)`, today's *start from*) | 0.77 of cold's time, all at the optimum | 1.8 of cold's time; one +159 000 nats |
| into stage 1 (`learn_beads(start=, start_stage1=True)`) | 0.69 (0.49–0.81), all at the optimum | 0.59 (0.51–1.0), all at the optimum |

Skipping stage 1 frees every mode at once from a pupil that may be wrong (another camera turns the
astigmatism by 90°), the trap stage 1 exists for (`workflows/beads.py`); started inside it, the previous
model's low modes move with the beads and the higher ones wait.  The 665LP acquisition started the
676/37 ones as well as they started each other, so no wavelength rescaling was needed there.

**Two channels: the transform is the start that matters.**  Simulated pairs (12 beads, biplane and
mirrored ratiometric, seeds 0–4): the centroid pairing starts 0.37–0.59 px off and every cold fit reaches
the optimum; moved 1.5 px more (2.4–2.6 px off) the ratiometric pairs failed 3 times in 5, at 4.5 px every
fit did (10 of 10, +86 000 to +208 000 nats, the secondary pupil bent to take the misplacement).  A true
transform saves no time.  The Gaussians' positions (each bead's mean over the slices near its focus, in
each channel, a projective fit: `gaussian_start`'s ``transform``) start 0.11–0.25 px off, 2–3 × closer than
the centroids, and every fit from them reached the optimum.

Zenodo 2ch (71 pairs, n_med 1.33), before the fixes of "Why Zenodo 2ch stalled" below, which every start
now reaches the same optimum after (2.98239 M, below this paragraph's best): the cold fit ends 22–26 M nats
above the best, stage 1 stopping after 4 iterations (the stall of roadmap item 4).  From the transform the cold fit itself ends with, or from the
Gaussians', it reaches the best (to 70–110 nats over three runs, in 52–80 s); the astigmatism into stage 1
as well stalled again (+13 M), the angled Gaussian's start ended +1 000.  Which basin the stalling stage 1
falls into depends on small differences of path (the same start gave +0 and +113 nats in two runs):
the start shifts the odds, the stall itself is the solver's or the model's to fix -- it was both the start's
backgrounds and the solver's (below).

**The estimator** (`model/astig.py`).  Per slice the spot's covariance; through focus D = C_xx − C_yy and
2C_xy are linear in the defocus (σ²_u − σ²_v = 4σ₀²c·z/d² in the astigmatic width model), so each bead's z
is where they cross zero and their slopes are the astigmatism, matched to the slopes the same estimator
reads from the model's own noise-free PSFs (so its biases cancel).  Weighted by each slice's precision
(N_eff / (C_xx² + C_yy²)), Huber per bead, the window started at the brightest slice: started at the
smallest spot it failed with 0.4 rad of spherical, where a fit far from focus collapses onto one lobe.
- *Estimators:* SMAPpy's `GaussXY` (C++, axis-aligned, < 1 s for 70 beads × 41 slices), an angled Gaussian
  (torch, 7 parameters, 20–40 s) and adaptive moments (0.2 s).  On pure astigmatism all three recover it
  (bright beads: 0.93, 0.91, 0.93 for 0.9 rad); moments put the bead z 75–150 nm off as soon as coma is
  present; only the angled fit sees Noll 5.  The lab's and Zenodo's astigmatism is Noll 6 (Noll 5 below
  0.02 rad: the cylindrical lens sits along the camera's axes), so **an angle in SMAPpy's fitter is not worth adding**.
- *Amplitude:* 84–86 % of the learnt Noll 6 on Zenodo (−0.48 for −0.56; 2ch −0.39, −0.42 for −0.46, −0.49),
  0.5–0.8 on simulations with 0.4 rad of spherical and a radial magnitude (Noll 4 = −0.15), which change
  how fast the spot widens and are not in the start.  Below about 1 000 photons per slice over 80–150
  background the slopes are noise.
- *Bead z:* within 5–15 nm (bright) and 15–30 nm (dim) of the truth, with a common offset of up to 60 nm
  where spherical shifts the focus.

**Decided from it and built** (plan §10, 5): `calibrate_beads` takes a previous model into stage 1 and
starts a pair's transform from the Gaussians' positions (above, "The calibration's entry point"); the
Gaussian astigmatism and z are not used as a start.

## Why Zenodo 2ch stalled (October 2026, roadmap item 4)

The cold fit of `2ch_40nm_bead` (71 pairs, n_med 1.33) stopped stage 1 after 4 iterations, 70.06 M nats
from a start of 70.13 M, and ended 22–26 M above the best.  Three things combined, each found in stage 1's
history (objective, α, evaluations, damping, step per iteration) and fixed:

1. **The start put backgrounds at softplus' floor** (`model/start.py`).  Channel 0 is dim: its border
   median is around 11 photons and moves in steps of the camera's gain, 4.7 photons.  Its minimum over 40
   slices, the start's background, was 0 or below for 50 of 88 beads and was clamped to 10⁻³, where the
   softplus's d(value)/du is 10⁻³.  The start now floors it at one photon (slope 0.63), `BACKGROUND_FLOOR`.
2. **The saturation guard shortened every parameter's step for one** (`solve/lbfgs.py`).  The first
   Gauss–Newton step drove three of those backgrounds further down; `_saturates` refused any step that
   shrinks a derivative more than 100-fold, and the line search quartered α for the whole step until it
   did not: 6 quarterings without an evaluation, α = 2·10⁻⁴ for all 71 beads and the pupil, the next
   iteration 9 quarterings and no step at all.  Then a step at α ≈ 4·10⁻⁶ moved no parameter by 0.1 of
   its standard error and stage 1's step test (`STAGE1_XTOL`) stopped it as converged.  Now only the
   components that would saturate are quartered (`_held_back`, zero after 8 tries); the rest keep the
   full step.
3. **The gradient was wrong where the pupil magnitude is negative** (`model/psf.py`).  1 + Σ c_j Z_j dips
   below zero at the rim once magnitude coefficients reach −0.1 to −0.2, and `torch.polar`'s backward
   (torch 2.14) flips the gradient's sign there while its forward mode (the Jacobian) and finite differences
   do not.  `value_and_grad` then disagreed with `normal_equations` by up to 3 000 nats per unit in every
   magnitude coefficient: each L-BFGS step after a rebuild failed its line search and the damping
   ratcheted ×10 per refresh, until a small simulated fit stopped 1 400 nats above the optimum, "converged".
   The pupil is now `polar(1, φ) · magnitude`.

| code (cold start) | stage 1 | final objective | time |
| --- | --- | --- | --- |
| before | 4 iterations, *step* | 25 992 485 | 62 s |
| the polar fix alone | 4, *step* | 25 762 666 | 53 s |
| the floor alone | 22 | 2 982 389 | 62 s |
| the polar fix and the guard, no floor | 35 | 2 982 389 | 135 s |
| all three | 22 | 2 982 390 | 66 s |

The floor removes the cause on this data, the guard keeps a parameter that reaches its bound mid-fit (the
M7 backgrounds, 11 photons to 0) from holding back the rest, and the polar fix matters wherever the
magnitude goes negative, Zenodo or not.  The step test was left as it was: requiring a gain below `tol` as
well cost stage 1 17 more iterations here.  (It now asks for `STALL_GAIN`, a nat, not `tol`: below.)

**A short step is not convergence** (17 December 2026, `solve/lbfgs.py`).  It can also mean that the line
search, which has one length for every emitter, is held near zero by a few.  M5's AF647 sweeps (2D, 3000
molecules) did that: stage 1 stopped on the step test with 25 570 nats to gain, "converged".  In a run the
rejection then dropped the strays and stage 2 converged, so the calibration was sound; with the rejection off,
two halves of the molecules stalled at different points and their pupils disagreed.  On a short step, and when
the damping runs out ("no decrease"), H is now rebuilt, and if it predicts more than `STALL_GAIN` (or what ``xtol`` for every parameter amounts to, for
stage 1's loose test) each emitter is refitted alone (`BlockLM`) and the joint fit goes on, up to
`MAX_STALLS` times or until a refit gains nothing; then it ends as "stalled", not converged, and the
calibration window warns when that is the final fit (`FitResult.unfinished`).  It is no cure for molecules
that are lost: with the rejection off, one half of M5's molecules came through stage 1 after 3 refits and
converged, the other ended 26 nats up after 300 iterations, and said so.  In a run, stage 1 on M5 still ends
"stalled" (12 613 nats, refits gaining nothing), the rejection takes the strays out, and stage 2 converges in
every round to the pupil of before (Z40 0.409, Z60 0.247 rad); M2's 3D sweeps likewise.

**What it changes.**  Every start now reaches the same optimum, 2 982 389 ± 1 nats (`starts.jsonl`, run
2026-10-21): cold in 66 s, the Gaussians' start (`gauss`) in 35 s, its positions in 37 s, its transform
alone or the cold fit's final transform in 52–69 s.  The "best" of the start study above, 3.0346 M, was
52 000 nats short: those fits started from the same floored backgrounds and kept many of them there.  So
the transform start was never what prevented the stall; it changed the first steps' direction enough to
miss the three saturating backgrounds.  n_med 1.35 (v1's) stalled in stage 1 the same way (70.08 M) and
escaped in stage 2 by chance (3.065 M); with the fixes it ends at 3.013 M, 31 000 nats worse than 1.33:
the data prefer water.

Found on the way: the Zenodo 2ch folders `Pos0_..._Z_1` and `Pos1_..._Z_1` hold the `..._Z_2` file, the
same bytes as the `_Z_2` folders', so 12 of the 88 beads are copies of others (stacks 0 and 1, 4 and 5;
beads 3 and 9 have the same data).  Every number on 2ch above includes them; left as they are (decided
2026-10-21), a later study may leave one copy out.

## M5, step 1: the in situ fit on cut regions (October 2026, plan §9 M5)

The core of in situ learning, before detection: each emitter's region in, the pupil, the focus and every
emitter's height out, with the sign of the even aberrations checked.

- **`model.InSituGeometry`**: `emitter.xyz` holds x, y and the height h above the coverslip; the shared
  `geometry.focus` (prior N(f₀, 500 nm)) is the focal plane's height.  It returns four coordinates per
  observation, (x, y, z_k − f, h); `ForwardModel` passes the fourth to the PSF as `depth_nm` (per emitter
  and observation now), and `emitter_linearisation` adds its tangent factor 2πi k_z,med.  So both the
  emitters' heights and the focus keep the linearised Jacobian columns: the in situ normal equations
  equal the JVPs' to 1e-10 (`test_insitu.py`).
- **`workflows.insitu.learn_insitu`**: every emitter localised on the starting pupil from heights every
  150 nm over ±900 nm about the height in focus, f·n_med/n_imm, the best kept (`localise_from_heights`);
  then `learn_beads` with `start_stage1` (low orders first, the beads' rejection); then the twin test
  (`twin_fit`): the learnt pupil's twin, every emitter localised on it again, fitted, and the optima
  compared.  ±10 nats (`TWIN_DECISIVE_NATS`) decides; the sign the start gave is kept and a preference
  for the twin is a warning (`InSituCalibration.warnings`).

**Measured** (simulated, 40 emitters 0–1000 nm deep, one frame each, 3000–6000 photons, NA 1.43 oil into
water, astigmatism 0.7 rad with coma and spherical, focus 720 nm started at 600; 4 CPU cores, ~9 s):

| start | phase | focus | heights | twin test |
| --- | --- | --- | --- | --- |
| astigmatism +0.4 (right sign) | every mode within 1.5σ of the truth | 610 nm, σ 82 | −80 nm in common, 19 nm rms about it | agree, +62 nats |
| astigmatism −0.4 (wrong sign) | the twin: astigmatism −0.69, spherical (Noll 11) +0.28 to make up for the mismatch | 664 nm, σ 114 | mirrored | prefer twin, −54 nats: warns |

The focus and all heights move together, nearly degenerate (the focal shift n_med/n_imm): the heights
relative to each other are well determined, their common offset only to the focus's CRLB.  That is what
the coverslip edge (plan §9 M5) is to pin, and part of the depth, n_med and spherical study.  Held-out
emitters are not in this step: the beads' held-out report fits slices of a stack, which a single frame
does not have; the in situ one comes with selection (step 4).

## M5, step 2: linked blinks (October 2026, plan §9 M5; `benchmarks/uipsf/synthetic/linked_blinks.py`)

A blink seen in K frames is one emitter: `InSituGeometry` gives every frame its one position, and
`PerObservation` its photons per frame.  The start needs nothing new (`rough_start` already places an
emitter once over its frames); `localise_from_heights` now starts every intensity model through the
batch's start, `PerObservation` takes a start per frame ([E, K]), and the emitters' photon score is their
mean per frame (`score_beads`).  Four linked frames halve the height's CRLB, as four times the light
should (`test_insitu.py`).

**Localisation on the true pupil**: 60 emitters 0–1500 nm deep, focus 600 nm (in focus at ~530), 3 frames
each, localised linked and frame by frame; the fraction within 100 nm of the true height and the median
error (`linked_blinks.jsonl`, 2026-10-21):

| photons per frame | distance from focus | linked: within 100 nm | median | single frames: within 100 nm | median |
| --- | --- | --- | --- | --- | --- |
| 500 | 0–300 nm | 94 % | 19 nm | 81 % | 45 nm |
| 500 | 300–600 nm | 57 % | 36 nm | 44 % | 240 nm |
| 500 | 600–1000 nm | 14 % | 650 nm | 5 % | 920 nm |
| 1500 | 0–300 nm | 100 % | 11 nm | 96 % | 15 nm |
| 1500 | 300–600 nm | 93 % | 21 nm | 77 % | 34 nm |
| 1500 | 600–1000 nm | 50 % | 110 nm | 19 % | 380 nm |

Linking matters where the decision was made for it: 300–1000 nm from focus it places 1.2–3 times as many
emitters.  What it cannot rescue, the dim ones far from focus, is mislocated by hundreds of nanometres,
far beyond the CRLB (77–170 nm): a localisation that ends on the wrong side or in a local minimum, from
heights 150 nm apart, in a 13-pixel region the spot outgrows.  Selection (step 4) has to keep those out.

**Learning** (`learn_insitu`, 30 blinks × 3 frames at 1500 photons per frame, start astigmatism +0.4,
focus 720 nm started at 600): linked and the same 90 frames alone learn the pupil equally well, phase error
0.016 rad rms against a CRLB of 0.016 for both; 20 s against 25 s, and 4 of the 90 single frames rejected.
The focus came back 590 ± 114 and 553 ± 111 nm (the degeneracy of step 1), the twin test agreed (+56, +52
nats).  So linking pays in localisation, the start, selection and the rounds, not in the joint fit, where
the shared pupil already holds each frame in place.

## M5, step 3: simulated blinking movies (October 2026, plan §9 M5; `uipsf/movie.py`)

`movie.simulate_movie(model, shared, MovieSettings)` makes the test data of the steps to come: whole
frames of molecules blinking at random places and heights, with a truth table (`MovieTruth`: frame,
molecule, blink, x, y, height, photons).

- *Molecules* uniform over the field, heights uniform in a range, a fraction exactly on the coverslip
  (`on_coverslip`, for the edge that is to pin the focus).
- *Blinking* is SMAPpy's model (`smappy.simulate.kinetics.blink` and `emission`), not a second one:
  continuous-time on, off and bleaching, a frame's photons by the time on in it.
- *Illumination*: a Gaussian profile on the molecules' photons, not on the background.
- *Spots*: the model's own PSF, pupil, blur and focus through `InSituGeometry`, rendered in a region of
  `spot_px` (25) pixels about each spot's pixel; flat background, Poisson noise, optional read noise.
  Frames are photons.

**A spot cut from the movie is the fit's μ** for that emitter (`test_movie.py`), up to the fit region's
circular blur: an 11-pixel region is 0.2–0.6 % of the peak off at its edges, under 10⁻⁴ in its centre;
renders in 25 and 41 pixels agree to 10⁻⁶.  An emitter in water imaged at NA 1.43 puts only ~60 % of its
"photons" in the frame: the normalisation counts the supercritical light of an emitter at the coverslip,
which one in the sample never emits.  Photons in the truth are therefore the model's, and a detection's
photons will be ~0.6 of them away from the coverslip.

**Size and density** (128 × 128 pixels, 1000 frames, 5000 ± 2500 photons per blink over 1.5 frames,
3 blinks each, P = 64, 4 CPU cores): 2000 molecules give 15 spots per frame (0.06 µm⁻²), 32 % of them
with another within 1.5 µm, in 2.6 s; 6000 give 45 per frame (0.19 µm⁻²), 70 % with a neighbour, in
5.8 s.

## M5, step 4: detection and selection (October 2026, plan §9 M5; `smappy/calibrate/insitu.py`)

A blinking movie in photons to the blinks `learn_insitu` learns from, in SMAPpy (detection and the
fitters are SMAPpy's, src/uipsf/CLAUDE.md), torch-free; `InSituROIs.batch()` makes the `uipsf.Batch`.
The steps as the plan decided them, with what the simulated movies changed:

- **Background**: a sliding median over 21 frames per pixel.
- **Detection**: DoG at σ 1.2, 2 and 3 px; a candidate is kept on its absolute significance (photons
  above the background in a disc of radius 2σ against the background's Poisson noise, ≥ 6).  An in-focus
  and a defocused molecule of the same photons are both found where the defocused one's DoG peak is
  under 0.2 of the other's, below v1's relative threshold (`test_insitu_rois.py`).
- **The first fit**, SMAPpy's elliptical Gaussian in a 15-pixel region.  *Found on the movies:* a
  defocused, astigmatic spot has several local maxima, and a secondary one sums the molecule's own
  photons, so it passes the significance test; half the detections were such, each rejecting its own
  molecule as an overlap.  Detections whose Gaussians meet within 2 px are one molecule.  And a quarter
  of what remained were Gaussians spread over the background (σ ~11 px against 2.7 for molecules), each
  rejecting everything within 3σ: a fit wider than a third of the region is no detection.  With both,
  96 % of the detections are molecules.
- **Blinks**: SMAPpy's `group.connect`, no dark frame, the precision test with a floor of 0.5 px (the
  Gaussian's CRLB, ~0.09 px, understates a fitted Gaussian's scatter on a PSF that is not one, ~0.2 px,
  and split blinks).  A blink's frames are **summed** into one region about their mean position: Poisson
  with mean (ΣN_k)·I + K·b, the read noise K times; K = 1 for every emitter, no padding.
- **Overlaps** by 3σ of each spot, masks, photon steps (inner frames by more than 2×), as decided.
- **Selection**: z proxy σx² − σy² (or σx² + σy²), 21 bins over its 1–99 % range, shape outliers out
  (3 robust sds of σx², σy² in the bin), a random draw from the factor-3 brightness window below the
  bin's 90th percentile, 10 % of the draw held out.  Every blink keeps its state and reason.

**On a simulated movie** (128 × 128 px, 600 frames, 600 molecules 0–1400 nm deep, 10 % on the
coverslip, focus 700 nm, Gaussian illumination of FWHM 160 px; astigmatism 0.7 rad with coma and
spherical): 5725 detections, ~1400 blinks; ~510 rejected as overlaps, ~515 outside the brightness window,
~86 for their shape; 230–280 used.  `learn_insitu` on them, started from astigmatism +0.4: every phase
mode within ~2σ (σ 0.003–0.008 rad), the focus 717 ± 30 nm, the twin test +832 nats; 6 s for the
selection, ~60 s for learning (4 cores).  The used blinks are molecules, 95 % within 3 px of one; spots
600–700 nm from focus (σ 4–5 px) are placed 2–4 px off by the Gaussian, truncated by the region.  Their
region is still about the molecule and the pupil fit places it; a larger region (17–21 px) would serve
those spots better, to measure with real data.

**Frames, not summed blinks, are fitted** (decided October 2026, after the above): each selected frame
is its own region about its own position (`InSituSettings.unit = "frame"`, v1's way); linking stays, so
that overlaps and photon steps are judged on a blink's frames and a molecule's frames are used or held
out together.  Summing (`unit = "blink"`) is the option, to be compared before it is the default.
Learning on the summed blinks and on the frames gave the same pupil in step 2's benchmark, and the
brightness window keeps a blink's bright central frames, drops its partial first and last.

## M5, step 5: the rounds and the coverslip edge (October 2026, plan §9 M5; `workflows/insitu_rounds.py`)

`calibrate_insitu(model, rois, start)`: round 1 learns from the Gaussian's selection; from round 2 every
unit the detection kept is localised on the model, chosen again by the model's height (z bins), photons
(brightness window) and deviance (shape, one-sided), and learnt again from the previous model with the
emitters started where they were found.  It stops when the Zernikes and the focus moved by no more than
their noise (rms of change / √(σ_new² + σ_old²) below 1: the largest of twenty changes is ~3 from noise
alone, since each round learns from other molecules) and the edge sits at 0, or after 4 rounds.  The
twin test runs once, at the end.

**The coverslip edge** (`coverslip_edge`): the lowest 30 % of the localised heights, fitted by maximum
likelihood as a flat density above an edge s, optionally a spike on it (kept if it gains > 6 nats), each
height blurred by κ ≥ 1 times its CRLB, plus ≤ 5 % outliers uniform over the window.  Each part was
found necessary on the simulated movies: at the true focus the molecules on the coverslip are localised
at 1 nm (median, IQR 27), but a few lie hundreds of nanometres low and the scatter (~20 nm) exceeds the
CRLB (17 nm), and without κ and the outliers the fit moved the edge 75 nm down to explain them; with a
spike's weight free and no molecules on the coverslip, its bound made the edge 10–28 nm high; with 20 %
outliers and a 2-nat threshold, a false spike 80 nm above the edge once in five.  On simulated heights
(1500, uniform 0–1400 nm, 1.2× the CRLB's scatter, 1 % outliers):

| on the coverslip | CRLB | bias | scatter | reported sd |
| --- | --- | --- | --- | --- |
| 20 % | 30 nm | −0.8 nm | 2.2 | 2.5 |
| 20 % | 80 nm | −12 nm | 31 | 13 |
| none | 30 nm | +1.7 nm | 10 | 8.6 |
| none | 80 nm | +3.4 nm | 15 | 16 |
| 5 % | 30 nm | −22 nm | 18 | 7.4 |
| 5 % | 80 nm | −59 nm | 15 | (none) |

A sparse pile-up is the weak case: neither model fits it, and the edge is pulled low.

**From the edge to the focus.**  The edge's shift s says how far all heights moved together; the next
round's focus prior is N(f − s·r, σ_s·r) with r the focus per height of the coverslip's molecules.  The
paraxial r = n_imm/n_med = 1.14 is far off at NA 1.43 into water: a focus 120 nm high raised those
molecules by 65 nm, not 106, so r ≈ 1.6–1.85 and a paraxial correction made only ~60 % of the way.  So r
is measured (`_measured_ratio`: the window's molecules localised again with the focus 50 nm higher) and
then refined by a secant on the rounds' (focus, edge) pairs.

**On simulated movies** (as step 4's, the focus started at 450 nm against 700):

| movie | round 1 | round 2 | then | twin |
| --- | --- | --- | --- | --- |
| 600 molecules, 20 % on the coverslip | 690 ± 29 | 699 ± 5 | 697, 702 (± 5) | +732 nats |
| 300 molecules, 20 % on the coverslip | 655 ± 41 | 697 ± 5 (r measured) | stopped | +312 |
| 600 molecules, none on the coverslip | 668 ± 34 | 675 ± 7 | stopped | +568 |

The Zernikes stay within ~2σ of the truth in every round.  With a pile-up the edge pins the focus to a
few nanometres; without one only to the flat edge's ~10–15 nm, and its reported error is optimistic
(675 ± 7 against 700).  A round costs one localisation of every unit (~2000 here, ~10 heights each) and
one learning: ~110 s on 4 cores at P = 32.

## M5, step 6: in situ in the PSF calibration window (October 2026, plan §9 M5)

A third method, *in situ (blinking molecules)* (`smappy.calibrate.psf_methods.InSitu`), beside the bead
average and the pupil model; the window shows its section and knows nothing else of it.

- **Files are movies** (`insitu_run.movie_rois`): *frames per movie* (4000) read in blocks of 200 spread
  over each movie, through the camera as a fit resolves it; detection per block, the choice over all.  The
  Stacks page reads one frame at a time in movie mode (`StackBrowser.set_movie`): every frame before
  detection, then only those with molecules, each unit ringed on its own frame, coloured by state.
- **The section *in situ*** (`InSituModelSettings`): *focus* (a value, or *auto*: estimated from the
  molecules on the coverslip before learning, `focus_from_data`), *astigmatism* (the start's Noll 6 in nm,
  when there is no *start from*), *on the coverslip*, *rounds*, *spline z*; the detection's settings
  (`InSituSettings`) under *more*.  One channel: *mode* is disabled.
- **The table counts** frames and molecules by state; no marks (thousands of molecules are chosen by rule).
- **Pages**: *z bins*, *Rounds and edge*, uipsf's *Pupil and Zernikes*, *Zernike table* and *Residual
  atlas*, the spline's *CRLB* (`psf_methods._crlb_page`, as the pupil model's and the molecules'), and
  *Model vs data* per height bin (`insitu_views`).
- **Saved** as the pupil model is: the spline beside the movies under the bead calibration's name, the model
  inside it (its geometry *in situ*, the focus with it; `export.model_file`).  The spline samples the
  model at the learnt focus through the used heights ± 100 nm, every 20 nm (`insitu_spline`); its z is the
  height above the plane in focus (z = 0 at the sharpest plane) or above the coverslip (the grid then
  reaching 0, since z0 must lie on it), recorded in its parameters with the focus and the offset.

**Measured** (simulated movie, 300 frames, 300 molecules, a fifth on the coverslip, true focus 700 nm):
a TIFF movie through the camera to a saved calibration, two rounds, focus 702 ± 5 nm from 450 given, every
phase mode within 1.6σ; 3 min on 4 cores and Apple's GPU.  With the focus on *auto*, the estimate before
learning was 774–780 nm (from a guess of 1000) and the rounds took it to 703 ± 5.  The estimate alone is a
start, 75–80 nm off: the window's rounds and the edge refine it.  Bounded to 200 molecules started from
heights every 250 nm over 0–3 µm, it takes ~100 s on one CPU core in float32.

**Tests and benchmark** (October 2026): every in situ test takes seconds on one core -- learning on 8–16
molecules with a pupil of 16 samples, a 64 × 64 movie of 150 frames, the window's run on a small model --
and the full-size runs (movies of 600 molecules, the rounds, the focus from the data) are a benchmark run by
hand, `benchmarks/uipsf/synthetic/insitu_movie.py`, whose numbers are the ones above.  The twin fit must
converge to the solver's own tolerance: stopped at stage 1's looser one, its optimum stayed too high and a
start of the wrong sign passed as agreeing.

**Speed** (October 2026).  A window-sized run -- the window's model, ~300 molecules learnt, ~1500 kept,
two rounds -- ran for over 40 minutes on Apple's GPU, for three reasons, each fixed:

- *the pupil's sampling*: `insitu_model` asked for defocus up to 2 µm without aliasing, 96 samples; what
  must not alias is the molecules' distance from the plane in focus (the depth's and the focus's waves
  largely cancel there), ±1 µm: 64 samples, 2.25 times less work;
- *recompiling*: on Apple's GPU the tangents' kernel is compiled for fixed shapes, and in situ calls it with
  a new number of emitters at every localisation, round and twin; after 8 shapes torch stopped compiling.
  The emitters and tangents are now padded to powers of two (`model.psf._bucket`);
- *the starts*: every unit was localised from 10–20 heights, the whole pool every round.  Each now starts
  where the model's own Gaussian widths match its own (`insitu.width_starts`: the two best matches and the
  height in focus) and where it was found last: 3–4 starts.

After: the same run in 69 s (two rounds, focus 707 nm from 450, truth 700): localising the pool 23 s, the
first round's localisation 10 s, learning 6 s.  The benchmark (P = 32, CPU) went from 558 s to 96 s and
from 193 s to 60 s with the same answers -- focus 702 ± 5 and 676 ± 9 nm, the largest Zernike error 3.3σ
over twenty-odd modes.

**The benchmark's run** (`insitu_movie.jsonl`, 2026-10-21, 4 CPU cores, P = 32): a fifth on the coverslip,
the focus from 450 nm: 690 ± 29, 704, 700, 705 (± 5) over four rounds, phase within 2.6σ, twin +663 nats,
558 s; none on the coverslip: 668 ± 34, then 678 ± 9, stopped, twin +568, 193 s.  The focus from the data
before learning, from a guess of 1000 nm: 735 nm with molecules on the coverslip, 628 without.

## M5 on real data: Zenodo `1ch_smlm_tubulin` against v1 (October 2026)

v1's demo settings (`DM_Li`: NA 1.35 silicone, immersion and sample 1.406, coverslip 1.524, 670 nm, 108 nm
pixels; gain 0.7471, offset 100; start 1 rad of Noll 6; the magnitude fixed), 4000 of the 10 000 frames
(v1: 5000), regions of 19 pixels, Zernike order 6, three rounds, no coverslip edge (tubulin 1.5 µm deep).
The movie is dense: 276 000 detections in 4000 frames, 66 000 of the frames rejected as overlaps.

| | Noll 5 | 6 | 7 | 11 | 16 | 17 | rms over v1's 18 modes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 (1570 molecules, 39 min on the CPU) | 0.122 | 0.852 | −0.039 | −0.076 | −0.097 | −0.061 | |
| v2, magnitude fixed (383 frames, 4 min) | 0.105 | 0.901 | −0.008 | −0.071 | −0.076 | −0.037 | 0.018 rad |
| v2, magnitude free (689 frames, 13 min) | 0.100 | 0.866 | 0.011 | −0.054 | −0.080 | −0.034 | 0.023 rad |

Every mode within 0.05 rad of v1's.  The twin test is *undecided* (+0.5 and −5.6 nats), as it must be with
matched indices: the start's sign stands.  One difference: v2's blur σ is 75–83 nm, v1's ~38 nm.

**Two bugs the real data found, fixed:**
- *off-centre localisations chosen*: in a dense movie many pool units localise onto a neighbour or into the
  background and still fit well; round 2 chose them (113 of 140 then rejected, and in the full run the
  learning diverged, heights to 86 µm).  The rounds now reject a localisation more than 3 px off its
  region's centre before choosing (`RoundSettings.max_xy_offset_px`);
- *masks as saturation*: learning used the beads' rule, more than 1 % masked pixels is out, which rejected
  every unit with a neighbour's pixels masked; in situ no longer counts masks (they are capped at selection).

**Memory.**  Round 2 localised the pool (~5000 units) in one chunk: 6–9 MB per unit on Apple's GPU, 38 GB,
twenty minutes of swapping.  In situ now computes at most 256 units at a time (`insitu.INSITU_CHUNK`, ~2 GB).

**Where the time goes** (Apple M-series GPU, this movie):

| step | magnitude free, whole pool | magnitude fixed, pool capped |
| --- | --- | --- |
| detection, 4000 frames | 83 s | 83 s |
| round 1: localising, learning | 21 s, 12 s | 20 s, 13 s |
| rounds 2 and 3: localising the pool | 285 s, 354 s | 43 s, 52 s |
| rounds 2 and 3: learning | 17 s, 12 s | 12 s, 8 s |
| twin test | 14 s | 12 s |
| total | 13.3 min | 4.0 min |

Detection was 300 s before: the disc sums only at the candidates, the background's median every 7 frames,
the greedy merging in arrays (`smappy/calibrate/insitu.py`) took a 200-frame block from 14.5 to 3.9 s.  The
pool is capped at 3 × *per bin* per z bin (`insitu_rounds._capped_pool`), the same units every round.

## Why in situ's blur σ is twice v1's on tubulin (October 2026, open)

v2's blur σ on Zenodo tubulin is 68–85 nm, v1's ~38 nm (its σ_v1/π · pixel / bin).  What was measured, on the
same detected molecules (cached, ~1300 frames, per bin 100):

- *Not the model's options.*  σx/σy: magnitude fixed 78/85, symmetric 66/80 (and Noll 6 moved to 1.08 against
  v1's 0.85: the symmetric magnitude trades with astigmatism here), pixels integrated 2 × 2 as v1 62/76 (the
  pixel's share, √(p²/12) ≈ 31 nm, is a small part), Zernike order 8 63/77, bright and isolated molecules
  only 59/71.
- *Not aliasing.*  Only molecules within ±1.2 µm of focus, the pupil sized for it (80 samples): 77/84.
- *Not the sample's index.*  Scanned 1.33–1.406 on the same molecules: the matched 1.406 has the best optimum
  (by 70 nats over 1.39), the lower ones put molecules below the coverslip; σ 67–75 at every index.
- *Not our learning.*  With v1's own pupil held, letting σ go free gains 2 900 nats and lands at 71/75;
  holding ours at 38 nm costs 2 500 nats.
- *Not the dim wings.*  σ fitted with v1's pupil on the spots' central pixels only (radius 2.5, 3.5, 5 px):
  51/72, 66/83, 59/72.
- *It is the in-focus spots.*  Per molecule, σ 73 against 38 with v1's pupil: better by 4–8 nats per molecule
  within 300 nm of focus (for 82–85 % of them), by 0.4 at 600–1000 nm, not at all beyond 1 µm.

σ refitted per third of heights is anisotropic and grows away from focus (e.g. 35/78, 72/81, 119/130), so a
single σ is a compromise; but the largest gain of the big σ is at focus.  The candidate left: **a lower
effective NA** -- less light at the pupil's rim widens the in-focus spot and barely changes a defocused one.
The system relays the pupil onto a deformable mirror (`DM_Li`) whose aperture can clip it, and the
silicone objective may transmit less at its steepest angles; with the magnitude fixed the model cannot
narrow the aperture, so σ does.  Next: scan the NA (1.20–1.35) with σ fitted on the same molecules.  Why
v1 settles at 38 nm with the same data is not known; its pupil, fixed magnitude and least-squares loss
fit differently, and its 4 bright spots per frame are mostly in focus.

The rounds can keep to heights near focus (`RoundSettings.z_range_nm`, off by default), added for these runs.

**The overlap rule on dense data** (October 2026): a neighbour now counts only with at least a fifth of the
molecule's photons (`InSituSettings.neighbour_fraction`, *neighbour light*); dimmer ones neither reject nor
mask.  On tubulin the overlap rejections fell by 9 % (66 369 to 60 598) and the candidates rose by a third,
with the learnt pupil unchanged (rms against v1 0.021, σ 76/81 nm); on a simulated movie of 1200 molecules
the used ones stayed molecules (98.8 % against 99.4 %), 13 % with a bright true neighbour within 1.5 µm
against 10 %, the pupil and focus as before.  So most of the rejections on tubulin are by neighbours at
least a fifth as bright: the molecules are crowded, or the background's false detections are not much
dimmer than its dim molecules.

## In situ on M2 with the same day's beads: the magnitude held from beads (October 2026, open)

**Caveat: a mismatched pair, confirmed by the metadata.**  The movie was taken without the cylindrical lens and
the beads with it.  M2's ht-SMLM configuration (EMU) names the lens *3DA*, two-state device 2 on
`Servos-Position1`, in at 28000 and out at 4000: the bead stacks read 28000, the movie and every other movie of
that session (`TIRF_p05`, `sweep`, `phase2_test200`) 4000.  The spots said so first: log₂(σx/σy)
of the brightest 20 % of its 107 000 detections spans −0.08 to +0.13 (25–75 %), against −0.57 to +0.70 for
the bead stack's middle third and −0.93 to +0.90 for all its slices, and they are narrower (1.28 against
~1.5 px) than the beads' least-confused middle.  The beads' astigmatic pupil (Noll 6 +0.55 rad) cannot
match it.  That alone could explain the
phase astigmatism ranging −0.29 to +0.61, the magnitude taking it over, the focus not settling and the bead
model fitting worst.  The 1727 molecules chosen spread −1 to +1 in that ratio only because detection draws
up to 100 per bin of the astigmatism proxy, filling the sparse elongated bins with pairs and odd spots.
Read what follows as measured on this pair, not as a property of in situ learning; it is to be repeated on an
astigmatic movie.  A matched M2 pair: `260821_AASJ_sun1_mRuby_pS8_CF_him8_A647_3D_2` and
`260821_AASJ_BeadsCalZ_638_665LP`, both at 638 nm, both with 3DA in (`docs/microscope-database.md`).

`benchmarks/uipsf/real/insitu_magnitude.py`, `results/insitu_magnitude.jsonl`.  Beads
(`260829_AA_BeadsCalZ_638_SingleMode`, 11 beads, 100 nm taken out) and a clathrin movie (`260829_AA_U2OS_CLC-SNAP_AF647_TIRF_1`,
200 000 frames, 4000 read) of the same day on M2's iXon: the same clocks (10 MHz, 3.3 µs vertical shift), EM
gain 25 for the beads and 100 for the movie; NA 1.43, 127 × 116 nm, 676 nm, order 8 for both.  The beads learn
σ 67/54 nm.  1727 molecules were found once and cached; every run learns from them.

The idea: the magnitude is mostly the objective's transmission, so it should hold from day to day and could
be calibrated on beads and held in situ, taking the parameters that trade with σ out.  Over the five iXon
bead days its symmetric modes barely move (Noll 11, 22, 37 within ±0.01; Noll 4 −0.04 to −0.14, against σ).
A held magnitude is a fixed map added to the pupil's (`BasedPupil` in the script; nothing in uipsf changed):
*free*, *bead-symmetric* (the m = 0 modes held, the others learnt), *bead* (all held); each from the beads'
pupil and σ, and *cold* from their Noll 6 alone.  The rounds choose different molecules per run (36 in common
of ~1300), so every model is scored on the 204 held out at detection, which no run learnt from, each
molecule localised on it from the same heights (Δnats = Δdeviance / 2 against the best):

| magnitude, start | σx/σy (nm) | focus (nm) | Δnats, 204 held out | Δnats, 1727 of round 1 |
|---|---|---|---|---|
| bead-symmetric, cold | 99/51 | 1162 | 0 | 835 |
| free, bead | 94/55 | 1129 | 10 | 0 |
| bead-symmetric, bead | 107/46 | 1192 | 153 | 219 |
| free, cold | 97/61 | 1460 | 187 | 2 001 |
| bead, cold | 81/26 | 787 | 265 | 1 867 |
| bead, bead | 74/26 | 544 | 391 | 1 699 |
| the bead model as it is, the focus scanned | 67/54 | 1100 (best) | 553 | – |

- *The whole bead magnitude held* brings σx to about the beads' and σy to half of theirs, and costs 1–2 nats
  per molecule: the data do not take it.
- *The symmetric part held* costs nothing measurable, and σ stays high: the symmetric modes are not what
  makes the blur.
- *A free magnitude trades its astigmatism with the phase's.*  Beads: phase Noll 6 +0.55, magnitude +0.015.
  In situ free from the beads: phase −0.29, magnitude −0.67; from cold, magnitude Noll 5/6 +1.4/−2.3, no
  transmission.  Holding the m = 0 modes leaves this open; the m ≠ 0 magnitude modes are the ones to hold
  (next).
- *The starts end in different optima*: free from cold is 177 / 2 000 nats behind free from the beads, and
  the phase Zernikes differ between runs by 0.2–0.6 rad against CRLBs of ~0.01.  The CRLBs say nothing about
  how loosely in situ fixes the pupil, so its Zernikes cannot be compared with the beads' mode by mode.
- *The bead model as it is* (pupil and σ, only the focus fitted) is the worst: in situ learning gains ~2.7
  nats per molecule over it.  Every model fits at 1.00–1.02 deviance per pixel, so all of this is small per
  molecule.
- *The focus is barely determined*: the bead model's deviance changes by 240 over a focus of 100–1700 nm,
  the heights shift with it.  So the learnt focus ends anywhere in 544–1460 nm, still moving after the four
  rounds in every run (the coverslip edge shifting 100–500 nm a round).
- *Not a thin layer*: the molecules' heights span ~1.5 µm (5–95 %), so this is HILO or includes vesicles
  in the cell; the coverslip is not where most of them are.

One set of molecules only; the spread between subsets is not measured.

## In situ on matched M2 pairs: magnitude, orders and what breaks it (October 2026)

`benchmarks/uipsf/real/insitu_magnitude.py` (learning, scoring) and `bead_slices.py` (beads slice by slice);
results in `benchmarks/uipsf/results/`: `insitu_magnitude.jsonl`, `insitu_orders.jsonl`,
`insitu_paint_filters.jsonl`, `bead_slices.jsonl`.  Three bead / movie pairs of M2, each with the camera's
clocks matched (EM gain 25 for beads, 100 for movies), NA 1.43, oil 1.516, sample 1.33, order 8 unless said:

| pair | movie | camera, pixel (nm) | emission | molecules learnt / held out | photons, background (ph/px) |
|---|---|---|---|---|---|
| January | `260105_AA_CLTA-B-SNAP_AF647_C8_638i75_UVi20_25ms_3D_1`, dSTORM, 25 ms | Evolve, 116 × 127 | 680 | 1884 / 216 | ~3100, 55 |
| dual-channel | `260821_AASJ_sun1_mRuby_pS8_CF_him8_A647_3D_2`, the right (brighter) half | iXon, 127 × 116 | 680 | 1806 / 218 | ~3800, 426 |
| DNA-PAINT | `260917_AA_CLC-SNAP-BG-5xR2_Cy3B_561i20_PCAD_3D_200ms_1`, HiLo, 200 ms | iXon, 127 × 116 | 580 | 1718 / 200 | ~3700, 23 |

**First, check that the movie is astigmatic like its beads.**  log₂(σx/σy) of the brightest half of a
movie's detections, 25–75 %: −0.85 to +0.88 (January), −0.93 to +0.61 (dual), −0.24 to +0.79 (DNA-PAINT),
against −0.6 … −1.2 to +0.7 … +0.9 for bead slices; the mismatched pair above, −0.08 to +0.13.  Cheap, and
it caught the one thing that made every result of that pair meaningless.  A split chip is cut to one channel
by `CalibrationSettings.region` / `InSituSettings.region` (hidden settings, scripts only so far).

**The beads, slice by slice** (`bead_slices.py`, the user's idea).  A bead does not move while the stage
steps through it, so each slice localised alone on the learnt model (`scoring.slice_fits`) should give the
same x, y and a z on the stage's line; what a model gets wrong shows as x, y wandering and z bending through
focus.  Systematic error (median over beads per slice, rms within ±600 nm), x / y / z in nm, with the
nats lost against the best model:

| magnitude, blur | January | dual-channel | DNA-PAINT beads (561) | Δnats |
|---|---|---|---|---|
| free, free | 2.1 / 1.0 / **2.7** | 2.9 / 1.3 / **2.6** | 1.2 / 1.0 / **2.9** | 0 |
| symmetric, free | 7.3 / 6.2 / **2.1** | 3.0 / 3.7 / **3.7** | 5.9 / 2.0 / **2.9** | 24 k–109 k |
| uniform, free | 7.7 / 6.5 / 26.5 | 5.9 / 2.3 / 28.6 | 7.8 / 2.1 / 38.4 | 404 k–607 k |
| free, σ = 0 | 3.0 / 1.8 / 11.5 | 3.2 / 5.4 / 16.4 | 1.7 / 3.0 / 13.5 | 239 k–459 k |

The symmetric magnitude and σ keep z straight; the non-symmetric magnitude only x and y, by 3–7 nm.  The
symmetric magnitude barely changes across days, cameras and colours: over these three bead sets and the five
earlier iXon days (`lab_beads.jsonl`), Noll 11 / 22 / 37 lie in −0.06 … −0.10 / −0.05 … −0.07 / −0.03 …
−0.04, and Noll 4 in −0.04 … −0.14, moving with σ: the objective's transmission, as the user reads it.  A bead set learnt with only the symmetric modes gives the same m = 0 values within ~0.01.  The
beads' spread over halves (`half_split_uncertainty`) is small: phase ≤ 0.006 rad, σ 2–4 nm.  A free blur
must start above 0 (30 nm): at 0 its transform cannot move it.

**In situ on the clean pairs: robust, and better than the bead model.**  Eleven models per pair -- the
magnitude free, its m ≠ 0 or m = 0 part held, all held, each from the beads' pupil and from a cold start,
and the bead model learnt with only symmetric modes, held whole or its m = 0 part with m ≠ 0 learnt -- scored
on the held-out molecules, Δnats per molecule against the best (1 nat per molecule ≈ moving each by 1.4
CRLB):

| in situ model | dual-channel, bead / cold start | January, bead / cold start |
|---|---|---|
| magnitude free | 1.03 / 1.24 | 0.09 / 0.05 |
| beads' m ≠ 0 held | **0** / 0.54 | 0.52 / 0.56 |
| beads' m = 0 held | 0.96 / 0.81 | 0.05 / **0** |
| beads' whole magnitude held | 0.54 / 0.91 | 0.65 / 0.65 |
| symmetric bead model, held whole | 0.66 / 0.91 | 0.70 / 0.74 |
| symmetric bead model, m = 0 held, m ≠ 0 learnt | 0.94 / – | 0.19 / – |
| the bead model as it is, the focus scanned | 2.21 | 6.58 |

- *Robust*: starts end within ~0.5 nats per molecule, the focus settles in 2–4 rounds with the coverslip
  edge at 0 ± 30 nm, the twin test agrees with the beads' sign, and on January a free magnitude learns the
  beads' phase astigmatism (−0.695 against −0.683) and symmetric magnitude (Noll 11 −0.074 against −0.072)
  from the molecules alone.  Deviance per pixel 1.04 (dual) and 1.10 (January).
- *In situ beats the bead model* by 2.2 and 6.6 nats per molecule, mostly through σ and the focus.  σ comes
  out *below* the beads' (dual σy 41 against 63 nm; January σx 54–63 against 75): part of the beads' blur may
  be the beads, not the microscope.
- *A free symmetric magnitude trades with the focus*, through the supercritical light only molecules near the
  coverslip send: with m ≠ 0 held, Noll 4 / 11 came out +0.02 / −0.08 from the beads' start and −0.21 / −0.32
  from cold, the focus 140 nm apart.  The beads' symmetric magnitude held whole removes it (the two starts'
  focus within 6 nm) at 0.7–0.9 nats per molecule; holding its m = 0 part and learning m ≠ 0 is within
  0.05–0.94 of the best and lets the data add a small astigmatic magnitude (January: Noll 5 / 6 ≈ −0.05,
  beads ≈ 0).  All magnitude choices lie within ~1 nat per molecule of each other.
- *The high-order phase is loose on every pair*: over the eleven runs the phase differs by 0.3–0.45 rad rms
  (41 modes) against per-mode CRLBs of 0.004–0.007, and the runs still score within ~1 nat per molecule.
  In situ Zernikes are not comparable with the beads' mode by mode; the held-out score is the measure.

**Which orders in situ: cross-validated.**  Each pair's molecules split by molecule into three disjoint sets
(`--subset`), each learnt at phase order 4, 6 and 8 and with the beads' modes above 4 or 6 held
(`--hold-phase-above`), the symmetric bead model's magnitude held in all; scored on the common held-out
molecules, Δ per molecule against the best single run (mean of the three sets, range):

| phase in situ | January | dual-channel |
|---|---|---|
| order 4 | 4.02 (3.95–4.05) | 1.55 (1.51–1.58) |
| order 6 | 1.09 (1.08–1.12) | 0.79 (0.63–0.98) |
| order 8 | **0.11** (0–0.27) | **0.49** (0–1.00) |
| order 4, beads above | 3.72 | 1.21 |
| order 6, beads above | 1.08 | 0.53 (0.44–0.59) |

The sets' agreement, sd between sets against the coefficients' rms: order 6, 0.004–0.006 against 0.09–0.76
(January) and 0.013–0.016 against 0.04–0.06 (dual): signal on both.  Order 8, 0.014–0.039 against
0.08–0.74 (January): still signal; 0.05–0.16 against 0.01–0.18 (dual): largely noise, the astigmatism
scattering by 0.14 rad and the held-out score by set from 0 to 1.0.  The likely difference is the
background, 426 against 55 photons per pixel at similar photons per molecule.  The beads' high orders gain
little over dropping them (0.3 above order 4, 0–0.26 above 6): the molecules' fine structure is not the
beads'.  At orders 6 and 8 the in situ astigmatism moves 0.26–0.29 rad from the beads' while staying
reproducible between sets -- a difference of the sample or a direction the molecules fix the same way every
time; agreement between sets cannot tell.  So: order 6 by default, the beads' modes above held (no cost,
steadier); order 8 only where disjoint sets agree.

**DNA-PAINT: the background, not the PSF.**  Every model fits it at 2.34–2.54 deviance per pixel and the
results swing with the start (up to 22 nats per molecule, focus 506–2027 nm), σ widening to 82–107 nm against
the beads' 71 × 58.  The free imagers' haze: the edge pixels of each molecule's region scatter 1.87 times
what the noise allows (median per molecule 1.36, 90 % 4.76), against 1.05 (dual) and 1.18 (January) --
close to the deviance per pixel of each (2.34, 1.04, 1.10).  The model's flat background per molecule cannot follow it.
Filters (`--max-haze`, `--shape-k`), the beads' symmetric magnitude held, Δ per molecule on all 200 held-out
and on the 54 clean ones (edge ratio ≤ 1.2):

| filter when learning | all held-out, bead / cold | clean held-out, bead / cold | focus (nm) | Noll 6 |
|---|---|---|---|---|
| none | 0.51 / 0 | 0.91 / 0 | 623 / 717 | 0.74 / 0.77 |
| background ≤ 1.2 | 2.16 / 0.26 | 0.97 / 1.77 | 1203 / 931 | 1.08 / 0.07 |
| shape 1.5 sd after round 1 | 1.04 / 0.99 | 0.48 / 0.56 | 583 / 588 | 0.75 / 0.76 |
| both | 77 / 121 | 40 / 61 | 3720 / 4756 | runaway |

The stricter shape test makes the starts agree; the background filter alone does not, and both together
leave a biased set that runs away.  The clean molecules fit at 1.32 per pixel against 2.38 for all: the haze
is most of it, but not all, and σ stays ~87 × 70 nm in every variant.  Untested: a sloped background per
molecule, motion within a 200 ms frame (a linker), Cy3B's emission against the 561 beads'.

**Known flaws of the scripts' variants**: the twin test mirrors the learnt modes but not a held map, so its
verdict is not fair with a held magnitude or phase (a −200 nats "prefer twin" there is that); the z bins below
the coverslip fill with poorly localised molecules (heights are not bounded at 0).  *Both fixed since*: the
twin test mirrors held modes too (`insitu.twin_model`, for the Zernike and the minimal pupil, tested in
`test_held_pupil.py`), and from the second round a molecule localised more than 3 errors below the coverslip
is not chosen once the edge has set the focus (`insitu_rounds.below_coverslip`, `RoundSettings.below_coverslip_sd`;
November 2026, not yet run again on the M2 pairs).

**Open**: which focus is right (held and free magnitude differ by ~100 nm on January; needs a sample of
known height); why σ in situ is below the beads' (bead size?); the residual 1.3 per pixel of clean DNA-PAINT
molecules.

### The region size, the blur and the background (October 2026)

At the 15 px region every v2 run on January learnt a primary astigmatism 0.3–0.4 rad stronger than the beads'
(Noll 6 −1.01 … −1.15 against −0.68, Noll 12 ≈ −0.2), whatever the depth, index, tilt, magnitude or noise
model; uiPSF v1 at its 25 px agreed with the beads (−0.70).  Scripts: `synthetic/insitu_region.py` (simulated),
`real/insitu_magnitude.py` (new: `--crop`, `--blur round`, `--z-range`, `--reject-k`); results
`insitu_region.jsonl`, `insitu_region_real.jsonl`, `insitu_round_sigma.jsonl`, `insitu_defaults.jsonl`
(`insitu_shape_r21.jsonl`, `insitu_v1settings_r21.jsonl`: the 21 px runs below).

**Not the truncation.**  A simulated M2 movie (NA 1.43, 116 × 127 nm, the January beads' pupil and symmetric
magnitude, 0–1300 nm, focus 430 nm, ~3000 photons on 55 per pixel, rendered in 41 px) learnt from the truth at
15, 21 and 25 px: Noll 6 within 0.008 rad of the truth at every size (CRLB 0.005), also with 15 % of each spot's
light added as a 600 nm halo.  The model is cut as the data are; an exact model at any region gives the truth.
That is why the simulated tests and benchmarks, all at 15 px, never showed it
(`test_insitu_region.py` pins it).  The bead model's own spot keeps 87 % of its light in 15 px, 95 % in 31: no
size keeps "the whole spot".

**The pixels, not the selection.**  January's molecules chosen at 25 px, fitted on their central part
(`--crop`; uniform magnitude, plain Poisson, order 6): Noll 6 −0.66 at 25 px, −0.68 at 21, −0.98 at 15 (Noll 12
−0.05 / −0.07 / −0.20).  On the held-out molecules the 15 px solution fits the inner 15 px better (2.9 Poisson
nats per molecule) and the outer rings worse by as much; over 25 px the two tie.

**Two nearly equal solutions, and the blur decides.**  January's molecules fit about as well with (A) the beads'
astigmatism and an anisotropic blur, or (B) 0.3 rad more, a secondary astigmatism and coma, and a round blur:

| solution | Noll 6 | Noll 12 | Noll 8 | σ (nm) | found with |
|---|---|---|---|---|---|
| A | −0.73 … −0.76 | −0.07 … −0.12 | ~0.26 | ~58 × 67 | σ free and 25 px, bead and cold start (−0.732 / −0.733); 29 px −0.72 |
| B | −0.96 … −1.05 | −0.20 | ~0.40 | ~63 round | 15 or 21 px with σ free (21 px: fresh detection −1.01, cut from 25 px −1.00, also with haze ≤ 1.5); σ round from a cold start at 25 px (−0.96 / −0.97); σ held at the beads' 75.8 (−0.92) |
| beads | −0.68 | 0.01 | 0.11 | 75 × 76 | – |

A needs both an anisotropic σ and a region large enough for the faint outer light to show it; with σ round the
start decides even at 25 px (bead start −0.76).  The held-out scores barely choose (up to 0.4 nats per molecule
either way, as much as similar runs scatter); the beads' astigmatism and v1 favour A.  With the default model
(the beads' symmetric magnitude held, order 8 above 6 held) 21 px is not enough; with uniform magnitude and order
6 it was.  The beads are round (75 × 76, round σ 75.8, the same pupil), so A says the movie has a blur ~10 nm
stronger along y that the beads do not: untested candidates, the EMCCD's charge smear along the readout (EM gain
100 in the movie, 25 for the beads), or motion within the 25 ms frame.  Holding the beads' σ in situ is wrong on
January (−0.92, 0.43 nats per molecule worse): its molecules want ~60 nm, its beads 76.

**The other pairs.**  The dual-channel half's astigmatism does not depend on σ or the region: +0.75 at 15 px,
+0.76 at 21, and at 25 px +0.61 (planar background, free σ), +0.62 (round), +0.61 (the beads' σ held), +0.69 /
+0.70 (round σ, haze ≤ 1.5, bead / cold start); beads +0.65 (learnt on the same right half, `--region`).
Zenodo FD (central 500 × 500 px, cold start): −0.709 at 25 px, −0.714 at 15, beads −0.691; heights (5 / 50 / 95 %)
−8 / 225 / 736 nm.

**A large region sees an uneven background.**  The dual channel (~430 photons per pixel) at 25 px with the flat
background per molecule ran away (focus 3.5 µm, from both starts): its edge pixels scatter more than the noise
allows the more of them there are (median 1.07 / 1.18 / 1.26 at 15 / 21 / 25 px; the share above 1.5: 16 / 29 /
36 %; January 14 / 7 / 6 %).  A planar background (`Planar`) or leaving out molecules whose edges scatter more
than 1.5 times the noise (`--max-haze`) each kept it at the beads' astigmatism; on January either costs nothing
(−0.76 / −0.74).  The stricter shape test (1.5 sd) did not (focus 1.95 µm).  The dual channel's focus does not
settle at 21 or 25 px in any variant (round 1's free focus falls to 0–130 nm, the coverslip correction swings,
the last edge 50–600 nm off); at 15 px it did.  Open.

**Cost of a large region** (January, dense dSTORM, 15 / 21 / 25 px): overlap rejections 21–22 % of detections at
every size, too much masked 0.3 / 0.6 / 0.8 %, masked pixels of used molecules 0.26 / 0.87 / 1.39 %; detection
~1.1 min; learning time unchanged (7–13 min).

**v1's other settings** -- heights within ±1 µm of focus (`RoundSettings.z_range_nm`), a stronger outlier
rejection (k = 2) -- changed nothing at 21 px (−0.99 … −1.00) and did not decide A against B at 25 px.

**Decided so far**: *region* on auto spans 3 µm of the sample (`insitu.region_px`, 25 px on M2, 29 on 110 nm;
it was 15 px); `VectorPSF(round_sigma=True)` and *blur* › *round* exist, but in situ σ stays free.  Proposed
with the user, not yet the code's defaults: haze rejection ≤ 1.5 rather than a planar background, heights
within ±1 µm of focus, no tilt, n_med 1.33.  The earlier tables of this section (orders, magnitude choices,
the bead model's cost) were measured at 15 px, where January sat on solution B: their January rows are to be
read with that in mind; the dual channel's are not affected.  Next: why January's molecules are blurred along
one axis (the beads' and the movie's camera settings, the in-focus spots' profile along x and y); a free-σ
confirmation at 25 px with the proposed defaults; perhaps the beads' astigmatism as a loose prior in situ.

**Implemented (decided with the user, October 2026).**  `ZernikePupil` holds modes (`held_phase`,
`held_magnitude`): fixed maps, no parameters, written to the model file and mirrored by the twin test
(`insitu.twin_model`).  In situ's *hold* (default *the start's*) holds the symmetric magnitude and the phase
above the order from *start from* or else the microscope's kept pupil (`insitu_run.held_pupil`); the m ≠ 0
magnitude is never learnt in situ.  *focus fit*: *learnt*, *from the coverslip* (the edge each round, not
fitted) or *typed*; with the magnitude learnt (*hold* nothing, or nothing to hold) the focus is pinned, and
a run says when no coverslip edge was found.  Order 8 stays an expert setting.  The stricter shape test
(1.5 sd) cost nothing on January (≤ 0.03 nats per molecule, the starts' focus within 2 nm).

## The layered model and a tilted coverslip (October 2026; `optics/layers.py`)

*Why:* in situ on M2 learns a primary astigmatism 0.3–0.4 rad stronger than the same day's beads, growing at
high angles (previous section); a coverslip tilt, with the oil → water mismatch, was the suspect.  And water
and silicone objectives with a coverslip of another index need the plate in the model anyway.

**The model.**  Sample (n_med, the emitter h above the glass), coverslip (n_cov, `Optics.d_cov_nm`, design
thickness `d_cov_design_nm`, both 170 µm by default and held), immersion (n_imm).  The interfaces are tilted by
t = (t_x, t_y), normal ∝ (t_x, t_y, 1).  The tangential wave vector is kept across them, so the normal
component in layer ℓ is k_n,ℓ = √(n_ℓ²/λ² − n_imm²/λ² + k_n,imm²) with k_n,imm = (k_z,imm − t·k)/√(1 + t²),
and the layers add

    φ(k) = [k_n,med(t) − k_n,imm]·h + [k_n,cov(t) − k_n,imm]·d_cov − [k_z,cov − k_z,imm]·d_cov,design

on top of the emitter's own exp(2πi(−k·r)) in the microscope's axes.  At t = 0 it is today's model exactly;
with oil (n_cov = n_imm) the coverslip term is zero at every tilt.  `geometry.tilt` is a shared parameter of
both geometries, declared only with `fit_tilt` or a held `tilt_rad`, with a prior N(0, 0.05 rad); off by
default for both (for beads with oil it cannot be seen at all).  `workflows.calibrate.insitu_model(…,
fit_tilt=True)` learns it in situ; a bead model's tilt starts an in situ one that learns it.

Three choices, each forced by a failure:

- *The brief's phase, k_z,med(t)·h + k_z,cov(t)·d_cov − k_z,imm·f, without the k_n,imm terms*, moves every
  emitter by d_cov·t: 1.7 µm at 0.01 rad.  With them the positions stay in the microscope's axes.
- *What is left of the shift is taken out.*  A molecule seen through the tilted glass appears displaced along
  the normal (+31 nm at 1°, 1 µm deep, oil), and through a tilted plate a water objective's beads move by
  −730 nm per degree: out of their regions, and the PSF off the centre SMAPpy samples.  A shift is exactly a
  lateral position, so its least-squares part a·k_x + b·k_y over the aperture is removed from both terms.
- *The critical angle's root is smoothed*, √(a + iε·exp(−a²/ε²)) with ε a 64th of a's step between samples.
  A tilt moves the critical ring through the pupil's samples, and each crossing put a kink in the objective:
  from a level start an in situ fit (24 molecules, 24 samples) stopped 28 nats above the optimum, the
  objective rough along the way.  Smoothed, level and true starts reach one optimum.  It must stay that
  small, because the samples near the critical angle carry most of what an oil objective sees: at 64 samples
  the coma of 1° at 1 µm is −0.189 rad smoothed against −0.187 converged exactly; ε 64 times larger gave
  −0.005.

**The solver** gets the tilt's Jacobian columns from the linearisation like the focus's: the waves'
derivative is the tangent pupil 2πi (h·∂c_h/∂t + ∂c_0/∂t)·A, its two parts emitter-independent, h weighing
the first (`ForwardModel.emitter_linearisation`); carried as two more coordinates of the positions, they
become columns as the transform's do.  Two tangents per component for beads, four in situ, and none while
the tilt is fixed (a localisation).  Normal equations equal the JVPs' to 10⁻⁹ (`test_tilt.py`).  A tilt
freed without `fit_tilt` falls back to JVPs through the whole model.

**The twin** keeps the tilt: to first order its phase is odd in k (coma, m = 1), and the twin of an odd
phase is itself; its second order, an even astigmatism ∝ t², cannot be mirrored and is ≤ 0.03 rad at 1°.

**The model file** writes the tilt's settings in the geometry's entry and the coverslip's thicknesses in the
optics only where they are not the defaults, and is version 3 only for a model that has either: every other
model is still written as version 2, readable by older SMAPpy, and a version-3 file is refused by them
rather than computed without its tilt.

**What a tilt does** (`benchmarks/uipsf/synthetic/tilt_aberrations.py`, `optics.layers.aberrations`): the
added phase in Noll-normalised Zernikes (rad), fitted beside piston, shift and the exact defocus; tilt along
x, so coma is Noll 8 and astigmatism Noll 6 (along y the same in Noll 7 and 5).  Oil NA 1.43, sample 1.33
(beads on the coverslip: nothing), 670 nm:

| tilt | depth | Noll 8 coma | Noll 16 2nd coma | Noll 6 astig. | Noll 11 spherical | shift (nm) |
|---|---|---|---|---|---|---|
| 0.5° | 0.5 µm | −0.053 | −0.037 | −0.001 | −0.002 | +8.6 |
| 0.5° | 1 µm | −0.106 | −0.074 | −0.003 | −0.005 | +17 |
| 1° | 0.5 µm | −0.092 | −0.062 | −0.004 | −0.005 | +15 |
| 1° | 1 µm | −0.183 | −0.124 | −0.007 | −0.011 | +31 |
| 2° | 0.5 µm | −0.154 | −0.099 | −0.010 | −0.009 | +27 |
| 2° | 1 µm | −0.307 | −0.198 | −0.020 | −0.018 | +54 |

Water NA 1.2 through 170 µm of glass (n 1.52), the same at every depth (sample and immersion are both
water):

| tilt | Noll 8 coma | Noll 16 2nd coma | Noll 6 astig. | Noll 11 | Noll 12 2nd astig. | shift (nm) |
|---|---|---|---|---|---|---|
| 0.5° | +0.549 | +0.153 | +0.008 | +0.002 | +0.002 | −364 |
| 1° | +1.097 | +0.305 | +0.031 | +0.007 | +0.009 | −728 |
| 2° | +2.196 | +0.611 | +0.123 | +0.027 | +0.036 | −1457 |

So a tilt is coma, linear in it, and astigmatism only at second order.  **It does not explain M2's in situ
astigmatism:** with oil, 2° at 1 µm gives 0.02 rad of Noll 6 against the 0.3–0.4 rad in situ learns beyond
the beads; even a tilt the coma would show plainly leaves the astigmatism alone.  With oil, the coma grows
with depth and near-critical rays carry most of it, so in situ separates it from the pupil's own coma by
depth: 24 molecules from 0 to 1.5 µm at 8000 photons find a tilt of (2.0°, −1.4°) to ±0.15–0.2°
(`test_tilt.py`).  With a water objective the plate's coma is depth-independent, a pupil aberration like
any other: it is identifiable apart from the pupil only through modes the pupil does not have (in the test,
secondary coma beyond n = 4), so for water beads it says what the pupil's coma is made of rather than
changing the PSF.  A silicone objective (n_imm 1.40) into water has both.

Not modelled: where the tilted coverslip lies over the field (each molecule's h and the shared focus absorb
a coverslip ±100 nm higher at ±20 µm and 0.005 rad), the Fresnel coefficients' and apodisation's change with
the tilt (first order only at the aperture's edge), and a wedge (the two faces not parallel).

## A wrong sample index in situ: z distortion and the likelihood (October 2026, `synthetic/insitu_nmed.py`)

*Why:* the user's question for thick samples -- does an n_med typed as water when the sample is
cytoplasm-like bend z over the ~2 µm depth of field, and could n_med be learnt in situ?  A simulated M2 movie
(`insitu_region.py`'s optics, pupil and symmetric magnitude, held), true n_med 1.37, molecules 0–2000 nm with
the focus imaging the middle sharply, 25 px regions; molecules found once, learnt in rounds at each n_med, then
the 1700 matched molecules (learnt and held out) localised against their true heights, the likelihood on the
364 held out only.  One seed (`results/insitu_nmed.jsonl`).  Distortion: the median residual per 200 nm bin
after a line, peak to peak.

| n_med fitted | Δnats, held out | slope | distortion p-p (nm) | learnt focus (nm, true 1107) | σ (nm) | Noll 11 / 22 error (rad) |
|---|---|---|---|---|---|---|
| truth model | 0 | 0.996 | 12 | – | 55 | – |
| 1.31 | 24.7 | 0.980 | 37 | 1137 | 46/43 | +0.05 / – |
| 1.33 | 13.8 | 0.986 | 30 | 1118 | 49/46 | +0.03 / – |
| 1.35 | 7.7 | 0.988 | 23 | 1127 | 52/50 | – |
| 1.36 | 16.3 | 0.971 | 26 | 913 | 54/52 | – |
| 1.37 (true) | 7.5 | 0.986 | 31 | 856 | 55/53 | −0.06 / – |
| 1.38 | 11.6 | 0.994 | 34 | 813 | 56/55 | −0.08 / −0.04 |
| 1.39 | 18.9 | 0.997 | 23 | 735 | 58/56 | −0.10 / −0.05 |
| 1.41 | 17.5 | 1.016 | 19 | 540 | 60/58 | −0.16 / −0.09 |

- *No distortion from the index.*  Over 1.31–1.41 the slope stays within 3 % and the residual within 19–37 nm
  peak to peak, the same as with the true index (31 nm).  The learnt run absorbs the index: Noll 11 and 22
  move monotonically with it (+0.05 … −0.16 rad), σ by ±7 nm, and the focus (and every height) shifts.
- *What in situ leaves at any index*: about +20 nm in the lowest bin (0–200 nm), which the truth model does
  not have (4 nm): near the coverslip, not from n_med.
- *The likelihood cannot find the index*: 7.5–25 nats over 364 molecules, ≤ 0.07 per molecule, not monotonic
  about the truth (1.36 worse than 1.35 and 1.37), the same size as the runs' own scatter (the focus ending
  856 or 1127 nm at neighbouring indices).
- *Thin control* (0–300 nm, focus 166 nm): fitted at 1.33 the slope is 0.94 (18 nm over the layer), at 1.37
  0.99, and the held-out likelihood prefers 1.33 by 42 nats -- the wrong way.

So for |Δn| ≤ 0.06 over 2 µm, n_med is neither a source of distortion in situ nor learnable from it: the
static spherical modes, σ and the focus take it.  Untested: larger mismatches (mounting media, 1.45), other
seeds, a deeper focus without the coverslip's molecules.

## A radial magnitude: a low-order centre and an edge (October 2026, `synthetic/radial_magnitude.py`)

*Why:* the symmetric magnitude is what in situ holds from beads, and what it describes sits mostly at the
edge, which radial Zernikes reach only with terms that also move the centre, where a bump trades with σ.
`magnitude.py`'s scenario (12 beads, ±750 nm, NA 1.43, truth σ 35 nm), three seeds at order 6 and one at 8
(`results/radial_magnitude.jsonl`).  The fits keep the m ≠ 0 Zernikes and replace the radial ones (Noll 4,
11, 22, 37) by Noll 4 alone (or 4 and 11, *c11*) and an edge: *spline*, added hats at ρ = 0.80 … 1.00, or
*logistic*, a multiplied 1 / (1 + exp((ρ − ρ_c)/w)), its two parameters bounded.  The pupils are the
benchmark's (`EdgePupil`, a `ZernikePupil` subclass); uipsf is unchanged.  Δnats against free Zernikes
(negative: better), the worst phase bias in CRLBs, and each slice localised alone (`slice_fits`): the z
slope and the bend about it within ±600 nm, peak to peak over the median of the beads per slice.

| truth, order 6 | Zernike: bias, σx | logistic: Δnats, bias, σx, ρ_c / w | spline: Δnats | flat: Δnats, z slope |
|---|---|---|---|---|
| matched | 1.9–3.2, 34–36 | 0 … +3, 2.0–3.1, 34–36, inert (ρ_c ≥ 1.06) | −1 … 0 | +9 … +17, 1.00 |
| bead-like (M2's Noll 4/11/22/37) | 2.3–3.0, 34–37 | −37 … −27, 1.8–2.3, 34–37, 0.99 / 0.03 | −37 … −29 | +1700, 0.94 |
| NA 1.40 | 13.6–14.7, 36.5–37.4 | −130 … −114, 10.7–11.4, 34.8–35.7, 0.980 / 0.007 | −135 … −118 | +1190, 0.95 |
| soft edge, outer 10 % | 2.4–3.8, 35–36.5 | −89 … −73, 1.8–2.5, 34–36, 0.971 / 0.021 | −91 … −76 | +3560, 0.92 |
| apodisation × √cos θ | 1.6–1.9, 34–36 | −0 … +3, 1.6–1.9, 34–36, inert (Noll 4 takes it) | −1 … 0 | +3280, 0.93 |

At order 8 (Zernikes then hold Noll 37 too) the edge models gain less: −37 / −31 nats (NA 1.40, spline /
logistic), −6 / −3 (soft edge), 0 / +2 (bead-like, which Zernikes describe exactly), 0 / +1 (matched).

- *The logistic edge with Noll 4 matches or beats free radial Zernikes everywhere*, with three symmetric
  parameters instead of three or four: up to 135 nats better at order 6, at most 3 worse.  It reads
  physically: ρ_c·NA is the effective NA (NA 1.40 → ρ_c 0.980 = 1.40/1.43), w the edge's softness; where the
  truth has no edge it goes inert and Noll 4 takes a smooth fall (the apodisation).  M2's measured symmetric
  magnitude is itself an edge: ρ_c 0.99, w 0.03.
- *σ is less biased*: NA 1.40 moves σx to 36.5–37.4 nm with Zernikes, 34.8–35.7 with the edge.  The phase
  bias of NA 1.40 drops from 14 to 11 CRLBs but stays: the NA's k_z, which no magnitude repairs.
- *z is the same for every magnitude that has a radial part*: slopes 0.998–1.006 and bends 11–30 nm with
  Zernikes and both edges alike.  Only a flat magnitude bends the z scale (slope 0.92–0.95, 0.96 at order 8).
- *The spline is not determined*: its hats swing ±0.1–0.4 between neighbouring knots even on the matched
  truth; only the last knot is fixed by the data.  It would need a smoothness penalty and gains nothing over
  the logistic.
- *A second centre mode is degenerate with the edge*: with Noll 11, Noll 4 and 11 combine to a near-constant
  over the centre (which the energy normalisation removes) at no cost (spline c11 on matched: −0.11 / −0.05),
  and logistic c11 stuck at its bounds on one matched seed (+21 nats).  Noll 4 alone, as the user proposed.

Untested: real beads (held-out nats, `bead_slices.py`'s z and x, y bend, ρ_c and w across the M2 days), and
holding the logistic edge in situ.

### On real beads, and the supercritical ring as its own term (October 2026, `real/edge_magnitude.py`)

Five M2 bead days (260622 Evolve; 260829, 260904, 260915, 261012 iXon), order 8, blur free, 100 nm beads, every
bead included; each variant through `run_calibration` with `bead_model`'s pupil replaced
(`results/edge_magnitude.jsonl`).  Δnats against free Zernikes (44 magnitude parameters); bends are
`bead_slices.measure`'s systematic x / y / z rms within ±600 nm.

- *The asymmetric magnitude is needed on beads*: every rotationally symmetric fit is 16 000–121 000 nats behind,
  and x or y bend by up to 11 nm (260915: y 3.4 → 10.9 nm; 260829: x 2.6 → 7.4); z barely moves (2–3.7 nm).
- *A logistic edge replaces the radial Zernikes*: symmetric, Noll 4 × logistic (3 parameters) beats Noll 4, 11,
  22, 37 on 4 of 5 days (by 760–2 860; 260904 −880); with the m ≠ 0 modes it beats free Zernikes on 4 of 5
  (by 345–1 350; 260829 −294).  ρ_c 0.973–0.995, w 0.021–0.027, about one pupil sample (2/P).
- *Monotone costs nothing where the data agree*: exp(−aρ²) equals Noll 4 within 20 nats on the four days where
  Noll 4 comes out negative; on 261012 (σx 91 nm) the data want the centre rising, and monotone loses 10 000.
  The rise follows σ over the days (the free Zernikes' profile at ρ 0.8: 1.10 at σx 91, 0.93 at σx 64), so it is
  read as the blur model, not the objective.  A ρ⁴ term stays at 0.  A Richards edge runs to its bound (ν ≈ 10)
  with a shoulder at ρ 0.93–0.95: the critical angle, n_med/NA = 0.93.
- *The bead's supercritical light* (the bead model has no depth: dye at the glass), as one factor exp(−2πκh) on
  the ring, κ = √((ρNA)² − n_med²)/λ.  One effective height reproduces a bead's height-averaged ring: the second
  cumulant of a 100 nm bead's heights (sd 22 nm) changes it by ≤ 1.2 % in amplitude, and a simulated bead
  (`synthetic/radial_magnitude.py`, *bead*) gives h 45–48 nm against its mean 50.
- *Simulated, the user's model works with the right bend*: subcritical magnitude cos θ_imm^γ (an apodisation's
  shape, γ ≥ 0) × the ring's exp(−2πκh), two parameters, recovers a bead with an extra √cos θ apodisation
  (γ 0.49–0.50, h 48–50 nm) with the subcritical profile within 0.002 and the likelihood of the logistic edge or
  better; exp(−aρ²) instead leaves the steepening to the ring (h → 0, a step s → 0.7) and is 7–30 nats worse.
  A step on the ring, a spread of heights and a hard NA cutoff add nothing.
- *Real, cos θ^γ × ring (2 symmetric parameters) with the m ≠ 0 modes*: against free Zernikes −2 372, −930, −718,
  +79, +4 786 nats (260915, 260904, 260622, 260829, 261012); against the logistic edge with them, better by
  1 022, 497, 215 on three days, equal on 260622, worse on 261012, the rising day.  The fall is all on the ring:
  the subcritical profile at ρ 0.93 is 0.88–0.98.  h 150–185 nm on four days (76 on 261012), three times a
  100 nm bead's mean height: the effective ring loses more than the bead's height explains, so it carries the
  objective's losses there too.  γ 0.025–0.21 falls with σ (0 at σx 91), the blur trade again.  A hard NA cutoff
  goes inert (ρ_c ≥ 1.04) or finds a worse optimum.  σ and the x / y / z bends do not change with the form.

So the symmetric magnitude of a bead model can be cos θ^γ below the critical angle and one effective
height on the ring, at no cost against Zernikes where the centre is monotone.  Emitters deeper than the ring's
decay length see only the cos θ^γ part.  Open: whether holding it (the ring term dropped, the in situ model's
own depth taking its place) beats the bead model's Zernike or logistic magnitude in situ on the matched M2
pairs; and the blur model, which the centre's rise and γ follow.

*The ring pinned to the bead's physics, and a layer of heights* (same five days, with the m ≠ 0 modes).  The
ring fixed to a 100 nm sphere on the glass (√(6(u − 2 + (u + 2)e^(−u))/u³), u = 4πκd; no parameter) is 12 500–
30 200 nats behind free Zernikes and 13 000–32 500 behind one free height, and z bends more (3.3–6.6 against
1.9–3.5 nm rms): γ rises to 0.24–0.41, the subcritical bend taking the ring's missing loss -- what the separation
was to avoid.  A uniform layer h₀ … h₀ + L (exact, √(e^(−4πκh₀)(1 − e^(−x))/x), x = 4πκL) collapses to one
height (L ≈ 1 nm) on three days and gains 300 nats on 260904 (h₀ 0, L 448: mean 224 nm), within 22 of one
height on 261012; on 260829 it stopped 2 100 worse.  Simulated, h₀ and L trade at equal likelihood and only
their mean is fixed (46.5 and 50.1 nm, true 50).  So the real beads send far less light into the ring than a
100 nm bead in water at NA 1.43 should, as one effective height of 150–185 nm, and a spread of heights does
not describe the difference.  Candidates: an effective NA below 1.43 (the ring's place n_med/NA and the edge
both move; NA and n_med are held at 1.43 and 1.33 here, PBS is ~1.334), the objective's coatings at its highest
angles, the polystyrene bead.  A Bertrand image of the beads separates them: the model puts the critical-angle
peak at 8.4× the centre for dye on the glass, 7.7× for a 100 nm bead; the fits imply 4.8–6.3×.

*The bead's physics with an effective NA* (`results/edge_magnitude_na.jsonl`; nominal NA 1.46 so the grid can
hold any cutoff, n_med 1.334 for PBS, with the m ≠ 0 modes).  The user's model: the exact 100 nm sphere ring,
cos θ_imm^γ and a cutoff at ρ_c (width half a pupil sample, 1/P), which is an effective NA exactly -- k_z, the
Fresnel terms and the critical angle depend on n sin θ, not on the nominal NA -- so two symmetric parameters.
Δnats against free Zernikes at the same optics, order 8:

| day | σx (nm) | NA_eff | γ | bead ring + NA | logistic edge | free height + NA | bead ring, no NA |
|---|---|---|---|---|---|---|---|
| 260904 | 64 | 1.406 | 0.22 | −1 347 | −2 961 | −3 290 | +46 813 |
| 260829 | 67 | 1.407 | 0.15 | −735 | −1 169 | −980 | +68 562 |
| 260622 | 77 | 1.399 | 0.16 | −410 | −761 | −505 | +86 713 |
| 260915 | 88 | 1.406 | 0.06 | +2 149 | −6 107 | −6 397 | +159 503 |
| 261012 | 92 | 1.427 | 0 (bound) | +4 314 | −8 228 | −325 | +157 946 |

- *The effective NA is the objective's*: 1.399–1.407 on four days, against the nominal 1.43; with it the bead's
  own supercritical light needs no free height, which with the NA free scatters from 7 to 211 nm.
- *The bead's physics with it beats free Zernikes on the three days of moderate σ*; it loses on the two of
  σx 88–92 nm, where γ is at its bound: the centre wants to rise there, the blur trade (above), not the edge.
- *σ does not move* (within 1.5 nm of the Zernike fit's on every day), nor does NA_eff follow σ.

*The asymmetric magnitude: its order, and the phase's* (same optics).  Against order 8 with the m ≠ 0 magnitude
to 8: that magnitude only to order 4 (12 coefficients, not 40) costs 3 400–20 000 nats at phase order 8 and
3 400–15 900 at order 10, while x and y bend within ±0.7 nm of the full one (better on two days, worse on two).
Phase to order 10 gains 6 300–24 700 nats for free Zernikes and 4 800–15 000 for the bead physics, and the
asymmetric magnitude does not shrink -- its rms grows from 0.05 to 0.06–0.11, much of it at orders 3 and 5 -- so it
is not phase the order lacked.  NA_eff (1.399–1.409; 1.427–1.429 on 261012), γ and σ (within 1 nm) do not change
with either.  So the symmetric part is two well-determined numbers; the asymmetric part is real structure up
to order 8 that matters for the likelihood far more than for a localisation, cause open (field dependence,
vignetting off axis).  Not yet compared: the bead physics with the m ≠ 0 magnitude to order 10 against free
Zernikes at order 10 (65 parameters against 42 here).

*Symmetric only* (no m ≠ 0 magnitude; same optics; Δnats against the symmetric Zernikes of that order, Noll
4, 11, 22, 37 at order 8 and 56 too at 10):

| day | physics (2), order 8 | logistic (3), order 8 | physics, order 10 | logistic, order 10 | asymmetric modes added, order 8 / 10 |
|---|---|---|---|---|---|
| 260904 | +1 164 | −656 | +3 065 | +748 | −97 000 / −84 000 |
| 260829 | −1 496 | −1 790 | +188 | +327 | −88 000 / −74 000 |
| 260622 | −2 133 | −2 407 | +1 373 | +942 | −19 000 / −16 000 |
| 260915 | −5 006 | −5 018 | +1 601 | +1 116 | −118 000 / −106 000 |
| 261012 | +2 322 | −11 372 | +12 383 | −731 | −53 000 / −34 000 |

σx / σy (nm) of the same fits, with free Zernikes (m ≠ 0 included, order 8) for reference:

| day | symmetric Zernikes, 8 / 10 | physics, 8 / 10 | logistic, 8 / 10 | free Zernikes, 8 |
|---|---|---|---|---|
| 260904 | 66.9/51.6, 66.6/52.8 | 66.2/51.5, 66.1/52.6 | 66.3/51.5, 66.1/52.5 | 64.8/52.7 |
| 260829 | 69.9/52.6, 68.9/53.7 | 69.5/52.5, 68.8/53.6 | 69.5/52.5, 68.9/53.6 | 67.7/54.3 |
| 260622 | 77.0/74.9, 76.6/75.1 | 76.6/74.6, 76.6/74.6 | 76.6/74.7, 76.6/74.6 | 77.2/74.3 |
| 260915 | 89.2/61.5, 88.5/62.1 | 88.8/61.1, 88.1/61.9 | 88.9/61.1, 88.3/61.9 | 87.8/62.1 |
| 261012 | 93.1/65.1, 92.2/65.4 | 94.5/66.5, 94.4/67.1 | 92.7/64.8, 92.2/65.2 | 91.8/66.4 |

σ is the same within 0.7 nm whichever symmetric form, except the physics on 261012 (+1.4–2.2 nm), where it cannot
rise towards the edge; dropping the m ≠ 0 modes widens σx by up to 2.2 nm and narrows σy by up to 1.7.  The
bead ring is the layered model's: dye in water at the heights of a sphere's slices.  A polystyrene bead (n ≈ 1.59)
is no such thing -- the dye sits inside a high-index sphere touching the glass at a point -- so the effective NA
may carry the bead's own optics too; index-matched beads, 20 nm beads or a Bertrand image would tell.

At order 8 the bead physics with γ and an effective NA does as well as the four radial Zernikes on three days
with two parameters, and within 300 nats of the logistic edge except on 261012 (the σx 92 nm day).  At order 10
the five radial Zernikes pull ahead by 190–3 100 nats (12 400 on 261012).  NA_eff (1.400–1.409, 1.427 on 261012)
and γ are those of the asymmetric fits, and the symmetric Zernikes come out the same with or without the
m ≠ 0 modes (Noll 4 within 0.004): the symmetric part does not depend on the asymmetric one.  The higher phase
order does not lessen what dropping the asymmetric magnitude costs (16 000–106 000 nats at order 10), nor the
bends it leaves: x 6–7 nm on 260829, y 9–11 nm on 260915, y 4–6 nm on 260904.

*One round blur σ instead of σx, σy* (same optics, order 8; `blur="round"`).  What the round σ costs against the
elliptical one, with the same magnitude, in nats, and z's bend (rms nm, elliptical → round):

| day (camera) | σx/σy → σ (nm) | symmetric magnitudes | with the m ≠ 0 modes | z bend |
|---|---|---|---|---|
| 260622 (Evolve) | 77/75 → 76 | 200–220 | 450–530 | 1.4–1.8 → 1.5–1.9 |
| 260829 (iXon) | 70/53 → 61 | 10 000 | 5 600–5 800 | 2.0–3.8 → 2.9–3.4 |
| 260904 (iXon) | 67/52 → 59 | 5 600–6 200 | 3 200–3 500 | 3.7–4.0 → 5.5–6.0 |
| 260915 (iXon) | 89/61 → 75 | 69 600–70 100 | 44 200–54 300 | 2.0–3.1 → 6.4–6.7 |
| 261012 (iXon) | 93/65 → 79 | 78 500–80 500 | 57 600–59 000 | 1.6–2.3 → 8.1–9.0 |

The anisotropy belongs to the iXon: on the Evolve day a round σ costs nothing, on the iXon days up to 80 000
nats and a z bent by up to 9 nm.  The m ≠ 0 magnitude takes part of it (the cost drops by a quarter to a half
with it, its rms grows to 0.06–0.11), not all.  NA_eff, γ and the order of the magnitude models do not change.
So the elliptical σ stays, as the camera's term rather than the optics' (an EMCCD's transfer along one axis, the
open question of roadmap item 6), and the magnitude findings above do not depend on it.

## The minimal model (November 2026; `model.MinimalPupil`, the bead calibration's default)

What M5's sixteen bead stacks (`docs/uipsf/m5-media.md`, `benchmarks/uipsf/real/m5_consensus.py`)
decided, as the user's choices:

- **Phase**: every Zernike to the order, learnt.
- **Magnitude**: rotationally symmetric and physical.  cos θ_imm^γ, γ learnt (0.32–0.41 on the 100 nm beads
  in two colours, oil and buffer, with and without the 3D lens); times, where n_med < NA, the ring
  exp(−2πκh), h learnt; times the aperture, a cutoff of a pupil sample's width at the objective's NA on a
  grid reaching 1.51 for NA 1.50 (`GRID_MARGIN`): at the nominal NA the grid's edge cut light the beads
  wanted.  No m ≠ 0 magnitude: free, x6 or xy8 won 0.2–80 k nats per set, but held at the other sets'
  joint estimate they cost 2–36 k each -- they follow the acquisition, not the objective.  They also move
  γ: the magnitude tilt (Noll 2, 3) raised it by 0.03, the rest barely.
- **Blur**: one σ, learnt, on top of the pixel's own p/√12 (`VectorPSF.pixel_blur`), which the model
  needs because it is drawn at pixel centres; held at the pixel's alone is *fixed* at 0.
- **Drift**: *linear per stack* (`BeadStackGeometry`), two numbers per stack.  On M5 every stack drifted in
  x by 5–54 nm per µm, the same sign everywhere, and the drift follows the time since the stack began (the
  40 nm stacks starting at different heights drift alike from their start), bending as it settles.  A free
  drift per frame follows that (0.1–2.5 nm lateral bias against 1.3–4.7), but the PSF is the linear one's:
  coma within 0.2/0.5 nm rms (Z7/Z8), σ 0.1 nm, γ 0.01; without drift the coma is off by up to 5 nm
  and γ by 0.03.

Open: the 40 nm beads learn γ 0.13–0.26 beside a σ of 45–50 nm where the 100 nm beads learn 0.28–0.41
and 22–36 nm -- the magnitude is the objective's and cannot depend on the bead, so something else is
read as both; whether σ should be learnt beside a field-dependent pupil; the magnitude tilt.

## The supercritical ring on a Zernike magnitude (November 2026; `model.ZernikePupil`, `real/m5_psf_model.py`)

The ring's exp(−2πκh) moved from `MinimalPupil` into `ZernikePupil`, so *Zernike*, *symmetric* and *fixed*
magnitudes can have it, and `VectorPSF.for_emitters` drops it for every pupil.  On request only (``zernike_ring``,
not in the form; the user's decision after the study below): a minimal magnitude has it by default, a Zernike one
not.  The question (the user's): without it the Zernikes must make the ring's loss, a kink at ρ = n_med/NA, with high
radial orders, and that loss stays in a spline for single molecules.  Simulated (`test_zernike_ring.py`), h
comes back within 15 nm and the other modes stay at 0, where without the ring the radial modes take the loss up.

On M5's 100 nm beads in buffer, order 8, every bead (`results/m5_zernike_ring.jsonl`, run while the ring was the Zernikes' default: its
`free` and `symmetric` rows are with the ring, `-noring` without; objective = −log L, lower
is better; bias = the spline's centred z error on the beads, rms / max within ±600 nm):

| acquisition | model | −log L | h (nm) | Noll 4 / 11 / 22 | bias rms / max |
|---|---|---|---|---|---|
| 676, 3D | Zernike + ring | 1 578 396 | 159 | −0.005 / +0.071 / +0.059 | 67.2 / 110 |
| | Zernike, no ring | 1 590 557 | -- | −0.189 / −0.081 / −0.030 | 10.2 / 21 |
| | Zernike + ring, spline with the ring | | | | 9.3 / 18 |
| | symmetric + ring | 1 801 788 | 157 | −0.010 / +0.065 / +0.056 | 62.7 / 100 |
| | symmetric, no ring | 1 811 184 | -- | −0.191 / −0.085 / −0.031 | 11.3 / 25 |
| | minimal | 1 813 355 | 60 | γ 0.36 | 28.7 / 51 |
| 600, 2D | Zernike + ring | 1 711 886 | 119 | −0.074 / +0.013 / +0.018 | 57.9 / 98 |
| | Zernike, no ring | 1 723 478 | -- | −0.206 / −0.096 / −0.037 | 12.9 / 22 |
| | symmetric + ring | 1 957 871 | 68 | −0.130 / −0.040 / −0.011 | 29.4 / 56 |
| | symmetric, no ring | 1 962 330 | -- | −0.200 / −0.097 / −0.037 | 11.5 / 20 |
| | minimal | 1 958 809 | 66 | γ 0.36 | 27.6 / 50 |

- *The ring wins likelihood*: 11 600–12 200 nats with free Zernikes, 4 500–9 400 with symmetric ones.
- *But h is not the beads' alone*: with free radial modes it runs to 119–159 nm, twice the minimal model's 60–66,
  and Noll 11 and 22 turn positive to give the edge back -- the ring and the radial modes trade, as on M2's
  beads in October (h 150–185 with cos θ^γ, "it carries the objective's losses there too").  Only where the
  radial modes were small anyway (600 2D, symmetric) does h land at the minimal model's.
- *Stripping that h moves the spline*: the molecules' spline fits the beads with 58–67 nm rms of z bias, against
  10–13 without the ring and 9.3 with the ring kept in the spline.  The beads' own view is the best model yet;
  whether the molecules' view is right depends on how much of h is the beads' and how much the objective's,
  which beads alone cannot say.

- *And the stripping is not a shift*: the bias is already centred per bead, and fitted against stage z the
  molecules' spline is compressed -- slope 0.83 / 0.91 (676 / 600) with free Zernikes and the ring, 0.84 / 0.96
  symmetric, against 0.98 without the ring, 0.98 with the ring kept in the spline and 0.94 / 0.95 for the minimal
  model's h of 60 -- most of it below the focus, where the error rises by about 100 nm and levels off.  The
  free h is twice what the beads would give, so most of that compression is the radial modes' work moved into h.

Open: hold h (at the bead's physics, or at a minimal model's) under free Zernikes, or keep the radial modes above
Noll 4 out while the ring is learnt; a Bertrand image or beads of another size would separate the beads' share.

## One PSF model (November 2026; `model/build.py`, `VectorPSF.for_emitters`, `VectorPSF.describe`)

The minimal model was the bead calibration's default, but every other workflow built its pupil and PSF itself
and kept its own copy of the choices that come with them.  The copies drifted: in situ handed pupils on as
Zernike-magnitude dicts, so a minimal bead model gave it a flat magnitude (and Spline 3D's *focus in situ*
regressed with it); `workflows/spline.py` and `movie.py` rebuilt the PSF and dropped the pixel's blur, and kept
the beads' ring damping for molecules.  Now there is one of each:

- **One description of the choices**: `smappy.calibrate.pupil.PSFModelSettings` (Zernike order, magnitude,
  blur, blur σ, pixel blur, SAF damping), a section of `BeadSettings` (one or two channels), of the window's in
  situ run (which reads it from the same form) and of `FourPiBeadSettings` (the same defaults, *same magnitude*
  on: one γ for both objectives; `docs/4pi.md` §23).  Each workflow keeps only its own fields
  beside it; the form shows what a method reads (`model_shown`: in situ hides the magnitude, the SAF damping,
  the bead's size, the drift and field dependence; the SAF damping only below the NA, a Zernike magnitude's only on request since November 2026).
  The form's main rows are the order and the magnitude; the blur and its σ are under *more*, and the pixel
  blur is not in the form at all (always on; `pixel_blur=False` for scripts that reproduce older models).
  A model file keeps the options nested (``psf``), version 6.
- **One builder**: `pupil_grid` (the grid, `GRID_MARGIN` beyond the NA for a minimal pupil), `make_pupil`
  (minimal or Zernike, with what it holds) and `make_psf` (the blur, the pixel's under it).  `bead_model`,
  `insitu_model` (SAF damping always off: it is the beads') and `FourPiModel`'s own pupils go through them;
  `fourpi_beads.learn` builds both objectives' pupils on one `pupil_grid`.  A spec that cannot hold what it is
  given (a minimal pupil and Zernike magnitude modes, or the reverse) is refused, not silently half-held.
- **One point-emitter view**: `VectorPSF.for_emitters(roi, upsample)` -- rebuilt from the settings
  (`VectorPSF.resized`), no bead kernel, a minimal pupil's ring undamped (`MinimalPupil.without_ring`: a ring
  at h = 0 is exactly no ring), the blur, its pixel part, kind and analyser kept.  `sample_psf`, `movie.render`
  and `sample_iab` draw through it.  Bead scoring's spline (`SplineFrames`) fits beads, so it keeps the beads'
  own PSF on its larger grid (`resized`), the pixel's blur now included.  `test_psf_model.py` compares a
  movie's spot with `sample_psf` and the scoring spline with the model's forward pass; both failed on the old
  rebuilds.
- **One hand-over**: `VectorPSF.describe(p)`, plain data: ``kind`` (minimal, zernike), ``phase_nm`` (every
  mode, held ones included, in nm of wavefront), ``gamma`` or ``magnitude`` (a Zernike pupil's modes),
  ``sigma_nm`` and ``pixel_blur``, and the optics.  The beads' h is left out: nothing downstream holds it.
  `held_from` makes what a model holds of it (`Held`: phase above the order, and γ or the symmetric magnitude
  modes; `MinimalPupil(held_gamma=, held_ring_h=)` holds γ and h as `ZernikePupil` holds modes), `start_from`
  its start.  A bead model holds γ by its spec, *pupil magnitude* "held" with ``held_gamma`` / ``held_na``
  (`build.spec_held`), filled by SMAPpy from the start model or the microscope (`calibrate.pupil.hold_gamma`) and
  kept in the model's options, so halves and a model read back hold the same.  *Add to microscope...* keeps the description (`objective_pupil`); `microscope_db.pupil_for`
  finds only described pupils -- the older dicts are no longer used, and are kept again from a new bead model.
  In situ (`insitu_run.held_pupil`) holds γ and the phase above the order and learns σ, the focus and the phase
  up to it; *hold* every aberration holds γ and every phase mode, which is what Spline 3D's *focus in situ*
  does with the bead model.

The user's decisions behind it: γ per channel in a dual calibration, and per colour in the microscope
database -- to revisit: if the channels' γ come out alike, one shared γ; σ round by default everywhere, in situ
included (*free* stays an option; in situ measured on it, "In situ on the minimal model": round stays); 4Pi gets one γ for both objectives under *same
magnitude* (`fourpi.MAGNITUDE`) and the same grid margin as one objective; no legacy for the old kept pupils.

**4Pi on the minimal pupil** (`docs/4pi.md` §23): the form's default since November 2026.  On uiPSF v1's 18
Zenodo 4Pi beads it is 9 700 nats behind the symmetric Zernikes at the nominal NA (1.35) and 4 900 ahead with
the aperture at 1.32, the effective NA 0.976 of the nominal one, as one objective's beads found (1.40 against
1.43); one γ costs nothing against one per objective (0.400 / 0.405).  `FourPiModel` had ignored
``pixel_blur`` since the builder came in (it blurred by `blur(p)`); it now blurs by `image_sigma(p)` as
`VectorPSF` does.  The aperture can be learnt (`MinimalPupil(learn_na=True)`, *learn NA*; `pupil.na`, shared
under *same magnitude* as γ is, described as ``na`` and held with γ by `held_from`), but the default is the typed
NA: why the aperture is that small is open (§23 there).

## The sample's index learnt (November 2026; `optics/medium.py`, `VectorPSF.learn_n_med`)

A diagnostic for every model -- beads in one and two channels, in situ, 4Pi: the sample's refractive index
``optics.n_med`` learnt from the typed one (*learn sample index*, `PSFModelSettings.learn_n_med`, off by default).
It was asked for by the effective NA the minimal pupil wants (`docs/4pi.md` §23-24): a buffer of lower index than
typed cuts the light at its own index.

- **Held, nothing changes.**  `PupilGrid.build` precomputes k_z,med, cos θ_med, the Fresnel factors and the
  apodisation once, in float64, and `VectorPSF.__init__` the dipole fields from them.  Without
  ``optics.n_med`` among the parameters every path reads those (`VectorPSF.medium`); the spec exists only with
  ``learn_n_med``.
- **Learnt, the medium's maps are functions of a tensor** (`optics.medium`): `maps` (cos θ_med, sin θ_med,
  k_z,med and κ = Im k_z,med) and `fields` (aperture × apodisation × dipole fields), on the device in its dtype.
  Two choices make them differentiable: cos θ_med through `layers._root`'s smoothed root, ε a 64th of how far
  1 − (ρ·NA/n)² moves between samples at the rim -- the same kink as a tilt's, the same remedy -- and
  t_p·apodisation, t_s·apodisation formed with cos θ_med cancelled, finite at the critical angle where the grid's
  separate factors are 0/0.  Away from the critical angle they equal the grid's to 10⁻⁹ (`test_medium.py`).
- **What reads it**: the fields and their energy per pupil sample (`pupil_field`'s normalisation; the reference
  energy and `norm` stay the typed index's, and cancel), the depth's wave in situ (k_z,med, and the layered
  model's `coefficients` / `derivatives` with a tilt), and a minimal pupil's ring, κ = Im k_z,med.
- **The ring is decided when the pupil is built**, from the typed n_med (`MinimalPupil`): with one, κ follows the
  learnt index through the smoothed root, so n_med can cross a pupil sample, or the NA, and stay differentiable
  (`test_the_index_is_differentiable_through_the_critical_angle`); without one -- a typed index above the NA --
  none is added, nor h, which the data could not fix while n_med stays above the NA.
- **The solver**: n_med is in `psf_names` but in no pupil group, so its column is a JVP through the whole model;
  the pupil's and the emitters' linearised columns read the fields at the learnt index (`VectorPSF.medium` in
  `pupil_linearisation` / `field_linearisation`, k_z,med in `emitter_linearisation`).  The linearised normal
  equations equal the JVPs' for beads, a bead kernel, the minimal pupil's ring, two channels and in situ
  (`test_medium.py`), and for 4Pi (`test_fourpi.py`, minimal pupils, matched and below the NA).
- **One sample**: `channels.SHARED` -- a channel c ≥ 1 reads the main channel's ``optics.n_med`` under its plain
  name, and both 4Pi objectives the same one.  4Pi's first stage holds it at the typed value
  (`workflows.fourpi.HELD_FIRST`): free beside the pupils' gross shape it trades with the magnitude and Δz.
- **Kept**: the model file's ``psf.learn_n_med`` and the learnt value among the shared parameters;
  `VectorPSF.describe` gives ``n_medium`` (typed or learnt, ``n_medium_learnt``); `start_values` carries it.
- **Recovered**: one objective's beads (NA 1.5, the minimal pupil with its ring) drawn at 1.36 and 1.40 give
  1.3596 ± 0.0011 and 1.3998 ± 0.0009 from a typed 1.33 (`test_beads_give_their_sample_index_back_within_its_crlb`,
  long tier); 4Pi beads drawn at 1.37 behind objectives typed index-matched give it back within 3 CRLB
  (`test_4pi_beads_give_their_buffers_index_back_within_its_crlb`, long tier).
- **In situ it says little**: a wrong index over 2 µm is taken up by the spherical modes, σ and the focus ("A wrong
  sample index in situ", above), so there it is offered as a check, not expected to be determined.

On real beads: `docs/4pi.md` §24.

## In situ on the minimal model (November 2026; `benchmarks/uipsf/{real,synthetic}/insitu_minimal.py`)

In situ as the window runs it since #133: the minimal pupil, order 6, γ and the phase above the order held from
the bead model (or the microscope), no SAF damping, the blur round, the focus learnt with the coverslip's edge.
Results `insitu_minimal.jsonl` (real) and `insitu_minimal_sim.jsonl` (simulated); molecules found once at 25 px
(`~/.cache/uipsf/insitu_{jan,2ch,tub}/rois_r25.pkl`), every run on the CPU (3–4 threads, 14–37 min).

**Where γ comes from.**  Without a start model in situ holds the microscope's γ (`microscope_db.gamma_of`: the
entry's ``gamma``, or a minimal pupil kept under any state of the 3D lens, nearest in emission, with the NA it
learnt if it did, since the two trade): γ is the objective's apodisation and nothing else's (the user's decision).  Only with none a nominal 0.36
(`build.NOMINAL_GAMMA`, M5's 100 nm beads), with a warning -- see below for why it must not pass silently.

**Simulated** (`synthetic/insitu_minimal.py`: M2's optics, January's bead phase, γ 0.36, 1500 frames, molecules
0–1300 nm, a tenth on the coverslip, focus 430 nm started at 580; ~1400 learnt, ~350 held out; Δnats per held-out
molecule against the truth's model):

| truth σ (nm) | learnt | start | Noll 6 error (rad) | σ (nm) | focus error (nm) | Δnats / molecule | twin |
|---|---|---|---|---|---|---|---|
| 55 round | round | truth / cold | +0.002 / +0.002 | 55.0 / 55.0 | 0.0 / 0.2 | 0.002 / 0.003 | +761 / +752 |
| 55 round | free | truth / cold | +0.002 / +0.002 | 54.7 × 55.4 / 54.8 × 55.2 | 0.0 / 0.3 | 0.001 / 0.002 | +738 / +745 |
| 50 × 65 | round | truth / cold | −0.011 / −0.012 | 55.9 / 55.9 | 0.1 / 0.3 | 0.080 / 0.079 | +795 / +779 |
| 50 × 65 | free | truth / cold | +0.004 / +0.005 | 49.5 × 64.2 / 49.1 × 64.1 | 2.5 / 1.5 | 0.009 / 0.010 | +678 / +685 |

The cold start (Noll 6 −0.5, every other mode 0) ends where the truth's does in every case; the coverslip edge
takes the focus from 580 to within 3 nm in two rounds (edge 27–40 nm, then ≤ 3); every phase mode within 3σ.  A
round blur on an anisotropic truth costs 0.01 rad of astigmatism and 0.08 nats per molecule: the 0.2–0.3 rad of
October's 15 px runs is not what a round σ does on the minimal model at 25 px.

**M2's matched pairs** (`real/insitu_minimal.py`; the beads learnt again with the minimal model, round σ, order 8:
January γ 0.078, σ 66.8, Noll 6 −0.696; dual-channel's right half γ 0.159, σ 60.3, Noll 6 +0.655; dual-channel
learnt with haze ≤ 1.5, which 25 px needs there).  Δnats per held-out molecule against the pair's best run:

| pair | σ | start | Noll 6 (beads) | Noll 12 | σ (nm) | focus (nm) | last edge (nm) | Δnats / molecule |
|---|---|---|---|---|---|---|---|---|
| January | round | bead / cold | −0.750 / −0.727 (−0.696) | −0.106 / −0.092 | 50.7 / 50.6 | 457 / 450 | −13 / −16 | 0.41 / 0.11 |
| January | free | bead / cold | −0.738 / −0.726 | −0.098 / −0.091 | 47.5 × 55.2 / 47.3 × 54.8 | 449 / 443 | −22 / −27 | 0.39 / 0.41 |
| dual | round | bead / cold | +0.679 / +0.678 (+0.655) | +0.033 / +0.037 | 48.3 / 47.0 | 660 / 650 | −45 / −73 | 0 / 1.02 |
| dual | free | bead / cold | +0.628 / +0.672 | −0.004 / +0.029 | 65.9 × 34.3 / 62.5 × 35.4 | 583 / 613 | −11 / −41 | 0.58 / 1.06 |

- *A round σ holds at 25 px.*  Both pairs land within 0.03–0.05 rad of their beads' astigmatism from both starts,
  round or free; October's 15 px solution B (−0.96 … −1.05 on January) does not appear with the beads' γ held.
- *A free σ buys nothing measurable*: on January it is 8 nm stronger along y and scores as round does; on the dual
  channel it doubles along x (66 × 34), moves the astigmatism by up to 0.05 rad between starts, and scores worse.
  The spread between starts (0.3–1 nat per molecule) is as large as anything σ changes.
- *The dual channel's focus still does not settle* at 25 px (583–660 nm, the edge 10–73 nm off after four
  rounds), round or free -- the high, uneven background of October's section.

**γ decides the astigmatism, not σ.**  January held at the nominal 0.36 instead of its beads' 0.078: Noll 6
−0.935, Noll 12 −0.170 -- solution B -- and the best held-out score of all (0.11–0.41 nats per molecule ahead).
Learnt from the molecules (*hold* nothing, the focus from the coverslip) γ comes out 0.361, with Noll 6 −0.972
and Noll 12 −0.171.  So January's molecules want γ ≈ 0.36 and 0.25 rad more astigmatism; its beads want γ 0.08
and their own.  The dual channel does not: held at 0.36 its astigmatism stays (+0.675 against +0.679) and the
held-out molecules score 2.1 nats per molecule worse than with its beads' 0.159.  On January the A/B ambiguity of
October is the magnitude's: holding the beads' γ is what gives in situ the beads' astigmatism.  Which γ is the microscope's is the open question.  On M2's beads it is not the
aperture -- *learn NA* gives 1.434 (January) and 1.4225 (dual), γ 0.075 and 0.162, 20 and 66 nats over 21 and 16
beads -- nor the blur: σ held at the pixel's own makes γ smaller (0.000 and 0.058) and the fit 31 k and 274 k
nats worse, the astigmatism within 0.01.  M5's 100 nm beads learnt 0.32–0.41 on another objective; M2's
molecules ask for that, M2's beads for a fifth of it.  To find out: a sample of known geometry on M2, or M2's
beads of 40 nm.

**Depth, n_med and spherical aberration with γ held** (simulated, the true index 1.37, round σ; focus error,
the heights' slope against the truth and their median error, Noll 11's error):

| fitted n_med | γ | start | focus error (nm) | γ learnt | slope | median height error (nm) | Noll 11 (rad) | σ (nm, true 55) | Δnats / molecule |
|---|---|---|---|---|---|---|---|---|---|
| 1.37 | held | truth / cold | 3.7 / 3.8 | – | 0.985 | 0.1 / 0.0 | +0.006 | 55.1 | 0.001 |
| 1.37 | learnt | truth / cold | 4.8 / 5.5 | 0.381 / 0.380 | 0.990 | 1.0 / 1.5 | +0.005 | 55.0 | 0.000 |
| 1.33 | held | truth / cold | 12.1 / 11.9 | – | 0.953 | −21 | +0.041 | 48.6 | 0.043 |
| 1.33 | learnt | truth / cold | 20.5 / 20.3 | 0.486 / 0.484 | 0.977 | −13 | +0.036 | 48.4 | 0.019 |

With the right index the focus is found to 4–6 nm either way: the coverslip edge, not γ, fixes it.  With the
index 0.04 low, a held γ puts the mismatch into σ (−6 nm), Noll 11 (+0.04 rad) and the z scale (−5 %); a learnt γ
takes part of it (0.36 → 0.49) and fits better (0.02 nats per molecule), the focus 8 nm farther off.  So holding γ
does not determine the focus better when the edge is there; it keeps γ a property of the objective, which a wrong
index otherwise moves by a third.  Two starts end within 2 nm in every case.

**The twin test and the coverslip edge on the minimal pupil**: the twin agreed on every simulated run (+678 …
+795 nats) and on both M2 pairs (+375 … +4449, January held at 0.36: +18 973); the edge brought the simulated
focus from 580 nm to within 3 nm and January's to within 16 nm of the bead start's.

**Zenodo `1ch_smlm_tubulin`** (no beads: the nominal γ held, as a microscope with none would; v1's optics, NA 1.35
silicone, 1.406, 670 nm, 108 nm; no coverslip edge, the focus from 1500 nm; three rounds; started from 0.85 and
0.5 rad of Noll 6): every run -- round or free, either start -- ends at Noll 6 1.005, Noll 5 0.118, focus 1466–1467
nm, the four within 0.016 nats per held-out molecule.  σ 70.9 round, 69 × 73 free: the round blur loses nothing.
v1 (its magnitude fixed, γ = 0 in effect) has 0.852, October's v2 with a fixed magnitude 0.901: more γ, more
astigmatism, as on January.  The twin test is undecided as matched indices make it (−86 … +5 nats over ~1800
molecules), and with −86 the run warns.

**Spline 3D's *focus in situ*** (`calibrate.depth.insitu_focus`, every aberration of a minimal bead model held: the
January beads learnt with the window's defaults, the January movie, 1000 molecules, two rounds) from no start
(its own estimate), 300 and 900 nm: focus 530, 524 and 535 nm, each ± 4 nm, half of the edge's window on the
coverslip, the blur 53–54 nm, the heights' 5 / 50 / 95 % at −40 / 670 / 1820 nm; 4 min each.  Stable to 12 nm and
sensible; ~80 nm above in situ's own 443–457 nm, which learns the low orders the focus run holds at the beads'.

**Settled**: σ stays round in situ, the default (free costs nothing on a round truth and gains nothing on real
data); γ the microscope's, never learnt by default.  **Open**: which γ M2's objective has -- its January beads' 0.08, its
August beads' 0.16 (the same objective and colour, another camera: γ is not as fixed as decided) or what its
January molecules ask for, 0.36; the dual channel's focus at 25 px.

## In situ against molecule stacks on M2 (November 2026)

The question: on one microscope on one day, does in situ learning from a blinking movie inside a cell give the
same PSF as learning from molecules on the coverslip in z sweeps (M9, `molecule-stacks.md`)?  And which of the
two should be used to fit the cell?  Scripts are in `benchmarks/uipsf/real/m2_pairs/` and results in
`benchmarks/uipsf/results/m2_pairs_*.jsonl`.  The data are not in git; the scripts read them from `$M2_DATA`.

**The paired data** were taken on M2 on 12 November 2026 with the Andor iXon (EM, pre-amp gain 1, chip ROI
254-59-202-218, 127 × 116 nm pixels on the astigmatic path), 50 ms frames, 638 nm excitation, emission taken as
690 nm, and the same objective (NA 1.43, oil 1.516).  All three sets share the camera ROI and laser settings
and were taken within 3.5 hours:
- `261112_MR_Intercalib2_Beads_1_700`: 5 bead stacks of 61 frames, ±1.5 µm in 50 nm steps (19:11).
- `261112_MR_Intercalib2_BGAAF647_50ms_30i_nucleus_1`: the in situ movie, BG-AF647 on nuclear pores of a fixed,
  permeabilised cell in a dSTORM GLOX buffer.  Two files, ~72 000 frames, the focus held by the focus lock
  (20:16).
- `261112_MR_Intercalib2_AB_50ms_coverslip`: AF647 molecules on the glass, 10 sweeps of 61 frames, ±1.5 µm in
  50 nm steps (22:25); its buffer is not recorded.

A second molecule set, `NBX4_50ms_coverslip`, gave too few molecules to learn from (2050; order 6 still
fails).  The metadata do not record the cylindrical lens or the collar.  Every model's Noll 6 of 57-87 nm says
the lens was in throughout.  The user confirmed that the movie was taken under the beads' conditions.

**The runs** all use the minimal pupil (`model.MinimalPupil`), Zernike phase to order 8 and a round σ.  They are
run by `m2_new.py` with environment variables, one line of `m2_pairs_runs.jsonl` each.
- *Molecule stack* `ab_n1345`: n_med 1.345 (a GLOX buffer, below).  γ learnt.  σ round and learnt.  The height
  above the glass learnt (h; since 58f38c76 the default holds it at 5 nm, so a rerun needs `HEIGHT=` unset to
  *auto*).  A focus per sweep and the focal plane's slope learnt.  The region is 21 px (`REGION_NM` 2600 nm).
  The selection is the soft one, now the default (525e9cb1), at significance 5.  4000 molecules were drawn of
  4553 that passed and 3468 kept after two rounds.  8.5 min on Apple's GPU.
- *In situ* (`run_insitu`, the region 25 px, `REGION_NM` 3000 nm), 1777 molecules used, 223 held out and 4105
  not drawn, started from the stack model:
  - `insitu_start_edge_n1345_ab_n1345` is the main comparison.  *hold* is the start's: γ 0.122 and the phase
    above order 8 (none at order 8) held from the stack model.  The phase to order 8 and σ are learnt, and the
    focus comes from the coverslip edge (`FOCUS_FIT=coverslip`).  n_med is 1.345.
  - `insitu_ab` is the free variant: n_med 1.33, γ 0.068 held from an earlier AB model (n 1.33), and the focus
    learnt.
  - `insitu_start_edge_n1345_tilt_s315_ab_n1345` adds a learnt coverslip tilt with σ held at the stack's 31.5 nm.
  - `insitu_all_n1345_ab_n1345` holds every aberration of the stack model and learns only the focus and σ.
    `insitu_all_n1345_tilt_s315_ab_n1345` does the same with a tilt and σ held.
- *Beads* (`beads`), for reference: 16 beads of 100 nm, linear drift, γ and σ learnt.

**The index.**  The literature has 1.34-1.35 for a GLOX/MEA dSTORM buffer, and the user expects a fixed,
permeabilised cell to be only slightly higher, so n_med is held at 1.345.  Learnt in situ with every aberration of the stack held, it went to 1.41 and gained only 650 nats over 1777
molecules (`insitu_all_nmed_ab`).  The index presets in the PSF calibration and
the fitters (a251380e) came from this.

**The comparison.**  Phase in nm rms.  Noll 4 is not a learnt mode, since each geometry's focus takes the
defocus, so the focus column stands in for it.  The two Δnats columns score each model on molecules that no
model learnt from, using `cross_score.py`, and are given in nats per molecule against the stack model (negative:
fits better):
- *stack held-out*: the 553 AB molecules that passed but were not drawn.  Each model's pupil, γ and σ are
  held, the stack geometry (sweep foci, plane, h) is learnt again on the same 600 drawn molecules, and then x,
  y, photons and background are free.
- *in situ held-out*: the movie's 223 *held out* molecules, drawn like the 1777 used (each z bin's share).
  Apart from them, its 4105 *not drawn*: the bins' surplus, which over-represent the heights where molecules
  are plentiful.  x, y, z, photons and background
  are free from five heights, and the best start is kept.  An in situ model uses its own focus.  The stack
  model enters as `insitu_all_n1345_ab_n1345`: every aberration held, the focus and σ learnt (420 nm,
  39.5 nm).  The stack held with a tilt (`insitu_all_n1345_tilt_s315_ab_n1345`) scores −0.22 / +1.52.

| model | Z5 | Z6 | Z7 | Z8 | Z11 | Z12 | Z16 | Z22 | Z37 | γ | σ (nm) | focus (nm) | h (nm) | Δ stack held-out | Δ in situ held out / not drawn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stack `ab_n1345` | −4.0 | 56.6 | −3.6 | 4.6 | 24.2 | 0.2 | 1.7 | 7.4 | −4.1 | 0.122 (learnt) | 31.5 | per sweep | 75 ± 4 (68 refit) | 0 | 0 / 0 (focus 420, σ 39.5) |
| in situ, edge, n 1.345 | −2.2 | 71.9 | −3.5 | 41.3 | 55.1 | 17.4 | 30.6 | 34.4 | 17.5 | 0.122 (held) | 38.8 | 682 | (151 refit) | +4.51 | −1.75 / +0.36 |
| in situ, edge, order 6, n 1.345 | −6.0 | 61.3 | 0.7 | 24.7 | 29.5 | 6.2 | 14.4 | 10.0 | −4.1 (held) | 0.122 (held) | 36.1 | 537 | (200 refit, the bound) | +2.32 | −1.61 / +1.09 |
| in situ free, n 1.33 | −1.7 | 86.7 | −5.8 | 49.8 | 80.8 | 30.7 | 35.0 | 50.4 | 22.7 | 0.068 (held) | 36.3 | 1052 | (200 refit, the bound) | +8.43 | −2.75 / +0.50 |
| in situ, edge + tilt, σ held | −4.7 | 57.8 | −22.9 | 9.9 | 37.7 | −0.1 | 0.5 | 12.6 | 3.3 | 0.122 (held) | 31.5 (held) | 1220 | – | – | −1.25 / +2.12 |
| beads | −4.1 | 57.8 | −5.5 | −3.3 | 21.4 | −0.5 | −6.5 | 3.6 | – | 0.102 (learnt) | 50.8 | – | – | – | – |

Things to read from the table:
- *The stack and the beads agree*.  Astigmatism matches within 1.3 nm and spherical within 3 nm.  The x coma
  (Z8, Z16) differs by 8 nm, and it is not the beads' sideways drift: without drift Z8 is −3.6.
- *In situ does not agree with them.*  The free and edge-pinned runs put 15-30 nm more into astigmatism (Z6),
  31-57 nm more into primary spherical (Z11), and 30-50 nm into x coma (Z8, Z16), secondary spherical (Z22,
  Z37) and Z12.  These are the pupil's even and x-odd modes, the ones that depth, the index and a tilt about y
  all produce.
- *A tilt takes most of the excess.*  With a coverslip tilt learnt (−1.6° about y, σ held), Z6, Z8, Z16 and
  Z12 return to the stack's within 6 nm.  Z11 keeps 13 nm extra and y coma (Z7, Z17) takes −20 nm instead.  A
  1.6° tilt is larger than the user expects.  Held at every aberration of the stack, the movie asks for
  −2.9°.
- *On held-out molecules each model wins on its own data.*  On the stack set the in situ pupils lose 4.5 and
  8.4 nats per molecule, and the refit then pushes the molecules' height to 151 and 200 nm (the bound), against
  the stack's own 68-75 nm.  On the in situ set's own held-out molecules the in situ pupils win by
  1.75 and 2.75 nats per molecule.  The surplus molecules (*not drawn*) go the other way by 0.36-0.50.  Which
  heights the surplus crowds at, and so where in z the stack's pupil is the better one, is not yet checked.  On the
  molecules they learnt from, the in situ pupils had led by ~3 nats per molecule (`fair_insitu`), so part of
  that lead was fitting their own molecules.  The two samples still ask for different PSFs: no single pupil
  with only the focus learnt serves both.

**z linearity in the cell**, from the simulation in `zfit_vs_zgt.py`.  The truth is the stack model propagated
into the sample (n 1.345, focus 607 nm, no tilt) at heights 0-1200 nm, with the movie's photons (4570) and
background (98).  Each model localises the spots, and the table gives the slope of z_fit against z_gt and the
rms about the line over 0-1000 nm:

| model | slope | rms (nm) |
|---|---|---|
| stack held, tilt learnt (`insitu_all_n1345_tilt_s315`) | 0.99 | 6 |
| in situ edge, n 1.345 | 1.03 | 12 |
| in situ free, n 1.33 | 1.08 | 15 |
| in situ edge + tilt, σ held | 1.13 | 13 |
| the stack's spline on the glass, no depth (`coverslip_fit.py`) | 1.17 | 37, strongly bent |

Every in situ model, and the stack model redrawn at depth, stays far straighter than a coverslip calibration
used as it is.  For fitting a cell, the depth matters more than which pupil is used.

**The control** (`insitu_control.py`) simulates a movie from the stack model at depth: molecules 0-1000 nm high,
a tenth on the glass, the movie's photons and background, 160 × 160 px, 4000 frames.  It is learnt as the real
movie was.  Every mode comes back within ~1 nm (Z6 55.4 for a truth of 56.6, Z11 23.6 for 24.2), the focus
607 nm, σ 30.2 for 31.5.  So in situ on this geometry and these settings is sound.  The 15-60 nm differences in
the table are in the data, not the method.

**NPC ring separation against z** (`npc_rings.chain.yaml`, `rings.batch.yaml`, `rings_vs_z.py`;
`m2_pairs_npc_rings.jsonl`).  The movie was fitted with Spline 3D under each calibration and drift-corrected
with RCC.  The pores come from *Segment regions*' NPC preset, with a two-Gaussian Line Profile in z per pore.
The table keeps pores whose separation error is below 10 nm, 20-120 nm apart, with at least 40 localisations:

| calibration | pores | separation (nm, median) | slope against z (nm per µm) |
|---|---|---|---|
| stack spline as calibrated (no depth) | 177 | 62.1 | 2 |
| stack redrawn at the focus (*auto*) | 153 | 55.0 | 24 |
| in situ free, n 1.33 | 178 | 59.2 | 15 |
| in situ from beads | 179 | 58.6 | 17 |
| in situ edge, n 1.345 | 183 | 56.6 | 19 |
| in situ edge + tilt, σ held | 160 | 59.6 | 37 |
| stack held + tilt | 167 | 53.4 | 28 |

The pores sit at two depths, near the coverslip and ~550 nm up.  The upper group reads 2-22 nm wider under
every calibration, more than the z scale explains.  Those pores are likely tilted on the nuclear envelope, so
this is not yet a clean test of linearity.

**Ruled out**:
- *A wrong index alone.*  At 1.345 the gap stays.  Learning n_med goes to 1.41 and recovers only 650 nats.
- *The molecule selection.*  Soft and standard selections, significance 3.5 or 5, a wider off-centre limit and
  the central field only (`ab_c50`, `ab_soft_c50`) move every mode by at most 3 nm.
- *h, γ and the NA in the stack.*  With h held at 10 nm, γ 0 with the NA free (1.403-1.430), or a restart from
  h = 10, the phase stays within ~2 nm.  Learnt h ranges from 34 to 98 nm across the variants.
- *The method.*  The simulated control recovers the truth.
- *The beads' drift for the coma.*  It changes Z8 by 0.3 nm.

**Open hypotheses**:
- *A sample tilt or curvature.*  The tilt explains most of the excess but needs 1.6-2.9°, and the pores' own
  tilt on the nuclear envelope may be what the model reads as one.
- *Focus drift over the 72 000 frames.*  A changing focus would blur the depth signal, and so the even modes.
  It is not yet measured per time block.
- *Refractive-index structure of the nucleus* above the buffer's, which a single n_med cannot hold.
- *The stack's h of 75 nm*: AF647 on the glass should sit a few nm up.  Yet learnt h stays at 34-98 nm in every
  variant, and the in situ pupils push it higher still.  The supercritical ring's brightness is how h is told,
  and the magnitude and γ trade with it.
- *The cross-check*: in situ with γ and the phase above order 6 held from the stack model.
  The order-6 cross-check is `insitu_start_o6_edge_n1345_ab_n1345`.  It holds the stack model's γ and
  every phase mode above order 6, takes the focus from the edge, uses n 1.345, and took 70 min.  It closes
  most of the low-order gap:

  | Noll | order 6, held | order 8 | stack |
  |---|---|---|---|
  | Z6, astigmatism | 61.3 | 71.9 | 56.6 |
  | Z11, primary spherical | 29.5 | 55.1 | 24.2 |
  | Z12 | 6.2 | 17.4 | 0.2 |
  | Z8, x coma | 24.7 | 41.3 | 4.6 |
  | Z16, x coma | 14.4 | 30.6 | 1.7 |

  - Of the low orders, x coma closes the least.  Z22, though it sits within order 6, is 10.0 against the
    stack's 7.4.
  - The focus is 537 nm, between the order-8 run's 682 and the stack-held 420.  σ is 36.1 nm.
  - On the held-out sets it costs +2.32 nats per molecule on the stack's, half the order-8 run's +4.51.  On the
    movie's held out it gains −1.61, nearly the order-8 run's −1.75.  On the movie's surplus it costs +1.09,
    against +0.36.
  - The stack refit still pushes h to the 200 nm bound.
  - The twin test prefers the mirrored pupil by 1467 nats, as the order-8 runs did (867-1258).
  - So the modes above order 6 carry most of in situ's excess in the low orders: by order 8 a large part of
    what it puts into Z11, Z6 and coma pays for the molecules it learnt from.  It does not close the gap: x
    coma and the stack's preference remain.

**The scripts** (`benchmarks/uipsf/real/m2_pairs/`; each says how it is called):
- `m2_new.py`: every learning run, steered by environment variables (`ORDER`, `HOLD`, `START`, `NMED`,
  `FOCUS_FIT`, `TILT`, `BLUR_NM`, `HEIGHT`, `SIG`, `SOFT`, ...).  It appends a row to `summary.jsonl`, which is
  `m2_pairs_runs.jsonl` here.
- `soft_select.py`: the soft selection as a patch, the prototype of 525e9cb1.
- `fair_compare.py` and `fair_insitu.py`: models scored on one fixed set of the molecules they learnt from
  (`m2_pairs_scores.jsonl`, `fair_*`).
- `cross_score.py`: the held-out scores of the table (`m2_pairs_cross.jsonl`).
- `insitu_control.py`: the simulated control.
- `zfit_vs_zgt.py` and `coverslip_fit.py`: z linearity (`m2_pairs_scores.jsonl`, `zfit_vs_zgt`, copied from
  their printout).
- `npc_rings.chain.yaml`, `rings.batch.yaml` and `rings_vs_z.py`: the NPC rings (`m2_pairs_npc_rings.jsonl`).

**The follow-up's scripts** (the open hypotheses above, tested from the molecules' heights alone; each script's
docstring says how to read it; run below):
- `heights.py`: every molecule of the movie (*used*, *held out*, *not drawn*) localised once per model, saved as
  `heights_<model>.npz` -- height, CRLB, ½ Σ deviance, chip position, frame.  The three below read these files.
- `tilt_from_edge.py`: the coverslip's edge per tile of the field and a plane through it.  A real tilt of 1.6° is
  ~28 nm per µm, ~700 nm across the field; with `--stack` the molecule stack's own focal-plane slope beside it.
- `edge_vs_time.py`: the edge per block of the 72 000 frames, with one model held: focus drift.
- `score_by_height.py`: two models' scores on the same unseen molecules per height bin: where the stack's pupil
  and the in situ pupils each fit better.
- The stack again with h held at 5 nm (`HEIGHT=5`), and in situ started from it, to see whether the stack's
  h of 75 nm is part of the gap.
- `stack_flatness.py` (added in the follow-up): the AB stack's spots, each with its own δz free, mapped over the
  field: how level and how flat a glass slide sits on M2.

### Follow-up (November 2026)

The follow-up's scripts were run on M2's data on 15 November 2026, with yesterday's models.  The results are in
`benchmarks/uipsf/results/m2_pairs_followup.jsonl` (heights, tilt, drift, score per height, flatness), and
`m2_pairs_cross.jsonl` and `m2_pairs_runs.jsonl` hold the h = 5 nm runs.  The stack held, focus learnt, is
`insitu_all_n1345_ab_n1345`, with the focus learnt (not from the edge).  `heights.py` took ~6 min per model on
the CPU.

**The tilt** (`tilt_from_edge.py`, 3 × 3 and 4 × 4 tiles; `stack_flatness.py`):
- *Most tiles have no molecules on the glass.*  Their spike fraction is 0, so they lie under the nucleus,
  and their "edge" is the nucleus' floor at 160-650 nm, not the coverslip.  The plane through every tile
  (0.5-1.0°, χ²/dof 40-80) measures that floor, not the glass.
- *Through the three tiles that do have molecules on the glass* (4 × 4, spike 0.7-0.9), the edge falls by
  23-29 nm per µm, 1.3-1.7°.  That is the size the pupil learnt, but along the chip's y, while x changes by
  only 2-5 nm per µm.  The pupil's tilt is along x: in `optics.layers` the normal is (t_x, t_y, 1), and the
  runs learnt t_x = −1.6° and t_y = −0.8° (edge, σ held), or t_x = −2.9° and t_y = 0.0° (the stack held).  The
  3 × 3 tiling, with two glass tiles at spike 0.3-0.4, gives −8 to −15 nm per µm along y.  Three tiles are
  little, and a tile's glass can be a flat patch of the cell's underside.
- *A glass slide on M2 is level and flat* (`stack_flatness.py` on the AB sweeps, 2669 spots within 400 nm of
  focus).  The learnt focal plane slopes +0.64 and +0.23 nm per µm (0.04°).  What it leaves per tile is a plane
  of −0.01 / −0.26 ± 0.18 nm per µm (4 × 4) and 4-5 nm rms about it (tiles' range 19-23 nm), with χ²/dof 1.0-1.5:
  noise.  The 10 sweeps' foci moved 31 nm (55 nm in the first sweep, 72-86 nm after).  The movie's 23-29 nm per
  µm, and the pupil's 1.6-2.9°, are 30-70 times what this slide shows.  If the tilt is real it is the cell
  sample's (another coverslip in another holder), not M2's stage.

**The drift** (`edge_vs_time.py`, 10 and 20 blocks of the ~68 000 frames counted):
- *Molecules on the glass appear only at the start.*  At frames 92-2215 the spike fraction is 0.32 and the edge
  +8 nm.  After frame ~2200 the spike fraction is 0 in every block, and the "edge" is the nucleus' floor again.
  The fitted line (+34 ± 4 and +48 ± 7 nm per 10 000 frames, the range −46 to +1499 nm with ill-determined
  blocks) compares the glass at the start with the floor later.  It is not a drift.
- *What the data bound*: from frame ~18 000 to the end, the floor is at 162-237 nm in the well-determined
  blocks (errors ≤ 35 nm), within about ±20 nm of 200.  The blocks' median height stays at 300-400 nm
  throughout.  A focus drift of more than a few tens of nm over the last 50 000 frames would show, and does not.
  Between frame ~2200 and ~18 000, where the glass vanishes, it is not determined.

**The score per height** (`score_by_height.py`; bins by the stack-held model's height; the movie's 223 *held
out* and 4105 *not drawn*; nats per molecule, the in situ pupil less the stack's, negative where in situ fits
better):

| height (nm) | molecules | in situ edge, n 1.345 | in situ free, n 1.33 |
|---|---|---|---|
| 0-200 | 282 | +8.4 ± 4.7 | +3.6 ± 2.0 |
| 200-400 | 2734 | +1.1 ± 0.7 | +1.7 ± 0.7 |
| 400-600 | 819 | −1.1 ± 0.5 | −0.9 ± 0.5 |
| 600-800 | 402 | −2.6 ± 1.5 | −2.7 ± 1.5 |
| 800-1000 | 45 | −6.4 ± 1.8 | −5.8 ± 2.0 |

- The stack's pupil fits better below ~400 nm, and the in situ pupils fit better above it, by more the deeper
  the molecule.
- The surplus crowds at 200-400 nm (2710 of the 4105), which is why it favoured the stack.  The *held out*,
  drawn evenly in height, reach deeper, which is why they favoured in situ.
- That is a depth-dependent difference, as the index or the nucleus would make, not a pupil error that is the
  same at every height.

**h held at 5 nm** (`ab_n1345_h5`: `HEIGHT=5`, otherwise as `ab_n1345`, 3368 molecules kept):
- *The phase is unchanged*: 0.4 nm rms over Z5-Z45, the largest change in Z11 (24.2 → 22.9) and Z37 (−4.1 → −3.1).
- *γ doubles to compensate* (0.122 ± 0.008 → 0.254 ± 0.004), σ 31.5 → 30.8 nm.  The z bend is a little larger
  (rms 9.1 against 7.7 nm within 600 nm).
- *On the stack's 553 held-out molecules the two score alike*: 229.39 against 229.43 nats per molecule.  h and
  γ trade, and the stack cannot tell 5 nm from 75 nm.
- *In situ started from it* (`insitu_start_edge_n1345_ab_n1345_h5`, γ 0.254 held) lands where it did from h =
  75 nm: Z6 76.1 (71.9), Z11 56.6 (55.1), Z12 20.9 (17.4), Z8 42.3 (41.3), focus 697 nm (682), σ 39.1 nm.
- Against the h5 stack, `cross_score.py` gives +5.20 nats per molecule on the stack's held-out molecules
  (+4.51 from h = 75), and −1.73 / +0.85 on the movie's held out and surplus (−1.75 / +0.36).  The movie's
  stack score is the h = 75 stack held, `insitu_all_n1345_ab_n1345`, since no h5 one was learnt.
- The twin test again prefers the mirrored pupil (805 nats).  The stack's h is not part of the gap.

**The order-6 cross-check** (above) is in these files too, as `insitu_start_o6_edge_n1345_ab_n1345`.

**The hypotheses now**:
- *Ruled out*:
  - The stack's h as part of the gap: held at 5 nm, the stack's phase and in situ's are unchanged, and only γ
    moves.
  - A tilted glass on M2's stage: a slide sits level to 0.04°.
  - A focus drift over the last ~50 000 frames, beyond ±20 nm.
- *Supported*: a depth-dependent cause.  The in situ pupils win by more the deeper the molecule and lose near
  the glass.  The candidates are the nucleus' refractive index above the buffer's, or a sample tilt.
- *Undecided*:
  - A tilt of the cell's coverslip: the glass tiles slope by the right amount, but along y, not along the
    pupil's x, and on three tiles.
  - A focus drift in the first ~18 000 frames, which nothing here measures.
- *Next*:
  - A focus per block of time in the learning, the first 18 000 frames against the rest.
  - A tilt held at the edge's value (along y) in situ, to see what the pupil does with it.
  - Learning the index per height range, or an index gradient.

**The stage's direction** (`z_direction.py`, written after the follow-up).  The twin test prefers the
mirrored pupil by 800-1500 nats in every M2 in situ run.  That is what a stage z running opposite to the code's
convention would give: every path takes a larger ``ZPositionUm`` as the objective raised (beads order their planes
by it, sweeps take z = −(stage z − focus), in situ's focus is the objective's rise above the coverslip), and beads
and molecules on the glass see no depth, so they would learn the twin without noticing.  The script prints the
files' z tags and their direction, the sweeps' and bead stacks' spot elongation at the smallest and largest stage
z, and the elongation of the movie's glass molecules (below the focus, in its first ~2200 frames).  If the
convention holds, the glass molecules are elongated the opposite way to the spots at the smallest stage z.

*Run on 2026-11-16: the convention holds.*  M2's stage z runs the way the code assumes, so the bead and sweep
models are not the twin, and the twin preference must have another cause.
- *The tags.*  Two frame tags name a z in every bead stack and in the AB sweep: ``ZPositionUm`` and
  ``PIZStage-Position``.  They agree to 3 nm on every plane (beads 63.407 → 66.407 µm against 63.408 → 66.409; AB
  46.505 → 49.505 against 46.504 → 49.505), so ``ZPositionUm`` is the PI Z piezo, Micro-Manager's focus device,
  and no second device counts the other way.  Stage z rises along the frames in 100 % of the bead stacks' steps
  and 99 % of the sweep's.  The tags alone cannot say whether the piezo moves the objective or the sample, and
  that is what the images settle.
- *The elongation through the sweep*, median log₂(σx/σy) of every spot per 0.25 µm of stage z.  Beads go from
  −0.98 (σy > σx, long along y) at 1.0 µm above the first plane, through round at 1.5 µm, to +0.87 at 1.75 µm.
  The AB sweep goes from −1.09 at 1.25 µm through −0.24 at 1.75 µm to +0.92 at 2.25 µm.  Lower half of the
  populated range against upper half: beads −0.44 / +0.33, AB −0.81 / +0.70.  The script's first version took
  the 10 % extremes of stage z.  There the beads are so defocused that the elliptical Gaussian falls back
  towards round (−0.11 / +0.01), and the AB sweep has no spot at all at the low end, so its verdict read a median
  of nothing as "−".  The script now prints the curve and judges by it.
- *The movie's glass molecules.*  The bright spots of frames 0-2200 are 30.7 % long along x (log₂(σx/σy) >
  +0.4) and 37.6 % long along y.  For frames 30 000-32 200 it is 3.5 % and 59.9 %.  The excess of the early frames is
  on one side only: +27.2 % along x, against −22.3 % along y, which is the dilution by the extra spots.  It holds
  for every window tried: +26.7 % (early 2200, late from 50 000), +22.9 % and +23.1 % (early 1500, late from
  30 000 and 50 000), +14.9 % (early 500).  By eye, in frames 2-11 the spots that stay in place, the glass, are
  round to slightly long along x (0 to +0.5).  The diffuse spots of the nucleus are long along y.
- *Verdict*, both stacks: spots at the lower stage z are long along y, the glass molecules along x, the
  opposite way, as the convention says.  The movie alone adds one thing.  The nucleus' molecules (−0.56 median
  late) and the glass below them (+) are elongated opposite ways, so they lie on opposite sides of the focus,
  which must sit between the glass and most of the nucleus.  Read with the stacks, the glass is below the focus
  and the nucleus above it, as it must be.  With an inverted stage z it would be the other way round, the glass
  above the focus and the nucleus below it, which the sample's geometry rules out.

*The stacks learnt with stage z turned round* (`m2_new.py` with ``FLIP_Z``, which reads every ``ZPositionUm`` as
−z; `flip_same.py`).  A pupil learnt from data on the glass is not quite free to become its twin.  The twin is
exact only for a real, centrosymmetric pupil amplitude and a z that enters only as the stage's defocus.  A free
pupil phase absorbs most of what departs from that.  It absorbs the height term e^{i k_z,med h}, a fixed phase
for one h, and the scalar Fresnel phase.  It cannot absorb two things.  One is the phase between s and p above
the critical angle, which differs and is summed incoherently.  The other is the evanescent weighting
e^{−2κh} of a spread of heights.  Beyond those, an order-8 basis cannot follow the kink at the critical radius,
so the twin of the learnt pupil may lie outside it.  Both stacks were learnt both ways on the same emitters:
- *Beads*, ``REJECT_K=1000`` (all 19 found, kept both ways): ½ deviance 491 346 as read, 518 590 flipped.  As
  read wins by **27 244 nats**.  With rejection on, the flipped run kept 15 beads and the other 16, and its lower
  total (399 581 against 410 584) is that bead.
- *AB sweep* (`flip_same.py`: the 4000 molecules found once, z negated for the second learning, one round,
  rejection off): 869 480 as read, 889 806 and 893 469 flipped in two runs.  As read wins by **20 326 and
  23 989 nats** (5-6 nats a molecule).  The as-read learning came back the same to the last digit, while the
  flipped one, from the same start, stopped in a different place.
  Rejection on gave the reverse at first.  The flipped model lost more molecules: 3253 against 3469 with
  `m2_new.py`'s three rounds, and 3669 against 3954 with k = 1000, through the 2 px offset limit.  Its total over
  fewer molecules came out 32-55 k lower, but per molecule it was worse each time (202.9 against 202.3, 219.1
  against 217.3 nats).
- *The flipped pupils are not twins in the radially symmetric modes.*  Astigmatism changes sign (beads Z6
  +57.8 → −57.4 nm, AB +56.7 → −55.5), and the coma stays, as a twin's would.  Spherical does not follow: beads Z11
  +21.4 → −2.1, Z22 +3.6 → +13.5, Z37 −5.5 → +13.3; AB Z11 +24.5 → −12.5 and −15.5, Z22 +7.8 → +1.0 and −2.2, Z37 −3.8 → +7.9 and +6.1.  Those are the
  modes the interface's terms live in.  The AB's learnt height moves too (74.5 → 49.5 and 49.2 nm).
- *The beads simulated with the direction known* (`flip_sim.py`).  Each learnt bead model drew the 19 beads
  again: the same slices, photons, background, drift and bleaching, with the camera's excess and read noise.
  Each draw was learnt in both layouts, two noise draws per model.  The flipped layout is the as-read one in
  reverse.  The reading's flip lands one slice further on, which each bead's learnt z takes up.

  | drawn from | learnt as read | learnt flipped | flipped − as read |
  | --- | --- | --- | --- |
  | as-read model | 422 109, 421 983 | 437 903, 437 765 | **+15 794, +15 782** |
  | flipped model | 437 196, 436 268 | 422 595, 422 022 | **−14 601, −14 246** |
  | the real beads | 491 346 | 518 590 | **+27 244** |

  The fit picks whichever direction drew the data, by 14-16 k nats either way.  It has no lean towards the
  as-read order: the gap barely changes with the noise draw (±0.2 k) and is almost the same size from either
  side.  The wrong direction is learnt into nearly the same pupil as on the real data.  From the as-read
  truth, the flipped learning finds Z11 −2.4 and Z22 +12.6 nm, γ 0.13; the real flipped learning found −1.7,
  +13.8 and 0.14.  So the model can tell the direction within its own basis, and the real gap points as the
  data were read.

  The real fits sit about 69 k (as read) and 81 k (flipped) nats above their matched draws.  That misfit adds
  another 12 k to the as-read side's lead, but the simulation cannot say where it comes from.  A model drawn
  in the order-8 basis cannot show what lies outside it.  A higher order is what would test the basis.

Both stacks agree with the images: the stage z runs as the code assumes.

**What the twin test's preference is** (`twin_check.py`, written after the stage's direction).  The test
starts from the twin with the focus kept and then learns everything again -- the pupil, σ, the focus and every
height, with no bound at the coverslip -- so "prefer twin" can be a deeper optimum any restart would find, the twin
absorbing a wrong depth model with heights below the glass, or a better twin.  The script refits each saved in situ
model four ways on the used molecules (from the learnt pupil and from its twin, the focus free and held), reports
each fit's optimum, low orders, focus, heights below 0 and edge, and scores every fit on the unseen molecules,
saved for `score_by_height.py`.  On a simulated movie with the true pupil the twin start loses by 130 nats and its
heights' edge sits 143 nm above the glass.

*It is not the runs' own test.*  Inside `calibrate_insitu`, `twin_fit` is different in three ways.  It compares
on the units the last round chose and rejection kept: 1558 of the first model's 1777, with an optimum of
411 190.  It localises the twin from each unit's widths (`width_starts`).  And it keeps the round model's
Gaussian prior on the focus from the edge.  The saved model keeps none of this.  The bead table lists units by
position alone, and positions repeat (1134 distinct among 1777).  The `start_edge` models hold their focus
fixed instead of keeping the prior.  So the refits below are the same test on the movie's 1777 *used* units,
from fixed heights.  The run's own optimum cannot be set beside A, and "had the run converged" stays open.
For the two `start_edge` models the focus is held, so C and D would repeat B and A and were not run.  Results
are in `m2_pairs_followup.jsonl`, ``kind`` ``twin_check`` and ``score_by_height``.

| model (the run's twin verdict) | fit | optimum | focus | below 0 | edge (nm) | Z6 | Z11 | Z22 | unseen, per molecule |
|---|---|---|---|---|---|---|---|---|---|
| `insitu_start_edge_n1345_ab_n1345` (prefer twin, 867) | A | 520 417 | 682 | 1.1 % | +22 | +74.7 | +54.6 | +33.6 | 288.779 |
| | B | 521 519 | 682 | 28.4 % | −113 | −56.5 | +13.2 | +10.5 | 288.822 |
| `insitu_start_o6_edge_n1345_ab_n1345` (prefer twin, 1467) | A | 520 044 | 537 | 2.5 % | +348 | +61.4 | +31.7 | +12.5 | 290.442 |
| | B | 520 583 | 537 | 41.4 % | −191 | −53.7 | +9.9 | +8.7 | 288.980 |
| `insitu_ab` (prefer twin, 1258) | A | 520 541 | 1062 | 1.1 % | +614 | +83.6 | +82.2 | +52.7 | 289.073 |
| | B | 517 692 | 1029 | 0.4 % | +66 | −63.6 | +18.0 | +6.6 | 289.576 |
| | D | 520 544 | 1052 held | 1.1 % | +175 | +83.4 | +81.8 | +52.5 | 289.008 |
| | C | 517 702 | 1052 held | 0.3 % | +78 | −64.1 | +18.8 | +6.9 | 290.006 |

- *B − A* is **+1102** and **+539 nats** for the two n = 1.345 models: on these units the twin loses.  For
  `insitu_ab` (n 1.33, the focus free) it is **−2849**, and C − D is **−2841**: holding the focus takes nothing
  from the twin's lead.
- *Below the glass.*  The n = 1.345 twins put 28 % and 41 % of their heights below 0, with the edge 113 and
  191 nm under the glass.  Even with that freedom they lose.  `insitu_ab`'s twin keeps its heights physical
  (edge +66 nm).  It is its *learnt* geometry that is not: the heights' lower edge is 614 nm above the glass
  (175 nm with the focus held), and the 5th percentile is 245 nm.
- *Unseen molecules* (223 held out, 4105 not drawn).  B − A is +0.04 nats per molecule for the first model, a
  tie.  It is −1.46 for the order-6 model, which wins on the units it did not learn from.  It is +0.50 for
  `insitu_ab` (C − D +1.00): its 2.8 k win does not carry over.
- *Per height* (`score_by_height.py`, B against A, by A's height, unseen molecules).  The twin wins deep in
  every model: −4.1 ± 0.6, −4.9 ± 0.8 and −3.7 ± 0.6 nats per molecule at 800-1000 nm (the first two) and
  1000-1200 nm (`insitu_ab`).  Where most molecules lie it is close: −0.8 ± 0.2 at 200-400 nm for the first,
  −1.6 and −1.1 at 200-600 nm for the order-6 model, −1.2 ± 0.1 at 400-600 nm for `insitu_ab`.  Near the glass
  it does not win: at 0-200 nm it is +1.6 ± 4.8 and +7.2 ± 4.5 (`insitu_ab` has 3 molecules there).  At
  600-800 nm the bin is noisy: −0.6 ± 0.4, +0.9 ± 1.6, and +3.4 ± 3.3 (+4.8 held), the last driven by a few
  outliers.  Holding the focus changes no bin by more than its error.
- *B is not a twin of A.*  Astigmatism changes sign (Z6 +74.7 → −56.5, +61.4 → −53.7, +83.6 → −63.6), but the
  radially symmetric modes do not follow.  Z11 goes +54.6 → +13.2, +31.7 → +9.9 and +82.2 → +18.0, where a twin
  would be −54.6, −31.7 and −82.2, and Z22 drops to 7-11 nm in all three.  Coma stays, but smaller in the first
  two (Z8 48.9 → 25.4, 25.4 → 17.8).  Every B lands in the same place: Z6 −54 to −64, Z11 +10 to +18, σ 40-42 nm.
  That is a pupil of its own, with small spherical aberration and the opposite astigmatism, not the mirror of
  each run.

*Verdict.*  None of the three explanations fits cleanly, and the runs' "prefer twin" does not survive this
refit.  With the run's index of 1.345, the twin does not win on the units it learnt from.  It comes close only
by moving a third of the molecules below the glass, so it is the twin cheating on depth, made to look like a
preference by the run's own procedure (its kept units, the width starts, the focus prior).  With n 1.33
(`insitu_ab`) the twin wins on the learnt units with physical heights.  But it loses on unseen molecules, and
the model it beats has its heights 600 nm off the glass: the learnt geometry is what is wrong.  In every model
the twin's advantage on unseen molecules lies deep, above 800 nm, as the in situ pupils' own advantage over the
stack's does (the follow-up's score per height).  The twin is one more pupil that absorbs depth, not a better
pupil.  The low orders all runs learn (Z6 > 0, Z11 > 0) stand.

*The test needs the coverslip bound.*  A twin that may put molecules below the glass is not the same model as
the one it is compared with, which the rounds keep above it (`below_coverslip`, the edge's prior).  Proposed for
`twin_fit`, not made here (a library change, with tests):
1. Give the twin's heights the rounds' bound: no height below the edge by more than `below_coverslip_sd`
   standard deviations, the edge taken from the learnt run's.  Or, simpler, a lower bound at
   0 − `edge_max_sd_nm` on ``emitter.xyz``'s z in the twin's specs.
2. Keep the learnt run's focus prior in the twin's model, rather than whatever the saved model holds.
3. Record the units and starts the test used with the calibration, so that a saved model can be tested again.

The 867-1467 nats the runs report would then be measured between two models with the same geometry.

## 4Pi from beads (October 2026; `docs/4pi.md` D7 and §8)

```
src/uipsf/
├── model/fourpi.py        FourPiModel(grid, roi, n_channels=4, n_phases=3, n_max, steps_rad, deltas_rad, transforms,
│                          intensity, background, bead_radius_nm) -> μ [E, C, J·M, Y, X]; .images(p, xyz) the four
│                          blurred images |h_up|², |h_lo|², Re and Im of h_up* h_lo; .channel_images(p, xyz, phase);
│                          swapped(model, shared): the arms' labels exchanged, the same images
├── model/fourpi_start.py  rough_start(batch, model): envelope from the summed channels, channel offsets and the
│                          mirror steps' direction from each bead's light per step
├── workflows/fourpi.py    learn_fourpi(model, batch) -> FourPiFit; sample_iab, fringe_slope, calibration(fit) ->
│                          smappy's FourPiCalibration with phase_per_nm measured from the model
└── workflows/fourpi_insitu.py  learn_insitu(bead_model, bead_shared, batch, start, period_nm) -> FourPiInSitu:
                           single molecules in single frames (molecule_model, molecule_batch), localised from
                           three z starts a fringe apart, poor fits out, shared and molecules learnt together;
                           InSituSettings.free: only the named shared parameters learnt (§34);
                           calibration(fit), the beads' export (docs/4pi.md §27)
src/smappy/calibrate/fourpi_beads.py   find_beads(paths, conversion, offset) -> FourPiBeads; learn; save (with the
                           model's recipe and values); build_model, model_from_calibration
src/smappy/calibrate/fourpi_insitu.py  choose(locs, z_range, settings), cut(source, layout, locs, ...): molecules
                           from a Spline 4Pi fit (alone over boxes and frames, `alone`), cut per channel as the
                           fitter cuts them; learnt(settings, shared): *learn*'s free set
benchmarks/uipsf/real/zenodo_4pi_beads.py   v1's 18 beads learnt and fitted back with both models
```

**The model.**  Two `VectorPSF`s, one per objective, vectorial by default (below; ``kind="scalar"`` is v1's), each with its own `ZernikePupil` (``pupil.*`` and
``lo.pupil.*``) and one blur.  The lower arm sees the emitter at −z.  Each channel mixes the arms' light
(a share f_c, a balance r_c), their interference (a coherence α_c) and a phase φ_e + s_m + δ_c.  Δ, the
objectives' misalignment, is shared by the channels.  Observations are z-major (slice, then mirror step),
so `Bleaching` runs along the acquisition.  Each channel c ≥ 1 has a projective map onto channel 0, as
`Channel`'s.  The arms' labels are an exact gauge (`swapped`): the twin of one pupil acts as the other.

**Vectorial** (``kind="vector"``, `docs/4pi.md` §17): the two `VectorPSF`s with their six dipole fields, each
arm's x and y components turned into the channel's polarisation by the quarter-wave plates' Jones rows
(``plates``: "aligned", the 4Pi-SMS's, gives the circular components; "crossed"; "none"), the lower arm's
axial dipole reversed, the cross term summed over the dipoles; ``polarisations`` names each channel's, s or
p.  `images(p, xyz, polarisation=)`; the gauge `swapped` is the scalar model's only.  Its pupils' magnitude
is rotationally symmetric unless ``magnitude_modes`` or ``magnitude_n_max`` says otherwise (`docs/4pi.md` §20).

**Linearised** (`docs/4pi.md` §19): `pupil_linearisation` gives each objective's pupil columns for every
channel at once (one pupil-plane product per arm, `VectorPSF.field_linearisation`, then a matrix DFT per
channel and the product rule on the four images; `Problem` takes a group whose channel is None as all
channels), and `emitter_linearisation` nine coordinates per observation and channel -- x, y, z, ψ, r_c,
α_c and Δ -- through which every parameter but the pupils and the blur acts.  Only the blur's columns are
JVPs; `tangents = 8`, since the JVPs' memory budget no longer binds.  One normal-equations pass of 29 beads
× 123 observations: 109 s by JVPs, 9.1 s scalar and 11.7 s vectorial; v1's 18 beads with a free photon
count per observation learn in 0.5 min (5.0 by JVPs).  The results, against v1's model, are in
`docs/4pi.md` §8.

**The start** (`docs/4pi.md` §20): stage 1 holds only the balance; Δ is free from `OFFSET_STARTS_NM`, off the
symmetric point where it has no curvature.  There are two, opposite, each learnt to the end and the better
kept: on the Vienna 4Pi's beads one start alone could stop 128 000 nats short, and which one did depended on
the sign of z (§38).  The window's vectorial model learns a rotationally symmetric magnitude (`magnitude_modes`,
`optics.zernike.symmetric_modes`): free in every mode it had three optima on v1's beads.

## Field dependence (November 2026; `model/field.py`, `smappy/field_splines.py`)

The study and the choices: `docs/uipsf/field-dependence.md`.  What is built:

- **`model.field.FieldPolynomial`**, a channel's coefficient field (`Channel(field=…)`): astigmatism (Noll 5, 6)
  to second order and coma (7, 8) to first in (u, v), the sample-plane distance from ``centre_px`` in units
  of 50 µm, each mode a polynomial of its own, ``field.phase`` [14].  `ForwardModel.channel_params` hands
  each channel's PSF ``pupil.phase`` as [E, n], one pupil per emitter; the pupil and emitter
  linearisations read it the same way, so the solver's field columns come from `pupil_linearisation`
  (`test_field.py` checks them against the Jacobian).  Beads and molecules on the coverslip in z sweeps
  (`molecule_stack_model(field_dependence=)`, which adds the focal surface's curvature,
  `CoverslipStackGeometry(curvature=)`, model file version unchanged: an optional geometry entry), in one
  channel or two: with two, every channel has its own polynomial of the main channel's chip position
  (`bead_model`); §13 of the study.
- **Two channels in SMAPpy**: `pupil.dual_calibration` gives each channel node splines over its own chip
  (`pupil.field_extent(…, channel)`, a secondary node drawn where `pupil.main_position` puts it), normalised by
  the pair's joint factor; the dual file keeps them per channel (``/main/field``, ``/secondary/field``);
  `dual.mirrored_spline` mirrors every node; `depth.dual_depth_calibration` redraws them.  The fitter,
  `fit_cspline_field_global` (`run_global` with a per-fit setup): nodes and weights per fit and channel into
  every channel's nodes one after another; `GlobalSplinePSF.fit(…, chip_xy=(n, C, 2))`, which
  `MultiChannelEngine.flush` fills from each channel's ROI centre on the chip.  `SplitEngine` passes each
  channel's chip position too (`LocalizationEngine.on_chip`).
- **In situ** (`insitu_model(field_centre_px=)`, set by `run_insitu` with *field dependence*): the field
  polynomial, no focal surface (each height is free and takes it up); `twin` mirrors the field's astigmatism
  terms as it mirrors the pupil's; the selection draws each z bin evenly over 4 × 4 regions of the field
  (`insitu.spread_draw`, `InSituSettings.field_tiles`, redrawn at the run's start); the coverslip's edge per
  region of 3 × 3 (`insitu_rounds.edge_over_field`) reports how far the focus moves over the field;
  `insitu_spline(extent=)` draws node splines through `sample_heights(field_xy=)` and `pupil.node_splines`.
- **Builders keep only the modes a pupil learns** (`calibrate.field_for`): coma needs order 3; a field of
  less than `diagnostics.field.MIN_SPAN_UM` (20 µm) is not judged by the report and gets no node splines
  (`pupil.field_extent`).
- **The report**, `diagnostics.field_report`: per mode the largest change across the used beads with its
  CRLB, and a Wald test of the 14 coefficients against zero, ½ c·C⁻¹·c in nats against ½ χ²(10⁻⁶): no
  refit.  The PSF calibration window's summary prints it when *field dependence* is ticked.
- **The maps**, `diagnostics.field_maps` (November 2026): every phase mode and the pupil's total RMS wavefront
  on a grid over the used emitters' span, never beyond it; a sine and cosine pair of |m| = 1 or 2 as one
  aberration of size √(c² + s²) and angle atan2(s, c)/m (`map_items`, `pair_vector`), drawn by
  `figures.draw_field_maps` as bars (astigmatism) and arrows (coma) over the size.  The window's *Aberration map*
  page, from the fit or from a model file alike (its bead table keeps the places).
- **The model file**, version 4 for a field (the channel's ``field`` entry); `sample_psf(…, field_xy=)`
  draws the PSF at a chip position, the field's centre by default.
- **SMAPpy's splines**: `calibrate.pupil.field_splines` samples the model on the smallest grid of
  `field_splines.GRIDS` over the used beads' span whose bilinear blend stays within 0.5 % of the PSF's peak
  (`field_splines.grid_size`), every node normalised by the centre's scale; one node means no field
  splines.  Grids beyond 9 × 9 (to 13 × 13) keep only each node's middle, within the memory 9 × 9 took
  (`field_splines.node_cells`, field-dependence §12).  The calibration file keeps them in an optional
  ``/field`` group, as float16; ``coeff`` is the centre's.
  `depth.depth_spline` redraws every node at a focus in the sample.
- **The fitter**, `fit_cspline_field` (`csrc/models.hpp`, `CSplineField`): per ROI its four nodes and
  bilinear weights, the coefficients blended before the tricubic evaluation; `SplinePSF.fit(…, chip_xy=)`
  and the localisation engine pass each ROI's chip centre (candidate + camera ROI offset).  Speed on four
  cores, 13 px ROIs: one spline 14 800 fits/s, the field with one node 17 900, with four 8 600 (1.7×).
- **Measured**: beads simulated with a field give it back within 0.02 rad; a learnt strong field (0.4 rad
  of astigmatism per 50 µm over a 110 µm span) became a 9 × 9 grid, and spots near the span's corner fitted
  with it had a z bias of 3 nm against 144 nm with the centre's spline alone.

## Chunks capped by the memory available (November 2026; `solve/problem.py`, `device.available_memory_bytes`)

`Problem` computes the emitters in chunks; their size was the tangent budget's (2²¹ output values per batch of
Jacobian columns, set for speed), so all beads of a calibration went into one chunk up to 2²¹ // values per
bead -- 71 beads of 40 × 27².  A chunk's own images grow with every value in it (~4 kB per value, plus the
2.3 GB a `normal_equations` takes whatever the chunk), and 60 such beads were killed on a 16 GB machine
(Zenodo `1ch_FD_bead`).  On CUDA the chunk was already capped by the card's free memory; now the CPU and MPS
cap it the same way: `HOST_SHARE` (0.5) of the available memory at `HOST_BYTES_PER_VALUE` (16 000) per value,
a caller's chunk too: measured on the CPU, one `normal_equations` of the field model's 60 beads took 0.45 GB
per bead of 40 × 27² (15.5 kB per value; chunks of 8: 4.3 GB, 108 s; of 29: 13.8 GB, 141 s), `slice_fits`
about 11 kB per value.  Available memory is psutil's where installed, else ``MemAvailable`` on Linux,
``GlobalMemoryStatusEx`` on Windows and the reclaimable pages of ``vm_stat`` on macOS, asked at most every
5 s; unknown, the chunk stays as before.  The sums do not depend on the chunk (`test_memory.py`).

## Chunks sized by a measured emitter (November 2026; `uipsf/memory.py`, `solve/problem.py`)

The rule above was off by a factor of four for another model: M6's default bead model (100 slices of 27²,
a pupil grid of 160² per slice) holds 30 to 57 kB per value on Apple's GPU, the more the more tangents, so
19 beads went into chunks of 6, filled 32 GB and swapped.  What an emitter costs depends on the pupil grid,
the slices and the device, so `Problem` now measures it, where the rough bound (`HOST_BYTES_ROUGH`, 100 kB
per value) says all the emitters might not fit at once: one emitter's normal equations at the tangents a
chunk of one takes, its peak read from the system (`memory.measure`: CUDA's allocator; on Apple's GPU what
Metal's driver holds after the work, its cache emptied before; on the CPU the footprint's interval maximum
on macOS or ``VmHWM`` after ``clear_refs`` on Linux, the allocator's free pages released first -- without
that a second measurement read 0; a Mac whose allocator does not hand them back, macOS 27.2, is not measured
on the CPU and falls back to the rule, `memory._MacMeter.hands_back`).  A chunk of n is taken to hold `MEASURED_MARGIN` (1.25) × n × that, and
takes `HOST_SHARE` (0.8) of the available memory, counting what MPS' allocator holds unused.  Measured,
one emitter cached per model, region shape, device and tangents (one normal equations of one bead, ~0.5 s):

| | per emitter, one alone | chunk held, per emitter |
|---|---|---|
| M6, MPS, 4 tangents | 2.2 GB | chunks of 2: 2.1 GB; of 4: 1.6 GB |
| M6, MPS, chunk of 4 at 14 tangents, a whole run | 2.1 GB at 16 | 8.6 GB a chunk; the run's peak 12.3 GB, 12.2 expected |
| 6 beads of 21 × 15², P 48, CPU | 75 MB | 1.06 to 1.21 × |
| 6 beads of 31 × 15², P 64, CPU | 214 MB | 0.94 to 0.97 × |

Smaller chunks cost little speed (M6: 0.40 s a bead in chunks of 1, 0.29 in chunks of 4); more than 4 tangents
gained nothing there and doubled the memory at 16.  Windows' CPU, where nothing was measured, kept the rule
(until 13 November, below).
`memory_plan` is the same figure before a run, measured even where the beads fit: the PSF calibration window
shows it after *Detect beads* (`smappy.calibrate.pupil.estimate_memory`).  A solver's ``cancel`` is the
`Problem`'s while it runs (`solve.stop.stoppable`) and is checked before every chunk, so *Stop* ends a fit
within a chunk: M6's whole matrix took minutes before, and the check between iterations let a stopped run go on.

On Apple's GPU the measurement is what Metal's driver holds after the work less what was *in use* before it, not
less what the driver held: emptying the cache keeps a heap that still holds a live tensor, and the work fits partly
into its free space.  After the window's estimates an M6 bead measured 1.0 GB that way instead of 2.1, 11 beads
went at once, and a calibration through the window peaked at 35.6 GB and took 442 s; measured so, 9.2 GB and 44 s.
After every job the PSF calibration window hands back what torch's allocators kept (`device.release_memory`:
Metal's or CUDA's cache, the CPU allocator's free pages): 3-4 GB stayed counted as the program's after a run.

**CUDA and Windows measured too (13 November 2026).**  The report: uiPSF in SMAPpy "consumes too much memory" on
the lab's Windows PC.  There the chunk came from rules -- 6 kB per pixel value on CUDA, 16 kB on Windows' CPU --
while one bead costs, per value, 5-26 kB at NA 1.43 (M2, 64 pupil samples) and 39-164 kB at NA 1.50 (128
samples), on the CPU and Apple's GPU alike: up to 25 times the CUDA rule, and a full card on Windows spills into
system memory.  Now a CUDA chunk is capped by one emitter measured with the card's allocator, as on the hosts,
against half of what the card has free (other programs' use counted).  On decodebox's 4090 with 8.5 GB of 25
free (a DECODE training beside it), 24 NA 1.50 beads: the rule alone one chunk of 24, measured chunks of 3,
predicted 4.2 GB, held 2.0.  Where no peak can be reset -- Windows, a Linux container forbidding clear_refs -- a
thread samples the process's use every millisecond while the bead is measured (`memory._SamplingMeter`); the rule
left for a system with neither is NA 1.50's 40 kB.  `benchmarks/uipsf/memory_check.py` prints all of it on the
machine at hand.

**A bead that does not fit at its tangents, and the spill seen (13 November 2026).**  The customer's 8 GB RTX 3070
Ti (Windows, SMAPpy 0.6.6), logged with nvidia-smi every 0.5 s: 10 beads of 61 × 27² held the card at 7.7 GB
while the process grew from 2 to 36.5 GB of system memory (WDDM's fallback), the GPU "100 %" busy at 1-2 % of its
bandwidth and ~100 of 310 W; learning took 2.5 min against the 39 s estimate, 4 beads 25 s.  Three things now:

- One bead measured ~7 GB at 16 tangents where half the card was 3.7 GB, so even a chunk of one spilled.  When one
  emitter does not fit, `Problem` halves the tangents and measures again until it does, or until one tangent.
- The run takes the tangents the chunk was sized by; before, it took the budget's (1 here) while the window's
  plan had measured at 16.  `memory_plan` measures at `Problem.tangents`, the run's.
- The plan's free memory is the card's on CUDA (`MemoryPlan.on_card`): it said "89.1 GB of the 88 GB free",
  the system's.  The window says when even one bead is more than the card has.

After a run the window says when torch's allocator held more than the card has (`memory.cuda_spill`), the one
sign of the driver's fallback a program can read.

## Phase masks in the pupil (November 2026; `model/mask.py`, S1 of `docs/uipsf/scanned-psfs.md`)

A mask is an analytic design Φ(u′, v′) in units of the objective's pupil radius, placed on the pupil by
(u′, v′) = R(−θ)((u, v) − c)/s with transmission exp(iαΦ): `Vortex` (charge ℓ), `TopHat` (π inside a radius,
its own parameter), `HalfMoon` (π on one half, δ on the other), `DoubleHelix` (Pavani & Piestun's sum of
Gauss–Laguerre modes by default, Prasad's annular vortex zones as ``design="prasad"``; idealisations of a
commercial plate) and `ZernikeMask` (a design given as Zernikes, moving as one block:
the tetrapod, the saddle point).

- **Parameters** `mask.centre`, `mask.rotation`, `mask.scale`, `mask.alpha` and a mask's own (`mask.radius`,
  `mask.delta`): held at the design (`ParamSpec.fixed`) unless named in `MaskSpec.free`, a diagnostic of
  misalignment then.  A mask offers only what it can show: a vortex has a centre and α (its scale changes
  nothing, its rotation is a piston), a top-hat a centre, α and its radius; freeing another is refused.
- **Derivatives through steps**: a step is a logistic over a quarter of a sub-sample, and each pupil sample
  takes the mean of exp(iαΦ) over 4 × 4 sub-samples; `gradcheck` passes for the centre of every mask.
- **Where it enters**: `ZernikePupil(mask=)` / `MinimalPupil(mask=)` carry it (`specs`, `transmission`,
  `truncated`, `describe`); `VectorPSF.pupil_field` multiplies the transmission into the field before the
  energy normalisation, so the solver's pupil Jacobian (JVPs of `pupil_field`) covers the mask's parameters
  with no other change.  The builder reads a spec's ``phase_mask`` (`MaskSpec`); `start_from` takes a previous
  model's placement for a mask of the same kind; the model file (version 7) writes the pupil's ``mask``.
- **Measured** (`test_phase_mask.py`): beads simulated through a vortex in emission, 0.06/−0.04 of the pupil
  radius off, with astigmatism and coma: the calibration finds the centre to 0.01 and Noll 5–8 to 0.03 rad
  (8 beads × 21 slices, 3 s on four CPU cores).
- **On real double-helix beads** (`benchmarks/uipsf/real/dh_beads.py`, scanned-psfs.md §6): the Pavani design
  with Zernikes to order 8 beats free Zernikes to order 12 (28.6 against 68.9 deviance per pixel on Moerner's
  bead, 50.9 against 66.7 on DHPSFU's) but stays far from the noise; the freed centre is stable only where the
  design fits.
- **Not yet**: the settings form (SMAPpy's `PSFModelSettings` has no mask section), the design's own weights,
  user masks as images, the freed parameters' report (value, CRLB, nats gained).

## Molecules on the coverslip in a z stack (November 2026; `model.CoverslipStackGeometry`, `workflows/molecule_stack.py`)

Single molecules stuck to the glass, imaged through repeated z sweeps: each detection its own emitter at a known
defocus, a focus per sweep, the focal plane's slope, and one height above the glass for all of them, the
sample's, learnt: it enters through the supercritical light's decay alone (`VectorPSF.saf_only_depth`), and the
pupil saved is the objective's, its phase referenced at that height (``phase_reference_nm``), so that an emitter
drawn at any height has the whole physics of its own z (no ``pupil.ring_h``).  Learnt as
beads are (`learn_beads`), in rounds with a z check after each -- each molecule localised again with its z free,
the bend and the scatter against the CRLB, the molecules off the plane dropped.  smappy's side, the detection
matched to each frame's defocus and the selection, is `smappy.calibrate.molecule_stack` (`molecule_dual` for a
split chip).  The design, the reuse of in situ and the comparison with the prototype on M5's AF647:
`molecule-stacks.md`.

## In situ on a split chip (November 2026; `smappy/calibrate/insitu_dual.py`, `docs/insitu-fitting-plan.md` phase 3)

Spline 3D 2C learns its two-channel model from the movie it fits.  No new workflow: the single-channel rounds
(`insitu_rounds.calibrate_insitu`, `learn_insitu`, the twin test) run on a model of two `Channel`s, since they
talk to the model and to `rois.batch(ids)` only.  What it took:

- `workflows.calibrate.insitu_model` builds several channels: one `Optics`, one `Held` per channel (each its
  own pupil from a two-channel bead model), the secondaries' transforms and `Channel` options.
- `Channel(fit_dz=False)` holds the defocus offset at the bead model's (*learn* = focus and blur), and
  `Channel(share_per_emitter=True)` gives each emitter its own share of the light, ``emitter.ch1.share``: two
  dyes on a ratiometric split send different shares, and one share for all is wrong for both
  (`ForwardModel._photons` broadcasts it; `rough_start` and `localise_from_starts` carry each emitter's start
  as ``share_each`` [E, C]; drawn without emitters, `sample_psf` uses the shared share or an even split).
- The placeholders the rounds build their specs from (`_blank`, `_placeholder`) have a background per channel.
- `movie.simulate_movie` draws a model of several channels: each molecule in every channel where its transform
  puts it, ``ch1.dz`` added, its photons split by the model's share or by its dye's (``dyes``), the molecules in
  ``region`` (the main half).

smappy's side: each half detected on its own with in situ's steps, units of the same frames paired within 2 px of
where the map puts them, a lone unit's partner cut where the map puts it with that half's molecules masked; the
selection is the main half's Gaussian (`DualInSituROIs`, `dual_movie_rois`).  On a simulated biplane movie (150
molecules, 64 × 128 px, ``ch1.dz`` = −300 nm, share 0.45), a start with half the astigmatism in both channels
and pupils of 16 samples: the aberrations learnt came back to 0.665 / 0.568 rad (truth 0.70 / 0.60), the coma
and spherical within 0.02, ``ch1.dz`` −297 nm, the share 0.458, the focus 667 nm (700), and the molecules held
out gained 17 nats each over the start with the focus learnt; 100 s on a CPU.  With two dyes (shares 0.2, 0.8)
and a share per emitter, the shares came out 0.24 / 0.75 and the rest as well.  Spline 3D 2C fitting with what
it learnt scattered 26 nm in z about the truth (MAD) where the start at the focus on auto scattered 33 nm
(`tests/uipsf_tests/test_insitu_dual.py`, `long`).  Not done: a field-dependent model (learnt and drawn without
its field), real data (Zenodo `2ch_smlm_nup96_WGA`, M2's two-colour movies).

## The excitation beam (November 2026; `model/excitation.py`, S2 of `docs/uipsf/scanned-psfs.md`)

The focal field of a laser beam focused by the objective, E(r) = Σ_k a(k)·[e_x h_x(k) + e_y h_y(k)]·exp(2πi k·r) Δk²,
the beam travelling towards +z.  By reciprocity h_x, h_y are detection's x- and y-analyser dipole fields read the
other way (their rows are E_x, E_y, E_z): with detection's apodisation and Fresnel factors this is exact up to the
constant n_imm/n_med, which the normalisation takes up (module docstring).

- **The pupil** a(k): the objective's `ZernikePupil` or `MinimalPupil` (magnitude rescaled to keep a flat beam's
  power), a phase mask (`model.mask`, not rescaled: what its steps scatter is lost), and the input beam, a
  Gaussian of 1/e field radius ``fill`` in aperture radii at ``centre``, normalised to unit total power so that
  overfilling loses light (`BeamSpec`; ``fill=None`` flat).
- **The polarisation** (ψ, χ), J = R(ψ)(cos χ, i sin χ), or a radial or azimuthal map.  ``beam.angle``,
  ``beam.ellipticity``, ``beam.fill``, ``beam.centre`` are held unless named in ``BeamSpec.free``.
- **Normalisation:** I = |E|² / (Δk² Σ_aperture |h_x|²), so a flat x-polarised beam integrates to one over the
  focal plane, a Gaussian to the share of its power the aperture passes, and a donut keeps the power of the
  Gaussian it is made from (crest 0.285 of the Gaussian's peak for SimuFLUX's fill, NA 1.4).
- **What an emitter absorbs** (`intensity`): |E|² for a rotating dye, |μ·E|² for a fixed dipole (``dipole``),
  Σ_d w_d |E_d|² for a bead (``weights``).  z enters through the immersion's k_z (the objective moved), a depth
  through the sample's.
- **Against Leutenegger's library** (`tests/uipsf_tests/test_excitation.py`, fixtures from
  `scripts/uipsf/make_oracles_focus.py` through SimuFLUX): weighted as the library weights its pupil, the fields
  agree to 0.3 % of the peak at 128 pupil samples and 0.05 % at 256 (Gaussian, circular, vortex, shifted vortex;
  the top-hat's sharp step 1 %, 2 µm into water 4 %), once two differences of the library are allowed for:
  - its E_z is n_m too small (t_p sin θ_imm / n_s where the p wave's is t_p sin θ_s): |E_z|² 2.3× low in oil, in
    MINFLUXexcitation's MATLAB and SimuFLUX's Python alike;
  - its pupil x is uipsf's −u (it transforms with exp(−i k·r)): a mask shifted by +s there is at −s here.
- **Apodisation, a departure kept:** the library weights by 1/cos θ_imm and an air-lens-air transmission, uipsf by
  the aplanatic √cos θ_imm / cos θ_med of detection, which the reciprocity argument gives.  The difference is about
  1 % of the peak for Gaussian beams and fills a top-hat's zero to 0.12 of the peak against 0.06; the objective's
  transmission is learnt (γ, a Zernike magnitude), so it is only the start.
- **Not yet:** the detection and its pinhole (S5), a learnt n_med or a tilted coverslip for the beam (the
  layered model), shared OPD Zernikes between excitation and detection.  The scan is the next section.

## A beam scanned over an emitter, open detector (November 2026; `model/scanned.py`, S3 of `docs/uipsf/scanned-psfs.md`)

μ(r_s) = N·I(r_e − r_s) + b: with the detector open, a scan's count is the excitation the emitter absorbs.

- **A `VectorPSF` with the beam's spectrum mirrored.**  The scan is the beam point-reflected about the emitter,
  which is the widefield image of s(−k); the pupil grid is symmetric, so that is a flip.  `ScannedBeamPSF`
  replaces only the six dipole fields by the beam's three components (the Jones vector in them, √w_d on each)
  and the pupil field by the beam's (`ExcitationBeam.objective · amplitude`, not rescaled), and keeps the rest:
  the matrix DFT, z, the forward model, `fit_beads`, the solver's pupil tangents (checked against autograd) and
  the CRLBs.  The scan step is the optics' pixel size; point samples, no upsampling.
- **The sample** (`sample_weights`): Σ_d w_d |E_d|² with w = 1 for a rotating dye, η_d for gold (the open
  detector's collection of a dipole along d, `collection`), Σ η + 2η_d for a fluorescent bead's fixed random
  dyes (the average over the sphere, checked by quadrature).  w_z = 0.65 for gold and 0.85 for a bead at NA 1.4
  in oil.
- **The polarisation** is read from the parameters on every call, held or free, so a held ellipticity given the
  other handedness is honoured; ``beam.*`` parameters are differentiated through the whole model.
- **A bead** is convolved with the sphere in a stack (as widefield's) and with its projection in one plane, the
  scan computed with a margin of the radius and cropped: an FFT's wrap had put 6 % of the peak on the edges.
- **Not yet:** reading real scans (Abberior `.msr` images), the scanner's geometry (scale, rotation, the
  bidirectional shift), dead time, a factor per scan line and one shared height for molecules (S4), an
  incoherent floor ε, the model file's modality and the GUI.

## A confocal raster scan (November 2026; `model/confocal.py`, C1 of `docs/uipsf/scanned-psfs.md` §9)

μ(r_s) = N·I_exc(r_e − r_s)·D(r_s − r_e) + b: the open-detector scan times D, the share of the collected photons
through the pinhole.

- **D** is the widefield `VectorPSF` at λ_em (not mirrored: an image is drawn where the emitter is), of an emitter
  at r_e − r_ph, convolved by FFT with the disc's transform (π R² jinc per pixel area) on a scan with a margin of
  the pinhole's radius and 400 nm of the PSF's tails, then cropped.  The pinhole's diameter is typed in Airy
  units of 1.22 λ_em/NA; its offset ``pinhole.offset`` (nm) is held unless freed.
- **One optical path:** the detection reads the excitation's pupil with its phase scaled by λ_exc/λ_em and without
  the mask (`_SharedPath`); the pupil coordinates are in units of the NA at both wavelengths.
- **Checks** (`tests/uipsf_tests/test_confocal.py`): wide open (20 AU) it is the open detector's scan to 1 %; a
  point pinhole gives I_exc·I_em; 1 AU passes 0.76 of an on-axis emitter's collected light; the disc integral
  agrees with quadrature to 1 %; a pinhole 100 nm off moves the scan 47 nm the other way.  SimuFLUX is not used
  as an oracle: its pinhole convolves the excitation's circular-light intensity at λ_exc with a pixel disc.
- **Samples:** a rotating dye exactly; a fluorescent bead as the open detector's weights times the unpolarised
  detection (each dye's absorption-emission correlation dropped); gold refused (coherent behind a pinhole).  A
  bead's size convolves the product, per plane.
- **The solver** differentiates it by JVPs through the whole model: `ForwardModel.linearisable` is False when a
  PSF says ``linearisable = False``, and `Problem` then skips the pupil and emitter linearisations, which assume an
  image linear in one pupil field.  A fit of 6 beads in one plane takes 5 s on the CPU.
- **Not yet:** paths that differ after the dichroic, a pinhole's diameter learnt, a blur of the product (scan
  jitter), the scan's geometry and reading real scans (C2), the report (C4).

## One bead scanned in 3-D: the beam learnt for alignment (December 2026; `workflows/scan_beads.py`, §8a of `docs/uipsf/scanned-psfs.md`)

The PhaseFLUX confocal's bead scans fitted with `ConfocalPSF` (or `ScannedBeamPSF`, open) behind an iris
(`model/iris.py`: `IrisPupil`, a disc in a pupil plane, and `FresnelIris`, its Fresnel shadow from a distance
before the SLM, by the angular spectrum on a 20 µm grid), the SLM's pattern (top-hat, half-moon, vortex), a
Gaussian or flat fill, the polarisation, photons per plane or a bleaching curve, and one background, one per
scan line, or one held from each line's ends.
- **Its own coordinates, outside the solver**, as the benchmark had them (the NA through a sigmoid, xyz in
  100 nm, logs), optimised by L-BFGS on the CPU in float64: the iris and the line background are no
  component's yet.  The solver takes over when several scans share parameters (§8a step 7).
- **Learnt or held:** `ScanOptions.fixed` holds any of `FIXABLE` at a physical value (an axis of a centre
  alone, a mode of the phase alone) by zeroing its gradient; `beam_of` turns another fit's result into such
  holds, the beam of a Gaussian scan for its day's pattern scans.  A half-moon's centre is one number, its
  offset across the step line: along it the likelihood sees nothing.
- **A vortex retarder** (`model/excitation.RetarderSpec`, `ScanOptions.retarder`): a half-wave plate whose fast
  axis turns as θ = (m/2)φ + δ (Thorlabs' WPV10L m = 1, WPV10 m = 2), a Jones map M(φ) = cos(Δ/2) − i sin(Δ/2)
  Q(mφ + 2δ) after the input's polarisation in `ExcitationBeam.jones`, its rotation, retardance and centre
  learnt or held.  The plate's rotation and the input's angle are learnt as 2δ − ψ and ψ (only 2δ − ψ is seen
  through a half wave; as δ and ψ L-BFGS stopped in their valley), from either handedness when the
  ellipticity is learnt (`handedness_starts`); the result says w ≤ ½ (w at δ is 1 − w at δ + 90°), the ellipse
  with |χ| ≤ 45° (`canonical_ellipse`), the share of azimuthal light (`ExcitationBeam.azimuthal_share`) and the
  zero's depth in the focal plane (`zero_fill`).  Two setups (`ScanOptions.retarder_hwp`): linear light and
  nothing after the plate, or circular light and a half-wave plate after it (`RetarderSpec.hwp_after`, its axis
  held along x: any other is the same beam at ψ − 2c, δ − 2c), whose rotator R(−mφ − 2δ) leaves the zero dark
  for any input ellipse and turns linear light into four spots.
- **What it reports:** the aberration refitted over the lit disc (`lit_disc`), the core's tilt with z and
  variants of the model that say what causes it (`tilt`), errors and correlations from the Hessian.  Figures
  in `diagnostics/scan_figures.py` (no pyplot), SMAPpy's *Scanned beam calibration* the GUI over it.
- **Checks** (`tests/uipsf_tests/test_scan_beads.py`): the shadow at the SLM is the disc; a y half-moon's
  rotation and offset, a vortex's centre, a held value staying put, a top-hat learnt on a held Gaussian beam,
  and the SLM's balance, each recovered from a simulated scan; a vortex retarder's rotation, retardance and
  centre with linear and elliptical light, and its physics in `test_excitation.py` (linear light azimuthal or
  radial as the plate turns, circular light half radial, dark again behind an HWP, linear light four spots
  there), and circular light's retardance and ellipse through the plate and an HWP.

## Which Zernike modes (December 2026)

*Auto* was order 6 everywhere; beads and molecules on the coverslip now learn Noll 29, 30 and 37 besides (coma 3 and
Z80, `PSFModelSettings.phase_modes`), 27 modes.  Measured as the z error of a spot of one PSF localised with another,
rms over ±600 nm with the common offset out (minimal pupil, round blur):

| | M2 beads | M2 AF647, 3D | M5 beads | M5 AF647, 3D | M5 AF647, 2D |
|---|---|---|---|---|---|
| order 6 against 8 | 2 nm | 1.5 | 17 | 12 | 14 |
| the 27 modes against 8 | 1 | 1 | 5 | 4 | 5 |
| the 27 modes, half against half of the molecules | – | 1 | – | 2.5 | 2 |
| between two files of a day | 2–3 | – | 5 | – | – |
| between days | 16–18 | – | 26–30 | – | – |

- M5 has the strong spherical aberration (Z40, Z60 and Z80 0.54, 0.34 and 0.15 rad on the 2D molecules), which is
  where truncating the series costs.  Order 8's 15 modes beyond order 6 gain nothing over these three that the
  scatter between files does not hide; order 4 was the worst, and order 10 gave no usable fit on molecules.
- The coefficients are the mode set's: Z40 on M5 2D is 0.39 with order 6 and 0.54 with the 27.
- Not measured, so left at order 6: in situ (where it holds what is above the order from the start model, these
  three from a bead model of today) and 4Pi.
