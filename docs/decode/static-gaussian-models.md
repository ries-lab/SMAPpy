# The shipped 2D Gaussian models for static imaging

The DECODE fitter offers trained models in its *trained model* menu as `shipped: NAME`
(`plugins/fit_decode.py`, `SHIPPED_KIND = "gaussian"`; downloaded on first use by
`smappy/shipped_models.py` from u:cloud's read-only share, `models/gaussian/`, listed in
`src/smappy/data/shipped_models.json`).  They are for 2D data without a bead calibration --
DNA-PAINT, dSTORM, PALM -- so they are trained on Gaussians (`calibrate/gaussian_psf.py`) and
report the width, `sigma_nm`, where a PSF model would report z.  This page records how their
brightness tiers were chosen, how they were trained and how they score.  The scripts are
`benchmarks/decode/gaussian_static/`: `make_static.py` (the jobs), `grid.py` (the scoring).

## 1. What a tier is, and what it is not tied to

The tracking models settled the pattern (docs/tracking-network-plan.md §8): one model across a
270-fold range of photons loses the dim end, a background range too narrow loses data while a broad
one costs nothing, the widths 75 -- 250 nm cost a dim model nothing, and a photon range narrowed from
20-fold to 10-fold gained nothing there.  Static imaging is narrower within one experiment than
tracking (Jonas, 2026-12-03: "For static imaging the brightness ranges are more narrow.  Here we can
train more"), so the static tiers are 8-fold in photons, each overlapping its neighbours about 3-fold,
with a background range about 50 -- 100-fold wide.

**Not tied to a camera's pixel.**  A network sees pixels, so all tiers share one width range in
pixels, 0.6 -- 2.5 px (65 -- 270 nm at the training's 108 nm), and another pixel is another range in
nm (`gaussian_psf.as_widths`; `trained_for.widths_px` in the registry).  0.6 px is green in focus
(~95 nm) on 160 nm EMCCD pixels; 2.5 px a defocused spot on 65 nm pixels.  The tracking models'
shared 75 -- 250 nm at 105.6 nm is 0.71 -- 2.37 px.

**Not tied to a dye**: a tier is a brightness, photons a frame and background a pixel.

## 2. The data the tiers come from

Photons in one frame and background photons a pixel in one frame -- not a blink's sum over frames.

| source | photons a frame | background a pixel | notes |
|---|---|---|---|
| DECODE's U2OS microtubules, dSTORM AF647 (local, `~/.cache/decode_smlm/pixelation/spline_B.hdf5`, 2.3 M fits) | p5 1 091, median 6 194, p95 41 735 | 72 -- 182 (p5 -- p95) | EMCCD, 3D spline fits |
| DECODE's Fig. 4e movie (local, `fig4e_raw_locs.hdf5`, 3.3 M fits) | 568, 3 519, 15 037 | 131 -- 223 | |
| M2, January in situ data (local, `~/.cache/uipsf/insitu_learn_m2/jan_focus_locs.hdf5`) | 1 058, 4 980, 21 181 | 35 -- 95 | EMCCD |
| AF647 dSTORM, Dempsey et al. 2011 | 3 823 -- 5 202 a switching event (mean), exponential | -- | 30 ms, TIRF |
| Nup96-SNAP-AF647, Thevathasan et al. 2019 | 7 000 -- 13 000 a merged event (mean), 1 -- 2 frames | -- | |
| SMLM challenge 2016, Sage et al. 2019 | N1 "AF647" 5 000; N2 "mEos3.2" 500; N3 3 000 | ~100; ~10; ~500 | the challenge's simulations |
| DNA-PAINT origami, Steen et al. 2024 | 100 ms: Cy3B 23 000, Atto643 23 000, Atto655 8 300, AF647 10 300 (means); on 2 -- 4 frames | ~250 -- 800 (from their SBR) | 130 nm, TIRF, sCMOS |
| DNA-PAINT Cy3B in cells, Helmerich et al. 2026 (PMC12956271) | ~3 100 -- 3 400 a full 100 ms frame | -- | EMCCD |
| PALM, mEos2 / 3.2, Dendra2, PAmCherry, mMaple (Wang et al. 2014 via Li & Vaughan 2018; Thevathasan 2019) | 700 -- 1 800 an event over 1 -- 3 frames: ~200 -- 1 000 a frame | 5 -- 20 (challenge N2) | |

So, a frame: PALM ~200 -- 1 000 photons on 5 -- 20; dSTORM AF647 ~1 000 -- 10 000, mostly
3 000 -- 5 000, on 10 -- 200; DNA-PAINT at 100 ms ~3 000 -- 25 000 on 200 -- 1 000 (two
papers 7-fold apart on Cy3B's flux: the setup and the photon calibration vary as much as the dyes),
and at longer exposures more of both.  None of the papers states the spots' width.

## 3. The tiers (agreed 2026-12-03)

| tier | photons a frame | background a pixel | targets from | for |
|---|---|---|---|---|
| GS1 | 60 -- 500 | 1 -- 80 | 30 | dim PALM, fast imaging |
| GS2 | 150 -- 1 200 | 2 -- 200 | 75 | PALM (mEos) |
| GS3 | 400 -- 3 200 | 5 -- 400 | 100 | dim dSTORM, PA dyes |
| GS4 | 1 000 -- 8 000 | 10 -- 1 000 | 100 | dSTORM AF647 |
| GS5 | 2 500 -- 20 000 | 20 -- 2 500 | 100 | DNA-PAINT at 100 ms |
| GS6 | 6 000 -- 50 000 | 50 -- 5 000 | 100 | DNA-PAINT at long exposures, bright dSTORM |

Photons and background are drawn uniform (linear) over each range, as the training window draws them.

Everything else is the training window's optimised model (`netfit.job.settings_from_estimates`):
GMN7C (a ConvGRU over 7 frames), each sample's mean on-time drawn over 1 -- 3 frames, half the movies
with an uneven background, 50 molecules on a frame per 40 x 40 pixels, 6 M samples, the sCMOS of the
training window's defaults (0.5 e- an ADU, 1.5 e- read noise).  **The camera question**: GS4 is
trained a second time on an EMCCD (gain 100, DECODE's example package's Evolve 512), `GS4E`, to see
whether an sCMOS model serves EMCCD data or each tier needs an EMCCD twin.

## 4. How they are scored

`grid.py` draws netfit's own test sets (`netfit.testset.draw`: the training's simulator on 64 x 64
frames, 512 samples, each molecule's CRLB) at 15 photon levels from 40 to 70 000, each +-15 %, with
the background 2 % and 10 % of the photons (at least 1) and 15 and 50 molecules a 40 x 40 pixels;
the widths over the whole range.  Once with the sCMOS, once with the EMCCD.  Every model is scored
on every set: Jaccard, recall, precision, lateral RMSE and its ratio to the CRLB, the width's RMSE, and
the pixelation, the KS distance of the positions within their pixel less the truth's
(`pixel_ks_excess`).  A molecule counts from half its level's lower edge in the frame (the 100-photon
rule of `metrics.evaluate` made relative to the level, since it would leave the dim levels empty).

## 5. Results

### 5.1 The camera: train on the EMCCD (GS4 and GS4E, 2026-12-03)

Jaccard of the two GS4 models on both grids, background 2 % / 10 % of the photons, 15 molecules a
40 x 40 pixels:

| photons | sCMOS data: GS4 | GS4E | EMCCD data: GS4 | GS4E |
|---|---|---|---|---|
| 1 000 | 0.97 / 0.95 | 0.96 / 0.94 | 0.94 / 0.77 | 0.96 / 0.92 |
| 3 000 | 0.99 / 0.97 | 0.99 / 0.98 | 0.86 / 0.68 | 0.98 / 0.95 |
| 5 000 | 0.99 / 0.97 | 0.99 / 0.99 | 0.82 / 0.65 | 0.98 / 0.96 |
| 8 500 | 0.98 / 0.95 | 0.99 / 0.98 | 0.77 / 0.59 | 0.97 / 0.94 |

The EMCCD model loses nothing on sCMOS data within its range, and the sCMOS model loses up to a third
of the molecules on EMCCD data: it was never shown the excess noise of the gain register (twice the
variance), takes its fluctuations for molecules and misses dim ones.  Below the range the EMCCD
model is a little worse on sCMOS data (0.53 against 0.61 at 200 photons, 10 % background), where a
dimmer tier takes over anyway.  So the tiers are trained on the EMCCD (`GS<k>E`); GS1 is trained both
ways, since a dim tier is where the camera's noise counts most, before the sCMOS twins are dropped.

### 5.2 Where a tier stops (GS2, GS4; the others to come)

A tier fails far more steeply above its top than below its bottom.  Below, it misses the dimmest
molecules gradually: GS4 (1 000 -- 8 000) still finds 0.93 at 600 photons and 0.82 at 350 (2 %
background, 15 molecules), where GS2 finds 0.93 and 0.89.  Above, it splits each spot into several
localizations within a pixel of each other: GS4 falls from 0.98 at 8 500 to 0.61 at 14 000, GS2
(150 -- 1 200) from 0.95 at 1 000 to 0.80 at 1 700 and 0.45 at 3 000, its recall staying 1 and its
precision falling.  The photons it reports do not show it -- they stay below its top -- which is why
the fitter's check counts close pairs instead (5.3).

### 5.3 The fitter's check against the grid

`training/suited.py` was run on every model and set.  Split spots (more than 10 % of the
localizations with another within a pixel in the same frame, and more than 0.35 times as many within
a pixel as 2 -- 3 pixels away) or a background above the training's flag every set 1.4 times or more
above a model's top, on both grids, but one GS2 set on the EMCCD grid, and no set within a model's
range; where the background piles at the cap, only brighter tiers are offered: there a model has at most 0.07 and 0.25.  The "dimmer" rule, the photons' median below
the range's bottom, fired at 1 000 photons on GS4, where it still found 0.97, and at 3 000 on GS5
(0.98): too early.  Against the best dimmer model on the sCMOS grid (GS1, GS2, GS4, GS5), by the found
median over the model's bottom:

| median / bottom | a dimmer model's gain in Jaccard |
| --- | --- |
| below 0.5 | 0.02 -- 0.65 (GS4 at 70 -- 350 photons, GS5 at 120 -- 1 000) |
| 0.5 -- 0.8 | 0 -- 0.07 (GS4 at 600, GS5 at 1 700), but 0.15 -- 0.35 for GS2 at 40 -- 70 (0.66 -- 0.81) |
| 0.8 -- 1.0 | -0.02 -- 0.05 (GS4 at 1 000, GS5 at 3 000), 0.04 -- 0.09 for GS2 at 120 |
| above 1.0 | none (at most 0.04) |

A model's found median floors near 0.7 of its bottom (GS2 at 40 photons: 0.66), since it finds only
the brightest of molecules it cannot see, so the cut has to sit above that floor: `DIMMER` = 0.8.  It
is checked again with GS3E between GS2 and GS4.

### 5.4 The brightest tier needs its camera (GS6, GS6E, 2026-12-03)

Below 20 000 photons the EMCCD models serve both cameras (5.1), but GS6 does not.  Jaccard at 15
molecules a 40 x 40 pixels, background 2 % / 10 % of the photons:

| photons | sCMOS data: GS5E | GS6E | GS6 | EMCCD data: GS5E | GS6E | GS6 |
|---|---|---|---|---|---|---|
| 8 500 | 0.99 / 0.99 | 0.99 / 0.98 | 0.99 / 0.98 | 0.99 / 0.97 | 0.98 / 0.97 | 0.96 / 0.78 |
| 14 000 | 0.99 / 0.99 | 0.99 / 0.96 | 0.99 / 0.98 | 0.99 / 0.97 | 0.98 / 0.97 | 0.93 / 0.73 |
| 24 000 | 0.96 / 0.87 | 0.84 / 0.42 | 0.99 / 0.98 | 0.95 / 0.92 | 0.98 / 0.98 | 0.84 / 0.46 |
| 40 000 | 0.58 / 0.17 | 0.43 / 0.06 | 0.99 / 0.98 | 0.53 / -- | 0.98 / -- | 0.54 / -- |
| 70 000 | 0.37 / 0.09 | 0.19 / 0.06 | 0.87 / 0.90 | 0.32 / -- | 0.84 / -- | 0.25 / -- |

Each tier-6 model holds its range on its own camera and loses it on the other: GS6E on sCMOS data
falls to 0.43 at 40 000 photons and below GS5E, GS6 on EMCCD data to 0.46 at 24 000.  The fitter's
check flags neither within the range -- the photons found stay inside it, no spot splits -- and
calls GS6 on EMCCD data at 24 000 "dimmer", which is wrong.  So tier 6 is one model per camera, and
the check has to know which camera a model was trained for (the model file records it,
`camera.em_gain`).

-- marks the EMCCD sets at 40 000 photons and more with 10 % background: their background, 4 000
photons a pixel, is 80 000 ADU at gain 100 and 5 e- an ADU, above the simulator's 16-bit clamp
(`netfit/simulate.py`), so every frame is saturated and every model finds nothing.  A real EMCCD there
runs at a lower gain; those sets say nothing about the models.

## References

- Dempsey et al. 2011, Nat. Methods 8, 1027: [10.1038/nmeth.1768](https://doi.org/10.1038/nmeth.1768) -- dyes' photons per switching event.
- Thevathasan et al. 2019, Nat. Methods 16, 1045: [10.1038/s41592-019-0574-9](https://doi.org/10.1038/s41592-019-0574-9) -- Nup96 reference standard, AF647 and mMaple.
- Sage et al. 2019, Nat. Methods 16, 387: [10.1038/s41592-019-0364-4](https://doi.org/10.1038/s41592-019-0364-4) -- the SMLM challenge 2016's parameters.
- Steen et al. 2024, Nat. Methods: [10.1038/s41592-024-02374-8](https://doi.org/10.1038/s41592-024-02374-8) -- DNA-PAINT dyes, photons per 100 ms.
- Wang et al. 2014, PNAS 111, 8452: [10.1073/pnas.1406593111](https://doi.org/10.1073/pnas.1406593111) and Li & Vaughan 2018, Chem. Rev. 118, 9412: [10.1021/acs.chemrev.7b00767](https://doi.org/10.1021/acs.chemrev.7b00767) -- photons of photoactivatable proteins.
