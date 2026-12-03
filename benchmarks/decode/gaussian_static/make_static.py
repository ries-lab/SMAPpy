"""netfit jobs for the shipped 2D Gaussian models of static imaging -- DNA-PAINT, dSTORM, PALM -- the DECODE fitter's
*shipped* menu (`plugins/fit_decode.SHIPPED_KIND` "gaussian"; docs/decode/static-gaussian-models.md).

Each tier is the training window's optimised model (`netfit.job.settings_from_estimates`: GMN7C, the ConvGRU over 7
frames, mean on-times 1 - 3 frames per sample, half the movies with an uneven background, targets from 100 photons)
on a Gaussian PSF (`calibrate.gaussian_psf`), its photons a frame uniform over the tier's range and its background a
pixel uniform over a broad range tied to it (docs/tracking-network-plan.md §8: a background too narrow loses data, a
broad one costs nothing).  All tiers share one width range in pixels: a model sees pixels, so a camera of another
pixel is another range in nm (`gaussian_psf.as_widths`).

    python make_static.py --cal               cal/static_gauss.h5 (the shared widths)
    python make_static.py GS3_s0 GS3E_s0 ...  jobs/<name>.json and testsets/<tier>_settings.json

A name is a tier (`TIERS`), ``E`` after it for an EMCCD camera instead of the sCMOS (the camera question), then the
seed.  Paths are the GPU host's: run it in ``~/netfit`` there, with ``PYTHONPATH`` at a smappy ``src``.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

here = Path.cwd()

#: the training's pixel, nm, and the widths in it: 0.6 - 2.5 pixels covers in-focus spots on 160 nm pixels (green
#: 95 nm = 0.6 px) to defocused ones on 65 nm pixels; 65 - 270 nm on 108 nm pixels, around the tracking models'
#: shared 75 - 250 nm on 105.6
PIXEL_NM = 108.0
SIGMA_NM = (65.0, 270.0)
CAL = "cal/static_gauss.h5"

#: photons a frame (uniform) and background photons a pixel (uniform), per tier; the targets from tmin photons in
#: the frame.  Filled from the agreed table (docs/decode/static-gaussian-models.md, "The tiers")
TIERS = {
    "GS1": dict(photons=(60.0, 500.0), bg=(1.0, 80.0), tmin=30.0),          # PALM, dim (FPs at short exposures)
    "GS2": dict(photons=(150.0, 1200.0), bg=(2.0, 200.0), tmin=75.0),       # PALM (mEos: 200 - 1000, bg 5 - 20)
    "GS3": dict(photons=(400.0, 3200.0), bg=(5.0, 400.0), tmin=100.0),      # dim dSTORM, PA dyes
    "GS4": dict(photons=(1000.0, 8000.0), bg=(10.0, 1000.0), tmin=100.0),   # dSTORM AF647 (1 - 10 k, mode 3 - 5 k)
    "GS5": dict(photons=(2500.0, 20000.0), bg=(20.0, 2500.0), tmin=100.0),  # DNA-PAINT 100 ms (3 - 25 k on 200 - 1000)
    "GS6": dict(photons=(6000.0, 50000.0), bg=(50.0, 5000.0), tmin=100.0),  # DNA-PAINT long exposures, bright dSTORM
}

#: an sCMOS (the training window's defaults for one: 0.5 e- an ADU, 1.5 e- read noise) and an EMCCD (DECODE's
#: example package's Evolve 512: gain 100, 5 e- an ADU, 58.8 e- read noise before the gain)
SCMOS = {"conversion_e_per_adu": 0.5, "baseline": 100.0, "em_gain": 0.0, "read_sigma": 1.5}
EMCCD = {"conversion_e_per_adu": 5.0, "baseline": 398.6, "em_gain": 100.0, "read_sigma": 58.8}
#: molecules on in a frame per 40 x 40 pixels (memory: train at 50, score at 50 and 15)
DENSITY = 50.0
#: the studies' snapshots, beside the last epoch's model
SNAPSHOTS = [1.5e6, 3.0e6, 4.5e6, 6.0e6]


def settings(tier: str, em: bool = False, seed: int = 0):
    from smappy.netfit.job import settings_from_estimates
    from smappy.calibrate.gaussian_psf import record_of_file
    t = TIERS[tier]
    rec = record_of_file(here / CAL)
    half = (SIGMA_NM[1] - SIGMA_NM[0]) / 2
    assert rec and abs(rec["sigma_ref_nm"] - (SIGMA_NM[0] + half)) < 1e-6, "make the calibration first: --cal"
    est = SimpleNamespace(intensity_mu_sig=(sum(t["photons"]) / 2, (t["photons"][1] - t["photons"][0]) / 4),
                          photons_range=t["photons"], background=t["bg"], z_nm=(-half, half), lifetime_frames=1.0)
    cam = EMCCD if em else SCMOS
    section = {"e_per_adu": cam["conversion_e_per_adu"], "baseline": cam["baseline"], "em_gain": cam["em_gain"],
               "read_sigma": cam["read_sigma"], "qe": 1.0, "px_size": [PIXEL_NM, PIXEL_NM]}
    s = settings_from_estimates(est, section, DENSITY, calibration=str(here / CAL), seed=seed)
    s.simulation.target_photons_min = t["tmin"]
    s.parts.schedule.settings["snapshots"] = SNAPSHOTS
    s.test_set = str(here / "testsets" / f"{tier}{'E' if em else ''}.npz")
    return s


def write_cal():
    from smappy.calibrate.gaussian_psf import gaussian_calibration
    from smappy.io.calibration import save_spline_calibration
    (here / "cal").mkdir(exist_ok=True)
    save_spline_calibration(str(here / CAL), gaussian_calibration(SIGMA_NM, PIXEL_NM, em_on=False), overwrite=True)
    print(CAL)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "--cal":
            write_cal()
            continue
        arm, seed = name.split("_s")
        em = arm.endswith("E")
        tier = arm[:-1] if em else arm
        s = settings(tier, em, int(seed))
        d = s.to_dict()
        (here / "jobs" / f"{name}.json").write_text(json.dumps(d, indent=1))
        # the tier's own test set, drawn as it trains (a monitor for Follow and the early stop)
        t = json.loads(json.dumps(d))
        t["simulation"]["movie_windows"] = 1
        (here / "testsets" / f"{arm}_settings.json").write_text(json.dumps(t, indent=1))
        print(name)
