"""netfit jobs for the kinesin movies (docs/decode/tracks-plan.md, the comparison with Fit moving spots): one per
half of the split chip, read in that colour's own frames (alternating excitation), from GMN7C_s0's network and
schedule.  The camera, pixel, PSF, photons and background from the kinesin preset and movie 6's fits
(benchmarks/kinesin_sim/real_stats.json: half 0 median 1450 photons on 500 a pixel, half 1 200 on 15), checked
against movie 6's own frames inside the lit discs (half 0 median 539, 99.9th percentile 2068 photons a pixel;
half 1 15 and 64); motion per
own frame (100 ms): walkers 0.55 +- 0.2 um/s ~ 0.5 px, pauses 0.3 / 1 per s, diffusers 0.05 um^2/s ~ 1 px.

    python tracks/make_kin.py JOB ...     KB0_s0 (half 0, moving data), KD1_s0 (half 1, + track outputs, detached),
                                          KC0_s0 (the pruned outputs: offsets and state only, docs/tracking-network-plan.md)
                                          KU_s0 (one model for both halves: KC's outputs over the union of the halves'
                                                 photons, backgrounds and widths, docs/tracking-network-plan.md §8)
                                          KN1_s0 (KC1 with the shared widths 75 - 250 nm, NARROW_SIGMA_NM)
                                          KN0_s0, KM_s0 (the bright and mid brightness models on those widths)
                                          KUL_s0 (KU for 12 M samples: the convergence question)
                                          KF1_s0 (KN1 on 60 - 600 photons, 10-fold: does a narrower tier gain?)
                                          KW0_s0 (KN0 on background 100 - 3000: does a broad background cost?)
                                          TD_s0, TM_s0, TB_s0 (the shipped tiers: dim, mid, bright)
    python tracks/make_kin.py --union-cal  the union's Gaussian calibration, cal/kin_gauss_u.h5 (100 - 240 nm)
    python tracks/make_kin.py --narrow-cal the shared widths' calibration, cal/kin_gauss_n.h5 (75 - 250 nm)
"""
import json, copy, pathlib, sys
here = pathlib.Path(__file__).resolve().parent.parent
base = json.load(open(here / "tracks/GMN7C_s0.json"))
HALF = {0: dict(cal="kin_gauss_h0.h5", z=[-65.0, 65.0], photons=[200.0, 8000.0], bg=[250.0, 800.0], tmin=100.0),
        1: dict(cal="kin_gauss_h1.h5", z=[-67.5, 67.5], photons=[30.0, 600.0], bg=[5.0, 30.0], tmin=30.0),
        # both halves' ranges at once: the widths 100 - 240 nm (h0 100 - 230, h1 105 - 240), z the width less 170
        "u": dict(cal="kin_gauss_u.h5", z=[-70.0, 70.0], photons=[30.0, 8000.0], bg=[5.0, 800.0], tmin=30.0),
        # the far-red half's brightness with the widths every half would share: from in-focus GFP in a cell (0.21
        # lambda / 1.33 = 81 nm, near the coverslip 72) to defocused far-red, 75 - 250 nm (KN1: does it cost far-red?)
        "1n": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[30.0, 600.0], bg=[5.0, 30.0], tmin=30.0),
        # the brightness models on the shared widths (§8): bright = GFP's, mid between, dim = far-red's (KN1)
        "0n": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[200.0, 8000.0], bg=[250.0, 800.0], tmin=100.0),
        "m": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[80.0, 2500.0], bg=[15.0, 300.0], tmin=50.0),
        # KN1 on 10-fold photons, nothing else changed: the far-red walkers span 100 - 330 (p5 - p95 of movies
        # 1 - 7, KC's tracks), the 20-fold range came from the prefit's rule -- does less spread find more?
        "1f": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[60.0, 600.0], bg=[5.0, 30.0], tmin=30.0),
        # KN0 with a broad background, nothing else changed: the GFP movies' fits run 200 - 1900, KN0 stops at 800
        # (Jonas: rather broader than too narrow)
        "0w": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[200.0, 8000.0], bg=[100.0, 3000.0], tmin=100.0),
        # the shipped tiers (§8): about 20-fold in photons, overlapping, each with a broad background, one width range
        "dim": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[30.0, 600.0], bg=[3.0, 60.0], tmin=30.0),
        "mid": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[150.0, 3000.0], bg=[20.0, 600.0], tmin=75.0),
        "bright": dict(cal="kin_gauss_n.h5", z=[-87.5, 87.5], photons=[200.0, 8000.0], bg=[100.0, 3000.0],
                       tmin=100.0)}
TIERS = {"TD": "dim", "TM": "mid", "TB": "bright"}
UNION_SIGMA_NM = (100.0, 240.0)
NARROW_SIGMA_NM = (75.0, 250.0)
MOTION = {"density_per_40px": 25.0, "track_frames": [5.0, 60.0], "blink_off": 0.05, "kinds": [0.35, 0.35, 0.3],
          "speed_px": [0.15, 1.2], "pause": [0.03, 0.1], "step_px": [0.3, 1.5], "exposure": 0.5,
          "cross_share": 0.3, "margin_px": 8.0}
TRACK = {"offsets": True, "presence": True, "state": 3, "lag2": True, "anchor": True, "sigma_floor_px": 0.05}
PRUNED = {"offsets": True, "state": 3, "sigma_floor_px": 0.05}


#: KUL: KU twice as long, 12 M samples, the learning rate's steps going on -- is the far-red gap training budget?
LONG = {"max_samples": 12.0e6, "snapshots_more": [9.0e6, 12.0e6]}


def settings(half, track=False, seed=0, test=None, outputs=None, long=False):
    h = HALF[half]
    s = copy.deepcopy(base)
    if long:
        sched = s["parts"]["schedule"]["settings"]
        sched["max_samples"] = LONG["max_samples"]
        sched["snapshots"] = sorted(set(sched.get("snapshots", [])) | set(LONG["snapshots_more"]))
    s["simulation"].update(density_per_40px=10.0, photons_range=h["photons"], background=h["bg"], z_nm=h["z"],
                           target_photons_min=h["tmin"], background_uneven=0.5, background_contrast=0.6,
                           motion=MOTION, lifetime_frames=1.0, lifetime_max_frames=3.0)
    s["camera"] = {"conversion": 0.24, "offset": 100.0, "em_gain": 0.0, "read_noise_e": 5.6, "qe": 1.0,
                   "pixel_nm": [105.6, 105.6]}
    s["calibration"] = str(here / "cal" / h["cal"])
    s["seed"] = seed
    if track:
        s["parts"]["backbone"]["settings"]["track"] = outputs or TRACK
        s["parts"]["loss"]["settings"]["track"] = {"joint": False}
    if test:
        s["test_set"] = str(here / "testsets" / f"{test}.npz")
    return s


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "--union-cal":
            sys.path.insert(0, str(here / "src_tracks"))
            from smappy.calibrate.gaussian_psf import gaussian_calibration
            from smappy.io.calibration import save_spline_calibration
            save_spline_calibration(str(here / "cal" / HALF["u"]["cal"]),
                                    gaussian_calibration(UNION_SIGMA_NM, 105.6, em_on=False), overwrite=True)
            print("cal/kin_gauss_u.h5")
            continue
        if name == "--narrow-cal":
            sys.path.insert(0, str(here / "src_tracks"))
            from smappy.calibrate.gaussian_psf import gaussian_calibration
            from smappy.io.calibration import save_spline_calibration
            save_spline_calibration(str(here / "cal" / HALF["1n"]["cal"]),
                                    gaussian_calibration(NARROW_SIGMA_NM, 105.6, em_on=False), overwrite=True)
            print("cal/kin_gauss_n.h5")
            continue
        if name.startswith("--testset"):
            half = int(name[-1])
            t = settings(half); t["simulation"]["movie_windows"] = 1
            (here / "tracks" / f"KT{half}_settings.json").write_text(json.dumps(t, indent=1)); print("KT", half)
            continue
        arm, seed = name.split("_s")
        half = (TIERS[arm] if arm in TIERS else "u" if arm in ("KU", "KUL") else "m" if arm == "KM" else "1f" if arm == "KF1" else "0w" if arm == "KW0"
                else f"{arm[-1]}n" if arm.startswith("KN")
                else int(arm[-1]))
        track = arm.startswith(("KD", "KC", "KU", "KN", "KM", "KF", "KW", "T"))
        outputs = PRUNED if arm.startswith(("KC", "KU", "KN", "KM", "KF", "KW", "T")) else None
        # the far-red half's test set for the dim models, the GFP half's for the rest: a monitor only
        test = "KT1" if str(half)[0] == "1" or half == "dim" else "KT0"
        (here / "jobs" / f"{name}.json").write_text(json.dumps(
            settings(half, track, int(seed), test, outputs, long=arm == "KUL"), indent=1))
        print(name)
