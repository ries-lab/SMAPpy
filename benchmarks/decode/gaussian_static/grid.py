"""Score the static Gaussian models on a grid of narrow test sets: where each tier works and where it stops
(docs/decode/static-gaussian-models.md).

Each test set is netfit's own (`netfit.testset.draw`: the training's simulator, 64 x 64 frames, molecules blinking
over the window, the camera, each molecule's CRLB), drawn from one tier's settings with the photons narrowed to
+-15 % around one level, the background a fixed share of it and the density one of two.  Every model is scored on
every set (`testset.evaluate`): Jaccard, lateral RMSE, its CRLB ratio, the width's RMSE and the pixelation (the KS
distance of the sub-pixel positions less the truth's, `metrics.evaluate`'s ``pixel_ks_excess``).

    python grid.py draw  --base jobs/GS3_s0.json --out testsets/static_grid [--samples 512]
    python grid.py score --sets testsets/static_grid --models jobs/GS1_s0 jobs/GS2_s0 ... --out static_grid.json

Run with ``PYTHONPATH`` at a smappy ``src``, on the GPU host (the CRLBs and the networks).
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

#: photons a frame at the grid's levels: about 1.7-fold apart, from below the dimmest tier to above the brightest
LEVELS = (40, 70, 120, 200, 350, 600, 1000, 1700, 3000, 5000, 8500, 14000, 24000, 40000, 70000)
#: +-15 % about each level: narrow enough to read a curve, wide enough that a level is not one number
SPREAD = 0.15
#: the background a pixel as a share of the photons: a bright field (dSTORM, DNA-PAINT in TIRF: 1 - 3 %) and a
#: dim one (PALM, HILO, imager in solution: 10 %); never below 1 photon a pixel
BG_SHARE = {"bg2": 0.02, "bg10": 0.10}
BG_FLOOR = 1.0
#: molecules on a frame per 40 x 40 pixels: the training's density, and a sparse one (memory: netfit-densities)
DENSITIES = {"d15": 15.0, "d50": 50.0}


def name_of(level, bg, dens):
    return f"p{level}_{bg}_{dens}"


def draw(a):
    from smappy.netfit import testset
    from smappy.netfit.train import load_settings
    s = load_settings(a.base)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        for bg, share in BG_SHARE.items():
            for dens, per40 in DENSITIES.items():
                path = out / (name_of(level, bg, dens) + ".npz")
                if path.exists():
                    continue
                b = max(BG_FLOOR, share * level)
                sim = replace(s.simulation, photons_range=(level * (1 - SPREAD), level * (1 + SPREAD)),
                              background=(b * 0.9, b * 1.1), density_per_40px=per40, movie_windows=1,
                              background_uneven=0.0, target_photons_min=min(s.simulation.target_photons_min,
                                                                             0.5 * level * (1 - SPREAD)))
                testset.draw(path, s.calibration, sim, s.camera, samples=a.samples, seed=a.seed,
                             device=a.device)
                print(path.name, flush=True)


KEEP = ("jaccard", "recall", "precision", "rmse_lat_nm", "rmse_ax_nm", "crlb_width_lat", "pixel_ks_excess",
        "pixel_mod", "molecules", "threshold", "suited", "said", "found_photons", "found_background",
        "close_share", "close_ratio")


#: a molecule counts (missed or found) from this share of its level's lower edge in the frame: the 100-photon rule
#: of `metrics.evaluate` made relative, since it would leave nothing of the dim levels; below it a molecule on for
#: part of the frame is neither a miss nor a false positive
COUNT_FROM = 0.5


def evaluate(model_path, path, device, level):
    """`netfit.testset.evaluate` with the level's own photon floor (`COUNT_FROM`)."""
    import numpy as np
    import torch
    from smappy.netfit import extract, metrics, testset
    from smappy.netfit.predict import Predictor
    p = Predictor(model_path, device)
    batch, truth, meta = testset.load(path, p.device, window=2 * p.window + 1)
    pixel_nm = tuple(meta["camera"]["pixel_nm"])
    outs = []
    with torch.no_grad():
        for k in range(0, len(batch.frames), 128):
            x = (batch.frames[k:k + 128] - p.scaling.input_offset) / p.scaling.input_scale
            outs.append(p.model(x))
    e = extract.extract(torch.cat(outs), p.scaling, p.threshold, p.extraction, p.scale,
                        layout=getattr(p.model, "layout", None))
    to = lambda v: v.detach().cpu().numpy().astype(np.float64)
    found = {"frame": to(e["frame"]).astype(np.int64), "xyz": np.c_[to(e["x"]), to(e["y"]), to(e["z_nm"])],
             "err": np.c_[to(e["x_err"]) * pixel_nm[0], to(e["y_err"]) * pixel_nm[1], to(e["z_err_nm"])]}
    out = metrics.evaluate(truth, found, pixel_nm, photons_min=COUNT_FROM * level * (1 - SPREAD))
    out.update(molecules=len(truth["frame"]), threshold=p.threshold)
    # what the fitter would say of the model on these data (`training.suited`, `fit_decode.model_verdict`): the
    # check's thresholds against where the model's Jaccard falls behind its neighbours'
    from smappy.calibrate.gaussian_psf import width_of
    from smappy.training.model_file import read_metadata
    from smappy.training.suited import check
    meta = read_metadata(model_path)
    sigma = width_of(to(e["z_nm"]), meta["psf"]) if meta.get("psf") else None
    v = check(meta, to(e["photons"]), to(e["background"]), sigma, pixel_nm,
              positions=(found["frame"], found["xyz"][:, 0], found["xyz"][:, 1]))
    out.update(suited=v.suited, said=v.said, found_photons=v.data.photons, found_background=v.data.background,
               close_share=v.data.shares.get("close_share"), close_ratio=v.data.shares.get("close_ratio"))
    return out


def score(a):
    import torch
    done = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    sets = sorted(Path(a.sets).glob("p*.npz"))
    for model in a.models:
        m = Path(model)
        path = m / "model.safetensors" if m.is_dir() else m
        key = m.name if m.is_dir() else m.stem
        for t in sets:
            if t.stem in done.get(key, {}):
                continue
            level = int(t.stem.split("_")[0][1:])
            with torch.no_grad():
                r = evaluate(path, t, a.device, level)
            done.setdefault(key, {})[t.stem] = {k: r[k] for k in KEEP if k in r}
            Path(a.out).write_text(json.dumps(done, indent=1))
            print(key, t.stem, round(r["jaccard"], 3), round(r.get("rmse_lat_nm", float("nan")), 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--base", required=True, help="a tier's settings: calibration, camera, widths, window")
    d.add_argument("--out", required=True)
    d.add_argument("--samples", type=int, default=512)
    d.add_argument("--seed", type=int, default=777)
    d.add_argument("--device", default="cuda")
    s = sub.add_parser("score")
    s.add_argument("--sets", required=True)
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda")
    a = p.parse_args()
    {"draw": draw, "score": score}[a.cmd](a)
