"""The movie split in two layers, the cheap way: what stays put (each pixel's
running median over +-N frames of its laser) and what changes (the frame
less that median), the second fitted with today's fitter and scored as the
baseline is (`score_baseline.py`).

The dynamic layer is written as a TIFF in ADU: each half's own frames less
their running median plus a flat pedestal, the median of that half's static
layer, so the fitter sees a spot on a background of the usual level and
its noise estimate is near the truth's away from static spots.  The other
laser's frames are the pedestal alone: they are not scored.  Holes -- a
molecule gone (bleached, left) while the median still holds it -- stay
negative; the peak finder looks for positive spots only, so they are not
fitted.

This is a test of whether the layers help, before a fitter that takes the
static layer as a known per-pixel background (exact Poisson statistics) is
built: here the noise under a static spot is underestimated.

    python benchmarks/kinesin_sim/dynamic.py RECIPE.sim.yaml N [--roi R] [--cutoff C] [--raw]

``--raw`` fits the raw movie with the same box and cutoff instead (the box
size alone).  Writes ``<name>_dynN.tif`` (reused), the fit and the scores
beside the recipe, and prints the report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_baseline as S


def dynamic_movie(recipe, half_frames, out):
    """Write the dynamic layer of ``recipe`` to ``out`` (float32 TIFF, ADU)."""
    import tifffile

    from smappy.io.tiff import open_stack
    from smappy.motion_filter import _running_median
    from smappy.simulate.source import read_recipe
    cam = read_recipe(recipe).camera
    frames = np.concatenate([b for _, b in open_stack(recipe).frames(chunk=100)]).astype(np.float32)
    photons = (frames - cam.offset) * cam.conversion
    halves, _ = S._half_geometry(recipe)
    w = frames.shape[2] // 2
    dyn = np.empty_like(photons)
    yy, xx = np.mgrid[0:frames.shape[1], 0:w]
    for ch, (parity, centre, radius_px) in enumerate(halves):
        x0 = 0 if ch == 0 else w
        own = photons[parity::2, :, x0:x0 + w]
        static = _running_median(own, int(half_frames), 1)
        # the pedestal from inside the lit circle, as for movie 6 (real_dynamic.py)
        pedestal = float(np.median(static[:, np.hypot(xx + x0 - centre[0], yy - centre[1]) <= radius_px]))
        dyn[parity::2, :, x0:x0 + w] = own - static + pedestal
        dyn[1 - parity::2, :, x0:x0 + w] = pedestal
    tifffile.imwrite(str(out), (dyn / cam.conversion + cam.offset).astype(np.float32))


def fit(path, recipe, roisize, cutoff):
    """`compare.fit` with a box of ``roisize`` px and, for a TIFF, the
    recipe's camera typed in."""
    from smappy.plugins import Context
    from smappy.plugins.fit import GaussianFit, GaussianFitSettings
    from smappy.simulate.source import read_recipe
    sim = read_recipe(recipe)
    s = GaussianFitSettings()
    s.source.path = str(path)
    s.channels.split = "two channels"
    s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
    if str(path).endswith(".tif"):
        s.camera.conversion, s.camera.offset = sim.camera.conversion, sim.camera.offset
        s.camera.pixelsize_um = sim.optics.pixelsize_nm / 1000
        s.camera.read_noise_e = sim.camera.read_noise * sim.camera.conversion
        s.camera.frame_time_ms = sim.frame_time_ms
        s.camera.em_on = False
    s.detection.cutoff = cutoff
    s.fit.roisize = roisize
    s.output.save = False
    s.finish = type(s.finish)()
    return GaussianFit().run(Context(), s).locs


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("recipe")
    a.add_argument("N", type=int)
    a.add_argument("--roi", type=int, default=7)
    a.add_argument("--cutoff", type=float, default=1.2)
    a.add_argument("--raw", action="store_true")
    o = a.parse_args()
    recipe = Path(o.recipe)
    stem = recipe.name.split(".")[0]
    if o.raw:
        movie, tag = recipe, f"raw_roi{o.roi}_c{o.cutoff:g}"
    else:
        movie = recipe.parent / f"{stem}_dyn{o.N}.tif"
        if not movie.exists():
            dynamic_movie(recipe, o.N, movie)
        tag = f"dyn{o.N}_roi{o.roi}_c{o.cutoff:g}"
    from smappy.io.formats import save
    locs = fit(movie, recipe, o.roi, o.cutoff)
    save(locs, str(recipe.parent / f"{stem}_{tag}.locs.hdf5"))
    out = S.score(recipe, locs)
    with open(recipe.parent / f"{stem}_{tag}.score.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"#### {stem} {tag}")
    print(S.report(out))
