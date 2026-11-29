"""Movie 6 as the simulations were tested (`dynamic.py`): its dynamic layer
(each half's own frames less their running median over +-N own frames) and
the raw movie, both fitted with a 7 px box, counted by `compare.real_stats`
-- walkers per 100 um^2 against the shuffled-frames count, inside the
illuminated circles.

    python benchmarks/kinesin_sim/real_dynamic.py [N] [MOVIE]

Each half's own frames are found from its brightness (the GFP half is ~500
photons/px in its laser's frames, ~7 in the other's), never the laser
metadata.  Fits and counts are written to $KINESIN_SIM_OUT (default the
system's temporary folder).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))
CONVERSION, OFFSET = 0.24, 100.0


def dynamic_movie(movie, half_frames, out):
    import tifffile

    from smappy.io.tiff import open_stack
    from smappy.motion_filter import _running_median
    frames = np.concatenate([b for _, b in open_stack(movie).frames(chunk=100)]).astype(np.float32)
    photons = (frames - OFFSET) * CONVERSION
    w = frames.shape[2] // 2
    left = photons[:, :, :w].mean(axis=(1, 2))
    gfp_parity = int(left[1::2].mean() > left[0::2].mean())
    dyn = np.empty_like(photons)
    yy, xx = np.mgrid[0:frames.shape[1], 0:w]
    for ch, (x0, parity) in enumerate(((0, gfp_parity), (w, 1 - gfp_parity))):
        own = photons[parity::2, :, x0:x0 + w]
        static = _running_median(own, int(half_frames), 1)
        # the pedestal from inside the lit circle: most of a half is outside it
        cx, cy, r = compare.CIRCLES[ch]
        pedestal = float(np.median(static[:, np.hypot(xx + x0 - cx, yy - cy) <= r]))
        dyn[parity::2, :, x0:x0 + w] = own - static + pedestal
        dyn[1 - parity::2, :, x0:x0 + w] = pedestal
    tifffile.imwrite(str(out), (dyn / CONVERSION + OFFSET).astype(np.float32))
    return gfp_parity


def fit(path, typed_camera):
    from smappy.plugins import Context
    from smappy.plugins.fit import GaussianFit, GaussianFitSettings
    s = GaussianFitSettings()
    s.source.path = str(path)
    s.channels.split = "two channels"
    s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
    if typed_camera:
        s.camera.conversion, s.camera.offset = CONVERSION, OFFSET
        s.camera.pixelsize_um, s.camera.read_noise_e = 0.1056, 5.6 * CONVERSION
        s.camera.frame_time_ms, s.camera.em_on = 50.0, False
    s.detection.cutoff = 1.2
    s.fit.roisize = 7
    s.output.save = False
    s.finish = type(s.finish)()
    return GaussianFit().run(Context(), s).locs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    movie = Path(sys.argv[2]) if len(sys.argv) > 2 else compare.MOVIE
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    raw = fit(movie, False)
    results["raw_roi7"] = compare.real_stats(raw)
    dyn_path = OUT / f"real6_dyn{n}.tif"
    dynamic_movie(movie, n, dyn_path)
    dyn = fit(dyn_path, True)
    compare.ROI = (0, 0)          # the written movie has no camera ROI: chip = frame
    results[f"dyn{n}_roi7"] = compare.real_stats(dyn)
    with open(OUT / f"real6_dyn{n}.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    with open(compare.HERE / "real_stats.json") as fh:
        today = json.load(fh)
    rows = ("locs_per_frame_um2", "pass_share", "track_length_median", "linked_share",
            "walkers_per_100um2", "walkers_shuffled_per_100um2")
    print(f"{'':28s}" + "".join(f"{n_:>14s}" for n_ in ("today 13px", "raw 7px", f"dyn{n} 7px")))
    for ch, name in ((0, "GFP"), (1, "far-red")):
        for k in rows:
            vals = [today[str(ch)].get(k, float("nan")), results["raw_roi7"][ch][k],
                    results[f"dyn{n}_roi7"][ch][k]]
            print(f"{name + ' ' + k:28s}" + "".join(f"{v:14.3g}" for v in vals))
