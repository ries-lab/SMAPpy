"""The shipped workflow -- *Fit moving spots (network)*, then *Classify tracks* with the network's state -- on a
movie with a given pair of models, beside the same on its shuffled control: for movies without a truth or the live
movies' lit discs, such as the purified kinesin of motorPAINT (docs/tracking-network-plan.md §8).

    python benchmarks/kinesin_sim/plugin_models.py TAG MODEL0 MODEL1 MOVIE ...    MODEL1 "-": MODEL0 for both
                                                                                 MODEL0 "": auto, each half its tier

The control: each laser's frames (even, odd) in a random order among themselves (`density_compare.shuffled_movie`'s
way), written beside the movie once.  The camera is the M5's (Fusion BT, as the live movies), typed, since the
shuffled copy carries no metadata.  Each movie's classes per 100 um^2 of each half's lit area, and the shuffled
copy's, go to ``<movie>.<TAG>.models.json``.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

CAMERA = {"camera.conversion": 0.24, "camera.offset": 100.0, "camera.pixelsize_um": 0.1056,
          "camera.em_on": False, "camera.read_noise_e": 5.6}


def shuffled(movie: Path, seed=0) -> Path:
    import tifffile
    out = movie.with_name(movie.name.split(".")[0] + f"_shuffled_s{seed}.tif")
    if out.exists():
        return out
    with tifffile.TiffFile(str(movie)) as tf:
        frames = np.stack([pg.asarray() for pg in tf.pages])
    idx = np.arange(len(frames))
    rng = np.random.default_rng(seed)
    for parity in (0, 1):
        idx[parity::2] = rng.permutation(idx[parity::2])
    tifffile.imwrite(str(out), frames[idx])
    return out


def frame_ms(movie: Path) -> float:
    from smappy.plugins.fit import SourceSettings, _open
    from smappy.plugins.fit import CameraSettings
    cam = CameraSettings().resolve(_open(SourceSettings(path=str(movie)), watch=False))
    return float(cam.frame_time_ms or 50.0)


def run(movie: Path, model0: str, model1: str, ms: float) -> dict:
    from smappy import plugins
    from smappy.gui.live_session import fit_settings
    from smappy.plugins import Context
    s = fit_settings("Localize/Track fit network", {
        "source.path": str(movie), **CAMERA, "camera.frame_time_ms": ms,
        "model.path": model0, "model.path_2": model0 if model1 == "-" else model1, "model.device": "cuda",
        "output.path": "", "output.raw_frames": 0, "channels.split": "two channels",
        "channels.layout": "right-left mirrored", "channels.main_channel": "left",
        "excitation.mode": "auto", "beads.source": "none"})
    t = time.time()
    fit = plugins.get("Localize/Track fit network")().run(Context(), s)
    t_fit = time.time() - t
    cl = plugins.get("Analysis/Tracking/Classify tracks")
    res = cl().run(Context(locs=fit.locs), cl.Settings())
    out = {"fit_s": round(t_fit), "localizations": len(fit.locs), "colours": {}}
    for c, per in res.data["counts"].items():
        a = res.data["areas_um2"].get(c) or float("nan")
        out["colours"][int(c)] = {"area_um2": a, **{k: 100 * v / a for k, v in per.items()},
                                  "tracks": int(sum(per.values()))}
    return out


if __name__ == "__main__":
    tag, model0, model1 = sys.argv[1:4]
    for m in sys.argv[4:]:
        movie = Path(m)
        ms = frame_ms(movie)
        r = {"movie": run(movie, model0, model1, ms), "shuffled": run(shuffled(movie), model0, model1, ms),
             "frame_ms": ms, "models": [model0, model1]}
        Path(str(movie) + f".{tag}.models.json").write_text(json.dumps(r, indent=1, default=float))
        for c in sorted(r["movie"]["colours"]):
            mv, sh = r["movie"]["colours"][c], r["shuffled"]["colours"].get(c, {})
            print(f"{tag} {movie.name} colour {c + 1}: " + "  ".join(
                f"{k} {mv.get(k, 0):.1f} ({sh.get(k, 0):.1f})" for k in ("walker", "stuck", "stopped", "diffusing",
                                                                          "unclear", "short")), flush=True)
