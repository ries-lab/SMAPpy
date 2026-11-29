"""The motion filter's background and noise steps, varied: what the dynamic
layer's fits taught (a running median over +-10 own frames erases slow
walkers, +-40 keeps them) and whether dividing by each pixel's measured noise
suppresses walkers where traffic is heavy.

    python benchmarks/kinesin_motion/variants.py RECIPE.sim.yaml [VARIANT ...]

Variants: ``now`` (+-10 frames, every 2nd; each pixel over its measured
noise), ``n40`` (+-40, every 4th; measured noise), ``n40_none`` (+-40, no
per-pixel division: one z-score over the movie), ``n40_shot`` (+-40, each
pixel over the shot noise its static level predicts, sqrt(median + read
noise^2), which motion cannot raise).  Recall per speed bin from the
scorer's walkers.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import movies
import run
import score

from smappy import motion_filter as mf

READ_NOISE_E = 5.6 * 0.24
VARIANTS = {"now": (10, 2, "measured"), "n40": (40, 4, "measured"),
            "n40_none": (40, 4, "none"), "n40_shot": (40, 4, "shot")}
SPEED_EDGES = (0, 300, 450, 600, 800, 5000)


def prepared(stack, half, step, noise):
    s = mf.remove_background(stack, static_half_frames=half, static_step=step)
    if noise == "measured":
        s /= mf.noise_map(s)
    elif noise == "shot":
        static = mf._running_median(stack, half, step)
        s /= np.sqrt(np.maximum(static, 0) + READ_NOISE_E ** 2)
    return s


def motion(half_data, variant):
    half, step, noise = VARIANTS[variant]
    own_s = float(np.median(np.diff(half_data["frames"]))) * 0.05
    speeds = np.array(run.SPEEDS_UM_S) * 1000 / score.PX * own_s
    s = prepared(half_data["stack"], half, step, noise)
    return mf.motion_score(s, mf.velocity_bank(speeds, 16, zero=True), mf.window_parts())


def detect(half_data, variant, thr=5.0, result=None):
    result = motion(half_data, variant) if result is None else result
    peaks = mf.find_peaks(result, thr)
    path = mf.link_paths(peaks, min_length=5)
    walk = mf.walking_paths(peaks, path)
    w = walk["walking"]
    pv = {i: (vx, vy) for i, vx, vy in zip(walk["id"], walk["vx"], walk["vy"])}
    v = np.array([pv[p] for p in path[w]], float).reshape(-1, 2) * score.PX
    return dict(frame=half_data["frames"][peaks["t"][w]],
                x_nm=(peaks["x"][w] + half_data["origin"][0]) * score.PX,
                y_nm=(peaks["y"][w] + half_data["origin"][1]) * score.PX,
                path=path[w], vx_nm=v[:, 0], vy_nm=v[:, 1], score=peaks["score"][w])


if __name__ == "__main__":
    from smappy.io.tiff import open_stack
    recipe = Path(sys.argv[1])
    halves = movies.frames_of(recipe)
    truth = open_stack(recipe).truth()
    if "--sweep" in sys.argv:
        # recall against false paths, each variant over its own thresholds
        for variant in [a for a in sys.argv[2:] if a != "--sweep"] or list(VARIANTS):
            res_by = {c: motion(halves[c], variant) for c in (1, 2)}
            print(f"#### {recipe.name.split('.')[0]} {variant}: threshold, recall in focus GFP|far-red,"
                  " false paths/100um2/min GFP|far-red", flush=True)
            for thr in (4, 5, 6, 7, 8, 10, 12, 15):
                det = {c: detect(halves[c], variant, thr, res_by[c]) for c in (1, 2)}
                res = score.score(recipe, det, truth)
                print(f"   {thr:4g}  {res[1]['recall_in_focus']:.2f} | {res[2]['recall_in_focus']:.2f}"
                      f"   {res[1]['false_paths_per_100um2_min']:6.1f} | "
                      f"{res[2]['false_paths_per_100um2_min']:6.1f}", flush=True)
        sys.exit()
    for variant in sys.argv[2:] or list(VARIANTS):
        t = time.time()
        det = {c: detect(halves[c], variant) for c in (1, 2)}
        res = score.score(recipe, det, truth)
        print(f"#### {recipe.name.split('.')[0]} {variant} ({time.time() - t:.0f} s)")
        for c, r in res.items():
            w = [x for x in r["walkers"].values() if x["in_focus"]]
            bins = score.binned([x["speed_nm_s"] for x in w], [x["stage"] == "called" for x in w],
                                SPEED_EDGES)
            by = "  ".join(f"{int(lo)}-{int(hi)}: {rc:.2f} ({n})" for (_, rc, n), lo, hi
                           in zip(bins, SPEED_EDGES[:-1], SPEED_EDGES[1:]))
            print(f"   {('GFP', 'far-red')[c - 1]:8s} recall in focus {r['recall_in_focus']:.2f}"
                  f"  precision {r['precision']:.2f}  false/100um2/min {r['false_paths_per_100um2_min']:.1f}"
                  f"  {r['detected_kind']}")
            print(f"            by speed nm/s: {by}")
