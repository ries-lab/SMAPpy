"""Run the motion filter on simulated kinesin movies and score it as the
fit -> link baseline is scored (`score.py`).

    python benchmarks/kinesin_motion/run.py [CONDITION ...]

The scores go to ``$KINESIN_MOTION_OUT/results.json`` (with every true
walker's fate) and, without the walkers, to ``results.json`` here.

base1 and base2 are the baseline session's recipes (copied into
``$KINESIN_MOTION_OUT/score``); the others are simulated here.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import movies  # noqa: E402
import score  # noqa: E402
from smappy import motion_filter as mf  # noqa: E402

SPEEDS_UM_S = (0.2, 0.4, 0.6, 0.8, 1.0)
THRESHOLDS = (5, 6, 8)
PX = score.PX

CONDITIONS = {
    # name: (recipe or simulation changes, shuffle)
    "base1": ("score/base1.sim.yaml", False),
    "base2": ("score/base2.sim.yaml", False),
    "base1_shuffled": ("score/base1.sim.yaml", True),
    "no_walkers": ({"components.0.enabled": False}, False),
    "no_haze": ({"components.3.enabled": False}, False),
    "sparse": ({"components.0.structure.density_um2": 0.25}, False),
    "dense": ({"components.0.structure.density_um2": 1.0}, False),
    "very_dense": ({"components.0.structure.density_um2": 2.0}, False),
}


def recipe_of(name):
    what = CONDITIONS[name][0]
    if isinstance(what, str):
        return movies.OUT / what
    return movies.simulate(name, 1, **what)


def detect(half, frame_s, shuffle=False, thresholds=THRESHOLDS, parts=mf.window_parts(),
           min_length=5):
    """The filter on one half; per threshold the walking paths' points in
    movie frames and chip nm, with the path's fitted velocity (nm per own
    frame)."""
    stack = mf.shuffle_frames(half["stack"]) if shuffle else half["stack"]
    own_s = float(np.median(np.diff(half["frames"]))) * frame_s
    speeds = np.array(SPEEDS_UM_S) * 1000 / PX * own_s
    t = time.time()
    s = mf.remove_background(stack)
    s /= mf.noise_map(s)
    result = mf.motion_score(s, mf.velocity_bank(speeds, 16, zero=True), parts)
    took = time.time() - t
    out = {}
    for thr in thresholds:
        peaks = mf.find_peaks(result, thr)
        path = mf.link_paths(peaks, min_length=min_length)
        walk = mf.walking_paths(peaks, path)
        w = walk["walking"]
        pv = {i: (vx, vy) for i, vx, vy in zip(walk["id"], walk["vx"], walk["vy"])}
        v = np.array([pv[p] for p in path[w]], float).reshape(-1, 2) * PX
        out[thr] = dict(frame=half["frames"][peaks["t"][w]],
                        x_nm=(peaks["x"][w] + half["origin"][0]) * PX,
                        y_nm=(peaks["y"][w] + half["origin"][1]) * PX,
                        path=path[w], vx_nm=v[:, 0], vy_nm=v[:, 1], score=peaks["score"][w])
    return out, result, took


def main(names):
    from smappy.io.tiff import open_stack
    path = movies.OUT / "results.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        recipe = recipe_of(name)
        shuffle = CONDITIONS[name][1]
        halves = movies.frames_of(recipe)
        truth = open_stack(recipe).truth()
        frame_s = 0.05
        dets, took = {}, {}
        for colour in (1, 2):
            dets[colour], result, took[colour] = detect(halves[colour], frame_s, shuffle)
            if name == "base1":
                np.savez(movies.OUT / f"{name}_c{colour}_score.npz", score=result.score,
                         index=result.index, velocities=result.velocities)
        allres[name] = {"filter_s": took}
        for thr in THRESHOLDS:
            res = score.score(recipe, {c: dets[c][thr] for c in (1, 2)}, truth)
            allres[name][str(thr)] = {str(c): r for c, r in res.items()}
            if name == "base1":
                for c in (1, 2):
                    np.savez(movies.OUT / f"{name}_c{c}_t{thr}_det.npz", **dets[c][thr])
            for c in (1, 2):
                r = res[c]
                print(f"{name} t{thr} c{c}: walkers {r['true_walkers']} (in focus {r['in_focus_walkers']})"
                      f" recall {r['recall']:.2f} in focus {r['recall_in_focus']:.2f}"
                      f" located {r['located_in_focus']:.2f}; paths {r['detected']} {r['detected_kind']}"
                      f" precision {r['precision']:.2f} false/100um2/min {r['false_paths_per_100um2_min']:.2f}"
                      f" speed ratio {r['speed_ratio_median']}", flush=True)
        path.write_text(json.dumps(allres, indent=1, default=float))
        summary = {n: {t: ({c: {k: v for k, v in r.items() if k != "walkers"} for c, r in d.items()}
                           if t[0].isdigit() else d) for t, d in res_n.items()}
                   for n, res_n in allres.items()}
        (HERE / "results.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONDITIONS))
