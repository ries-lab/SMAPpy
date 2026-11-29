"""Which in-focus walkers each method calls, by walking speed, and what two
methods call together -- from the ``.score.json`` files `score_baseline.py`
and `dynamic.py` write.

    python benchmarks/kinesin_sim/by_speed.py RECIPE.sim.yaml NAME=SCORE.json ... [--union A+B ...]

A walker's speed is its longest walking run's displacement over its
duration (the truth's own frames, 0.1 s apart); bins in um/s.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import score_baseline as S

BINS = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 10.0)
OWN_FRAME_S = 0.1


def in_focus_speeds(recipe):
    """Per half: {molecule: speed um/s} of the in-focus true walkers."""
    from smappy.io.tiff import open_stack
    truth = open_stack(recipe).truth()
    halves, h = S._half_geometry(recipe)
    out = {}
    for ch, (parity, centre, radius) in enumerate(halves):
        cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]
        inside = (lambda x, y, cm=cm, radius=radius:
                  np.hypot(x / S.PX - cm[0] / cm[2], y / S.PX - cm[1] / cm[2]) <= radius)
        ts = S.truth_spots(truth, ch, parity, inside)
        runs = [w for w in S.walking_runs(ts) if w[2] - w[1] + 1 >= S.MIN_RUN
                and w[3] >= compare.MIN_DISPLACEMENT_NM]
        speeds = {}
        for mol, k0, k1, disp, rows in runs:
            rf = rows[np.abs(ts["z"][rows]) <= S.FOCUS_NM]
            if len(rf) < S.MIN_RUN or np.hypot(np.ptp(ts["x"][rf]), np.ptp(ts["y"][rf])) \
                    < compare.MIN_DISPLACEMENT_NM:
                continue
            v = disp / 1000 / ((k1 - k0) * OWN_FRAME_S)
            speeds[mol] = max(speeds.get(mol, 0.0), v)
        out[ch] = speeds
    return out


def called(score, ch):
    return {int(m) for m, s in score[str(ch)]["walker_stage_by_mol"].items() if s == "called"}


if __name__ == "__main__":
    recipe = sys.argv[1]
    methods, unions = {}, []
    args = sys.argv[2:]
    for a in args:
        if a.startswith("--union="):
            unions.append(a.split("=", 1)[1].split("+"))
        else:
            name, path = a.split("=", 1)
            with open(path) as fh:
                methods[name] = json.load(fh)
    speeds = in_focus_speeds(recipe)
    for ch in (0, 1):
        sp = speeds[ch]
        mols = np.array(list(sp))
        v = np.array([sp[m] for m in mols])
        sets = {n: called(s, ch) for n, s in methods.items()}
        for u in unions:
            sets["+".join(u)] = set().union(*(sets[n] for n in u))
        print(f"== {('GFP', 'far-red')[ch]}: {len(mols)} in-focus walkers; recall by speed (um/s)")
        head = "   " + f"{'method':22s}" + "".join(f"{f'{a:g}-{b:g}':>9s}" for a, b in zip(BINS[:-1], BINS[1:])) + f"{'all':>8s}"
        print(head)
        print("   " + f"{'(walkers)':22s}" + "".join(
            f"{np.sum((v >= a) & (v < b)):9d}" for a, b in zip(BINS[:-1], BINS[1:])) + f"{len(v):8d}")
        for n, got in sets.items():
            hit = np.array([m in got for m in mols])
            cells = "".join(f"{hit[(v >= a) & (v < b)].mean() if np.any((v >= a) & (v < b)) else float('nan'):9.2f}"
                            for a, b in zip(BINS[:-1], BINS[1:]))
            print("   " + f"{n:22s}" + cells + f"{hit.mean():8.2f}")
