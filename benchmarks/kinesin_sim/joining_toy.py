"""Planted encounters for the tracklet joiner (`joining.py`), without the simulator:
walkers at 50 nm (or 20 nm) per frame, sigma 60 nm, 15 % of the localizations missing,
40 frames, 40 copies of each scene -- two walkers crossing at 90 degrees, a walker past a
stuck molecule at 150 and 30 nm, a slow walker past one, one walker overtaking another on
its line.  Prints per arm the tracks per molecule (frag) and the changes of molecule along
the tracks (switches).

    python benchmarks/kinesin_sim/joining_toy.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joining as J

CASES = {"cross 90deg": [(50, 0, -1000, 0), (0, 50, 0, -1000)],
         "walker past stuck 150nm": [(50, 0, -1000, 0), (0, 0, 0, 150)],
         "walker over stuck 30nm": [(50, 0, -1000, 0), (0, 0, 0, 30)],
         "slow 20nm/fr past stuck 150": [(20, 0, -400, 0), (0, 0, 0, 150)],
         "overtake same line": [(50, 0, -1000, 0), (25, 0, -500, 0)]}


def make(mols, reps=40, sigma=60.0, drop=0.15, n=40, seed=0):
    """x, y, frame, molecule of ``reps`` copies of the scene, 6 um apart."""
    rng = np.random.default_rng(seed)
    X, Y, F, T = [], [], [], []
    for rep in range(reps):
        for k, (vx, vy, x0, y0) in enumerate(mols):
            for t in range(n):
                if rng.random() < drop:
                    continue
                X.append(rep * 6000 + x0 + vx * t + rng.normal(0, sigma))
                Y.append(y0 + vy * t + rng.normal(0, sigma))
                F.append(t)
                T.append(rep * 10 + k)
    return np.array(X), np.array(Y), np.array(F, np.int64), np.array(T)


def score(tid, F, T):
    frag = [len(np.unique(tid[(T == k) & (tid >= 0)])) for k in np.unique(T)]
    switches, n = 0, 0
    for j in np.unique(tid[tid >= 0]):
        m = tid == j
        switches += int((np.diff(T[m][np.argsort(F[m])]) != 0).sum())
        n += 1
    return f"frag {np.mean(frag):.2f} switches {switches:4d} tracks {n}"


if __name__ == "__main__":
    for name, mols in CASES.items():
        X, Y, F, T = make(mols)
        print(name)
        for arm, fn in J.ARMS.items():
            print(f"   {arm:9s}", score(fn(X, Y, F), F, T))
