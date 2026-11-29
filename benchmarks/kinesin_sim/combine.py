"""The raw fits and the dynamic layer's fits (`dynamic.py`) as one set of
localizations, linked once and scored as the baseline is.

Both are filtered as `compare.FILTER` says; where a raw fit lies within
`SAME_NM` of a dynamic one of the same frame and half, it is the same spot
seen twice and the dynamic one is kept: on its own it is the same, beside a
static spot it is the mover without the static spot's light.  What is left
of the raw fits is what the dynamic layer lost -- slow walkers, long
pauses, the static spots.  The union is linked as `compare.walkers` links
(300 nm), with ``memory`` dark frames bridged.

    python benchmarks/kinesin_sim/combine.py RECIPE.sim.yaml RAW.hdf5 DYN.hdf5 [MEMORY ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import score_baseline as S

SAME_NM = 150.0
COLUMNS = ("x_nm", "y_nm", "frame", "xy_err_nm", "logl_rel", "sigma_nm", "camera_channel",
           "photons")


def _table(path):
    from smappy.io.formats import load
    t = load(path)
    t = t[0] if isinstance(t, tuple) else t
    return {k: np.asarray(t[k]) for k in COLUMNS}


def passing(g):
    f = compare.FILTER
    return (g["xy_err_nm"] <= f["xy_err_nm"]) & (g["logl_rel"] >= f["logl_rel"]) \
        & (g["sigma_nm"] <= f["sigma_nm"])


def merged(raw, dyn):
    """The passing fits of both, a raw one dropped where a dynamic one is
    within `SAME_NM` in its frame and half; ``source`` 0 raw, 1 dynamic."""
    from scipy.spatial import cKDTree
    raw = {k: v[passing(raw)] for k, v in raw.items()}
    dyn = {k: v[passing(dyn)] for k, v in dyn.items()}
    # one coordinate per frame and half, far apart: one tree answers all
    stride = 1e7

    def key(g):
        return np.c_[g["x_nm"] + (g["frame"] * 2 + g["camera_channel"]) * stride, g["y_nm"]]
    d, _ = cKDTree(key(dyn)).query(key(raw), distance_upper_bound=SAME_NM)
    keep = ~np.isfinite(d)
    out = {k: np.concatenate([raw[k][keep], dyn[k]]) for k in COLUMNS}
    out["source"] = np.r_[np.zeros(keep.sum(), int), np.ones(len(dyn["x_nm"]), int)]
    return out


def linked(g, memory):
    """Track ids per row, each half on its own, in its own frames."""
    from smappy.tracking.link import link_tracks
    tid, _ = link_tracks(g["x_nm"], g["y_nm"], g["frame"] // 2, max_jump_nm=300.0,
                         memory=memory, min_length=5,
                         groups=g["camera_channel"] * 2 + g["frame"] % 2)
    return tid


if __name__ == "__main__":
    recipe = Path(sys.argv[1])
    g = merged(_table(sys.argv[2]), _table(sys.argv[3]))
    for memory in [int(a) for a in sys.argv[4:]] or [3]:
        tid = linked(g, memory)
        out = S.score(recipe, g, track_ids=tid)
        tag = f"{recipe.name.split('.')[0]}_combined_m{memory}"
        with open(recipe.parent / f"{tag}.score.json", "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"#### {tag}: {int((g['source'] == 0).sum())} raw fits kept beside "
              f"{int((g['source'] == 1).sum())} dynamic")
        print(S.report(out))
