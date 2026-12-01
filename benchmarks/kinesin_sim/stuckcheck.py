"""Why is a stuck molecule spread over ~6 tracks (docs/tracking-network-plan.md, section 5)?  netfit's localizations
of a simulation, linked as the workflow links them (`linkcheck.link`, two layers, still memory 10, cut), matched to
the truth (`diffcheck.matched_molecules`); for every true stuck molecule with at least `diffcheck.MIN_FITS` matched
localizations, its localizations in time order, and each place where the track changes from one to the next sorted
by what is there:

* ``same frame`` -- two localizations of the molecule in one frame (a double fit; one of them must be another track);
* ``unlinked`` -- one side is in no track (a singleton);
* ``layer`` -- one side is in the still layer, the other in the moving one (``p_still`` across the 0.4);
* ``gap > memory`` -- the molecule was not found for more than the layer's memory (10 own frames still, 1 moving);
* ``taken`` -- the next localization's track is mainly another molecule's (a mislink took it);
* ``refused`` -- the rest: same layer, within the memory, and still not linked (the linker's distance, or the cut).

Also the share of the stuck molecules' localizations in the moving layer.

    KINESIN_MODEL=KC0_s0 python benchmarks/kinesin_sim/stuckcheck.py x1 ...
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import density_compare as DC
import diffcheck as DF
import linkcheck as LC

STUCK = 1          # score_baseline.STATES: walking, stuck, diffusing


def _distance(c, a, b, gap):
    """The linker's distance from ``a`` to ``b`` in sigmas (`offsets.link_by_offsets`)."""
    from smappy.tracking.offsets import GAP_GROWTH, SIGMA_FLOOR
    g = gap ** GAP_GROWTH
    return float(np.hypot((c["x"][b] + gap * c["dx"][b] - c["x"][a]) / (max(c["sx"][b], SIGMA_FLOOR) * g),
                          (c["y"][b] + gap * c["dy"][b] - c["y"][a]) / (max(c["sy"][b], SIGMA_FLOOR) * g)))


def reasons(tid, layer, k, mol, state, cue):
    main = {}
    for t in np.unique(tid[(tid >= 0) & (mol >= 0)]):
        m, c = np.unique(mol[(tid == t) & (mol >= 0)], return_counts=True)
        main[int(t)] = int(m[np.argmax(c)])
    out, pieces, moving, n_loc, d = Counter(), [], 0, 0, []
    for m in np.unique(mol[(mol >= 0) & (state == STUCK)]):
        r = np.flatnonzero((mol == m) & (state == STUCK))
        if len(r) < DF.MIN_FITS:
            continue
        r = r[np.argsort(k[r], kind="stable")]
        kk, nk = np.unique(k[r], return_counts=True)
        double = set(kk[nk > 1].tolist())
        n_loc += len(r)
        moving += int((layer[r] == 0).sum())
        pieces.append(len(np.unique(tid[r][tid[r] >= 0])))
        for a, b in zip(r[:-1], r[1:], strict=True):
            if tid[a] == tid[b] and tid[a] >= 0:
                continue
            if k[a] == k[b]:
                out["same frame"] += 1
            elif tid[a] < 0 or tid[b] < 0:
                out["unlinked"] += 1
            elif layer[a] != layer[b]:
                out["layer"] += 1
            elif k[b] - k[a] - 1 > (10 if layer[a] == 1 else 1):
                out["gap > memory"] += 1
            elif main.get(int(tid[b]), m) != m:
                out["taken"] += 1
            elif k[a] in double or k[b] in double:
                out["refused, two at once"] += 1        # two localizations of the molecule run side by side
            else:
                out["refused"] += 1
                d.append(_distance(cue, a, b, k[b] - k[a]))
    d = np.asarray(d)
    return {"changes": dict(out), "refused_sigmas_median": float(np.median(d)) if len(d) else None,
            "refused_beyond_gate": float((d > 3).mean()) if len(d) else None, "molecules": len(pieces), "tracks_median": float(np.median(pieces)),
            "moving_layer_share": moving / max(n_loc, 1)}


if __name__ == "__main__":
    from smappy.io.formats import load
    res = {}
    for name in sys.argv[1:]:
        t = load(str(DC.OUT / f"{name}.netfit_{LC.MODEL}.hdf5")); locs = t[0] if isinstance(t, tuple) else t
        res[name] = {}
        for cut in [g for g in os.environ.get("STUCK_VARIANTS", "3,5").split(",")]:
          tid, layer = LC.link(locs, "layers, still memory 10" + ("" if cut == "3" else f", gate {cut}"))
          for ch in (0, 1):
            rows, mol, state = DF.matched_molecules(locs, DC.recipe_of(name), ch)
            k = np.asarray(locs["own_index"])[rows].astype(int)
            cue = {"x": np.asarray(locs["x_nm"])[rows] / DF.PX, "y": np.asarray(locs["y_nm"])[rows] / DF.PX}
            cue.update({a: np.asarray(locs[f"off_{a}_px"])[rows] for a in ("dx", "dy", "sx", "sy")})
            r = reasons(tid[rows], layer[rows], k, mol, state, cue)
            res[name][f"{ch}{'' if cut == '3' else ' gate ' + cut}"] = r
            tot = max(sum(r["changes"].values()), 1)
            print(f"{name} half {ch}{'' if cut == '3' else ' gate ' + cut}: refused at {r['refused_sigmas_median']:.1f} sigmas "
                  f"median, {r['refused_beyond_gate']:.2f} beyond 3;", flush=True)
            print(f"{name} half {ch}: {r['molecules']} stuck molecules, median {r['tracks_median']:.0f} tracks, "
                  f"{r['moving_layer_share']:.2f} of their localizations in the moving layer; track changes:",
                  "  ".join(f"{c} {v / tot:.2f}" for c, v in sorted(r["changes"].items(), key=lambda kv: -kv[1])),
                  f"(n {tot})", flush=True)
    with open(DC.OUT / f"stuckcheck.{LC.MODEL}.json", "w") as fh:
        json.dump(res, fh, indent=1)
