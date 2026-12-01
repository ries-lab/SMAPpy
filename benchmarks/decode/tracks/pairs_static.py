"""Close pairs and splits for any model (step 4's question: do extra slots find the second molecule of a close pair?).
merge_eval's scoring, on each model's own extraction (threshold for the matched loss, slot_peak for slots under the
mixture, mixture_peak otherwise), at the threshold where precision on bright molecules (>= 1000 photons) reaches
0.97.  -> <job>/pairs_<set>.json.  The poc's pair_eval.py (gpuvm ~/netfit), kept here for the tracks pilot's
step 6 (docs/decode/tracks-plan.md), with the model's layout handed to the extraction.

    python pair_eval.py TESTSET.npz JOB [JOB ...]
"""
import json
import pathlib
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

from smappy.netfit import extract, metrics, testset
from smappy.netfit.predict import Predictor
from smappy.training.reference import pixel_modulation

PH_MIN, P_AT = 1000.0, 0.97
B = pathlib.Path(sys.argv[1])
batch = None
for job in map(pathlib.Path, sys.argv[2:]):
    p = Predictor(job / __import__("os").environ.get("MODEL", "model_6M.safetensors"), "cuda")
    batch, truth, meta = testset.load(B, p.device, window=2 * p.window + 1); px = np.array(meta["camera"]["pixel_nm"], float)
    with torch.no_grad():
        out = torch.cat([p.model((batch.frames[a:a + 128] - p.scaling.input_offset) / p.scaling.input_scale)
                         for a in range(0, len(batch.frames), 128)])
    n = lambda v: v.detach().cpu().numpy().astype(float)
    how = p.extraction if p.extraction in ("threshold", "slot_peak") else "mixture_peak"
    e = extract.extract(out, p.scaling, 0.05 if how == "threshold" else 0.1, how, p.scale, layout=p.model.layout)
    FF = n(e["frame"]).astype(int); FX = np.c_[n(e["x"]), n(e["y"]), n(e["z_nm"])]; PR = n(e["prob"])
    tf, tx, tph = truth["frame"], truth["xyz"], truth["photons"]; bright = tph >= PH_MIN
    pairs, singles = [], []
    for k in np.unique(tf):
        a = np.flatnonzero(tf == k)
        if len(a) < 2: continue
        allp = tx[a, :2] * px; d2 = cKDTree(allp).query(allp, 2)[0][:, 1]
        singles += list(a[bright[a] & (d2 > 500)])
        br = a[bright[a]]
        if len(br) < 2: continue
        pb = tx[br, :2] * px; dd, jj = cKDTree(pb).query(pb, 2)
        for u in range(len(br)):
            v = jj[u, 1]
            if jj[v, 1] == u and u < v and dd[u, 1] < 300: pairs.append((br[u], br[v], dd[u, 1]))
    pairs = np.array(pairs); singles = np.array(singles, int)
    pa, pb_, psep = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2]
    dz = np.abs(tx[pa, 2] - tx[pb_, 2])

    def score(th):
        keep = PR >= th; ff, fx = FF[keep], FX[keep]
        ti, fi = map(np.asarray, metrics.match(tf, tx, ff, fx, tuple(px)))
        used = np.zeros(len(ff), bool); used[fi] = True
        found = np.zeros(len(tf), bool); found[ti] = True
        tp = int(bright[ti].sum()); fn = int((bright & ~found).sum()); fp = int((~used).sum())
        return {"threshold": float(th), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1)}, ff, fx, ti, fi

    ths = np.round(np.arange(0.1, 1.51, 0.05), 2)
    th = next((t for t in ths if score(t)[0]["precision"] >= P_AT), ths[-1])
    r, ff, fx, ti, fi = score(th)
    trees = {k: cKDTree(fx[ff == k, :2] * px) for k in np.unique(ff)}
    def near(i, rad):
        t = trees.get(tf[i]); return set(t.query_ball_point(tx[i, :2] * px, rad)) if t is not None else set()
    both = np.array([(len(sa := near(u, 100)) > 0) and (len(sb := near(v, 100)) > 0) and len(sa | sb) >= 2 for u, v in zip(pa, pb_)])
    r["pairs_both"] = {}
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        m = (psep >= lo) & (psep < hi)
        r["pairs_both"][f"{lo}-{hi}"] = {"all": float(both[m].mean()), "n": int(m.sum()),
            "by_dz": [float(both[m & (dz >= a) & (dz < c)].mean()) for a, c in ((0, 200), (200, 500), (500, 2000))]}
    r["singles_split"] = float(np.mean([len(near(s, 250)) >= 2 for s in singles]))
    r["singles_seen"] = float(np.mean([len(near(s, 100)) >= 1 for s in singles]))
    fit_of = np.full(len(tf), -1); fit_of[ti] = fi; g = bright & (fit_of >= 0)
    r["pixel_mod"] = pixel_modulation(np.r_[fx[fit_of[g], 0], fx[fit_of[g], 1]])
    r["n_pairs"], r["n_singles"], r["extraction"] = len(pairs), len(singles), how
    json.dump(r, open(job / f"pairs_{B.stem}.json", "w"), indent=1)
    print(job.name, json.dumps(r), flush=True)
