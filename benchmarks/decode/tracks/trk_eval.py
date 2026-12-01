"""The tracks pilot's scorer (docs/decode/tracks-plan.md): a model on a moving test set (M7, X7), by what the
standard score cannot say.

    PYTHONPATH=src python trk_eval.py TESTSET.npz JOB [JOB ...]       -> JOB/trk2_<set>.json

At the threshold of the best Jaccard index on bright molecules (>= 1000 photons) -- the poc-plan's rule,
precision 0.97, is out of reach on moving molecules for a model trained without them -- over the middle frame's targets matched one to one (`metrics.match`, 250 nm / 500 nm):

* **by state** -- recall and lateral RMSE of the still blinkers (on in the window for <= 3 frames: PAINT-like),
  the still tracked, the walking and the diffusing (``state`` at the middle frame; a blinker is a molecule not
  alive at both neighbouring frames);
* **close pairs with motion** -- two targets of one sample < 300 nm apart at the middle frame, at least one
  moving: both found, each within 100 nm of its own detection, in bins 0-100, 100-200, 200-300 nm;
* **association to the frame before** -- each matched target alive at t - 1: its detection's guess of where
  it was (its position plus the predicted offset, or its position where the model predicts none) against the
  true t - 1 positions of every target of its sample alive there; correct when the nearest is its own.  The
  oracle localizations at t - 1 isolate association from detection there; the candidates are the targets lit
  at t (molecules dark at t are not in the set).  Reported for all, for moving ones and for those in a close
  pair with motion, and the offsets' RMSE where the model predicts them.
"""
import json
import pathlib
import sys

import numpy as np
import torch

from smappy.netfit import extract, metrics, testset
from smappy.netfit.predict import Predictor

PH_MIN, P_AT = 1000.0, 0.97


def run(test, job, model="model_6M.safetensors", device="cuda"):
    p = Predictor(pathlib.Path(job) / model, device)
    lay = p.model.layout
    batch, truth, meta = testset.load(test, p.device, window=2 * p.window + 1)
    px = np.array(meta["camera"]["pixel_nm"], float)
    with torch.no_grad():
        out = torch.cat([p.model((batch.frames[a:a + 64] - p.scaling.input_offset) / p.scaling.input_scale)
                         for a in range(0, len(batch.frames), 64)])
    e = extract.extract(out, p.scaling, 0.1, p.extraction, p.scale, layout=lay)
    n = lambda v: v.detach().cpu().numpy().astype(float)
    FF = n(e["frame"]).astype(int); FX = np.c_[n(e["x"]), n(e["y"]), n(e["z_nm"])]; PR = n(e["prob"])
    OFF = None
    slot = e.get("slot", torch.zeros_like(e["frame"]))

    def per_slot(start, c):          # each detection's c track channels of its own slot (slot-major blocks)
        ch = start + slot[:, None] * c + torch.arange(c, device=slot.device)[None]
        return out[e["frame"][:, None], ch, e["row"][:, None], e["column"][:, None]]
    if lay.track_off:
        OFF = n(per_slot(lay.trk, 4))                                                  # (m, 4): to t-1, t+1
    STATE = n(torch.softmax(per_slot(lay.trk_state, lay.track_state), 1)) if lay.track_state else None
    m = batch.motion
    mask = n(batch.mask).astype(bool)
    T = m["xy"].shape[2]; mid = T // 2
    xy = n(m["xy"])[mask]; alive = n(m["alive"])[mask].astype(bool); state = n(m["state"])[mask].astype(int)
    tf, tx, tph = truth["frame"], truth["xyz"], truth["photons"]
    bright = tph >= PH_MIN
    blinker = ~(alive[:, mid - 1] & alive[:, mid + 1]) & (state[:, mid] == 0)
    group = np.where(state[:, mid] == 1, "walking", np.where(state[:, mid] == 2, "diffusing",
                     np.where(blinker, "still_blink", "still_tracked")))

    def at(th):
        keep = PR >= th
        ti, fi = map(np.asarray, metrics.match(tf, tx, FF[keep], FX[keep], tuple(px)))
        fi = np.flatnonzero(keep)[fi]
        used = np.zeros(len(FF), bool); used[fi] = True
        tp = int(bright[ti].sum()); fp = int((keep & ~used).sum()); fn = int(bright.sum()) - tp
        return ti, fi, tp / max(tp + fp, 1), tp / max(tp + fp + fn, 1)

    ths = np.round(np.arange(0.1, 1.21, 0.05), 2)
    th = max(ths, key=lambda t: at(t)[3])
    ti, fi, prec, jac = at(th)
    found = np.full(len(tf), -1); found[ti] = fi
    res = {"model": str(job), "test_set": str(test), "threshold": float(th), "precision_bright": prec, "jaccard_bright": jac,
           "recall_bright": float((found[bright] >= 0).mean())}
    err = lambda a: np.hypot((tx[a, 0] - FX[found[a], 0]) * px[0], (tx[a, 1] - FX[found[a], 1]) * px[1])
    for g in ("still_blink", "still_tracked", "walking", "diffusing"):
        a = np.flatnonzero((group == g) & bright)
        hit = a[found[a] >= 0]
        res[f"recall_{g}"] = float(len(hit) / max(len(a), 1))
        res[f"rmse_lat_{g}"] = float(np.sqrt(np.mean(err(hit) ** 2))) if len(hit) else None
        res[f"n_{g}"] = len(a)
    # close pairs with motion
    pairs = []
    for k in np.unique(tf):
        a = np.flatnonzero(tf == k)
        if len(a) < 2:
            continue
        d = np.hypot((tx[a, None, 0] - tx[None, a, 0]) * px[0], (tx[a, None, 1] - tx[None, a, 1]) * px[1])
        u, v = np.nonzero(np.triu(d < 300, 1))
        for i, j in zip(a[u], a[v]):
            if (state[i, mid] > 0 or state[j, mid] > 0) and bright[i] and bright[j]:
                pairs.append((i, j, d[np.flatnonzero(a == i)[0], np.flatnonzero(a == j)[0]]))
    pairs = np.array(pairs) if pairs else np.zeros((0, 3))
    in_pair = np.zeros(len(tf), bool)
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        sel = pairs[(pairs[:, 2] >= lo) & (pairs[:, 2] < hi)] if len(pairs) else pairs
        both = 0
        for i, j, _ in sel:
            i, j = int(i), int(j)
            if found[i] >= 0 and found[j] >= 0 and err(np.array([i]))[0] < 100 and err(np.array([j]))[0] < 100:
                both += 1
        res[f"pairs_both_{lo}_{hi}"] = both / max(len(sel), 1)
        res[f"pairs_n_{lo}_{hi}"] = len(sel)
    for i, j, _ in pairs:
        in_pair[int(i)] = in_pair[int(j)] = True
    # association to t - 1
    prev = xy[:, mid - 1]; ok_prev = alive[:, mid - 1]
    hit = np.flatnonzero((found >= 0) & ok_prev)
    guess = FX[found[hit], :2].copy()
    if OFF is not None:
        guess += OFF[found[hit], 0:2]
    correct = np.zeros(len(hit), bool)
    for q, i in enumerate(hit):
        c = np.flatnonzero((tf == tf[i]) & ok_prev)
        d = np.hypot((prev[c, 0] - guess[q, 0]) * px[0], (prev[c, 1] - guess[q, 1]) * px[1])
        correct[q] = c[np.argmin(d)] == i
    moving = state[hit, mid] > 0
    res["assoc_all"] = float(correct.mean())
    res["assoc_moving"] = float(correct[moving].mean()) if moving.any() else None
    res["assoc_pairs"] = float(correct[in_pair[hit]].mean()) if in_pair[hit].any() else None
    res["assoc_pairs_n"] = int(in_pair[hit].sum())
    if OFF is not None:
        d_true = (prev[hit] - xy[hit, mid])
        d_err = (OFF[found[hit], 0:2] - d_true) * px
        res["offset_rmse_nm_moving"] = float(np.sqrt(np.mean((d_err[moving] ** 2).sum(1))))
        res["offset_rmse_nm_still"] = float(np.sqrt(np.mean((d_err[~moving] ** 2).sum(1))))
    if STATE is not None:
        pred = STATE[found[ti]].argmax(1)
        tru = state[ti, mid]
        res["state_accuracy"] = float((pred == tru).mean())
        res["state_confusion"] = [[int(((tru == a) & (pred == b)).sum()) for b in range(3)] for a in range(3)]
    return res


if __name__ == "__main__":
    test = pathlib.Path(sys.argv[1])
    for job in sys.argv[2:]:
        r = run(test, job)
        (pathlib.Path(job) / f"trk2_{test.stem}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                          if not isinstance(v, list)}))
