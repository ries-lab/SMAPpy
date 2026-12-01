"""The tracks pilot's movie test (docs/decode/tracks-plan.md): tracks linked over long movies, by what a
network predicts, against the simulation's track ids.

    PYTHONPATH=src python movie_eval.py JOB [JOB ...]      -> JOB/movie.json

Movies of 64 x 64 pixels and 7 + 63 frames are drawn as the moving test set M7 is (`netfit.motion`, the
job's camera and calibration, a fixed seed), each window's middle frame's targets kept with their molecule
(``Batch.motion["track"]``, unique within a movie), so every frame from the fourth to the 66th has its truth.
The network reads the movies' windows; detections (`extract`, the model's own extraction, at the best-Jaccard
threshold on that model's frames) are matched to the truth per frame (`metrics.match`), and each detection
of frame t is linked to one of frame t - 1 by a one-to-one assignment (Hungarian) within 2.5 pixels:

* **nearest** -- the cost is the distance between the two detections (zero motion);
* **offsets** -- the cost is the distance between the detection of t - 1 and where the one of t says it was
  (its position plus its predicted offset to t - 1), for a model with track outputs;
* **gated** -- as offsets, the distance in units of the predicted offset's sigma, and no link beyond 3 of
  them: a molecule whose partner was not detected at t - 1 is left unlinked rather than given a neighbour.

A link is *right* when both detections are matched to the same molecule.  Link precision: right links over
links between matched detections; link recall: right links over the truth's consecutive pairs (one molecule
lit and detected in both frames).  Both again for *encounters*: pairs whose molecule had another molecule
within 300 nm at t or t - 1.  The *close* rows count only detections within `CLOSE_NM` of their molecule:
at 250 nm, matching in a crowded frame mislabels detections, and a link between two of them reads wrong
whatever the linker did.
"""
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from smappy.netfit import extract, metrics
from smappy.netfit.predict import Predictor
from smappy.netfit.render import SplineRenderer
from smappy.netfit.simulate import draw_batch

MOVIES, WINDOWS, SIZE, GATE_PX, ENCOUNTER_NM, CLOSE_NM = 16, 64, 64, 2.5, 300.0, 60.0


def draw(p, ts):
    """The movies, from the job's own calibration, camera and ranges, with M7's motion and density."""
    from smappy.netfit.train import _calibration
    sim = replace(ts.simulation, frame_px=SIZE, movie_windows=WINDOWS, density_per_40px=35.0,
                  motion=ts.simulation.motion if ts.simulation.motion is not None else {}, pairs=None)
    _, drawn = _calibration(ts.calibration, bool(ts.camera.em_gain))
    r = SplineRenderer(drawn, p.device)
    g = torch.Generator(p.device).manual_seed(777)
    torch.manual_seed(777)
    return [draw_batch(r, sim, ts.camera, WINDOWS, g) for _ in range(MOVIES)]


def link(pos_t, guess_t, pos_p, sig=None, gate=None):
    """One-to-one links (i at t, j at t - 1) minimising the distance from guess_t[i] to pos_p[j], within GATE_PX;
    with ``sig`` (n, 2) pixels, the distance in sigmas, within 3."""
    if not len(pos_t) or not len(pos_p):
        return []
    if sig is None:
        d = np.hypot(guess_t[:, None, 0] - pos_p[None, :, 0], guess_t[:, None, 1] - pos_p[None, :, 1])
        c = np.where(d <= (gate or GATE_PX), d, 1e6)
    else:
        s = np.maximum(sig, 0.05)
        d = np.hypot((guess_t[:, None, 0] - pos_p[None, :, 0]) / s[:, None, 0],
                     (guess_t[:, None, 1] - pos_p[None, :, 1]) / s[:, None, 1])
        c = np.where(d <= 3.0, d, 1e6)
    i, j = linear_sum_assignment(c)
    return [(a, b) for a, b in zip(i, j) if c[a, b] < 1e6]


def run(job):
    from smappy.netfit.train import settings_from_dict
    p = Predictor(pathlib.Path(job) / "model_6M.safetensors", "cuda")
    ts = settings_from_dict(p.metadata["settings"])
    two_d = "gauss" in str(ts.calibration)
    lay = p.model.layout
    px = np.array(ts.camera.pixel_nm, float)
    movies = draw(p, ts)
    per = []                         # per frame: detections (pos, off_prev, prob), truth (pos, id)
    for b in movies:
        with torch.no_grad():
            x = (b.movie - p.scaling.input_offset) / p.scaling.input_scale
            out = p.model(x, WINDOWS)                                             # (WINDOWS, C, h, w)
        e = extract.extract(out, p.scaling, 0.1, p.extraction, p.scale, layout=lay)
        n = lambda v: v.detach().cpu().numpy().astype(float)
        f = n(e["frame"]).astype(int)
        pos = np.c_[n(e["x"]), n(e["y"]), n(e["z_nm"])]
        prob = n(e["prob"])
        off = np.zeros((len(f), 2)); sig = np.ones((len(f), 2))
        if lay.track_off:
            slot = e.get("slot", torch.zeros_like(e["frame"]))
            ch = lay.trk + slot[:, None] * 4 + torch.arange(2, device=slot.device)[None]
            off = n(out[e["frame"][:, None], ch, e["row"][:, None], e["column"][:, None]])
            sig = n(out[e["frame"][:, None], ch + 4 * lay.slots, e["row"][:, None], e["column"][:, None]])
        mask = n(b.mask).astype(bool)
        tpos, tid = n(b.xyz), n(b.motion["track"]).astype(int)
        for w in range(WINDOWS):
            k = f == w
            per.append({"pos": pos[k], "off": off[k], "sig": sig[k], "prob": prob[k], "tpos": tpos[w][mask[w]], "tid": tid[w][mask[w]],
                        "movie": len(per) // WINDOWS})
    # the threshold: best Jaccard over all frames
    def jac(th):
        tp = fp = fn = 0
        for fr in per:
            k = fr["prob"] >= th
            ti, fi = metrics.match(np.zeros(len(fr["tpos"])), fr["tpos"], np.zeros(int(k.sum())), fr["pos"][k], tuple(px))
            tp += len(ti); fp += int(k.sum()) - len(ti); fn += len(fr["tpos"]) - len(ti)
        return tp / max(tp + fp + fn, 1)
    ths = np.round(np.arange(0.2, 1.01, 0.1), 2)
    th = max(ths, key=jac)
    best = jac(th)
    # match, then link
    for fr in per:
        k = fr["prob"] >= th
        fr["pos"], fr["off"], fr["sig"] = fr["pos"][k], fr["off"][k], fr["sig"][k]
        ti, fi = metrics.match(np.zeros(len(fr["tpos"])), fr["tpos"], np.zeros(len(fr["pos"])), fr["pos"], tuple(px))
        fr["id"] = np.full(len(fr["pos"]), -1); fr["id"][np.asarray(fi, int)] = fr["tid"][np.asarray(ti, int)]
        ti_, fi_ = np.asarray(ti, int), np.asarray(fi, int)
        dm = np.hypot((fr["tpos"][ti_, 0] - fr["pos"][fi_, 0]) * px[0], (fr["tpos"][ti_, 1] - fr["pos"][fi_, 1]) * px[1])
        fr["close"] = np.zeros(len(fr["pos"]), bool); fr["close"][fi_[dm < CLOSE_NM]] = True
        d = np.hypot((fr["tpos"][:, None, 0] - fr["tpos"][None, :, 0]) * px[0],
                     (fr["tpos"][:, None, 1] - fr["tpos"][None, :, 1]) * px[1])
        np.fill_diagonal(d, 1e9)
        fr["crowded"] = set(fr["tid"][d.min(1) < ENCOUNTER_NM]) if len(d) > 1 else set()
    res = {"model": str(job), "two_d": two_d, "threshold": float(th), "jaccard": best}
    # nearest at tighter gates too: the precision a fixed gate buys at the recall the sigma gate has
    modes = ["nearest", "nearest@0.5", "nearest@0.75", "nearest@1"] + (["offsets", "gated"] if lay.track_off else [])
    for mode in modes:
        right = made = truth_pairs = 0
        right_e = made_e = truth_e = 0
        right_c = made_c = right_ce = made_ce = 0
        for t in range(1, len(per)):
            a, b0 = per[t], per[t - 1]
            if a["movie"] != b0["movie"]:
                continue
            guess = a["pos"][:, :2] + (a["off"] if mode in ("offsets", "gated") else 0)
            gate = float(mode.split("@")[1]) if "@" in mode else None
            links = link(a["pos"][:, :2], guess, b0["pos"][:, :2], a["sig"] if mode == "gated" else None, gate)
            enc = a["crowded"] | b0["crowded"]
            ids_both = set(a["id"][a["id"] >= 0]) & set(b0["id"][b0["id"] >= 0])
            truth_pairs += len(ids_both); truth_e += len(ids_both & enc)
            for i, j in links:
                if a["id"][i] < 0 or b0["id"][j] < 0:
                    continue
                ok = a["id"][i] == b0["id"][j]
                made += 1; right += ok
                if a["id"][i] in enc or b0["id"][j] in enc:
                    made_e += 1; right_e += ok
                if a["close"][i] and b0["close"][j]:
                    made_c += 1; right_c += ok
                    if a["id"][i] in enc or b0["id"][j] in enc:
                        made_ce += 1; right_ce += ok
        res[mode] = {"link_precision": right / max(made, 1), "link_recall": right / max(truth_pairs, 1),
                     "encounter_precision": right_e / max(made_e, 1), "encounter_recall": right_e / max(truth_e, 1),
                     "links": made, "truth_pairs": truth_pairs, "encounter_pairs": truth_e,
                     "close_precision": right_c / max(made_c, 1), "close_encounter_precision": right_ce / max(made_ce, 1),
                     "close_links": made_c, "close_encounter_links": made_ce}
    return res


if __name__ == "__main__":
    for job in sys.argv[1:]:
        r = run(job)
        (pathlib.Path(job) / "movie.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r))
