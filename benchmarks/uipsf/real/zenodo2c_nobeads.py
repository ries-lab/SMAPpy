"""Spline 3D 2C without beads on uiPSF's Zenodo two-colour movie, `2ch_smlm_nup96_WGA` (Nup96 and WGA in U2OS, the
chip split in two and mirrored, M2, 2019-09-10): a movie that has no beads of its own (docs/insitu-fitting-plan.md,
Open), so the case the workflow is for.

*PSF model* in situ, no calibration: the optics from a microscope entry, the map between the halves and the focus from
the movie, as `npc4c_product.py` does on the four-colour one.  ``--main`` and ``--astigmatism`` are what should not
matter: which half is the main one, and how well the astigmatism typed is known.

    PYTHONPATH=src python benchmarks/uipsf/real/zenodo2c_nobeads.py MOVIE OUT [--main lower] [--astigmatism -54]
    PYTHONPATH=src python benchmarks/uipsf/real/zenodo2c_nobeads.py compare OUT
    PYTHONPATH=src python benchmarks/uipsf/real/zenodo2c_nobeads.py rings MOVIE OUT [RUN ...]

``compare`` sets the runs against each other on the molecules both found: the slope and offset of z, its scatter,
and which fits the molecules better. ``rings`` fits the whole movie with each run's PSF, at the depth it learnt, and
measures the distance of Nup96's two rings (`npc4c_rings.py`; the share `NUP96` of the light, AF647's) in thirds of
the height; ``reproduced_nm`` is how far that fit's z is from the run's own, and must be about 0. A JSON line per
run and per pair in ``results/zenodo2c_nobeads.jsonl``.
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
PIXEL_NM = np.array([116.0, 127.0])
NUP96 = (0.13, 0.24)            # AF647's share of light in the upper half
RESULTS = Path(__file__).resolve().parents[1] / "results" / "zenodo2c_nobeads.jsonl"


def note(row):
    print(json.dumps(row), flush=True)
    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def settings(movie, main, out, model, start=0, stop=None):
    from smappy.plugins.fit import (
        CameraSettings,
        ChannelsSettings,
        DualSplineFitSettings,
        OutputSettings,
        SourceSettings,
    )
    return DualSplineFitSettings(
        source=SourceSettings(path=movie, start=start, stop=stop),
        camera=CameraSettings(microscope="M2 2019", pixelsize_um=0.116, pixelsize_y_um=0.127),
        channels=ChannelsSettings(layout="up-down mirrored", main_channel=main), model=model,
        output=OutputSettings(path=str(out)))


def run(args):
    from npc4c_product import entry
    name = f"{args.main}_{args.astigmatism:g}"
    out = Path(args.out) / name
    (out / "config").mkdir(parents=True, exist_ok=True)
    os.environ["SMAPPY_CONFIG_DIR"] = str(out / "config")
    (out / "config" / "microscopes.json").write_text(json.dumps({"microscopes": [entry(args.astigmatism)]}))
    from npc4c_fit import COLUMNS
    from smappy.calibrate.depth import SampleSettings
    from smappy.plugins import Context
    from smappy.plugins.fit import DualModelSettings, DualSplineFit
    s = settings(args.movie, args.main, out / "locs.hdf5",
                 DualModelSettings(source="insitu", sample=SampleSettings(medium="typed", sample_index=1.35)),
                 args.start, args.stop)
    told, t = [], time.time()

    def tell(text):
        told.append(str(text))
        if any(w in told[-1] for w in ("in situ", "focus", "channel", "registered", "molecules")):
            print(f"{(time.time() - t) / 60:5.1f}  {told[-1][:200]}", flush=True)
    ctx = Context(progress=tell)
    result = DualSplineFit().run(ctx, s)
    locs = result.locs
    a = {c: np.asarray(locs[c], float) for c in COLUMNS if c in locs.columns}
    if args.main == "upper":            # put where the lower half saw them, its channel first
        T = np.linalg.inv(np.asarray(locs.metadata["registration_used"]["transformation"], float))
        q = np.c_[a["x_nm"] / PIXEL_NM[0], a["y_nm"] / PIXEL_NM[1], np.ones(len(locs))] @ T.T
        a["x_nm"], a["y_nm"] = (q[:, :2] / q[:, 2:] * PIXEL_NM).T
        for k in ("photons", "photons_err", "bg"):
            if f"{k}_ch1" in a:
                a[f"{k}_ch0"], a[f"{k}_ch1"] = a[f"{k}_ch1"], a[f"{k}_ch0"]
    np.savez(out.with_suffix(".npz"), **a)
    used = result.settings.model
    z, share = a["z_nm"], a["photons_ch1"] / (a["photons_ch0"] + a["photons_ch1"])
    note(dict(run=name, frames=[args.start, args.stop], minutes=round((time.time() - t) / 60, 1), n=len(locs),
              focus_nm=used.sample.focus_nm, map=used.registration.map,
              transformation=np.round(np.asarray(locs.metadata["registration_used"]["transformation"], float),
                                      5).tolist(),
              z_percentiles=np.nanpercentile(z, [1, 5, 25, 50, 75, 95, 99]).round().tolist(),
              share_percentiles=np.nanpercentile(share, [10, 25, 50, 75, 90]).round(3).tolist(),
              logl_rel=round(float(np.nanmedian(a["logl_rel"])), 4),
              notes=[x for x in told if x.startswith(("in situ", "focus on auto", "registered"))][-10:],
              warnings=[str(w)[:400] for w in ctx.warnings]))


def compare(out):
    from scipy.spatial import cKDTree
    runs = {p.stem: dict(np.load(p)) for p in sorted(Path(out).glob("*.npz"))}
    for one, two in combinations(runs, 2):
        a, b = runs[one], runs[two]
        at = [np.c_[t["x_nm"], t["y_nm"], t["frame"] * 1e6] for t in (a, b)]
        d, j = cKDTree(at[1]).query(at[0], distance_upper_bound=60)
        ok = np.isfinite(d)
        za, zb = a["z_nm"][ok], b["z_nm"][j[ok]]
        bright = (a["photons_ch0"] + a["photons_ch1"])[ok] > 2000
        fit = np.ones(len(za), bool) & bright & np.isfinite(za) & np.isfinite(zb)
        for _ in range(5):
            slope, offset = np.polyfit(za[fit], zb[fit], 1)
            r = zb - slope * za - offset
            fit = bright & (np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[fit])))
        e = np.percentile(za[bright], np.linspace(5, 95, 7))
        local = [round(float(np.polyfit(za[q], zb[q], 1)[0]), 2) for lo, hi in zip(e[:-1], e[1:], strict=True)
                 for q in [fit & (za >= lo) & (za < hi)]]
        dll = (b["logl_rel"][j[ok]] - a["logl_rel"][ok])[bright]
        note(dict(pair=[one, two], matched=int(ok.sum()), share=round(float(ok.mean()), 3), slope=round(slope, 3),
                  offset_nm=round(offset, 1), sd_nm=round(1.4826 * float(np.median(np.abs(r[fit]))), 1),
                  slope_by_height=local, heights_nm=e.round().tolist(),
                  logl_rel_second_minus_first=round(float(np.nanmedian(dll)), 5)))


def rings(movie, out, names):
    from npc4c_rings import distances, envelope
    from scipy.spatial import cKDTree
    out = Path(out)
    for name in names or sorted(p.stem for p in out.glob("*_*.npz")):
        os.environ["SMAPPY_CONFIG_DIR"] = str(out / name / "config")
        from smappy.calibrate.depth import SampleSettings
        from smappy.plugins import Context
        from smappy.plugins.fit import DualModelSettings, DualSplineFit
        rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines()]
        focus = [row["focus_nm"] for row in rows if row.get("run") == name][-1]
        # the file keeps the pupil model, drawn at the glass: the depth learnt is told again
        model = DualModelSettings(source="file", calibration=str(out / name / "locs.hdf5"), sample=SampleSettings(
            focus="typed", focus_nm=focus, medium="typed", sample_index=1.35))
        main = name.split("_")[0]
        locs = DualSplineFit().run(Context(progress=lambda text: None),
                                   settings(movie, main, out / name / "full.hdf5", model)).locs
        t = {k: np.asarray(locs[k], float) for k in ("frame", "x_nm", "y_nm", "z_nm", "z_err_nm", "photons_ch0",
                                                     "photons_ch1")}
        own = dict(np.load(out / f"{name}.npz"))
        moved = None
        if main == "lower":             # the other's positions are kept in the lower half's place
            at = [np.c_[q["x_nm"], q["y_nm"], q["frame"] * 1e6] for q in (t, own)]
            d, j = cKDTree(at[0]).query(at[1], distance_upper_bound=20)
            moved = round(float(np.median(np.abs(t["z_nm"][j[np.isfinite(d)]] - own["z_nm"][np.isfinite(d)]))), 2)
        light = t["photons_ch0"] + t["photons_ch1"]
        share = t["photons_ch1" if main == "lower" else "photons_ch0"] / light
        xyz, inside = np.c_[t["x_nm"], t["y_nm"], t["z_nm"]], (t["z_nm"] > -40) & (t["z_nm"] < 800)
        dye = inside & (light > 2000) & (t["z_err_nm"] < 14) & (share >= NUP96[0]) & (share < NUP96[1])
        slope = envelope(xyz[dye], xyz[inside & (light > 1500) & (t["z_err_nm"] < 20)])
        whole, thirds, n = distances(xyz[dye], t["z_err_nm"][dye], t["frame"][dye], slope)
        note(dict(rings=name, n=len(locs), nup96=int(dye.sum()), pairs=n, reproduced_nm=moved,
                  all=whole, by_height=thirds))


def main():
    if sys.argv[1] == "rings":
        return rings(sys.argv[2], sys.argv[3], sys.argv[4:])
    if sys.argv[1] == "compare":
        return compare(sys.argv[2])
    p = argparse.ArgumentParser()
    p.add_argument("movie")
    p.add_argument("out")
    p.add_argument("--main", default="lower", choices=("lower", "upper"))
    p.add_argument("--astigmatism", type=float, default=-54.0, help="nm; 0: the entry gives none")
    p.add_argument("--start", type=int, default=8000)
    p.add_argument("--stop", type=int, default=12000)
    run(p.parse_args())


if __name__ == "__main__":
    main()
