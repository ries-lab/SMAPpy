"""The four-colour NPC movie fitted by Spline 3D 2C with each PSF `npc4c_insitu.py` learnt, and compared: z molecule
by molecule against the run that started from beads, and the photon ratio of the two channels, which names the dye.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_fit.py fit MOVIE LEARNT OUT RUN [--start N --stop N]
    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_fit.py compare OUT

A ``.npz`` of plain columns per run in OUT; ``compare`` prints a JSON line per run
(``benchmarks/uipsf/results/npc4c_fit.jsonl``).
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
COLUMNS = ("frame", "x_nm", "y_nm", "z_nm", "z_err_nm", "xy_err_nm", "logl_rel", "photons", "photons_ch0",
           "photons_ch1", "photons_err_ch0", "photons_err_ch1", "bg_ch0", "bg_ch1")


def fit(args):
    from smappy.plugins import Context
    from smappy.plugins.fit import CameraSettings, DualSplineFit, DualSplineFitSettings, OutputSettings, SourceSettings
    name = args.run.replace(" ", "_")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = DualSplineFitSettings(source=SourceSettings(path=args.movie, start=args.start, stop=args.stop),
                              camera=CameraSettings(pixelsize_um=0.116, pixelsize_y_um=0.127),
                              output=OutputSettings(path=str(out / f"{name}_locs.hdf5")))
    # the splines as `npc4c_insitu` drew them, at the depth learnt: no focus set again
    s = replace(s, model=replace(s.model, source="file", calibration=str(Path(args.learnt) / f"{name}_3dcal.h5"),
                                 link_photons=False, sample=replace(s.model.sample, focus="calibrated")))
    ctx = Context(progress=lambda text: None)
    locs = DualSplineFit().run(ctx, s).locs
    np.savez(out / f"{name}.npz", **{c: np.asarray(locs[c]) for c in COLUMNS if c in locs.columns})
    print(args.run, len(locs), sorted(locs.columns), [str(w)[:200] for w in getattr(ctx, "warnings", [])], flush=True)


def ratio(t):
    return t["photons_ch1"] / np.maximum(t["photons_ch0"] + t["photons_ch1"], 1.0)


def compare(args):
    from insitu_nobeads import against
    results = Path(__file__).resolve().parents[1] / "results" / "npc4c_fit.jsonl"
    tables = {p.stem: dict(np.load(p)) for p in sorted(Path(args.out).glob("*.npz"))}
    for name, t in tables.items():
        row = dict(run=name, n=len(t["frame"]), z=np.nanpercentile(t["z_nm"], [5, 25, 50, 75, 95]).round(0).tolist(),
                   logl_rel=float(np.nanmedian(t["logl_rel"])) if "logl_rel" in t else None,
                   against_beads=against(tables["beads"], t) if name != "beads" else None,
                   ratio=np.histogram(ratio(t)[t["photons_ch0"] > 1500], np.arange(0, 0.41, 0.02))[0].tolist())
        line = json.dumps(row)
        print(line, flush=True)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    f = sub.add_parser("fit")
    for name in ("movie", "learnt", "out", "run"):
        f.add_argument(name)
    f.add_argument("--start", type=int, default=5000)
    f.add_argument("--stop", type=int, default=9000)
    c = sub.add_parser("compare")
    c.add_argument("out")
    args = p.parse_args()
    (fit if args.what == "fit" else compare)(args)


if __name__ == "__main__":
    main()
