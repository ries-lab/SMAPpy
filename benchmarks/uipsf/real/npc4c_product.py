"""Spline 3D 2C as a user runs it on the four-colour NPC movie without beads: *PSF model* in situ, no calibration,
the optics from a microscope entry, the map between the channels and the focus from the movie -- where
`npc4c_insitu.py` built the start by hand and typed the focus.

``--main upper`` takes the dim half (150 of a molecule's 1250 photons) as the main channel: which half is the main
one should not matter.  Its positions are mapped onto the lower half and its channels swapped, to be compared.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_product.py MOVIE FITS OUT [--main lower] [--astigmatism -54]

FITS holds ``beads.npz`` of `npc4c_fit.py`; a JSON line per run in ``benchmarks/uipsf/results/npc4c_product.jsonl``.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
PIXEL_NM = np.array([116.0, 127.0])


def entry(astigmatism):
    """M2 as it was in 2019 (`npc4c_beads.py`): what a user types into the microscope manager."""
    values = {"wavelength_nm": 680.0, "pixel_nm": PIXEL_NM.tolist()}
    if astigmatism:
        values["astigmatism_nm"] = astigmatism
    return {"name": "M2 2019", "camera": "Evolve 1", "objective": {"NA": 1.43, "n_immersion": 1.516}, "parameters": values,
            "channels": {"lower": {"side": "lower"}, "upper": {"side": "upper", "mirror": "y"}}}


def main():
    p = argparse.ArgumentParser()
    for name in ("movie", "fits", "out"):
        p.add_argument(name)
    p.add_argument("--main", default="lower", choices=("lower", "upper"))
    p.add_argument("--astigmatism", type=float, default=-54.0, help="nm; 0: the entry gives none")
    p.add_argument("--start", type=int, default=5000)
    p.add_argument("--stop", type=int, default=9000)
    args = p.parse_args()
    name = f"{args.main}_{args.astigmatism:g}"
    out = Path(args.out) / name
    (out / "config").mkdir(parents=True, exist_ok=True)
    os.environ["SMAPPY_CONFIG_DIR"] = str(out / "config")
    (out / "config" / "microscopes.json").write_text(json.dumps({"microscopes": [entry(args.astigmatism)]}))
    from insitu_nobeads import against
    from npc4c_fit import COLUMNS
    from smappy.calibrate.depth import SampleSettings
    from smappy.plugins import Context
    from smappy.plugins.fit import (
        CameraSettings,
        ChannelsSettings,
        DualModelSettings,
        DualSplineFit,
        DualSplineFitSettings,
        OutputSettings,
        SourceSettings,
    )
    s = DualSplineFitSettings(
        source=SourceSettings(path=args.movie, start=args.start, stop=args.stop),
        camera=CameraSettings(microscope="M2 2019", pixelsize_um=0.116, pixelsize_y_um=0.127),
        channels=ChannelsSettings(layout="up-down mirrored", main_channel=args.main),
        model=DualModelSettings(source="insitu", sample=SampleSettings(medium="typed", sample_index=1.35)),
        output=OutputSettings(path=str(out / "locs.hdf5")))
    told, t = [], time.time()

    def tell(text):
        told.append(str(text))
        if any(w in told[-1] for w in ("in situ", "focus", "channel", "registered", "molecules")):
            print(f"{(time.time() - t) / 60:5.1f}  {told[-1][:200]}", flush=True)
    ctx = Context(progress=tell)
    plugin = DualSplineFit()
    print(plugin.describe(None, replace(s)).hints.get("model.calibration"), flush=True)
    result = plugin.run(ctx, s)
    locs = result.locs
    a = {c: np.asarray(locs[c], float) for c in COLUMNS if c in locs.columns}
    if args.main == "upper":
        T = np.linalg.inv(np.asarray(locs.metadata["registration_used"]["transformation"], float))
        q = np.c_[a["x_nm"] / PIXEL_NM[0], a["y_nm"] / PIXEL_NM[1], np.ones(len(locs))] @ T.T
        a["x_nm"], a["y_nm"] = (q[:, :2] / q[:, 2:] * PIXEL_NM).T
        for k in ("photons", "photons_err", "bg"):
            if f"{k}_ch1" in a:
                a[f"{k}_ch0"], a[f"{k}_ch1"] = a[f"{k}_ch1"], a[f"{k}_ch0"]
    np.savez(out.with_suffix(".npz"), **a)
    beads = dict(np.load(Path(args.fits) / "beads.npz"))
    used = result.settings.model
    row = dict(run=name, minutes=round((time.time() - t) / 60, 1), n=len(locs), focus_nm=used.sample.focus_nm,
               map=used.registration.map, against_beads=against(beads, a),
               logl_rel=round(float(np.nanmedian(a["logl_rel"])), 4),
               notes=[x for x in told if x.startswith(("in situ:", "focus on auto", "registered"))][-8:],
               warnings=[str(w)[:300] for w in ctx.warnings])
    print(json.dumps(row), flush=True)
    results = Path(__file__).resolve().parents[1] / "results" / "npc4c_product.jsonl"
    with results.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
