"""MotorPAINT (2026-08-15, M5): every movie through *Fit moving spots* and
*Classify tracks*, one row of numbers per movie.

    python benchmarks/kinesin_sim/motorpaint.py MOVIE_FOLDER_NAME [variant]

``variant``: ``default`` (static layer and admitted dim fits on), ``plain``
(both off) -- whether what was built for the live cells' haze is needed on
clean motorPAINT.  The registration comes from the bead movies
``Beads_Cal_488_640`` (fitted on the first run, kept beside them).  Results
go to $KINESIN_SIM_OUT/motorpaint/<movie>_<variant>.{hdf5,json}.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DATA = Path("/Users/ries/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/smappy test/"
            "Nestor_KinesinTracking_DualColor/260815_NC_MotorPAINT_M5")
BEADS = DATA / "Beads_Cal_488_640"
OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim")) / "motorpaint"


def movie_of(name):
    return next((DATA / name).glob("*_MMStack_Pos0.ome.tif"))


def registration():
    """The bead registration's file, if a run has kept one beside the beads."""
    found = sorted(BEADS.glob("*_2ct.h5")) + sorted(OUT.glob("*_2ct.h5"))
    return found[0] if found else None


def settings_for(name, variant):
    from smappy.plugins.fit_tracks import FitTracks
    s = FitTracks.Settings()
    s.source.path = str(movie_of(name))
    two = "DualChannel" in name
    if two:
        s.channels.split = "two channels"
        s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
        s.excitation.mode = "auto" if "Alternate" in name else "simultaneous"
        reg = registration()
        if reg is not None:
            s.beads.source, s.beads.path = "file", str(reg)
        else:
            s.beads.source, s.beads.beads = "movies", str(BEADS)
    if variant == "plain":
        s.static.on = False
        s.motion.on = False
    s.output.save = False
    return s


def _plain(o):
    """JSON-able: numpy keys and values made Python ones."""
    if isinstance(o, dict):
        return {str(k.item() if hasattr(k, "item") else k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if hasattr(o, "tolist"):
        return o.tolist()
    return o if isinstance(o, (str, int, float, bool, type(None))) else str(o)


if __name__ == "__main__":
    from smappy.io.formats import save
    from smappy.plugins import Context
    from smappy.plugins.classify_tracks import ClassifyTracks
    from smappy.plugins.fit_tracks import FitTracks
    name = sys.argv[1]
    variant = sys.argv[2] if len(sys.argv) > 2 else "default"
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    fitted = OUT / f"{name}_{variant}.hdf5"
    if fitted.exists():
        from smappy.io.formats import load
        locs = load(str(fitted))
        locs = locs[0] if isinstance(locs, tuple) else locs
        fit_text = "(fit read back)"
    else:
        fit = FitTracks().run(Context(), settings_for(name, variant))
        locs, fit_text = fit.locs, fit.text
        save(locs, str(fitted))
    t_fit = time.time() - t
    cs = ClassifyTracks.Settings()
    cl = ClassifyTracks().run(Context(locs=locs), cs)
    if cl.locs is not None:
        save(cl.locs, str(OUT / f"{name}_{variant}_classified.hdf5"))
    row = {"movie": name, "variant": variant, "fit_s": round(t_fit), "localizations": len(locs),
           "fit_text": fit_text, "classify_text": cl.text,
           "counts": cl.data.get("counts"), "areas_um2": cl.data.get("areas_um2"),
           "pairs": cl.data.get("pairs"), "registration": str(registration())}
    with open(OUT / f"{name}_{variant}.json", "w") as fh:
        json.dump(_plain(row), fh, indent=1)
    print(f"#### {name} {variant}: fit {t_fit:.0f} s, {len(locs)} localizations")
    print(cl.text)
