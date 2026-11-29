"""Movies 1-7 counted as movie 6 was (`real_admit.py`): the dynamic layer
(N = 40) fitted with a 7 px box at cutoffs 1.2 and 0.6, and walkers per
100 um^2 inside the lit circles (the same in every movie, `crops.json`) for
the usual fits, all low-cutoff fits and the dim fits the motion filter
admits, each against shuffled frames.

    python benchmarks/kinesin_sim/real_movies.py N [VARIANT THRESHOLD]

Writes ``movie<N>.json`` to $KINESIN_SIM_OUT and prints one line per set.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kinesin_motion"))
import admit
import combine
import compare
import real_admit as RA
import real_dynamic as RD


def movie_path(n):
    folder = compare.MOVIE.parent.parent / f"hU2OS_674_Alternate_640i10_488i3_{n}"
    return folder / "hU2OS_674_Alternate_640i10_488i3_MMStack_Pos0.ome.tif"


def fits_of(n):
    """The dynamic layer of movie ``n`` and its fits at both cutoffs, cached."""
    from smappy.io.formats import save
    RD.OUT.mkdir(parents=True, exist_ok=True)
    dyn = RD.OUT / f"movie{n}_dyn40.tif"
    if not dyn.exists():
        RD.dynamic_movie(movie_path(n), 40, dyn)
    out = []
    for cutoff in (1.2, 0.6):
        path = RD.OUT / f"movie{n}_dyn40_c{cutoff}.locs.hdf5"
        if not path.exists():
            locs = fit(dyn, cutoff)
            save(locs, str(path))
        out.append(combine._table(str(path)))
    return out


def fit(path, cutoff):
    from smappy.plugins import Context
    from smappy.plugins.fit import GaussianFit, GaussianFitSettings
    s = GaussianFitSettings()
    s.source.path = str(path)
    s.channels.split = "two channels"
    s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
    s.camera.conversion, s.camera.offset = RD.CONVERSION, RD.OFFSET
    s.camera.pixelsize_um, s.camera.read_noise_e = 0.1056, 5.6 * RD.CONVERSION
    s.camera.frame_time_ms, s.camera.em_on = 50.0, False
    s.detection.cutoff = cutoff
    s.fit.roisize = 7
    s.output.save = False
    s.finish = type(s.finish)()
    return GaussianFit().run(Context(), s).locs


if __name__ == "__main__":
    import os
    os.environ.setdefault("ADMIT_FILTER", "loose")
    n = int(sys.argv[1])
    variant = sys.argv[2] if len(sys.argv) > 2 else "n40"
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    std, low = fits_of(n)
    pts = RA.path_points(RA.halves(movie_path(n)), variant, thr)
    sets = {"usual cutoff": admit.admitted(std, std, None),
            "all low-cutoff fits": admit.admitted(std, low, None),
            "admitted by filter": admit.admitted(std, low, pts)}
    res = {}
    for name, g in sets.items():
        w, ws = RA.walkers(g), RA.walkers(g, shuffle=True)
        res[name] = {str(ch): [w[ch][1], ws[ch][1]] for ch in (0, 1)}
        print(f"movie {n} {name:22s}" + "  ".join(
            f"{('GFP', 'far-red')[ch]} {w[ch][1]:5.1f} ({ws[ch][1]:4.1f})" for ch in (0, 1)), flush=True)
    with open(RD.OUT / f"movie{n}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    np.save(RD.OUT / f"movie{n}_done.npy", np.ones(1))
