"""The fits of `npc4c_fit.py` against the authors' own SMAP fit of the same movie (`*_sml.mat` in `NPC4C.zip`):
z molecule by molecule and whether both give a molecule the same dye.

SMAP keeps this EM-port movie mirrored in x; the shift between the two is voted for, over the four orientations
and a few frame offsets.  The dyes are cut at fixed ratios between the four peaks (`CUTS`), the same for both.

    python benchmarks/uipsf/real/npc4c_smap.py FITS SMAP_sml.mat
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

CUTS = (0.036, 0.11, 0.225)              # of ch1 / (ch0 + ch1): CF680 | CF660C | AF647 | DY634
PIXEL_NM = (116.0, 127.0)


def robust_line(a, b):
    use = np.ones(len(a), bool)
    for _ in range(10):
        line = np.polyfit(a[use], b[use], 1)
        r = b - np.polyval(line, a)
        s = 1.4826 * np.median(np.abs(r[use] - np.median(r[use])))
        use = np.abs(r - np.median(r[use])) < 3 * s
    return line, s


def alignment(t, s):
    """(frame offset, shift x, y, sign x, y) that most pairs of 60 frames agree on, and their number."""
    best = None
    f0 = int(t["frame"].min()) + 100
    for ax, ay in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        for off in range(-3, 4):
            d = []
            for f in range(f0, f0 + 60):
                a = np.c_[t["x_nm"], t["y_nm"]][(t["frame"] == f) & (t["photons"] > 2000)]
                q = s["frame"] + off == f
                b = np.c_[ax * s["xpix"][q] * PIXEL_NM[0], ay * s["ypix"][q] * PIXEL_NM[1]]
                d.append((a[:, None] - b[None]).reshape(-1, 2))
            d = np.concatenate(d)
            edges = [np.arange(np.floor(v.min() / 100) * 100, v.max() + 100, 100) for v in d.T]
            h, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=edges)
            i, j = np.unravel_index(h.argmax(), h.shape)
            if best is None or h.max() > best[-1]:
                near = (np.abs(d - [ex[i] + 50, ey[j] + 50]) < 150).all(1)
                best = (off, *np.median(d[near], 0), ax, ay, float(h.max()))
    return best


def main():
    fits = {p.stem: {k: v.astype(float) for k, v in np.load(p).items()}
            for p in sorted(Path(sys.argv[1]).glob("*.npz"))}
    with h5py.File(sys.argv[2]) as f:
        s = {k: np.asarray(f["saveloc/loc"][k][0], float)
             for k in ("frame", "xpix", "ypix", "znm", "phot1", "phot2")}
    off, dx, dy, ax, ay, votes = alignment(fits["beads"], s)
    print(json.dumps(dict(frame_offset=off, shift_nm=[round(dx, 1), round(dy, 1)], signs=[ax, ay], votes=votes)))
    frames = fits["beads"]["frame"]
    keep = (s["frame"] + off >= frames.min()) & (s["frame"] + off <= frames.max()) & (s["phot1"] > 1500)
    s = {k: v[keep] for k, v in s.items()}
    tree = cKDTree(np.c_[ax * s["xpix"] * PIXEL_NM[0] + dx, ay * s["ypix"] * PIXEL_NM[1] + dy,
                         (s["frame"] + off) * 1e6])        # in float64: a frame times 1e6 is lost in float32
    theirs = s["phot2"] / (s["phot1"] + s["phot2"])
    results = Path(__file__).resolve().parents[1] / "results" / "npc4c_smap.jsonl"
    for name, t in fits.items():
        use = (t["photons_ch0"] > 1500) & (t["z_err_nm"] < 25)
        d, j = tree.query(np.c_[t["x_nm"], t["y_nm"], t["frame"] * 1e6][use], distance_upper_bound=60)
        ok = np.isfinite(d)
        j, z = j[ok], t["z_nm"][use][ok]
        ours = (t["photons_ch1"] / (t["photons_ch0"] + t["photons_ch1"]))[use][ok]
        mid = np.abs(s["znm"][j]) < 350
        line, sd = robust_line(s["znm"][j][mid], z[mid])
        dye = np.digitize(ours, CUTS)
        row = dict(run=name, n=int(use.sum()), matched=round(float(ok.mean()), 3), z_slope=round(float(line[0]), 4),
                   z_sd_nm=round(float(sd), 1), same_dye=round(float(np.mean(dye == np.digitize(theirs[j], CUTS))), 4),
                   dyes=(np.bincount(dye, minlength=4) / len(dye)).round(3).tolist())
        print(json.dumps(row), flush=True)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
