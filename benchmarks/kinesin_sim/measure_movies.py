"""What the kinesin simulator's background is set from: M5's alternating
two-colour movies, each half under its own laser and under the other's.

Per movie and half: the GFP frames found as those where the left half is
brighter (the laser state in the metadata is not trusted); the median
photons per pixel inside the illuminated circle and outside it, in the
half's own frames and in the other laser's; inside the circle, the cell (the
brighter pixels of the time mean) against the rest; and the circle's edge,
the distance over which the time mean falls from 90 % to 10 % of its level
inside.  Photons are (ADU - 100) x 0.24, the camera's.

    python benchmarks/kinesin_sim/measure_movies.py [MOVIE_FOLDER]
"""
import json
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(sys.argv[1] if len(sys.argv) > 1 else
              "/Users/ries/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/smappy test/"
              "Nestor_KinesinTracking_DualColor/261126_NC_hU2OS_674_M5")
#: frame pixels, from split_channels_cropped/crops.json (the same in every movie)
CIRCLES = {"left": (139.2, 132.2, 135.9), "right": (833.8, 169.8, 120.0)}
SPLIT = 490


def photons(adu):
    return (adu.astype(np.float32) - 100.0) * 0.24


def edge_width(mean, cx, cy, r):
    """10-90 % of the radial profile's fall at the circle's edge, px."""
    yy, xx = np.mgrid[0:mean.shape[0], 0:mean.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    bins = np.arange(r - 40, r + 40, 2.0)
    prof = np.array([np.median(mean[(d >= a) & (d < a + 2)]) if ((d >= a) & (d < a + 2)).any()
                     else np.nan for a in bins])
    inside, outside = np.nanmedian(prof[:8]), np.nanmedian(prof[-8:])
    norm = (prof - outside) / (inside - outside)
    centre = bins + 1
    hi = centre[np.argmax(norm < 0.9)]
    lo = centre[np.argmax(norm < 0.1)]
    return float(lo - hi), prof.round(1).tolist()


def measure(path):
    import tifffile
    a = tifffile.imread(path)
    ph = photons(a)
    left_even = np.median(ph[0::2, :, :SPLIT]) > np.median(ph[1::2, :, :SPLIT])
    gfp, red = (ph[0::2], ph[1::2]) if left_even else (ph[1::2], ph[0::2])
    yy, xx = np.mgrid[0:ph.shape[1], 0:ph.shape[2]]
    out = {"gfp_parity": 0 if left_even else 1}
    for half, own, other in (("left", gfp, red), ("right", red, gfp)):
        cx, cy, r = CIRCLES[half]
        d = np.hypot(xx - cx, yy - cy)
        side = (xx < SPLIT) if half == "left" else (xx >= SPLIT)
        inside, outside = (d <= r - 5) & side, (d > r + 25) & side
        own_mean, other_mean = own.mean(0), other.mean(0)
        cell_cut = np.percentile(own_mean[inside], 30)       # the dim 30 %: no cell, or thin
        width, prof = edge_width(np.where(side, own_mean, np.nan), cx, cy, r)
        out[half] = {
            "own_inside": float(np.median(own_mean[inside])),
            "own_inside_p10": float(np.percentile(own_mean[inside], 10)),
            "own_inside_p90": float(np.percentile(own_mean[inside], 90)),
            "own_outside": float(np.median(own_mean[outside])),
            "own_dim30_inside": float(np.median(own_mean[inside][own_mean[inside] <= cell_cut])),
            "other_inside": float(np.median(other_mean[inside])),
            "other_outside": float(np.median(other_mean[outside])),
            "edge_10_90_px": width,
            "own_inside_first_vs_last": [float(np.median(own[:10].mean(0)[inside])),
                                         float(np.median(own[-10:].mean(0)[inside]))],
            "other_inside_first_vs_last": [float(np.median(other[:10].mean(0)[inside])),
                                           float(np.median(other[-10:].mean(0)[inside]))],
        }
    return out


if __name__ == "__main__":
    results = {}
    for k in range(1, 8):
        movie = FOLDER / f"hU2OS_674_Alternate_640i10_488i3_{k}" / \
            "hU2OS_674_Alternate_640i10_488i3_MMStack_Pos0.ome.tif"
        results[k] = measure(movie)
        r = results[k]
        print(k, "gfp parity", r["gfp_parity"],
              *(f"{h}: own in {r[h]['own_inside']:.0f} (p10 {r[h]['own_inside_p10']:.0f}, "
                f"dim30 {r[h]['own_dim30_inside']:.0f}) out {r[h]['own_outside']:.0f} | "
                f"other in {r[h]['other_inside']:.1f} out {r[h]['other_outside']:.1f} | "
                f"edge {r[h]['edge_10_90_px']:.0f} px" for h in ("left", "right")), sep="\n   ")
    json.dump(results, open(Path(__file__).with_name("movie_background.json"), "w"), indent=1)
