"""Photons and background of the same beads by three routes: spline fit,
Gaussian fit and summing the background-corrected pixels.

The question: precisions come out small and photon counts large, and both
differ between fitting modalities.  If the models are consistent, every route
must agree on how much light is *inside a given box* -- a fit's N times the
fraction of its normalised model that falls in the box (N f_box) against
sum(pixels - bg) over the same box.  The total N of each model may differ
(the spline's is normalised to its calibration box at best focus, the
Gaussian's to an infinite plane), but the light in the box may not.  Where
they part, the difference is the model's, not the photons'.

One bead stack (an acquisition of several positions, each a z stack): the
spline is calibrated on the first positions and tested on the rest, so no
bead is fitted with a model made from itself.  Per test bead and z plane:

* spline fit in boxes `SPLINE_BOXES`, best of three z starts;
* Gaussian fit (free sigma) in boxes `GAUSS_BOXES`;
* aperture sums in boxes `APERTURES` with several backgrounds: an annulus
  far out, a flat rolling ball (grey opening) of the frame, the frame's
  median, and the two fits' own backgrounds.

Everything is in photons (`camera.to_photons`, the database's conversion),
with the read-noise variance added as the pipeline does (`with_readout`).

    python benchmarks/photometry/photon_comparison.py DATASET_DIR OUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import erf

from smappy.api import _camera
from smappy.calibrate.core import CalibrationSettings, calibrate
from smappy.calibrate.input import discover_acquisitions, read_bead_stacks
from smappy.camera import to_photons
from smappy.io.calibration import evaluate_spline
from smappy.io.tiff import open_stack
from smappy.pipeline import with_readout, without_readout
from smappy.psf import GaussianPSF, SplinePSF

CAL_BOX = 27
SPLINE_BOXES = (11, 15, 21, 27)
GAUSS_BOXES = (11, 15, 21, 27, 35)
APERTURES = tuple(range(5, 52, 2))
ANNULUS = (45, 51)          # inner and outer box of the far ring, px
BALL_RADIUS = 25            # px, the rolling ball's (flat disc's) radius
Z_STARTS_NM = (-800.0, 0.0, 800.0)


def find_beads(proj, n, isolation, edge, rival=0.1):
    """The `n` brightest maxima of the stack's mean projection with no
    neighbour brighter than `rival` times their height within `isolation` px,
    `edge` px from the border.  The fields hold a few bright beads among many
    dim spots; counting every spot as a neighbour left only the dim ones."""
    sm = ndimage.gaussian_filter(proj.astype(np.float32), 2)
    bg = np.median(sm)
    noise = 1.4826 * np.median(np.abs(sm - bg))
    peaks = (sm == ndimage.maximum_filter(sm, 7)) & (sm > bg + 8 * noise)
    y, x = np.nonzero(peaks)
    h = sm[y, x] - bg
    keep = []
    for i in np.argsort(-h):
        d = np.hypot(x - x[i], y - y[i])
        if np.any((d > 0) & (d < isolation) & (h > rival * h[i])):
            continue
        if min(x[i], y[i], proj.shape[1] - 1 - x[i], proj.shape[0] - 1 - y[i]) < edge:
            continue
        keep.append(i)
        if len(keep) == n:
            break
    return [(int(x[i]), int(y[i])) for i in keep]


def cut(frame, cx, cy, size):
    h = size // 2
    return frame[cy - h:cy + h + 1, cx - h:cx + h + 1]


def rolling_ball(frame, radius):
    """Flat rolling ball: grey opening by a disc, on a lightly smoothed frame,
    then smoothed -- the background under spots narrower than the disc."""
    r = radius
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = xx ** 2 + yy ** 2 <= r * r
    opened = ndimage.grey_opening(ndimage.gaussian_filter(frame, 1.5), footprint=disc)
    return ndimage.uniform_filter(opened, 2 * r + 1)


def gauss_fraction(x, y, s, n):
    """The share of a normalised pixel-integrated Gaussian inside an n x n box
    (pixel i covers [i - 0.5, i + 0.5], as `models.hpp`)."""
    r = np.sqrt(2) * s
    fx = 0.5 * (erf((n - 0.5 - x) / r) - erf((-0.5 - x) / r))
    fy = 0.5 * (erf((n - 0.5 - y) / r) - erf((-0.5 - y) / r))
    return fx * fy


def fit(model, rois, variance, **kw):
    result = model.fit(with_readout(np.ascontiguousarray(rois, np.float32), variance), **kw)
    without_readout(result, model, variance)
    return result, model.unpack(result)


def spline_fit(cal, rois, variance):
    """Best of `Z_STARTS_NM` by likelihood, per ROI."""
    best = None
    for z0 in Z_STARTS_NM:
        res, out = fit(SplinePSF(cal, z_start_nm=z0), rois, variance)
        if best is None:
            best = (res, out)
            continue
        better = res.logl > best[0].logl
        for k in out:
            best[1][k] = np.where(better, out[k], best[1][k])
        best[0].logl = np.where(better, res.logl, best[0].logl)
        best[0].theta = np.where(better[:, None], res.theta, best[0].theta)
    return best


def analyse(dataset: Path, out: Path, n_train: int, beads_per_pos: int, settings, tag=""):
    paths = discover_acquisitions([dataset])
    train, test = paths[:n_train], paths[n_train:]
    name = dataset.name + tag
    print(f"{name}: calibrating on {len(train)} positions, testing on {len(test)}")
    calres = calibrate(train, settings)
    cal = calres.calibration
    print(f"  spline from {int(np.sum(calres.accepted))} beads, z0={cal.z0:.1f}, dz={cal.dz}")
    # how much of the model's light the calibration box holds, per z plane
    psf = np.asarray(cal.psf)
    np.save(out / f"{name}_cal_plane_sums.npy", psf.sum(axis=(1, 2)))

    rows = []
    variance = None
    margin = ANNULUS[1] // 2 + 1
    for path in test:
        cam = _camera(None, open_stack(path))
        variance = cam.readout_variance
        for stack in read_bead_stacks(path):
            frames = to_photons(np.asarray(stack.images), cam)
            proj = frames.mean(axis=0)
            beads = find_beads(proj, beads_per_pos, isolation=30, edge=margin)
            pos = stack.axes.get("position", path.stem)
            print(f"  {path.name}: {len(beads)} beads")
            balls = np.stack([rolling_ball(f, BALL_RADIUS) for f in frames])
            medians = np.median(frames.reshape(len(frames), -1), axis=1)
            nz = len(frames)
            for b, (bx, by) in enumerate(beads):
                bead = f"{name}|{pos}|{b}"
                # centre per plane from a first spline fit, the box then cut there
                first = np.stack([cut(f, bx, by, 21) for f in frames])
                _, o = spline_fit(cal, first, variance)
                cx = np.round(bx - 10 + o["x_roi"]).astype(int)
                cy = np.round(by - 10 + o["y_roi"]).astype(int)
                far = np.abs(cx - bx) + np.abs(cy - by) > 6     # a failed fit: stay put
                cx[far], cy[far] = bx, by
                zs = o["z_nm"]

                spline, gauss = {}, {}
                for n in SPLINE_BOXES:
                    rois = np.stack([cut(frames[k], cx[k], cy[k], n) for k in range(nz)])
                    res, o = spline_fit(cal, rois, variance)
                    zi = cal.z_nm_to_index(o["z_nm"])
                    f = np.array([evaluate_spline(cal, o["x_roi"][k], o["y_roi"][k], zi[k], n).sum()
                                  for k in range(nz)])
                    spline[n] = (o, f, res.logl)
                for n in GAUSS_BOXES:
                    rois = np.stack([cut(frames[k], cx[k], cy[k], n) for k in range(nz)])
                    res, o = fit(GaussianPSF(1.3), rois, variance)
                    f = gauss_fraction(o["x_roi"], o["y_roi"], o["sigma_pix"], n)
                    gauss[n] = (o, f, res.logl)

                for k in range(nz):
                    big = cut(frames[k], cx[k], cy[k], ANNULUS[1]).astype(np.float64)
                    i0 = (ANNULUS[1] - ANNULUS[0]) // 2
                    ring = big.copy()
                    ring[i0:-i0, i0:-i0] = np.nan
                    bgs = {"annulus": float(np.nanmedian(ring)),
                           "ball": float(cut(balls[k], cx[k], cy[k], 1)[0, 0]),
                           "frame": float(medians[k]),
                           "spline21": float(spline[21][0]["background"][k]),
                           "gauss21": float(gauss[21][0]["background"][k])}
                    base = dict(dataset=name, position=pos, bead=bead, plane=k,
                                stage_z_nm=float(stack.z_nm[k]), z_fit_nm=float(zs[k]))
                    for n, (o, f, ll) in spline.items():
                        rows.append(dict(base, method="spline", box=n, N=o["photons"][k],
                                         N_err=o["photons_err"][k], bg=o["background"][k],
                                         f_box=f[k], N_box=o["photons"][k] * f[k],
                                         x_err_nm=o["x_err_pix"][k] * cam.pixelsize_nm_or_default[0][0],
                                         z_nm=o["z_nm"][k], sigma_px=np.nan, logl=ll[k]))
                    for n, (o, f, ll) in gauss.items():
                        rows.append(dict(base, method="gauss", box=n, N=o["photons"][k],
                                         N_err=o["photons_err"][k], bg=o["background"][k],
                                         f_box=f[k], N_box=o["photons"][k] * f[k],
                                         x_err_nm=o["x_err_pix"][k] * cam.pixelsize_nm_or_default[0][0],
                                         z_nm=np.nan, sigma_px=o["sigma_pix"][k], logl=ll[k]))
                    for n in APERTURES:
                        s = cut(frames[k], cx[k], cy[k], n).astype(np.float64).sum()
                        for bname, bg in bgs.items():
                            rows.append(dict(base, method=f"sum_{bname}", box=n, N=s - bg * n * n,
                                             N_err=np.nan, bg=bg, f_box=np.nan, N_box=s - bg * n * n,
                                             x_err_nm=np.nan, z_nm=np.nan, sigma_px=np.nan,
                                             logl=np.nan))
    keys = list(rows[0])
    with open(out / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps(dict(
        train=[p.name for p in train], test=[p.name for p in test], z0=float(cal.z0),
        dz=float(cal.dz), read_variance=variance, conversion=float(cam.conversion),
        offset=float(cam.offset), cal_box=CAL_BOX), indent=1))
    print(f"  {len(rows)} rows -> {out / (name + '.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=3, help="positions the spline is learnt on")
    ap.add_argument("--beads", type=int, default=3, help="test beads per position")
    ap.add_argument("--default-cal", action="store_true",
                    help="the calibration window's defaults (brightness range 6, threshold 6 sigma)")
    ap.add_argument("--cal-threshold", type=float, default=40.0,
                    help="detection threshold (sigma) of the calibration's beads")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # These fields hold a few bright 100 nm beads among many dim spots: with the
    # defaults the brightness range is set by the dim ones, every real bead is
    # rejected as too bright and the spline is learnt from spots whose plane
    # sums are mostly background error.  Bright beads only, then.
    if a.default_cal:
        settings, tag = CalibrationSettings(roi_size=CAL_BOX), "_defaultcal"
    else:
        settings, tag = CalibrationSettings(roi_size=CAL_BOX, brightness_range=None,
                                            detection_threshold_sigma=a.cal_threshold), ""
    for d in a.datasets:
        analyse(d, a.out, a.train, a.beads, settings, tag)


if __name__ == "__main__":
    main()
