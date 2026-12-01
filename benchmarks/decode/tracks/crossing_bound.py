"""The tracks plan's step 1, moving pairs (docs/decode/tracks-plan.md): how much a motion model tightens the
Cramer-Rao bound of two molecules where one passes the other.

A still molecule at the origin and a walker passing it at a closest approach ``d`` at the window's middle
frame, at ``v`` pixels a frame, both lit in all ``T`` frames; Gaussian spots (2D data: a Gaussian PSF,
Jonas 2026-11-30) of ``sigma`` pixels, integrated over pixels, the walker blurred along its path
(``K`` substeps); ``N`` photons a frame each, a background ``b`` a pixel, an EM camera (excess noise
factor 2: the Fisher information halved).  The bound of the middle frame's positions under three models:

* **free** -- every frame's positions and photons on their own: what a localizer of one frame has, the
  joint two-emitter bound of that frame (its neighbours tell nothing);
* **static** -- each molecule one position over the window, as if neither moved (the walker's motion then
  ignored: a model that is wrong for it, so shown only for the still molecule);
* **motion** -- the still molecule one position, the walker a position at the middle frame and a velocity;
  the photons per frame and the background per frame free in all three.

The parameters are what a network with the right motion prior could at best reach.  Derivatives by
central differences of the rendered images.

    python crossing_bound.py      -> a table, and crossing_bound.json beside it
"""
import json
import pathlib

import numpy as np
from scipy.special import erf

T, K, SIZE = 7, 5, 21
PX_NM = 117.0


def spot(x, y, sigma, size=SIZE):
    """A unit Gaussian integrated over the pixels of a size x size frame, centre at (x, y) pixels from the
    frame's centre."""
    a = np.arange(size) - size // 2
    s = np.sqrt(2) * sigma
    px = 0.5 * (erf((a - x + 0.5) / s) - erf((a - x - 0.5) / s))
    py = 0.5 * (erf((a - y + 0.5) / s) - erf((a - y - 0.5) / s))
    return py[:, None] * px[None, :]


def movie(theta, model, sigma, v_dir):
    """The expected images (T, SIZE, SIZE) for the parameters of ``model``."""
    mid = T // 2
    if model == "free":
        pos = theta[:4 * T].reshape(T, 4)                    # per frame: x1, y1, x2, y2
        ph = theta[4 * T:6 * T].reshape(T, 2)
        bg = theta[6 * T:7 * T]
        vel = None
    else:
        x1, y1, x2, y2 = theta[:4]
        if model == "motion":
            vx, vy = theta[4:6]; rest = theta[6:]
        else:
            vx = vy = 0.0; rest = theta[4:]
        ph = rest[:2 * T].reshape(T, 2); bg = rest[2 * T:3 * T]
        vel = (vx, vy, x1, y1, x2, y2)
    out = np.zeros((T, SIZE, SIZE))
    for t in range(T):
        if vel is None:
            a = pos[t]
            s1, s2 = spot(a[0], a[1], sigma), None
            # the walker's blur within the frame: along the true direction at the true speed (fixed)
            s2 = np.mean([spot(a[2] + v_dir[0] * ((k + 0.5) / K - 0.5), a[3] + v_dir[1] * ((k + 0.5) / K - 0.5), sigma)
                          for k in range(K)], 0)
        else:
            vx, vy, x1, y1, x2, y2 = vel
            s1 = spot(x1, y1, sigma)
            s2 = np.mean([spot(x2 + vx * (t - mid + (k + 0.5) / K - 0.5), y2 + vy * (t - mid + (k + 0.5) / K - 0.5),
                               sigma) for k in range(K)], 0)
        out[t] = ph[t, 0] * s1 + ph[t, 1] * s2 + bg[t]
    return out


def crlb(theta, model, sigma, v_dir, excess=2.0):
    mu = movie(theta, model, sigma, v_dir).ravel()
    J = np.empty((len(mu), len(theta)))
    for i in range(len(theta)):
        h = 1e-4 * max(1.0, abs(theta[i])) if i >= (4 * T if model == "free" else 4) else 1e-4
        tp, tm = theta.copy(), theta.copy(); tp[i] += h; tm[i] -= h
        J[:, i] = (movie(tp, model, sigma, v_dir).ravel() - movie(tm, model, sigma, v_dir).ravel()) / (2 * h)
    F = J.T @ (J / mu[:, None]) / excess
    return np.sqrt(np.clip(np.diag(np.linalg.pinv(F)), 0, None))


def case(d_nm, v_px, N=2000.0, b=50.0, sigma=1.3):
    """The bounds (nm, the middle frame's x, y of each molecule, root of the sum of the two axes'
    variances) at closest approach d_nm, the walker moving along x."""
    d = d_nm / PX_NM
    mid = T // 2
    x2 = lambda t: v_px * (t - mid)
    v_dir = (v_px, 0.0)
    free = np.concatenate([np.ravel([[0.0, 0.0, x2(t), d] for t in range(T)]), np.full(2 * T, N), np.full(T, b)])
    cf = crlb(free, "free", sigma, v_dir)
    f1 = np.hypot(cf[4 * mid], cf[4 * mid + 1]) * PX_NM
    f2 = np.hypot(cf[4 * mid + 2], cf[4 * mid + 3]) * PX_NM
    mot = np.concatenate([[0.0, 0.0, 0.0, d, v_px, 0.0], np.full(2 * T, N), np.full(T, b)])
    cm = crlb(mot, "motion", sigma, v_dir)
    m1, m2 = np.hypot(cm[0], cm[1]) * PX_NM, np.hypot(cm[2], cm[3]) * PX_NM
    return {"d_nm": d_nm, "v_px": v_px, "free_still": f1, "free_walker": f2, "motion_still": m1, "motion_walker": m2}


if __name__ == "__main__":
    rows = []
    for v in (0.5, 1.0):
        for d in (0, 50, 100, 150, 200, 300, 600):
            r = case(d, v); rows.append(r)
            print(f"v {v} px/frame  d {d:4d} nm:  free still {r['free_still']:7.1f}  walker {r['free_walker']:7.1f}"
                  f"   |  motion still {r['motion_still']:6.1f}  walker {r['motion_walker']:6.1f}")
    (pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps(rows, indent=1))
