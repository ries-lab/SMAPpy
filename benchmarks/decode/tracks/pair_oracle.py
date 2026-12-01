"""The tracks plan's step 1, static pairs (docs/decode/tracks-plan.md): how many close pairs a single frame
lets anyone find both of -- an upper bound on what a second slot could give DECODE without time or motion.

Two molecules ``d`` apart in one frame, drawn as netfit's training draws them in 2D (Jonas 2026-11-30: most
data are 2D; a Gaussian PSF of a width uniform in 100 - 220 nm per molecule, 117 x 127 nm pixels, photons
normal 7000 +- 3000, a background uniform 20 - 200 a pixel, an EM camera as `netfit.simulate.camera`), and
one molecule alone.  On each, two maximum-likelihood fits *started from the truth* -- one emitter (x, y,
width, photons, background) and two (each x, y, width, photons; one background) -- on the frame's
photons halved (the EM register's excess noise: a Poisson of half the counts has the right variance).
Two are called where the likelihood ratio passes a cut set so that 0.5 % of the single molecules split
(the network's isolated splits were 0.2 - 0.5 %, poc-plan 2026-11-15); a pair is *found both* when two are
called and each fitted position lies within 100 nm of its own molecule.  Started from the truth, with the
number tested by the best test there is (Neyman-Pearson), this is more than any method reaches.  The
*search* rows start the two-emitter fit as a multi-emitter fitter would, from the one-emitter fit split by
half its width in four directions, the best of the four kept -- what is reachable without the truth.

    python pair_oracle.py [N]       -> a table, and pair_oracle.json beside it
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

PX = np.array([117.0, 127.0])
SIZE = 15
rng = np.random.default_rng(1)


def spots(params, n):
    """Expected photons (SIZE, SIZE): n emitters (x, y px from the centre, sigma px, photons) + background."""
    a = np.arange(SIZE) - SIZE // 2
    img = np.full((SIZE, SIZE), params[-1])
    for k in range(n):
        x, y, s, N = params[4 * k:4 * k + 4]
        s = max(s, 0.3)
        r = np.sqrt(2) * s
        px = 0.5 * (erf((a - x + 0.5) / r) - erf((a - x - 0.5) / r))
        py = 0.5 * (erf((a - y + 0.5) / r) - erf((a - y - 0.5) / r))
        img = img + N * py[:, None] * px[None, :]
    return img


def camera(mu):
    """netfit's EM camera (gain 100, read noise 58.8 e, 5 e/ADU), back to photons."""
    e = rng.poisson(mu)
    e = rng.gamma(np.maximum(e, 1e-6)) * 100 * (e > 0)
    adu = np.round((e + 58.8 * rng.standard_normal(mu.shape)) / 5.0 + 398.6)
    return (adu - 398.6) * 5.0 / 100


def nll(params, img, n):
    mu = np.maximum(spots(params, n), 1e-3) / 2
    d = np.maximum(img, 0) / 2
    return float(np.sum(mu - d * np.log(mu)))


def fit(img, start, n):
    lo = [-SIZE / 2, -SIZE / 2, 0.5, 1.0] * n + [0.1]
    hi = [SIZE / 2, SIZE / 2, 3.0, 1e5] * n + [1000.0]
    scale = np.array([1, 1, 1, 1000] * n + [100.0])
    r = minimize(lambda q: nll(q * scale, img, n), np.asarray(start) / scale, method="L-BFGS-B",
                 bounds=list(zip(np.array(lo) / scale, np.array(hi) / scale)))
    return r.x * scale, r.fun


def split_fit(img, p1):
    """The two-emitter fit from the one-emitter fit ``p1`` split by half its width in four directions."""
    best = None
    for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        o = 0.5 * p1[2] * np.array([np.cos(th), np.sin(th)])
        r = fit(img, np.r_[p1[:2] - o, p1[2], p1[3] / 2, p1[:2] + o, p1[2], p1[3] / 2, p1[4]], 2)
        if best is None or r[1] < best[1]:
            best = r
    return best


def molecule():
    s = rng.uniform(100, 220) / PX.mean()
    N = max(rng.normal(7000, 3000), 100.0)
    return s, N


def trial(d_nm):
    bg = rng.uniform(20, 200)
    c = rng.uniform(-0.5, 0.5, 2)
    if d_nm is None:
        s, N = molecule()
        truth = np.r_[c, s, N, bg]
        img = camera(spots(truth, 1))
        p1, f1 = fit(img, truth, 1)
        p2, f2 = split_fit(img, p1)
        return f1 - f2, None, f1 - f2
    th = rng.uniform(0, np.pi)
    half = 0.5 * d_nm / PX * np.array([np.cos(th), np.sin(th)])
    (s1, N1), (s2, N2) = molecule(), molecule()
    truth2 = np.r_[c - half, s1, N1, c + half, s2, N2, bg]
    img = camera(spots(truth2, 2))
    p2, f2 = fit(img, truth2, 2)
    p1, f1 = fit(img, np.r_[c, (s1 + s2) / 2, N1 + N2, bg], 1)
    q2, g2 = split_fit(img, p1)

    def err(p):
        e = lambda k, t: np.hypot(*((p[4 * k:4 * k + 2] - t) * PX))
        # each fitted emitter to its own molecule, in whichever order is closer
        return min(max(e(0, c - half), e(1, c + half)), max(e(0, c + half), e(1, c - half)))
    return f1 - f2, err(p2), f1 - g2, err(q2)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    singles = np.array([trial(None)[0] for _ in range(2 * n)])
    cut = float(np.quantile(singles, 0.995))           # the same cut for both: the singles' split fit
    rows = []
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        r = np.array([trial(rng.uniform(lo, hi)) for _ in range(n)])
        row = {"bin_nm": [lo, hi], "n": n}
        for name, (a, b) in (("oracle", (0, 1)), ("search", (2, 3))):
            called = r[:, a] > cut
            row[name] = {"called_two": float(called.mean()), "found_both": float((called & (r[:, b] < 100)).mean())}
        rows.append(row)
        print(f"{lo:3d}-{hi:3d} nm: oracle found both {row['oracle']['found_both']:.3f}   "
              f"search found both {row['search']['found_both']:.3f}")
    out = {"cut_llr": cut, "single_split": 0.005, "rows": rows}
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
