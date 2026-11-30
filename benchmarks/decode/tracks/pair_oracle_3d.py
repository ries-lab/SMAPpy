"""`pair_oracle.py` in 3D: the static-pair oracle with the astigmatic bead spline, on test set B's ranges -- to
set beside the poc's one-frame network numbers (3 / 7 / 13 % of pairs found both, astigmatic 3D,
poc-plan 2026-11-15).

Two molecules ``d`` apart laterally, each at its own z uniform in +-800 nm, photons normal 7000 +- 3000, a
background uniform 20 - 200, drawn by netfit's renderer (`render.SplineRenderer`, `beads_pupil.h5`, mirrored
for the EM camera as a training draws it) and netfit's EM camera; one- and two-emitter maximum-likelihood fits
(x, y, z, photons each, one background) on the photons halved, gradients by autograd, L-BFGS.  The two-emitter
fit from the truth (*oracle*) and from the one-emitter fit split by half a pixel in four directions, each at
its z and at z -+ 300 nm (*search*); the cut on the likelihood ratio from the single molecules' search
fits, 0.5 % split.

    python pair_oracle_3d.py CAL.h5 [N]      -> a table, and pair_oracle_3d.json beside it
"""
import json, pathlib, sys
import numpy as np, torch
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
from smappy.netfit.render import SplineRenderer          # noqa: E402
from smappy.netfit.settings import CameraModel           # noqa: E402
from smappy.netfit.simulate import camera                # noqa: E402
from smappy.netfit.train import _calibration             # noqa: E402

PX = np.array([117.0, 127.0])
SIZE, C = 17, 8
torch.manual_seed(2)
rng = np.random.default_rng(2)
g = torch.Generator().manual_seed(2)
CAM = CameraModel(conversion=5.0, offset=398.6, em_gain=100.0, read_noise_e=58.8, qe=1.0, pixel_nm=(117.0, 127.0))


def image(r, q, n):
    """Expected photons (SIZE, SIZE) for parameters q (torch, float64): n x (x, y, z/1000, N/1000), bg/100."""
    img = torch.zeros((1, SIZE, SIZE), dtype=torch.float64) + q[-1] * 100
    x, y, z, N = (q[k:4 * n:4] for k in range(4))
    spot, ox, oy = r.spots(x.float(), y.float(), (z * 1000).float())
    a = torch.arange(r.size)
    for k in range(n):
        cols, rows = ox[k] + a, oy[k] + a
        ci = (cols >= 0) & (cols < SIZE); ri = (rows >= 0) & (rows < SIZE)
        patch = spot[k].double() * N[k] * 1000
        img[0][rows[ri][:, None], cols[ci][None]] += patch[ri][:, ci]
    return img[0]


def nll_grad(q, r, data, n):
    t = torch.tensor(q, dtype=torch.float64, requires_grad=True)
    mu = image(r, t, n).clamp_min(1e-3) / 2
    d = data.clamp_min(0) / 2
    f = (mu - d * torch.log(mu)).sum()
    f.backward()
    return float(f), t.grad.numpy().copy()


def fit(r, data, start, n):
    lo = [1.0, 1.0, -1.0, 0.01] * n + [0.001]
    hi = [SIZE - 2.0, SIZE - 2.0, 1.0, 100.0] * n + [10.0]
    res = minimize(nll_grad, np.asarray(start, float), args=(r, data, n), jac=True, method="L-BFGS-B",
                   bounds=list(zip(lo, hi)), options={"maxiter": 200})
    return res.x, res.fun


def search(r, data, p1):
    best = None
    for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        o = 0.5 * np.array([np.cos(th), np.sin(th)])
        for dz in (0.0, -0.3, 0.3):
            s = np.r_[p1[:2] - o, p1[2] + dz, p1[3] / 2, p1[:2] + o, p1[2] - dz, p1[3] / 2, p1[4]]
            out = fit(r, data, np.clip(s, [1, 1, -1, 0.01] * 2 + [0.001], [SIZE - 2, SIZE - 2, 1, 100] * 2 + [10]), 2)
            if best is None or out[1] < best[1]:
                best = out
    return best


def mol():
    return rng.uniform(-0.8, 0.8), max(rng.normal(7000, 3000), 100.0) / 1000


def trial(r, d_nm):
    bg = rng.uniform(20, 200) / 100
    c = C + rng.uniform(-0.5, 0.5, 2)
    if d_nm is None:
        z, N = mol()
        truth = np.r_[c, z, N, bg]
        data = camera(image(r, torch.tensor(truth), 1).float()[None], CAM, g)[0].double()
        p1, f1 = fit(r, data, truth, 1)
        return f1 - search(r, data, p1)[1]
    th = rng.uniform(0, np.pi)
    half = 0.5 * d_nm / PX * np.array([np.cos(th), np.sin(th)])
    (z1, N1), (z2, N2) = mol(), mol()
    truth = np.r_[c - half, z1, N1, c + half, z2, N2, bg]
    data = camera(image(r, torch.tensor(truth), 2).float()[None], CAM, g)[0].double()
    p2, f2 = fit(r, data, truth, 2)
    p1, f1 = fit(r, data, np.r_[c, (z1 + z2) / 2, N1 + N2, bg], 1)
    q2, h2 = search(r, data, p1)

    def err(p):
        e = lambda k, t: np.hypot(*((p[4 * k:4 * k + 2] - t) * PX))
        return min(max(e(0, c - half), e(1, c + half)), max(e(0, c + half), e(1, c - half)))
    return f1 - f2, err(p2), f1 - h2, err(q2)


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    _, drawn = _calibration(sys.argv[1], True)
    r = SplineRenderer(drawn, "cpu")
    singles = np.array([trial(r, None) for _ in range(2 * n)])
    cut = float(np.quantile(singles, 0.995))
    rows = []
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        res = np.array([trial(r, rng.uniform(lo, hi)) for _ in range(n)])
        row = {"bin_nm": [lo, hi], "n": n}
        for name, (a, b) in (("oracle", (0, 1)), ("search", (2, 3))):
            called = res[:, a] > cut
            row[name] = {"called_two": float(called.mean()), "found_both": float((called & (res[:, b] < 100)).mean())}
        rows.append(row)
        print(f"{lo:3d}-{hi:3d} nm: oracle found both {row['oracle']['found_both']:.3f}   "
              f"search found both {row['search']['found_both']:.3f}", flush=True)
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps({"cut_llr": cut, "rows": rows}, indent=1))
