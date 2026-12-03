"""The scanned beads' aberrations compared on common pupil discs: which modes the data sets agree on.

Each fit learns the objective's phase (Noll 5-11 on the whole NA 1.45 pupil), but its data see only the disc its
iris lights: the Gaussian beam NA 0.95, the SLM scans NA 1.10-1.21, centred about 0.07 pupil radii off the axis.
Outside its lit disc a fit's phase is unconstrained, so the learnt coefficients themselves are not comparable
(the Gaussian's spherical 0.36 rad against 0.15).  Here each fit's phase is projected onto the same discs --
the Gaussian's lit disc, which every scan lights, and the top-hats' -- as Zernikes of that disc, piston, tilt and
defocus removed, with Poisson errors propagated from each fit's covariance (`correlations`, `std`).

    python benchmarks/uipsf/real/confocal_aberrations.py REPORT_DIR "PSF_DIR"

Builds each fit's model as `confocal_gauss_stack.py --redraw-pupil` does, from ``figures/<tag>_params.pt``.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import confocal_gauss_stack as g  # noqa: E402

COMMON = ("--per-plane --iris --fill gauss --apd-um 90 --pinhole-mag 25 --iris-z-mm 45 --na-start 1.2").split()
SCANS = {
    "gauss": ("20261202_BypassGauss_Pinhole2mm_Aperture1mm1_zscan_4um_007.tif", []),
    "patx": ("20261127_PatX_ZStack_001.tif", "--mask half-moon --polarisation linear --hold m_centre:0=0".split()),
    "zpat29px": ("20261127_zpat29px_zstack_003.tif", "--mask top-hat --mask-radius 0.7".split()),
    "patz": ("20261127_PatZ_ZScan_007.tif", "--mask top-hat --mask-radius 0.7".split()),
}
JS = list(range(5, 12))
WAVELENGTH = 640.0


def parse(argv):
    """The fit script's own arguments, through its parser."""
    import argparse
    got = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        got["a"] = orig(self, argv)
        raise SystemExit
    argparse.ArgumentParser.parse_args = grab
    try:
        g.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return got["a"]


def mode_maps(stack_path, extra, figures, tag):
    """The objective's phase (rad) on the pupil grid, and the map of each learnt mode (rad per unit coefficient),
    with u, v in objective pupil radii."""
    from uipsf import Batch
    args = parse([stack_path, *COMMON, *extra, "--figures", figures, "--tag", tag])
    stack, g.STEP_NM, g.Z_NM, args.slm = g.read(args.stack)
    z = torch.tensor(g.Z_NM if args.flip else -g.Z_NM) * args.z_scale
    keep = np.ones(stack.shape, bool)
    batch = Batch(data=torch.tensor(stack)[None, None], z_nm=z, mask=torch.tensor(keep)[None, None])
    psf, _fm, _ = g.build(args, batch, g.modes(args.modes))
    p = torch.load(os.path.join(figures, f"{tag}_params.pt"))
    inner = psf.pupil.inner
    with torch.no_grad():
        phase = inner(p)[1].numpy()
        base = inner(dict(p, **{"pupil.phase": torch.zeros_like(p["pupil.phase"])}))[1].numpy()
        maps = []
        for k in range(len(p["pupil.phase"])):
            e = torch.zeros_like(p["pupil.phase"])
            e[k] = 1.0
            maps.append(inner(dict(p, **{"pupil.phase": e}))[1].numpy() - base)
    u, v = psf.pupil.u.numpy() / inner.na, psf.pupil.v.numpy() / inner.na
    return phase - base, np.stack(maps), u, v


def disc_zernikes(u, v, centre, radius):
    """The least-squares projector onto Noll 1-22 of a disc (objective pupil radii), and the disc's mask."""
    from uipsf.optics.zernike import zernike
    ru, rv = (u - centre[0]) / radius, (v - centre[1]) / radius
    rho, phi = np.hypot(ru, rv), np.arctan2(rv, ru)
    lit = rho <= 1
    A = np.stack([zernike(j, rho[lit], phi[lit]) for j in range(1, 23)], 1)
    return np.linalg.pinv(A), lit


def covariance(row):
    """The phase modes' covariance (rad²) from the fit's σ and correlations, in Noll order 5-11."""
    names = [g.NOLL[j] for j in JS]
    sd = np.array([row["std"][n] for n in names])
    cor = np.eye(len(names))
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            if a != b:
                cor[a, b] = row["correlations"].get(na, {}).get(nb, 0.0)
    return np.outer(sd, sd) * cor


def main():
    root, psf_dir = sys.argv[1], sys.argv[2]
    torch.set_default_dtype(torch.float64)
    rows = {json.loads(line)["file"]: json.loads(line) for line in open(os.path.join(root, "fits.jsonl"))}
    figures = os.path.join(root, "figures")
    fits = {}
    for tag, (name, extra) in SCANS.items():
        row = next(r for f, r in rows.items() if f.endswith(name))
        fits[tag] = (row, *mode_maps(os.path.join(psf_dir, name), extra, figures, tag))
    na = {t: fits[t][0]["na"] / 1.45 for t in fits}
    discs = {
        "gauss's lit disc (NA 0.95)": (np.array(fits["gauss"][0]["iris_centre"]), na["gauss"]),
        "the top-hats' lit disc (NA 1.20)": (np.array(fits["patz"][0]["iris_centre"]), na["patz"]),
    }
    out = {}
    for dname, (centre, radius) in discs.items():
        res = {}
        for tag, (row, phase, maps, u, v) in fits.items():
            P, lit = disc_zernikes(u, v, centre, radius)
            c = P @ phase[lit] / (2 * np.pi)                       # waves, Noll 1-22
            J = P @ maps[:, lit].T / (2 * np.pi)                   # d(waves)/d(coefficient, rad)
            cov = J @ covariance(row) @ J.T
            sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            beyond = np.hypot(u - row["iris_centre"][0], v - row["iris_centre"][1]) > na[tag]
            res[tag] = {"coef_nm": {j: float(c[j - 1] * WAVELENGTH) for j in range(5, 23)},
                        "sd_nm": {j: float(sd[j - 1] * WAVELENGTH) for j in range(5, 23)},
                        "unlit_share": float((lit & beyond).sum() / lit.sum())}
        out[dname] = res
    json.dump(out, open(os.path.join(root, "aberrations.json"), "w"), indent=1)
    names = {j: g.NOLL.get(j, f"Z{j}") for j in range(5, 23)}
    for dname, res in out.items():
        print(f"\n== {dname} (nm; ± Poisson)   unlit share: "
              + ", ".join(f"{t} {r['unlit_share']:.2f}" for t, r in res.items()))
        print(f"{'':12s}" + "".join(f"{t:>16s}" for t in res))
        for j in range(5, 16):
            print(f"{names[j]:12s}" + "".join(f"{r['coef_nm'][j]:+8.1f} ±{r['sd_nm'][j]:5.1f} " for r in res.values()))
    figure(out, names, os.path.join(root, "figures", "aberrations.png"))


def figure(out, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    js = list(range(5, 12))
    fig, axes = plt.subplots(1, len(out), figsize=(13, 4.2), sharey=True)
    for ax, (dname, res) in zip(axes, out.items(), strict=True):
        w = 0.8 / len(res)
        for k, (tag, r) in enumerate(res.items()):
            x = np.arange(len(js)) + (k - (len(res) - 1) / 2) * w
            ax.bar(x, [r["coef_nm"][j] for j in js], w, yerr=[2 * r["sd_nm"][j] for j in js], capsize=2,
                   label=tag + (f"  ({r['unlit_share']:.0%} unlit: extrapolated)" if r["unlit_share"] > 0.005 else ""),
                   color={"gauss": "k", "patx": "C2", "zpat29px": "C0", "patz": "C1"}[tag],
                   hatch="///" if r["unlit_share"] > 0.05 else None, alpha=0.45 if r["unlit_share"] > 0.05 else 1,
                   edgecolor="w" if r["unlit_share"] > 0.05 else None)
        ax.set_xticks(range(len(js)), [names[j] for j in js], rotation=30, fontsize=9)
        ax.axhline(0, c="0.5", lw=0.8)
        ax.set_title(f"over {dname}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("nm RMS (Noll; error bars ±2σ Poisson)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
