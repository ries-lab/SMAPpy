"""Can the molecules tell the upside-down model from the right one?  Every model scored on the same images.

`npc4c_insitu.py`'s held-out deviances may compare different molecules, since each run's rounds select and reject by
its own model.  Here the molecules are drawn once, from those the finder accepted (no overlap, no neighbour: nothing a
PSF model decided), and none is dropped afterwards: each is localised on every model from the same grid of heights and
its deviance taken over the same pixels.  Differences are per molecule, their errors by a bootstrap over blinks.  The
models are put together from the values `npc4c_insitu.jsonl` keeps (to 0.1 nm), as `run_insitu_dual` made them.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_twin.py ROIS BEADS_3dcal.h5 OUT.npz
        [--n 3000] [--score "theory 500 sign"]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REFERENCE = "theory 500"
MODELS = (REFERENCE, "theory 500 sign", "theory 500 half", "theory 900", "beads")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def difference(d, blink, rng):
    """(sum, its bootstrap error over blinks, share of molecules > 0)."""
    _, i = np.unique(blink, return_inverse=True)
    s = np.bincount(i, d)
    draws = [s[rng.integers(0, len(s), len(s))].sum() for _ in range(1000)]
    return [round(float(d.sum()), 1), round(float(np.std(draws)), 1), round(float(np.mean(d > 0)), 3)]


def learnt(row, beads, rois, device):
    """(model, its shared values) of one line of `npc4c_insitu.jsonl`."""
    import torch
    from npc4c_insitu import WAVELENGTH_NM, theory
    from smappy.calibrate.depth import resolved_medium
    from smappy.calibrate.insitu_dual import _optics
    from smappy.calibrate.pupil import BeadSettings

    from uipsf.model.build import held_from
    from uipsf.model.channels import view
    from uipsf.workflows import insitu_model, start_values
    strength = -1.0 if "sign" in row["run"] else 0.5 if "half" in row["run"] else 1.0
    start = beads if row["run"].startswith("beads") else theory(beads, strength)
    spec = BeadSettings.from_options(start.options).psf
    spec = spec.__class__(**{**vars(spec), "zernike_order": 6})
    held = []
    for c in range(2):
        psf = start.model.channels[c].psf
        held.append(held_from(psf.describe(view(start.shared, c)), 6, psf.grid.optics.wavelength_nm, every=False,
                              source="the start model"))
    spec = spec.__class__(**{**vars(spec), "magnitude": held[0].kind})
    H = np.asarray(rois.transform.transformation, float)
    roi = int(rois.units.regions.shape[-1])
    n = resolved_medium(start, 1.35)
    model = insitu_model([_optics(start.model, c, n) for c in range(2)], spec, (roi, roi), row["focus_nm"],
                         device=device, held=held, fit_focus=True, transforms=[None, H / H[2, 2]],
                         channel_options=[{"fit_transform": False, "fit_dz": True, "dz_nm": row["dz_nm"],
                                           "share": row["share"], "share_per_emitter": True}])
    shared = {k: torch.as_tensor(v).detach().clone() for k, v in start_values(model, start).items()}
    put = {"geometry.focus": row["focus_nm"], "ch1.dz": row["dz_nm"]}
    for c, p in enumerate(("", "ch1.")):
        put[p + "psf.sigma"] = row["blur_nm"][c]
        modes = model.channels[c].psf.pupil.phase_modes
        kept = {int(j): v for j, v in row[f"phase{c}_nm"].items()}
        assert set(modes) == set(kept), (modes, kept)
        put[p + "pupil.phase"] = [kept[j] * 2 * np.pi / WAVELENGTH_NM for j in modes]
    for k, v in put.items():
        old = shared.get(k)
        shape = old.shape if old is not None else np.shape(v)
        shared[k] = torch.as_tensor(np.broadcast_to(np.asarray(v, float), shape).copy())
    dtype = model.psf.grid.rho.dtype
    return model, {k: v.to(device=device, dtype=dtype) for k, v in shared.items()}


def main():
    p = argparse.ArgumentParser()
    for a in ("rois", "beads", "out"):
        p.add_argument(a)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--score", choices=MODELS, help="score this model alone, kept beside OUT (one process each)")
    args = p.parse_args()
    import torch
    from smappy.calibrate import depth
    from smappy.calibrate.dual import load_dual_color_calibration

    from uipsf.workflows.insitu_rounds import FOCUS_SEARCH_NM, FOCUS_SEARCH_STEP_NM, localise_units
    rois = pickle.loads(Path(args.rois).read_bytes())
    u, rng = rois.units, np.random.default_rng(0)
    fine = np.flatnonzero([r is None for r in u.reason])
    held = np.asarray(rois.ids("held out"), int)
    rest = np.setdiff1d(fine, held)
    ids = np.sort(np.r_[held, rng.choice(rest, min(args.n, len(rest)), replace=False)])
    pixels, blink = rois.masked_pixels(ids), np.asarray(u.blink)[ids]
    heights = np.arange(FOCUS_SEARCH_NM[0], FOCUS_SEARCH_NM[1] + 1, FOCUS_SEARCH_STEP_NM)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(fine)} accepted by the finder, {len(ids)} scored, {len(held)} held out; heights {heights[[0, -1]]}")
    rows = {r["run"]: r for r in map(json.loads, (RESULTS / "npc4c_insitu.jsonl").read_text().splitlines())}
    loaded = depth.model_of(load_dual_color_calibration(args.beads).main, channels=2)
    beads = SimpleNamespace(model=loaded.model, options=loaded.options,
                            shared=loaded.shared() if callable(loaded.shared) else loaded.shared)
    dev, h, photons = {}, {}, {}
    for name in [args.score] if args.score else MODELS:
        kept = Path(args.out).with_suffix(f".{name.replace(' ', '_')}.npz")
        if kept.exists():
            q = np.load(kept)
            assert np.array_equal(q["ids"], ids), f"{kept} scored other molecules"
            dev[name], h[name], photons[name] = q["dev"], q["h"], q["n"]
            continue
        model, shared = learnt(rows[name], beads, rois, device)
        _, noise = rois.batch(ids=ids[:1])
        parts = [localise_units(model, shared, rois, ids[i:i + 1000], noise, heights)
                 for i in range(0, len(ids), 1000)]
        dev[name] = np.concatenate([np.asarray(q["deviance"], float) for q in parts]) * pixels
        h[name] = np.concatenate([q["h"] for q in parts])
        photons[name] = np.concatenate([q["photons"] for q in parts])
        print(name, "deviance", round(float(np.nansum(dev[name]))), "not finite", int((~np.isfinite(dev[name])).sum()),
              flush=True)
        np.savez(kept, ids=ids, dev=dev[name], h=h[name], n=photons[name])
    if args.score:
        return
    np.savez(args.out, ids=ids, held=np.isin(ids, held), blink=blink, pixels=pixels,
             **{f"{k}_{m}".replace(" ", "_"): v[m]
                for k, v in (("dev", dev), ("h", h), ("n", photons)) for m in MODELS})
    ok = np.all([np.isfinite(v) for v in dev.values()], 0)
    for name in MODELS[1:]:
        d = dev[name] - dev[REFERENCE]                       # > 0: the reference explains the molecule better
        row = dict(model=name, against=REFERENCE, n=int(ok.sum()), all=difference(d[ok], blink[ok], rng),
                   held_out=difference(d[ok & np.isin(ids, held)], blink[ok & np.isin(ids, held)], rng))
        trimmed = ok & (np.abs(d) <= np.quantile(np.abs(d[ok]), 0.98))
        row["without_2pct_largest"] = difference(d[trimmed], blink[trimmed], rng)
        e = np.quantile(h[REFERENCE][ok], np.linspace(0, 1, 7))
        row["by_height"] = [[round(float(a)), round(float(b)), *difference(d[q], blink[q], rng)]
                            for a, b in zip(e[:-1], e[1:], strict=True)
                            for q in [ok & (h[REFERENCE] >= a) & (h[REFERENCE] <= b)]]
        print(json.dumps(row), flush=True)
        with (RESULTS / "npc4c_twin.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
