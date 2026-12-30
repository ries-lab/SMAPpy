"""How far in situ without beads can be trusted: Spline 3D with *PSF model* = *in situ*, *start from* = the
microscope's optics in theory, on real movies, with one thing at a time about the start or the data made wrong.

    PYTHONPATH=src python benchmarks/uipsf/real/insitu_nobeads.py OUT [DATASET ...] [--runs NAME ...] [--list]

Data sets (each has a reference that needed no theory):

* ``tubulin`` -- uiPSF's Zenodo `1ch_smlm_tubulin` (record 10602740): a deformable mirror's vertical astigmatism,
  silicone immersion, matched sample, 1.5 µm deep, a microscope not in the database.  Reference: uiPSF v1's in situ
  phases (docs/uipsf/architecture.md), in rad, and the nominal run's z.
* ``jan``, ``sep`` -- M2, the cells of `insitu_theory_m2.py`, with a bead calibration of their own day: the
  reference is *in situ* from those beads.
* ``dm_N_M`` -- the uiPSF paper's figure 3 (Zenodo 10823244, `Fig3_DM.zip`): the tubulin sample's microscope with one
  Zernike mode (n, m) put on by the mirror.  How much was put on is not in the record, so what is asked is whether the
  named mode stands out of the phase learnt (``applied_nm`` against ``largest_other_nm``), not its size.
* ``nup96_5um`` -- the same record's `Fig3_nup96_zpos5um.zip`: oil immersion 5 µm into water, no reference.

Runs: ``nominal`` (what the microscope's entry says), then one change each -- the astigmatism's size and sign,
none at all, the NA, the emission, the sample's index, γ -- fewer frames, other frames, and another Zernike order.
A learnt model the checks refuse is still recorded (``learnt``), so a wrong start that was caught reads apart from
one that was not.  Rows go to ``benchmarks/uipsf/results/insitu_nobeads.jsonl``.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insitu_theory_m2 import error_columns, pairs  # noqa: E402

DATA = Path(os.environ.get("SMAPPY_INSITU_DATA", os.path.expanduser("~/netfit/data/insitu")))
BEADS = Path(os.environ.get("SMAPPY_INSITU_BEADS", os.path.expanduser("~/netfit/insitu_out/m2")))
# v1's phases, rad, by Noll index (its table in docs/uipsf/architecture.md, "M5 on real data")
V1_TUBULIN = {5: 0.122, 6: 0.852, 7: -0.039, 11: -0.076, 16: -0.097, 17: -0.061}

DATASETS = {
    "tubulin": dict(movie=DATA / "zenodo/1ch_smlm_tubulin", wavelength=670.0, medium=1.406, beads=None,
                    depth_nm=1500.0,            # as recorded; no molecules on the coverslip to find it from
                    camera=dict(conversion=0.7471, offset=100.0, pixelsize_um=0.108, em_on=False, read_noise_e=1.5),
                    # the mirror's 1 rad of Noll 6 as set, in nm of wavefront: 670 / 2 pi
                    values=dict(NA=1.35, n_immersion=1.406, pixel_nm=[108.0, 108.0], astigmatism_nm=106.6,
                                wavelength_nm=670.0)),
    "jan": dict(movie=DATA / "m2/260105_AA_CLTA-B-SNAP_AF647_C8_638i75_UVi20_25ms_3D_1", wavelength=680.0,
                medium=None, beads=BEADS / "jan_beads_3dcal.h5", camera={}, values=dict(wavelength_nm=680.0)),
    "sep": dict(movie=DATA / "m2/260917_AA_CLC-SNAP-BG-5xR2_Cy3B_561i20_PCAD_3D_200ms_1", wavelength=590.0,
                medium=None, beads=BEADS / "sep_beads_3dcal.h5", camera={}, values=dict(wavelength_nm=590.0)),
}
DM = Path(os.environ.get("SMAPPY_INSITU_DM", "/tmp/ries_insitu"))
#: the mirror's modes fetched, (n, m) -> Noll; the sign of m in the folders and the file names disagrees for some
DM_MODES = {(2, 2): (6, 5), (3, 1): (8, 7), (4, 0): (11,), (6, 0): (22,), (3, 3): (10, 9), (4, 2): (12, 13)}
for (_n, _m), _noll in DM_MODES.items():
    DATASETS[f"dm_{_n}_{_m}"] = dict(DATASETS["tubulin"], movie=DM / f"dm/depth_1p5um_zernike_{_n}_{_m}_-1_1",
                                     applied=_noll)
DATASETS["nup96_5um"] = dict(
    movie=DM / "nup96_5um", wavelength=680.0, medium=1.335, beads=None, depth_nm=5000.0,
    camera=dict(conversion=0.05, offset=398.6, pixelsize_um=(0.127, 0.116), em_on=False, read_noise_e=1.5),
    values=dict(NA=1.43, n_immersion=1.516, pixel_nm=[127.0, 116.0], astigmatism_nm=54.0, wavelength_nm=680.0))
# name: changes -- ``scale`` / ``add`` on the entry's values, or a setting of the fit
RUNS = {
    "beads": dict(start="beads"),
    "nominal": {},
    "edge": dict(focus="edge"),                 # tubulin: a coverslip looked for where there is none
    "first half": dict(frames=0.5),             # two independent halves: what the choice of molecules moves
    "second half": dict(frames=0.5, first=0.5),
    "astig x0.5": dict(scale=dict(astigmatism_nm=0.5)),
    "astig x1.5": dict(scale=dict(astigmatism_nm=1.5)),
    "astig x2": dict(scale=dict(astigmatism_nm=2.0)),
    "astig 0": dict(scale=dict(astigmatism_nm=0.0)),
    "astig sign": dict(scale=dict(astigmatism_nm=-1.0)),
    "NA -0.05": dict(add=dict(NA=-0.05)),
    "NA +0.03": dict(add=dict(NA=0.03)),
    "wavelength -20": dict(add=dict(wavelength_nm=-20.0)),
    "wavelength +20": dict(add=dict(wavelength_nm=20.0)),
    "index +0.02": dict(index=0.02),
    "index -0.02": dict(index=-0.02),
    "gamma nominal": dict(gamma=0.36),
    "frames 500": dict(frames=500),
    "frames 1000": dict(frames=1000),
    "frames 2500": dict(frames=2500),
    "order 4": dict(order=4),
    "order 8": dict(order=8),
    # a depth typed wrong, where one is typed: what of it the phase takes up, and what is left in z
    "depth x0": dict(depth=0.0),
    "depth x0.5": dict(depth=0.5),
    "depth x1.5": dict(depth=1.5),
    # a start with spherical aberration: whether a small one learnt from none is the optimum or where it stuck
    "spherical +100": dict(phase={"11": 100.0}),
    "spherical -100": dict(phase={"11": -100.0}),
    "spherical2 +100": dict(phase={"22": 100.0}),
    "spherical2 -100": dict(phase={"22": -100.0}),
}


def described(auto) -> dict:
    """The learnt pupil: its phase in nm by Noll index, its γ and blur."""
    psf = auto.drawn.model.channels[0].psf
    d = psf.describe(auto.drawn.shared)
    return {k: ({n: round(float(v), 2) for n, v in d[k].items()} if isinstance(d[k], dict) else d[k])
            for k in ("phase_nm", "gamma", "sigma_nm") if k in d}


def against(a, b) -> dict:
    """``b``'s z against ``a``'s on the localizations both found: the median difference, the scale (the slope of a
    robust line through z_b against z_a, 1 where the depth is not stretched) and the scatter about that line."""
    from scipy.spatial import cKDTree
    big = 1e6
    pa, pb = (np.c_[np.asarray(t["x_nm"], float), np.asarray(t["y_nm"], float),
                    np.asarray(t["frame"], float) * big] for t in (a, b))
    bright = np.asarray(a["photons"]) > 500
    d, j = cKDTree(pb).query(pa[bright], distance_upper_bound=50.0)
    ok = np.isfinite(d)
    za, zb = np.asarray(a["z_nm"], float)[bright][ok], np.asarray(b["z_nm"], float)[j[ok]]
    lo, hi = np.percentile(za, [5, 95])
    keep = np.isfinite(za) & np.isfinite(zb) & (za > lo) & (za < hi)
    za, zb = za[keep], zb[keep]
    if len(za) < 100:
        return {"matched": int(len(za))}
    use = np.ones(len(za), bool)
    for _ in range(10):
        slope, offset = np.polyfit(za[use], zb[use], 1)
        r = zb - slope * za - offset
        s = 1.4826 * np.median(np.abs(r[use] - np.median(r[use])))
        use = np.abs(r) < 3 * s
    return {"matched": int(len(za)), "share": round(len(za) / max(1, bright.sum()), 3),
            "bias_nm": round(float(np.median(zb - za)), 1), "scale": round(float(slope), 4),
            "sd_nm": round(float(s), 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("datasets", nargs="*", default=list(DATASETS))
    p.add_argument("--runs", nargs="*", default=list(RUNS))
    p.add_argument("--frames", type=int, default=10000)
    p.add_argument("--note", default="")
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import smappy.microscope_db as db
    from smappy.calibrate import depth, insitu_run, microscope_psf
    from smappy.plugins import Context
    from smappy.plugins.fit import (
        CameraSettings,
        OutputSettings,
        SourceSettings,
        SplineFit,
        SplineFitSettings,
        SplineModelSettings,
    )

    from uipsf.device import default_device
    results = Path(__file__).resolve().parents[1] / "results" / "insitu_nobeads.jsonl"
    db.pupil_of = lambda summary: None                      # a microscope that keeps no pupil
    gamma_of, own_scope, judge = db.gamma_of, SplineFit._scope, depth.judged
    both, order_of, theory = {}, insitu_run.block_order, microscope_psf.theory_pupil

    def judged(first, second, learn, progress=None):
        both.update(first=first, second=second)
        return judge(first, second, learn, progress)
    depth.judged = judged

    from smappy.io.hdf5 import load_localizations
    for name in args.datasets:
        data = DATASETS[name]
        movie = sorted(data["movie"].rglob("*.ome.tif"))[0]
        for run in args.runs:
            change = RUNS[run]
            if (change.get("start") == "beads" and data["beads"] is None
                    or ("depth" in change or change.get("focus") == "edge") and not data.get("depth_nm")):
                continue

            def scope(self, settings, data=data, change=change):
                if data["beads"] is None:
                    found, em = {"name": "DM_Li", "states": {}, "values": {}}, False
                else:
                    found, em = own_scope(self, settings)
                values = {**found["values"], **data["values"]}
                for key, f in change.get("scale", {}).items():
                    values[key] = values[key] * f
                for key, a in change.get("add", {}).items():
                    values[key] = values[key] + a
                # the emission is the main arm's where the entry gives one (`microscope_db.emission_of`), the value else
                arms = [{**c, "wavelength_nm": values["wavelength_nm"]} if c.get("wavelength_nm") is not None else c
                        for c in found.get("channels") or []]
                return {**found, "values": values, "channels": arms}, em
            SplineFit._scope = scope

            def pupil(summary, wavelength_nm, change=change):
                found = theory(summary, wavelength_nm)
                return {**found, "phase_nm": {**found["phase_nm"], **change.get("phase", {})}}
            microscope_psf.theory_pupil = pupil
            db.gamma_of = ((lambda s, w=None, g=change["gamma"]: (g, None, "typed")) if "gamma" in change
                           else gamma_of)
            frames = change.get("frames", args.frames)
            frames = int(frames * args.frames) if frames <= 1 else frames
            start = int(change.get("first", 0) * args.frames)
            index = (data["medium"] or 1.33) + change.get("index", 0.0)
            path = out / f"{name}_{run.replace(' ', '_')}_locs.hdf5"
            beads = change.get("start") == "beads"
            s = SplineFitSettings(
                source=SourceSettings(path=str(movie), start=start, stop=start + frames),
                camera=CameraSettings(**data["camera"]), output=OutputSettings(path=str(path)),
                model=SplineModelSettings(source="insitu", start_from="file" if beads else "microscope",
                                          calibration=str(data["beads"]) if beads else "", learn="phase",
                                          learn_order=change.get("order"), medium="typed", sample_index=index,
                                          **(dict(focus="typed", focus_nm=data["depth_nm"] * change.get("depth", 1.0))
                                             if data.get("depth_nm") and "focus" not in change
                                             else dict(focus="edge"))))
            both.clear()
            # nothing learnt by another run is taken again: what is kept is keyed by the movie and the start, not
            # by the frames or by what is changed here -- and nothing goes into the user's configuration
            os.environ["SMAPPY_CONFIG_DIR"] = str(out / "config" / run.replace(" ", "_"))
            depth._FOUND.clear()
            # in situ takes its molecules from the whole movie whatever frames are fitted: here from these alone
            insitu_run.block_order = lambda n, size, a=start, m=frames: [a + b for b in order_of(min(n - a, m), size)]
            ctx = Context(progress=lambda text: None)
            t = time.time()
            row = dict(dataset=name, run=run, frames=frames, device=str(default_device()), note=args.note)
            try:
                result = SplineFit().run(ctx, s)
                locs, second, first = result.locs, both.get("second"), both.get("first")
                kept = not first.fallback
                row.update(localizations=int(len(locs)), kept=bool(kept),
                           focus_nm=round((second if kept else first).focus_nm, 1),
                           learnt_focus_nm=round(second.focus_nm, 1), first_focus_nm=round(first.focus_nm, 1),
                           learnt_below=None if second.below is None else round(second.below, 4),
                           learnt=described(second), heldout=first.heldout,
                           heldout_molecules=int(len(first.result.rois.ids("held out"))),
                           blink_pairs=pairs(locs, error_columns(locs.columns)),
                           logl_rel=round(float(np.nanmedian(locs["logl_rel"])), 4)
                           if "logl_rel" in locs.columns else None,
                           z_percentiles=[round(float(v)) for v in
                                          np.nanpercentile(locs["z_nm"], [5, 25, 50, 75, 95])],
                           warnings=[str(w) for w in getattr(ctx, "warnings", [])])
                for ref in ("beads", "nominal"):
                    r = out / f"{name}_{ref}_locs.hdf5"
                    if ref != run and r.exists() and start == 0:
                        row[f"against_{ref}"] = against(load_localizations(r), locs)
                if data.get("applied"):
                    nm = {int(n): float(v) for n, v in row["learnt"]["phase_nm"].items()}
                    row["applied_nm"] = {n: nm.get(n) for n in data["applied"]}
                    other = {n: v for n, v in nm.items() if n not in data["applied"]}
                    top = max(other, key=lambda n: abs(other[n]))
                    row["largest_other_nm"] = {top: other[top]}
                if name == "tubulin":
                    k = 2 * np.pi / 670.0
                    got = {n: float(row["learnt"]["phase_nm"].get(str(n), row["learnt"]["phase_nm"].get(n, 0.0))) * k
                           for n in V1_TUBULIN}
                    row["rad"] = {n: round(v, 3) for n, v in got.items()}
                    row["rms_to_v1_rad"] = round(float(np.sqrt(np.mean([(got[n] - v) ** 2
                                                                        for n, v in V1_TUBULIN.items()]))), 4)
            except Exception as error:  # noqa: BLE001 -- a start that cannot be learnt from is a result
                row["error"] = f"{type(error).__name__}: {error}"
            row["minutes"] = round((time.time() - t) / 60, 2)
            print(json.dumps(row, default=str), flush=True)
            with results.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")


if __name__ == "__main__":
    main()
