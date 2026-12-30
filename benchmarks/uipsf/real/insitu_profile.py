"""Do a movie's molecules determine the focus?  In situ with the focus held at a series of values, the phase learnt at
each, all scored on the same molecules held out.

A free in situ run ends at one focus; it does not say how much worse another would have been.  Focus, spherical
aberration and the molecules' heights trade, so a movie can be explained nearly as well over hundreds of
nanometres -- and which point a fit ends at is then the optimiser's (M2 Sep: 568 nm with November 2026's, 1070 nm
with December's).  A row per focus: the held-out deviance, the share of molecules under the coverslip, the
phase.  ``free:edge`` and ``free:first`` leave the focus free, started at the coverslip's edge or at the focus
learnt alone (what `depth.insitu_focus` does from a bead model).

    python benchmarks/uipsf/real/insitu_profile.py OUT sep --beads FOLDER --focus 150 300 450 free:edge
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "insitu_profile.jsonl"


class Done(Exception):
    pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("dataset")
    p.add_argument("--beads", required=True)
    p.add_argument("--focus", nargs="+", default=["150", "300", "450", "600", "750", "900", "1100", "1300"])
    p.add_argument("--note", default="")
    args = p.parse_args()

    import numpy as np
    import torch
    from smappy.calibrate import depth
    from smappy.calibrate.insitu import InSituSettings
    from smappy.calibrate.insitu_run import InSituModelSettings, heldout_deviance

    from uipsf.workflows.insitu_rounds import FOCUS_SEARCH_NM, FOCUS_SEARCH_STEP_NM, localise_units

    def profile(cal, paths, camera, n_med=None, focus_nm=None, progress=None, cancel=None, order=None, **_):
        edge, detection = focus_nm, InSituSettings()
        rounds = InSituModelSettings().max_rounds
        first = depth._insitu(cal, paths, camera, n_med, edge, "blur", detection, 2, None, cancel)
        rois = first.result.rois
        n = len(rois.ids("held out"))
        rows = [("focus alone", first, 0.0)]
        # the same molecules on every model, those held out first: each one's height and deviance, since a sum over the
        # molecules is a few badly fitted ones' (Sep's jumped by 40 nats each between neighbouring focuses)
        ids = np.concatenate([rois.ids("held out"), rois.ids("used")[:600]])
        _, noise = rois.batch(ids=ids[:1])
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)

        def each(name, found):
            model = found.result.model
            dtype = model.psf.grid.rho.dtype
            shared = {k: torch.as_tensor(v).detach().to(dtype) for k, v in found.result.cal.shared().items()}
            got = localise_units(model, shared, rois, ids, noise,
                                 np.arange(FOCUS_SEARCH_NM[0], FOCUS_SEARCH_NM[1] + 1, FOCUS_SEARCH_STEP_NM))
            pixels = np.asarray(rois.units.masks[ids], bool).reshape(len(ids), -1).sum(1)
            np.savez(folder / f"{args.dataset}_{name}_{found.focus_nm:.0f}.npz".replace(":", "_").replace(" ", "_"),
                     ids=ids, n_heldout=n, h=got["h"], sd_h=got["sd_h"], photons=got["photons"],
                     nats=np.asarray(got["deviance"], float) * pixels / 2, focus_nm=found.focus_nm)

        def write(name, found, minutes):
            shared = found.result.cal.shared()
            pupil = found.result.model.psf.pupil
            nm = found.result.model.psf.grid.optics.wavelength_nm / (2 * 3.141592653589793)
            fit = found.result.cal.result
            phase = zip(pupil.phase_modes, shared["pupil.phase"], strict=True)
            row = dict(dataset=args.dataset, run=name, note=args.note, edge_nm=round(edge, 1),
                       focus_nm=round(found.focus_nm, 1), heldout=heldout_deviance(found.result), n_heldout=n,
                       below=None if found.below is None else round(found.below, 4), blur_nm=round(found.blur_nm, 1),
                       n=found.n, stop=fit.stop_reason, remaining=round(float(fit.remaining), 2),
                       phase_nm={} if name == "focus alone" else
                       {j: round(float(v) * nm, 1) for j, v in phase},
                       minutes=round(minutes, 1))
            print(json.dumps(row), flush=True)
            RESULTS.parent.mkdir(exist_ok=True)
            with RESULTS.open("a") as f:
                f.write(json.dumps(row) + "\n")
        for r in rows:
            write(*r)
            each(r[0], r[1])
        for what in args.focus:
            t0 = time.time()
            free = what.startswith("free:")
            at = (edge if what == "free:edge" else first.focus_nm) if free else float(what)
            found = depth._insitu(cal, paths, camera, n_med, at, "phase", detection, rounds, None, cancel, rois=rois,
                                  hold_focus=not free, order=order)
            write(what if free else "held", found, (time.time() - t0) / 60)
            each(what if free else "held", found)
        raise Done

    depth.insitu_focus = profile
    sys.path.insert(0, str(HERE))
    import insitu_theory_m2
    sys.argv = ["insitu_theory_m2.py", args.out, args.dataset, "--runs", "beads/phase", "--beads", args.beads]
    try:
        insitu_theory_m2.main()
    except Done:
        pass


if __name__ == "__main__":
    main()
