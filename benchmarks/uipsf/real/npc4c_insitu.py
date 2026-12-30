"""Two-channel in situ without a bead calibration, on the four-colour NPC movie (BioStudies S-BSST839; Li et al.'s
global fitting data): what SMAPpy does not offer yet (Spline 3D 2C's in situ starts from beads), tried here.

Every run learns from the same molecules:

* ``beads``, ``beads blur``: from the same-day beads' two pupils (`npc4c_beads.py`), the phase learnt or held;
* ``theory F``: from no bead at all -- each channel's pupil the optics in theory (astigmatism alone, at a typed
  strength), no offset between the channels in z, the registration measured from the movie by Gaussian 2D 2C --
  with the focus started at F nm;
* ``theory F sign``, ``theory F half``: the same with the astigmatism's sign wrong, or half its strength.

The bead calibration is read in a theory run only for the shape of the model: every shared value is written over.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_insitu.py MOVIE BEADS_3dcal.h5 MOVIE_2ct.h5 OUT [--runs ...]
"""
import argparse
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

RUNS = ["beads blur", "beads", "theory 500", "theory 200", "theory 900", "theory 500 half", "theory 500 sign"]
ASTIGMATISM_NM, GAMMA, BLUR_NM, WAVELENGTH_NM = -54.0, 0.2, 40.0, 680.0


def theory(start, sign: float = 1.0):
    """``start`` (the dual bead model) with every learnt value replaced by what theory says."""
    import torch
    shared = {k: torch.as_tensor(v).clone() for k, v in start.shared.items()}
    rad = 2 * 3.141592653589793 / WAVELENGTH_NM
    for c, p in enumerate(("", "ch1.")):
        modes = start.model.channels[c].psf.pupil.phase_modes
        shared[p + "pupil.phase"] = torch.tensor([sign * ASTIGMATISM_NM * rad if j == 6 else 0.0 for j in modes],
                                                 dtype=shared[p + "pupil.phase"].dtype)
        shared[p + "pupil.gamma"].fill_(GAMMA)
        shared[p + "psf.sigma"].fill_(BLUR_NM)
        shared[p + "pupil.ring_h"].fill_(0.0)
    shared["ch1.dz"].fill_(0.0)
    shared["ch1.share"].fill_(0.5)
    return SimpleNamespace(model=start.model, shared=shared, options=start.options)


def main():
    p = argparse.ArgumentParser()
    for name in ("movie", "beads", "map", "out"):
        p.add_argument(name)
    p.add_argument("--runs", nargs="*", default=RUNS)
    p.add_argument("--rois", default="", help="the molecules chosen, kept here and read again: a second machine "
                                              "then needs no movie (a pickle: only one this script wrote)")
    p.add_argument("--focus", type=float, default=0.0, help="where the bead runs' focus starts, nm (0: estimated)")
    p.add_argument("--molecules", type=int, default=2000)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    from smappy.calibrate import depth
    from smappy.calibrate.dual import load_dual_color_calibration, save_dual_color_calibration, with_registration
    from smappy.calibrate.insitu import InSituSettings
    from smappy.calibrate.insitu_dual import dual_movie_rois
    from smappy.calibrate.insitu_run import InSituModelSettings, heldout_deviance
    from smappy.calibrate.pupil import camera_for
    from smappy.plugins.fit import ChannelTransformSettings
    camera = None
    if not (args.rois and Path(args.rois).exists()):
        camera = camera_for(args.movie)
        camera.pixelsize_um = [0.116, 0.127]
    beads = load_dual_color_calibration(args.beads)
    own = with_registration(beads, ChannelTransformSettings(map="file", path=args.map).load())
    loaded = depth.model_of(beads.main, channels=2)
    values = loaded.shared() if callable(loaded.shared) else loaded.shared
    start = SimpleNamespace(model=loaded.model, shared=values, options=loaded.options)
    settings = InSituSettings(molecules=args.molecules)
    if args.rois and Path(args.rois).exists():
        rois = pickle.loads(Path(args.rois).read_bytes())
    else:
        rois = dual_movie_rois([args.movie], own, settings, camera)
        if args.rois:
            Path(args.rois).write_bytes(pickle.dumps(rois))
    print(f"{len(rois.ids('used'))} molecules used, {len(rois.ids('held out'))} held out", flush=True)
    results = Path(__file__).resolve().parents[1] / "results" / "npc4c_insitu.jsonl"
    rounds = InSituModelSettings().max_rounds
    for run in args.runs:
        word = run.split()
        bead = word[0] == "beads"
        learn = "blur" if "blur" in word else "phase"
        t = time.time()
        # the phase from the beads starts at the focus the beads' aberrations found, as the product's does
        first = float(word[1]) if not bead else args.focus or None
        strength = -1.0 if "sign" in word else 0.5 if "half" in word else 1.0
        found = depth._insitu_dual(beads if bead else own, start if bead else theory(start, strength),
                                   [args.movie], camera, 1.35, first, learn,
                                   settings, rounds, False, True, None, None, rois=replace(rois))
        s, nm = found.drawn.shared, WAVELENGTH_NM / (2 * np.pi)
        row = dict(run=run, focus_nm=round(found.focus_nm, 1), below=found.below,
                   minutes=round((time.time() - t) / 60, 1),
                   heldout=float(heldout_deviance(found.result)), n_heldout=len(rois.ids("held out")),
                   dz_nm=round(float(s["ch1.dz"]), 1), share=round(float(s["ch1.share"]), 3),
                   blur_nm=[round(float(s[k].mean()), 1) for k in ("psf.sigma", "ch1.psf.sigma")],
                   gamma=[round(float(s[k]), 3) for k in ("pupil.gamma", "ch1.pupil.gamma")
                          if k in s], stop=found.result.cal.result.stop_reason)
        for c, k in enumerate(("pupil.phase", "ch1.pupil.phase")):
            modes = found.result.model.channels[c].psf.pupil.phase_modes
            if k in s:
                row[f"phase{c}_nm"] = {j: round(float(v) * nm, 1) for j, v in zip(modes, s[k], strict=True)}
        save_dual_color_calibration(out / (run.replace(" ", "_") + "_3dcal.h5"), found.spline, overwrite=True)
        line = json.dumps(row)
        print(line, flush=True)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
