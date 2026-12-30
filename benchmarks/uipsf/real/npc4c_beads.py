"""The bead reference of the four-colour NPC movie (BioStudies S-BSST839, `NPC4C.zip`): a dual pupil calibration
of its same-day beads, `191022_beads`, with the window's defaults.

The beads were read through the normal port and the full chip, the movie through the EM port and a region of it, so
the stacks are mirrored in x here, into the movie's orientation: Spline 3D 2C mirrors no calibration itself (it only
warns), as Spline 3D does.  The registration is in full-chip pixels, the movie's region a part of them.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_beads.py BEADS OUT_3dcal.h5
"""
import json
import sys
from dataclasses import replace
from pathlib import Path


def main():
    import numpy as np
    from smappy.calibrate.dual import DualColorSettings
    from smappy.calibrate.input import read_bead_stacks
    from smappy.calibrate.pupil import BeadSettings, OpticsSettings, bead_rois, camera_for, run_calibration

    files = sorted(str(p) for p in Path(sys.argv[1]).glob("*/*.tif"))
    camera = camera_for(files[0])                          # M2's Evolve, 5 MHz, gain 1
    camera.pixelsize_um = [0.116, 0.127]                   # the database has it square (docs/uipsf/data.md)
    stacks = [st for f in files for st in read_bead_stacks(f)]
    for st in stacks:
        st.images = np.ascontiguousarray(np.asarray(st.images)[..., ::-1])
    camera.em_on = True                                    # the orientation the images now have
    optics = OpticsSettings(NA=1.43, wavelength_nm=680.0, wavelength2_nm=680.0, n_immersion=1.516, n_medium=1.35,
                            pixel_x_nm=116.0, pixel_y_nm=127.0)
    # the lower half the main channel: in the movie it has 1100 of a molecule's 1250 photons, and in situ chooses its
    # molecules by their image in the main channel
    settings = DualColorSettings()
    settings.channels = replace(settings.channels, layout="up-down mirrored", main_channel="lower")
    rois = bead_rois(stacks, camera, dual=True, settings=settings)
    run = run_calibration(files, True, optics, BeadSettings(), camera=camera, save_to=sys.argv[2], rois=rois)
    shared, nm = run.cal.shared(), 680.0 / (2 * 3.141592653589793)
    out = dict(stacks=len(stacks), beads=len(run.rois.records), stop=run.cal.result.stop_reason,
               em_on=run.calibration.main.em_on)
    out["registration"] = np.round(np.asarray(run.calibration.transformation, float), 5).tolist()
    out["geometry"] = {k: v for k, v in run.calibration.geometry.items()
                       if isinstance(v, (str, int, float)) or k in ("regions", "mirror")}
    psf = run.cal.model.psf
    for key in ("pupil.phase", "ch1.pupil.phase"):
        if key in shared:
            values = [round(float(v) * nm, 1) for v in shared[key]]
            out[key + "_nm"] = {j: v for j, v in zip(psf.pupil.phase_modes, values, strict=True) if abs(v) > 5}
    for key in ("psf.sigma", "ch1.psf.sigma", "ch1.dz", "ch1.share", "ch1.transform"):
        if key in shared:
            out[key] = [round(float(v), 4) for v in shared[key].reshape(-1)]
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
