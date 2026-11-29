"""Simulate the kinesin preset with some settings changed, fit it as movie 6
was fitted and print the comparison (`compare.py`).

    python benchmarks/kinesin_sim/run_sim.py NAME [dotted.name=value ...]

A dotted name is the form's: ``components.0.structure.density_um2=0.2``,
``acquisition.off_2=60``.  Recipes and results go to ``$KINESIN_SIM_OUT``
(default: a ``kinesin_sim`` folder in the system's temporary folder).
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))


def settings_with(changes):
    from smappy.plugins import settings_from
    from smappy.plugins.simulate import SimulateSettings, preset_values
    values = preset_values("Kinesin tracking (two colours)")
    for key, text in changes.items():
        parts = key.split(".")
        if parts[0] == "components":
            target, name = values["components"][int(parts[1])], ".".join(parts[2:])
        else:
            target, name = values, key
        if name not in target:
            raise KeyError(f"{key}: not a setting of the preset")
        old = target[name]
        target[name] = (text if isinstance(old, str) else type(old)(float(text))
                        if old is not None else float(text))
    return settings_from(SimulateSettings, values)


def run(name, changes, seed=1):
    from smappy.plugins import Context
    from smappy.plugins.simulate import Simulate
    OUT.mkdir(parents=True, exist_ok=True)
    s = settings_with(changes)
    s.seed = seed
    s.camera.path = str(OUT / f"{name}.sim.yaml")
    t = time.time()
    Simulate().run(Context(), s)
    locs = compare.fit(s.camera.path, layout=("right-left mirrored", "left"))
    stats = compare.sim_stats(locs, s.camera.path)
    json.dump(stats, open(OUT / f"{name}.stats.json", "w"), indent=1, default=float)
    real = json.load(open(compare.HERE / "real_stats.json"))
    print(f"{name} ({time.time() - t:.0f} s)", changes)
    print(compare.table(real, {str(k): v for k, v in stats.items()}))
    for ch in (0, 1):
        print(f"   half {ch}: fits in the other laser's frames {stats[ch]['fits_in_other_frames']}"
              f" against {stats[ch]['fits_in_own_frames']} in its own;"
              f" passing {stats[ch]['classes']['passing']}; rejected {stats[ch]['classes']['rejected']}")
    return stats


if __name__ == "__main__":
    run(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
