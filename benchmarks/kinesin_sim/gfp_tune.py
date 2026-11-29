"""The kinesin preset against movie 6 with the 7 px box, raw and in the
dynamic layer (`dynamic.py`), as `real_dynamic.py` measured the movie: one
simulation with some settings changed (`run_sim.settings_with`), both fits
counted by `compare.sim_stats`, the ratios to movie 6 printed.

    python benchmarks/kinesin_sim/gfp_tune.py NAME [dotted.name=value ...]

Needs ``real6_dyn40.json`` from `real_dynamic.py` in ``$KINESIN_SIM_OUT``.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import dynamic
import run_sim

N = 40
ROWS = ("locs_per_frame_um2", "photons_median", "background_median", "pass_share",
        "track_length_median", "linked_share", "walkers_per_100um2",
        "walkers_shuffled_per_100um2", "fading_last_over_first")


def table(real, sim):
    lines = [f"{'':30s} {'GFP real':>9s} {'sim':>8s} {'ratio':>6s}   {'red real':>9s} {'sim':>8s} {'ratio':>6s}"]
    for layer in ("raw_roi7", f"dyn{N}_roi7"):
        lines.append(layer)
        for k in ROWS:
            cells = []
            for ch in ("0", "1"):
                a, b = real[layer][ch][k], sim[layer][ch][k]
                cells.append(f"{a:9.3g} {b:8.3g} {b / a if a else float('nan'):6.2f}")
            lines.append(f"  {k:28s} " + "   ".join(cells))
    return "\n".join(lines)


def run(name, changes, seed=1):
    from smappy.plugins import Context
    from smappy.plugins.simulate import Simulate
    out = run_sim.OUT
    out.mkdir(parents=True, exist_ok=True)
    s = run_sim.settings_with(changes)
    s.seed = seed
    recipe = out / f"{name}.sim.yaml"
    s.camera.path = str(recipe)
    t = time.time()
    from smappy.io.formats import load, save
    raw_path = out / f"{name}_raw7.locs.hdf5"
    if changes or not recipe.exists():      # the unchanged preset is simulated once
        Simulate().run(Context(), s)
        raw_path.unlink(missing_ok=True)
    result = {}
    if raw_path.exists():
        raw = load(str(raw_path))
    else:
        raw = dynamic.fit(recipe, recipe, 7, 1.2)
        save(raw, str(raw_path))
    result["raw_roi7"] = compare.sim_stats(raw, recipe)
    dyn_path = out / f"{name}_dyn{N}.tif"
    dynamic.dynamic_movie(recipe, N, dyn_path)
    dyn = dynamic.fit(dyn_path, recipe, 7, 1.2)
    result[f"dyn{N}_roi7"] = compare.sim_stats(dyn, recipe)
    js = json.loads(json.dumps(result, default=float))
    with open(out / f"{name}.tune.json", "w") as fh:
        json.dump(js, fh, indent=1)
    with open(out / f"real6_dyn{N}.json") as fh:
        real = json.load(fh)
    print(f"{name} ({time.time() - t:.0f} s)", changes)
    print(table(real, js))
    for layer in ("raw_roi7", f"dyn{N}_roi7"):
        for ch in ("0", "1"):
            c = js[layer][ch]["classes"]
            print(f"   {layer} half {ch}: passing {c['passing']}  rejected {c['rejected']}")
    return js


if __name__ == "__main__":
    run(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
