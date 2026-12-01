"""The movies the tracklet-joining arms are scored on (`joining.py`): the
kinesin preset simulated as RESULTS.md's base1, base2 and slow1, and movie 6,
each as its dynamic layer (N = 40) fitted with the 7 px box at cutoff 1.2 --
RESULTS.md §6's "dynamic layer's usual fits".

    python benchmarks/kinesin_sim/joining_data.py base1|base2|slow1|real6

Writes ``<name>.sim.yaml`` and its frames (simulations), ``<name>_dyn40.tif``
and ``<name>_dyn40_c1.2.locs.hdf5`` to ``$KINESIN_SIM_OUT``.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))
N = 40
SIMS = {"base1": ({}, 1), "base2": ({}, 2),
        "slow1": ({"components.0.molecules.speed_um_s": "0.2",
                   "components.0.molecules.speed_std_um_s": "0.1"}, 1)}


def simulated(name):
    import dynamic
    from run_sim import settings_with

    from smappy.io.formats import save
    from smappy.plugins import Context
    from smappy.plugins.simulate import Simulate
    changes, seed = SIMS[name]
    recipe = OUT / f"{name}.sim.yaml"
    if not recipe.exists():
        s = settings_with(changes)
        s.seed = seed
        s.camera.path = str(recipe)
        Simulate().run(Context(), s)
    movie = OUT / f"{name}_dyn{N}.tif"
    if not movie.exists():
        dynamic.dynamic_movie(recipe, N, movie)
    locs = dynamic.fit(movie, recipe, 7, 1.2)
    save(locs, str(OUT / f"{name}_dyn{N}_c1.2.locs.hdf5"))


def real6():
    import compare
    import real_dynamic as RD

    from smappy.io.formats import save
    movie = OUT / f"real6_dyn{N}.tif"
    if not movie.exists():
        RD.dynamic_movie(compare.MOVIE, N, movie)
    save(RD.fit(movie, True), str(OUT / f"real6_dyn{N}_c1.2.locs.hdf5"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1]
    real6() if name == "real6" else simulated(name)
    print("done", name, flush=True)
