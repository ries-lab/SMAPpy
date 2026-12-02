"""One network for both halves of the split chip, or one per half?  (docs/tracking-network-plan.md §8)

Each pairing of models -- half 0 (GFP) read by MODEL0, half 1 (far-red) by MODEL1: the kinesin models as trained
(KC0 on GFP, KC1 on far-red), crossed, one of them for both, or the union model KU for both -- through the same
inference (`density_compare.netfit_locs`), saved as the tables `classshare.py` reads under TAG, which links them
as the plugin does and sorts them into classes:

* the simulations (x1, x2, x4), scored against the truth;
* the live movies 1 - 7 (``m1`` .. ``m7``), each beside its control (each half's own frames read in a random
  order, `density_compare.real_own`'s).

    python benchmarks/kinesin_sim/cross_models.py TAG MODEL0 MODEL1 NAME ...     NAME: x1 x2 x4 m1 .. m7
    KINESIN_LINK="layers, still memory 10, gate 5" python benchmarks/kinesin_sim/classshare.py TAG x1 x2 x4
    KINESIN_REAL=6 KINESIN_LINK="layers, still memory 10, gate 5" python benchmarks/kinesin_sim/classshare.py TAG real

The movies are read from ``$KINESIN_MOVIES/movie<n>.ome.tif`` (default: beside the outputs' folder).
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402

MOVIES = Path(os.environ.get("KINESIN_MOVIES", DC.OUT.parent))


def tables(tag, model0, model1, name, device="cuda"):
    from smappy.io.formats import save
    t = time.time()
    if name.startswith("m"):
        n = int(name[1:])
        ro = "" if n == 6 else f".m{n}"
        movie = MOVIES / f"movie{n}.ome.tif"
        for label, shuffle in (("movie", None), ("shuffled", 0)):
            locs = DC.netfit_locs(movie, model0, model1, device, origin=compare.ROI, shuffle=shuffle)
            save(locs, str(DC.OUT / f"real_own{ro}.{label}.{tag}.hdf5"))
    else:
        locs = DC.netfit_locs(DC.recipe_of(name), model0, model1, device)
        save(locs, str(DC.OUT / f"{name}.netfit_{tag}.hdf5"))
    print(f"{tag} {name}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    tag, model0, model1 = sys.argv[1:4]
    for name in sys.argv[4:]:
        tables(tag, model0, model1, name)
