"""Movie 6 and a simulation side by side: one frame of each colour and the
mean of ten, each half cut to its illuminated circle's square, the far-red
half turned back from its mirror, photons per pixel.

    python benchmarks/kinesin_sim/side_by_side.py RECIPE.sim.yaml OUT.png
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from compare import MOVIE


def main(recipe, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tifffile

    from smappy.io.tiff import open_stack
    from smappy.simulate.camera import illumination_discs
    from smappy.simulate.source import read_recipe
    ph = lambda a: (np.asarray(a, float) - 100) * 0.24
    real = ph(tifffile.imread(MOVIE, key=range(40, 60)))
    settings = read_recipe(recipe)
    _, sim = next(iter(open_stack(recipe).frames(chunk=60)))
    sim = ph(sim)[40:60]

    def square(stack, cx, cy, half=135):
        cx, cy = int(round(cx)), int(round(cy))
        pad = np.pad(stack, ((0, 0), (half, half), (half, half)), constant_values=np.nan)
        return pad[:, cy:cy + 2 * half, cx:cx + 2 * half]

    rl = square(real, 139.2, 132.2)
    rr = square(real, 833.8, 169.8)[:, :, ::-1]
    (c1, _), (c2, _) = illumination_discs(settings)
    sl = square(sim, *c1)
    sr = square(sim, *c2)[:, :, ::-1]
    # the GFP frames: movie 6's even ones; the simulation's, its colour 1's
    lasers = settings.acquisition.lasers(settings.n_frames)[40:60]
    g_sim = int(np.flatnonzero(lasers == 1)[0])
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
    for row, (L, R, g, name) in enumerate([(rl, rr, 0, "movie 6"), (sl, sr, g_sim, "simulation")]):
        panels = [(L[g], "GFP half, a GFP frame"), (R[1 - g], "far-red half, a far-red frame"),
                  (np.nanmean(L[g::2], 0), "GFP half, mean of 10"),
                  (np.nanmean(R[1 - g::2], 0), "far-red half, mean of 10")]
        for col, (img, title) in enumerate(panels):
            lo, hi = np.nanpercentile(img, [1, 99.7])
            ax[row, col].imshow(img, cmap="gray", vmin=lo, vmax=hi)
            ax[row, col].set_title(f"{name}: {title}", fontsize=9)
            ax[row, col].axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=70)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
