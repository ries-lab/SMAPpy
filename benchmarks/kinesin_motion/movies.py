"""Simulated kinesin movies for scoring the motion filter: a recipe's frames
cut into each half's own frames, in photons.

    recipe = simulate("dense", seed=1, **{"components.0.structure.density_um2": 1.0})
    halves = frames_of(recipe)   # colour -> dict(stack (n_own, H, W), frames, origin (x0, y0))

The halves follow the preset: colour 1 (GFP) the left half; colour 2
(far-red) the right half, mirrored.  The truth and its scoring are the
baseline's (`benchmarks/kinesin_sim/score_baseline.py`), so the motion filter
and fit -> link are scored alike, on the same movies where they share one
(base1 and base2, from the baseline session).

Recipes and the cut frames go to ``$KINESIN_MOTION_OUT`` (default: a folder
in the system's temporary folder).
"""
import os
import tempfile
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("KINESIN_MOTION_OUT", Path(tempfile.gettempdir()) / "kinesin_motion"))
PRESET = "Kinesin tracking (two colours)"


def settings_with(changes):
    """The preset with dotted settings changed (``components.0.structure.density_um2``)."""
    from smappy.plugins import settings_from
    from smappy.plugins.simulate import SimulateSettings, preset_values
    values = preset_values(PRESET)
    for key, value in changes.items():
        parts = key.split(".")
        if parts[0] == "components":
            target, name = values["components"][int(parts[1])], ".".join(parts[2:])
        else:
            target, name = values, key
        if name not in target:
            raise KeyError(f"{key}: not a setting of the preset")
        old = target[name]
        target[name] = (value if isinstance(old, (str, bool)) else type(old)(value)
                        if old is not None else float(value))
    return settings_from(SimulateSettings, values)


def simulate(name, seed=1, **changes) -> Path:
    """The recipe of the preset with ``changes``, written once."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.sim.yaml"
    if not path.exists():
        from smappy.plugins import Context
        from smappy.plugins.simulate import Simulate
        s = settings_with(changes)
        s.seed = seed
        s.camera.path = str(path)
        Simulate().run(Context(), s)
    return path


def frames_of(recipe) -> dict:
    """Each colour's own frames of the recipe's movie, in photons, cached."""
    from smappy.motion_filter import own_frames, to_photons
    recipe = Path(recipe)
    cache = OUT / (recipe.name.split(".")[0] + ".halves.npz")
    if not cache.exists():
        from smappy.io.tiff import open_stack
        from smappy.simulate.source import read_recipe
        s = read_recipe(recipe)
        src = open_stack(recipe)
        frames = np.concatenate([f for _, f in src.frames(chunk=100)])
        per_frame = s.acquisition.lasers(s.n_frames)
        half = frames.shape[2] // 2
        out = {}
        for colour, x0 in ((1, 0), (2, half)):
            f = own_frames(per_frame, colour)
            out[f"stack{colour}"] = to_photons(frames[f][:, :, x0:x0 + half], s.camera.offset,
                                               s.camera.conversion)
            out[f"frames{colour}"] = f
            out[f"origin{colour}"] = np.array([x0, 0])
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **out)
    z = np.load(cache)
    return {c: dict(stack=z[f"stack{c}"], frames=z[f"frames{c}"], origin=tuple(z[f"origin{c}"]))
            for c in (1, 2)}
