"""The integration plan's diffusion check (docs/tracking-network-plan.md, section 4): does the workflow serve a project
of stuck and diffusing molecules -- the kinesin preset with no walkers (``density_compare.py simulate d1 1 1 0``),
netfit KD's localizations -- and does the cut leave diffusers whole?

Each localization matched to the truth's spot of its frame within `score_baseline.MATCH_NM` (as the scorer does);
per true molecule of a state (stuck, diffusing) with at least `MIN_FITS` matched localizations: the number of tracks
its localizations are spread over and the largest share in one; and the tracks' purity (the share of a track's
matched localizations that are its main molecule's).  The linking is two-layer, memory 1 (`smappy.tracking.offsets`);
the cut variants: none, jumps only, jumps and turns everywhere, jumps and turns only while walking (the plan's).

    python benchmarks/kinesin_sim/diffcheck.py d1
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402
from smappy.tracking.cut import cut_tracks  # noqa: E402
from smappy.tracking.offsets import link_layers  # noqa: E402

MIN_FITS = 10
PX = compare.PX


def matched_molecules(locs, recipe, ch=0):
    """Rows of half ``ch`` in its own frames inside its disc, and each row's true molecule and state (-1 none)."""
    from scipy.spatial import cKDTree
    from smappy.io.tiff import open_stack
    truth = open_stack(str(recipe)).truth()
    halves, h = SB._half_geometry(recipe)
    parity, centre, radius = halves[ch]
    inside = lambda x, y: np.hypot(x / PX - centre[0], y / PX - centre[1]) <= radius
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel")}
    rows = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"]))
    cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]
    inside_main = lambda x, y: np.hypot(x / PX - cm[0] / cm[2], y / PX - cm[1] / cm[2]) <= radius
    ts = SB.truth_spots(truth, ch, parity, inside_main)
    x, y, k = g["x_nm"][rows], g["y_nm"][rows], g["frame"][rows] // 2
    xm, ym = (x, y) if ch == 0 else SB._to_main(x, y, h)
    mol, state = np.full(len(rows), -1), np.full(len(rows), -1)
    for kk in np.unique(k):
        r = np.flatnonzero(k == kk)
        cand = np.flatnonzero(ts["k"] == kk)
        if not len(cand):
            continue
        d, j = cKDTree(np.c_[ts["x"][cand], ts["y"][cand]]).query(np.c_[xm[r], ym[r]])
        ok = d <= SB.MATCH_NM
        mol[r[ok]] = ts["mol"][cand[j[ok]]]
        state[r[ok]] = ts["state"][cand[j[ok]]]
    return rows, mol, state


def fragments(tid, mol, state, which):
    """Per molecule of state ``which``: tracks it is spread over and its largest share in one track (medians)."""
    sel = (mol >= 0) & (state == which) & (tid >= 0)
    spread, share = [], []
    for m in np.unique(mol[sel]):
        t = tid[sel & (mol == m)]
        if len(t) < MIN_FITS:
            continue
        _, c = np.unique(t, return_counts=True)
        spread.append(len(c)); share.append(c.max() / c.sum())
    return (float(np.median(spread)) if spread else np.nan, float(np.median(share)) if share else np.nan, len(spread))


if __name__ == "__main__":
    from smappy.io.formats import load
    name = sys.argv[1]
    t = load(str(DC.OUT / f"{name}.netfit_KD0_s0.hdf5")); locs = t[0] if isinstance(t, tuple) else t
    rows, mol, state = matched_molecules(locs, DC.recipe_of(name), 0)
    g = {k: np.asarray(locs[k])[rows] for k in ("x_nm", "y_nm", "own_index", "off_dx_px", "off_dy_px", "off_sx_px",
                                                 "off_sy_px", "p_still", "p_walk", "p_diff")}
    f, x, y = g["own_index"].astype(int), g["x_nm"] / PX, g["y_nm"] / PX
    tid, layer = link_layers(f, x, y, g["off_dx_px"], g["off_dy_px"], g["off_sx_px"], g["off_sy_px"], g["p_still"])
    walking = np.nan_to_num(g["p_walk"]) > 0.5
    from smappy.tracking.offsets import link_by_offsets
    together = link_by_offsets(f, x, y, g["off_dx_px"], g["off_dy_px"], g["off_sx_px"], g["off_sy_px"], memory=1)
    together3 = link_by_offsets(f, x, y, g["off_dx_px"], g["off_dy_px"], g["off_sx_px"], g["off_sy_px"], memory=3)
    cuts = {"no cut": tid, "jumps only": cut_tracks(tid, f, x, y, None),
            "layers, still memory 10, walking cut": cut_tracks(link_layers(f, x, y, g["off_dx_px"], g["off_dy_px"],
                g["off_sx_px"], g["off_sy_px"], g["p_still"], memory=1, still_memory=10)[0], f, x, y, walking),
            "together, no cut": together,
 "together, walking cut": cut_tracks(together, f, x, y, walking),
            "together memory 3, walking cut": cut_tracks(together3, f, x, y, walking),
            "jumps + turns everywhere": cut_tracks(tid, f, x, y, np.ones(len(tid), bool)),
            "jumps + turns while walking": cut_tracks(tid, f, x, y, walking)}
    st = {s: i for i, s in enumerate(SB.STATES)}
    print(f"{name}, GFP half: {len(rows)} localizations in the disc, matched {int((mol >= 0).sum())}; "
          f"state of matched: {np.bincount(state[state >= 0], minlength=4).tolist()} {SB.STATES}")
    pred = np.argmax(np.nan_to_num(np.c_[g["p_still"], g["p_walk"], g["p_diff"]]), 1)
    for s, name_s in ((st["stuck"], "stuck"), (st["diffusing"], "diffusing")):
        m = state == s
        print(f"  network's state on true {name_s}: still / walking / diffusing "
              f"{np.bincount(pred[m], minlength=3).tolist()}")
    for v, t in cuts.items():
        out = []
        for s, name_s in ((st["stuck"], "stuck"), (st["diffusing"], "diffusing")):
            sp, sh, n = fragments(t, mol, state, s)
            out.append(f"{name_s} n={n}: tracks {sp:.0f}, largest share {sh:.2f}")
        print(f"  {v:28s} " + " | ".join(out))
