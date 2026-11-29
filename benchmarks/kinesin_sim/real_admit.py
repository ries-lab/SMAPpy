"""Movie 6: the dynamic layer's fits, with dim fits admitted by the motion
filter (`admit.py`), counted against shuffled frames, and kymographs of
walkers that only the admission finds.

    python benchmarks/kinesin_sim/real_admit.py STD.hdf5 LOW.hdf5 VARIANT THRESHOLD [FIGURE.png]

STD and LOW are fits of `real_dynamic.py`'s dynamic movie (frame = chip
coordinates) at the usual and a low cutoff.  Walkers are `compare.py`'s
test on tracks linked as `combine.linked` links, inside the circles.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kinesin_motion"))
import admit
import combine
import compare
import score_baseline as S

PX = compare.PX


def halves(movie):
    """Each half's own frames in photons (GFP found by its brightness),
    their movie frame numbers and the half's x origin, as `movies.frames_of`."""
    from smappy.io.tiff import open_stack
    frames = np.concatenate([b for _, b in open_stack(movie).frames(chunk=100)]).astype(np.float32)
    photons = (frames - 100.0) * 0.24
    w = frames.shape[2] // 2
    left = photons[:, :, :w].mean(axis=(1, 2))
    gfp = int(left[1::2].mean() > left[0::2].mean())
    out = {}
    for c, (x0, parity) in ((1, (0, gfp)), (2, (w, 1 - gfp))):
        idx = np.arange(parity, len(frames), 2)
        out[c] = dict(stack=photons[idx, :, x0:x0 + w], frames=idx, origin=(x0, 0))
    return out


def path_points(h, variant, thr):
    import variants
    parts = [variants.detect(h[c], variant, thr) for c in (1, 2)]
    return (np.concatenate([p["frame"] for p in parts]),
            np.concatenate([np.full(len(p["frame"]), c) for c, p in enumerate(parts)]),
            np.concatenate([p["x_nm"] for p in parts]),
            np.concatenate([p["y_nm"] for p in parts]))


def walkers(g, shuffle=False):
    """Per half, inside its circle: the walking tracks (row indices into
    ``g``) and their count per 100 um^2."""
    out = {}
    for ch, (cx, cy, r) in compare.CIRCLES.items():
        m = (g["camera_channel"] == ch) & (np.hypot(g["x_nm"] / PX - cx, g["y_nm"] / PX - cy) <= r)
        rows = np.flatnonzero(m)
        f = g["frame"][rows] // 2
        if shuffle:
            perm = np.random.default_rng(0).permutation(int(f.max()) + 1)
            f = perm[f]
        from smappy.tracking.link import link_tracks
        tid, _ = link_tracks(g["x_nm"][rows], g["y_nm"][rows], f, max_jump_nm=300.0, memory=3,
                             min_length=5)
        r_, walk = S.walking_of(tid, g["x_nm"][rows], g["y_nm"][rows], f)
        tracks = [rows[r_.order[r_.start[j]:r_.start[j] + r_.n[j]]] for j in walk]
        out[ch] = (tracks, 100 * len(walk) / (np.pi * (r * PX / 1000) ** 2))
    return out


def new_only(found, base, g_found, g_base):
    """The tracks of ``found`` that no track of ``base`` covers: fewer than
    half their points within 200 nm of a base walker's point in that frame."""
    from scipy.spatial import cKDTree
    out = {}
    for ch in found:
        pts = [i for t in base[ch][0] for i in t]
        if not pts:
            out[ch] = found[ch][0]
            continue
        tree = cKDTree(admit._key(g_base["frame"][pts], 0, g_base["x_nm"][pts], g_base["y_nm"][pts]))
        keep = []
        for t in found[ch][0]:
            d, _ = tree.query(admit._key(g_found["frame"][t], 0, g_found["x_nm"][t], g_found["y_nm"][t]),
                              distance_upper_bound=200.0)
            if np.mean(np.isfinite(d)) < 0.5:
                keep.append(t)
        out[ch] = keep
    return out


def kymograph(stack, frames, origin, x, y, f, margin_nm=800.0, pad=10, width=1):
    """The half's own frames sampled along the line through the track's
    points (extended by ``margin_nm``), averaged over ``2 width + 1`` px
    across, for the track's frames and ``pad`` more each side."""
    from scipy.ndimage import map_coordinates
    p = np.c_[x, y] / PX - np.asarray(origin)
    c = p.mean(0)
    axis = np.linalg.svd(p - c, full_matrices=False)[2][0]
    along = (p - c) @ axis
    s = np.arange(along.min() - margin_nm / PX, along.max() + margin_nm / PX, 0.5)
    normal = np.array([-axis[1], axis[0]])
    k = np.searchsorted(frames, f)
    ks = np.arange(max(k.min() - pad, 0), min(k.max() + pad + 1, len(frames)))
    img = np.zeros((len(ks), len(s)))
    for o in range(-width, width + 1):
        q = c + s[:, None] * axis + o * normal
        for i, kk in enumerate(ks):
            img[i] += map_coordinates(stack[kk], [q[:, 1], q[:, 0]], order=1)
    return img / (2 * width + 1), s, ks, along, k


if __name__ == "__main__":
    import json
    std_t, low_t = combine._table(sys.argv[1]), combine._table(sys.argv[2])
    variant, thr = sys.argv[3], float(sys.argv[4])
    figure = sys.argv[5] if len(sys.argv) > 5 else None
    h = halves(compare.MOVIE)
    pts = path_points(h, variant, thr)
    sets = {"usual cutoff": admit.admitted(std_t, std_t, None),
            "all low-cutoff fits": admit.admitted(std_t, low_t, None),
            f"admitted by filter {variant} {thr:g}": admit.admitted(std_t, low_t, pts)}
    res = {}
    for name, g in sets.items():
        w, ws = walkers(g), walkers(g, shuffle=True)
        res[name] = (g, w)
        print(f"{name:34s}" + "  ".join(
            f"{('GFP', 'far-red')[ch]} {w[ch][1]:5.1f} (shuffled {ws[ch][1]:4.1f})" for ch in (0, 1)),
            flush=True)
    if figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        name = list(sets)[-1]
        g, w = res[name]
        gb, wb = res["usual cutoff"]
        extra = new_only(w, wb, g, gb)
        picks = [(ch, t) for ch in (0, 1) for t in sorted(extra[ch], key=len, reverse=True)[:4]]
        fig, axes = plt.subplots(2, 4, figsize=(16, 9))
        for ax, (ch, t) in zip(axes.ravel(), picks):
            half = h[ch + 1]
            img, s, ks, along, k = kymograph(half["stack"], half["frames"], half["origin"],
                                             g["x_nm"][t], g["y_nm"][t], g["frame"][t])
            ax.imshow(img, aspect="auto", cmap="gray", origin="upper",
                      extent=(s[0] * PX / 1000, s[-1] * PX / 1000, ks[-1] * 0.1, ks[0] * 0.1))
            src = g["source"][t]
            ax.plot(along * PX / 1000, k * 0.1, ".", ms=4, color="none")
            for sv, col in ((0, "#3b8fd9"), (1, "#e0453a")):
                m = src == sv
                ax.plot(along[m] * PX / 1000 + 0.35, k[m] * 0.1, "|", ms=6, color=col)
            ax.set_title(f"{('GFP', 'far-red')[ch]}: {len(t)} fits, {int(np.sum(src == 1))} admitted",
                         fontsize=9)
            ax.set_xlabel("along the track (um)")
            ax.set_ylabel("time (s)")
        fig.suptitle(f"Movie 6: walkers found only with dim fits admitted by the motion filter ({variant}, {thr:g}).\n"
                     "Raw photons along the track; ticks beside it: blue usual-cutoff fits, red admitted dim fits")
        fig.tight_layout()
        fig.savefig(figure, dpi=110)
        print("figure", figure, "with", len(picks), "walkers;", {c: len(v) for c, v in extra.items()},
              "new walkers per half")
    print(json.dumps({n: {ch: w[ch][1] for ch in (0, 1)} for n, (g, w) in res.items()}))
