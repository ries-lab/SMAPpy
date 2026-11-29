import numpy as np
from scipy.ndimage import maximum_filter
from smappy.tracking.link import link_tracks
from smappy import traces as T
ref = np.load("ref_walkers.npy", allow_pickle=True)

def peaks(best, v, thr):
    m = (best == maximum_filter(best, size=(1, 5, 5))) & (best > thr)
    t, y, x = np.nonzero(m)
    return t, x.astype(float), y.astype(float), best[t, y, x], v[t, y, x]

def segs(best, v, thr, min_len=6, min_disp_px=3.0):
    t, x, y, z, vv = peaks(best, v, thr)
    tid, _ = link_tracks(x * 105.6, y * 105.6, t, max_jump_nm=250, memory=1, min_length=min_len)
    out = []
    for k in np.unique(tid[tid > 0]):
        m = np.flatnonzero(tid == k); o = m[np.argsort(t[m])]
        # direction consistency: the peaks' velocities agree with the net motion
        d = np.array([x[o[-1]] - x[o[0]], y[o[-1]] - y[o[0]]]); disp = np.hypot(*d)
        if disp < min_disp_px: continue
        cosv = (vv[o] @ d) / (np.hypot(vv[o, 0], vv[o, 1]) * disp + 1e-9)
        if np.median(cosv) < 0.7: continue
        out.append(np.c_[t[o], x[o], y[o], z[o]])
    return out

def covered(found, refs, r=2.5):
    """a ref walker is found when >= half its frames have a found point within r px"""
    pts = np.concatenate(found) if found else np.zeros((0, 4))
    n = 0
    for w in refs:
        hit = 0
        for f, x, y in w:
            q = pts[pts[:, 0] == f]
            hit += bool(len(q)) and np.hypot(q[:, 1] - x, q[:, 2] - y).min() <= r
        n += hit >= 0.5 * len(w)
    return n

if __name__ == "__main__":
    B = [np.load(f"dbest_{s}.npy") for s in (0, 1)]; V = [np.load(f"dv_{s}.npy") for s in (0, 1)]
    for thr in (8, 10, 12, 15):
        real = segs(B[0], V[0], thr); sh = segs(B[1], V[1], thr)
        print(f"thr {thr}: walker segments real {len(real)} shuffled {len(sh)}  ref covered {covered(real, ref)}/52")
