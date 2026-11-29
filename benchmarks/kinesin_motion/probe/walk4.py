import sys, numpy as np
sys.path.insert(0, "/Users/ries/Documents/SMAPpy assistant/kinesin_dualcolor")
import walking_kinesins_video as Wk
from smappy import traces as T
from smappy.tracking.link import link_tracks
from tracks2 import peaks, covered
PX = 105.6

def walkers(t, x, y, max_jump=300, memory=2, min_track=5):
    """yesterday's walking test on points (frame, x px, y px)"""
    xn, yn = x * PX, y * PX
    tid, _ = link_tracks(xn, yn, t, max_jump_nm=max_jump, memory=memory, min_length=min_track)
    r = T.runs(tid, t); xs, ys, fs = xn[r.order], yn[r.order], t[r.order].astype(float)
    st = T.statistics(r, xs, ys, fs)
    ok = (st["displacement_nm"] >= Wk.MIN_DISPLACEMENT_NM) & (st["eccentricity"] >= Wk.MIN_ECCENTRICITY)
    out = []
    for j in np.flatnonzero(ok):
        s = slice(r.start[j], r.start[j] + r.n[j])
        if Wk.steady(xs[s], ys[s], fs[s]):
            out.append(np.c_[fs[s], xs[s] / PX, ys[s] / PX, np.zeros(r.n[j])])
    return out

if __name__ == "__main__":
    ref = np.load("ref_walkers.npy", allow_pickle=True); vel = np.load("vel3.npy")
    for variant in ("static", "haze"):
        B = [np.load(f"pbest_{variant}_{s}.npy") for s in (0, 1)]; A = [np.load(f"parg_{variant}_{s}.npy") for s in (0, 1)]
        for b, a in zip(B, A): b[a == 0] = -np.inf
        for thr in (5, 6, 8, 10):
            res = []
            for b, a in zip(B, A):
                t, x, y, z, _ = peaks(b, vel[a], thr)
                res.append(walkers(t, x, y))
            print(f"{variant} thr {thr}: walkers real {len(res[0])} shuffled {len(res[1])} covered {covered(res[0], ref)}/52")
