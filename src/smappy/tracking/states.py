"""Linking in one layer with motion states: an interacting-multiple-model linker fed by a network's states.

The network (`netfit` with track outputs) calls each localization still, walking or diffusing (``p_still``,
``p_walk``, ``p_diff``) and predicts where it was the frame before (``off_dx_px``, ...).  `offsets.link_layers` links
the still and the moving localizations apart, and on Nestor's single-colour kinesin cells 93 % of a walker's breaks
were the walker itself called still for a frame or two (docs/tracking-network-plan.md §9): every such call ends its
moving track.  Linked in one layer by the offsets alone, the stuck molecules and static spots of a crowded field are
chained into false walks.

**Here** every track carries a probability over the three states, and each state predicts where the track's next
localization lies (the interacting multiple models of Genovesio et al. 2006, doi:10.1109/tip.2006.872323; with an
assignment per frame as in Feng et al. 2011, doi:10.1016/j.jsb.2010.11.001):

* *still*: at the mean of the track's last localizations, within their precision -- a stuck neighbour a few tens
  of nm off fits it badly;
* *walking*: on the track's own line of travel, the velocity fitted to its last localizations (the network's
  offset while there are fewer than three), with a jitter per frame -- so a frame the network calls still still
  lies where the walk predicts;
* *diffusing*: at the last place, spread by the track's diffusion coefficient.

A state is carried on by a transition matrix that keeps it with probability ``stay`` (walks keep walking), and the
network's own call of the candidate weights each state.  The cost of a link is minus the log of the mixture's
density at the candidate (per px^2), times a robust check of the candidate's own offset back to the track's end;
one assignment per frame takes the links below ``max_cost``, the rest start tracks.  After a link the state
probabilities are the mixture's posterior.  Positions in pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STILL, WALK, DIFF = 0, 1, 2


@dataclass
class StateOptions:
    stay: float = 0.95            # a state's probability of being kept from one frame to the next
    max_cost: float = 6.0         # no link costing more (minus log density per px^2)
    memory: int = 2               # own frames a moving track may skip
    still_memory: int = 10        # ... a still one (state still above one half)
    history: int = 6              # localizations a track's still mean and walking line are fitted to
    walk_jitter: float = 0.3      # px per frame: a walker's departure from its line
    still_jitter: float = 0.05    # px: a still molecule's wobble beyond its precision
    d_prior: float = 0.0          # px^2 per frame, the diffusers' D before a track has its own; 0: from the data
    d_weight: float = 3.0         # the prior's weight in steps
    offset_weight: float = 0.8    # the share of the offset check that is Gaussian; the rest uniform within 3 px
    floor: float = 0.02           # the least the network's call of a state counts
    max_radius: float = 8.0       # px: no candidate farther from a track's end
    loc_floor: float = 0.05       # px: the least precision of a localization


def _log_n2(d2, var):
    return -np.log(2 * np.pi * var) - d2 / (2 * var)


def link_states(frame, x, y, cue: dict, *, loc_err=None, options: StateOptions | None = None) -> np.ndarray:
    """Track ids (0, 1, ...) of one colour's localizations in their own frames; ``cue`` the network's offsets
    (``off_dx_px``, ``off_dy_px``, ``off_sx_px``, ``off_sy_px``) and states (``p_still``, ``p_walk``, ``p_diff``)."""
    from scipy.special import logsumexp
    from scipy.spatial import cKDTree

    from .offsets import _assign
    o = options or StateOptions()
    f = np.asarray(frame, np.int64)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(f)
    tid = np.full(n, -1, np.int64)
    if not n:
        return tid
    q = np.c_[[np.nan_to_num(np.asarray(cue[k], float), nan=1 / 3) for k in ("p_still", "p_walk", "p_diff")]].T
    q = np.maximum(q, o.floor)
    q /= q.sum(1, keepdims=True)
    ox = np.nan_to_num(np.asarray(cue["off_dx_px"], float))
    oy = np.nan_to_num(np.asarray(cue["off_dy_px"], float))
    osig = np.hypot(np.nan_to_num(np.asarray(cue["off_sx_px"], float), nan=0.3),
                    np.nan_to_num(np.asarray(cue["off_sy_px"], float), nan=0.3)) / np.sqrt(2)
    e = (np.full(n, 0.2) if loc_err is None else np.nan_to_num(np.asarray(loc_err, float), nan=0.2))
    e = np.maximum(e, o.loc_floor)
    d0 = o.d_prior
    if d0 <= 0:
        dif = q[:, DIFF] > 0.5
        d0 = float(np.median(ox[dif] ** 2 + oy[dif] ** 2) / 4) if dif.sum() > 20 else 0.5
        d0 = max(d0, 0.05)
    trans = np.full((3, 3), (1 - o.stay) / 2)
    np.fill_diagonal(trans, o.stay)
    log_u = -np.log(np.pi * 9.0)

    K = o.history
    cap = 1024
    hx = np.zeros((cap, K)); hy = np.zeros((cap, K)); hf = np.zeros((cap, K))
    hn = np.zeros(cap, np.int64)
    pi = np.zeros((cap, 3)); last = np.zeros(cap, np.int64); lrow = np.zeros(cap, np.int64)
    dsum = np.zeros(cap); dn = np.zeros(cap)
    nt = 0
    active = np.zeros(0, np.int64)

    def grow():
        nonlocal hx, hy, hf, hn, pi, last, lrow, dsum, dn, cap
        cap *= 2
        hx, hy, hf = (np.vstack([a, np.zeros_like(a)]) for a in (hx, hy, hf))
        hn, last, lrow = (np.r_[a, np.zeros_like(a)] for a in (hn, last, lrow))
        pi = np.vstack([pi, np.zeros_like(pi)])
        dsum, dn = np.r_[dsum, np.zeros_like(dsum)], np.r_[dn, np.zeros_like(dn)]

    def push(k, r):
        hx[k] = np.roll(hx[k], -1); hy[k] = np.roll(hy[k], -1); hf[k] = np.roll(hf[k], -1)
        hx[k, -1], hy[k, -1], hf[k, -1] = x[r], y[r], f[r]
        hn[k] = min(hn[k] + 1, K)
        last[k], lrow[k] = f[r], r

    order = np.argsort(f, kind="stable")
    bounds = np.flatnonzero(np.diff(f[order])) + 1
    for g in np.split(order, bounds):
        t = f[g[0]]
        if len(active):
            gap = t - last[active]
            mem = np.where(pi[active, STILL] > 0.5, o.still_memory, o.memory)
            active = active[(gap >= 1) & (gap <= mem)]
        linked = np.zeros(len(g), bool)
        if len(active):
            A = active
            gap = (t - last[A]).astype(float)
            m = hn[A]
            # the still mean and the walking line over each track's last localizations
            idx = np.arange(K)[None, :] >= (K - m)[:, None]
            w = idx.astype(float)
            mx = (hx[A] * w).sum(1) / m
            my = (hy[A] * w).sum(1) / m
            mf = (hf[A] * w).sum(1) / m
            df = (hf[A] - mf[:, None]) * w
            sff = (df ** 2).sum(1)
            fit = (m >= 3) & (sff > 0)
            vx = np.where(fit, (df * (hx[A] - mx[:, None])).sum(1) / np.where(fit, sff, 1), -ox[lrow[A]])
            vy = np.where(fit, (df * (hy[A] - my[:, None])).sum(1) / np.where(fit, sff, 1), -oy[lrow[A]])
            lx, ly = x[lrow[A]], y[lrow[A]]
            # the walk predicted from the line's value at the last frame, not the last point (its noise averaged)
            wx = np.where(fit, mx + vx * (last[A] - mf), lx) + vx * gap
            wy = np.where(fit, my + vy * (last[A] - mf), ly) + vy * gap
            ea = e[lrow[A]]
            d_tr = (d0 * o.d_weight + dsum[A]) / (o.d_weight + dn[A])
            var_s = ea ** 2 * (1 + 1 / m) + o.still_jitter ** 2
            var_w = ea ** 2 + (o.walk_jitter ** 2) * gap ** 2
            var_d = ea ** 2 * 2 + 2 * d_tr * gap
            radius = np.minimum(np.maximum.reduce([3.5 * np.sqrt(var_d) + 0.0, 3.5 * np.sqrt(var_w)
                                                   + np.hypot(vx, vy) * gap, 3.5 * np.sqrt(var_s)]), o.max_radius)
            tree = cKDTree(np.c_[x[g], y[g]])
            pairs = tree.query_ball_point(np.c_[lx, ly], radius)
            ib = np.repeat(np.arange(len(A)), [len(p) for p in pairs])
            if len(ib):
                ia = np.concatenate([np.asarray(p, np.int64) for p in pairs])
                r = g[ia]
                k = ib
                ll = np.c_[_log_n2((x[r] - mx[k]) ** 2 + (y[r] - my[k]) ** 2, var_s[k] + e[r] ** 2),
                           _log_n2((x[r] - wx[k]) ** 2 + (y[r] - wy[k]) ** 2, var_w[k] + e[r] ** 2),
                           _log_n2((x[r] - lx[k]) ** 2 + (y[r] - ly[k]) ** 2, var_d[k] + e[r] ** 2)]
                prior = np.log(pi[A[k]] @ trans)
                lp = prior + np.log(q[r]) + ll
                lmix = logsumexp(lp, axis=1)
                # the candidate's own offset back to the track's end, robust: a still call's offset may be ~0
                bx = x[r] + ox[r] * gap[k] - lx[k]
                by = y[r] + oy[r] * gap[k] - ly[k]
                var_o = (osig[r] ** 2) * gap[k] + ea[k] ** 2 + e[r] ** 2
                loff = np.logaddexp(np.log(o.offset_weight) + _log_n2(bx ** 2 + by ** 2, var_o),
                                    np.log(1 - o.offset_weight) + log_u)
                cost = -(lmix + loff - log_u)            # relative to a candidate scattered at random
                ok = cost < o.max_cost
                ia, ib, cost, lp, lmix = ia[ok], ib[ok], cost[ok], lp[ok], lmix[ok]
                post = np.exp(lp - lmix[:, None])
                for a, b in _assign(len(g), len(A), ia, ib, cost):
                    kk = A[b]
                    rr = g[a]
                    sel = np.flatnonzero((ia == a) & (ib == b))[0]
                    p = np.maximum(post[sel], 0.01)
                    pi[kk] = p / p.sum()
                    step2 = (x[rr] - x[lrow[kk]]) ** 2 + (y[rr] - y[lrow[kk]]) ** 2
                    gg = max(t - last[kk], 1)
                    dsum[kk] += pi[kk, DIFF] * step2 / (4 * gg)
                    dn[kk] += pi[kk, DIFF]
                    push(kk, rr)
                    tid[rr] = kk
                    linked[a] = True
        new = g[~linked]
        while nt + len(new) > cap:
            grow()
        for r in new:
            kk = nt
            nt += 1
            hn[kk] = 0
            pi[kk] = q[r]
            dsum[kk] = dn[kk] = 0.0
            push(kk, r)
            tid[r] = kk
        active = np.r_[active, np.arange(nt - len(new), nt)]
    return tid
