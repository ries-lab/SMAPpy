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

**Both directions** (`link_states_both`, what *Fit moving spots (network)* links with): the same run with time
reversed, and only the links both runs make kept.  A forward run cannot see that the next frame continues a
neighbour better; the backward run can, and a wrong link rarely wins both.  On the overlaid cells of
docs/tracking-network-plan.md §9 it halved the walkers made of two cells' molecules at the same restored breaks.

The defaults are those tuned there (round O, 2026-12-06): a still track waits 2 own frames, not 10 (a stuck
molecule otherwise collects whatever lands on it later), the offset check 95 % Gaussian, and no link costing more
than 3.  Each was the largest single gain of its round; looking two frames ahead and a veto by the x(t) line were
tried and left out (the one changed nothing, the other cut real walks).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STILL, WALK, DIFF = 0, 1, 2


@dataclass
class StateOptions:
    stay: float = 0.95            # a state's probability of being kept from one frame to the next
    max_cost: float = 3.0         # no link costing more (minus log density per px^2)
    memory: int = 2               # own frames a moving track may skip
    still_memory: int = 2         # ... a still one (state still above one half)
    history: int = 6              # localizations a track's still mean and walking line are fitted to
    walk_jitter: float = 0.3      # px per frame: a walker's departure from its line
    still_jitter: float = 0.05    # px: a still molecule's wobble beyond its precision
    d_prior: float = 0.0          # px^2 per frame, the diffusers' D before a track has its own; 0: from the data
    d_weight: float = 3.0         # the prior's weight in steps
    offset_weight: float = 0.95   # the share of the offset check that is Gaussian; the rest uniform within 3 px
    floor: float = 0.02           # the least the network's call of a state counts
    max_radius: float = 8.0       # px: no candidate farther from a track's end
    loc_floor: float = 0.05       # px: the least precision of a localization
    lookahead: int = 0            # own frames ahead a link's continuation is judged in (0: none)
    look_weight: float = 1.0      # how much the continuation moves a link's cost
    look_cap: float = 6.0         # the most a continuation can count
    reverse: bool = False         # frames run backwards (`link_states_both`): offsets read from the track's end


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
    groups = np.split(order, bounds)
    gframe = np.array([f[g[0]] for g in groups])
    trees = {}

    def tree_of(i):
        if i not in trees:
            trees.pop(i - 3, None)
            trees[i] = cKDTree(np.c_[x[groups[i]], y[groups[i]]])
        return trees[i]
    sgn = 1.0 if o.reverse else -1.0          # the velocity from a localization's own offset

    def future(t, gi, ax, ay, ea, logp, sx, sy, vs, vx, vy, dd, ra):
        """Each hypothesis's best continuation in the next ``lookahead`` own frames: the gain of its best
        candidate over one scattered at random (0 if none is better); a frame skipped costs one."""
        best = np.zeros(len(ax))
        for j in range(gi + 1, len(groups)):
            h = gframe[j] - t
            if h > o.lookahead:
                break
            gn = groups[j]
            var_w = ea ** 2 + (o.walk_jitter * h) ** 2
            var_d = 2 * ea ** 2 + 2 * dd * h
            rad = np.minimum(np.maximum.reduce([3.5 * np.sqrt(var_d), 3.5 * np.sqrt(var_w) + np.hypot(vx, vy) * h,
                                                3.5 * np.sqrt(vs)]), o.max_radius)
            pairs = tree_of(j).query_ball_point(np.c_[ax, ay], rad)
            ib = np.repeat(np.arange(len(ax)), [len(p) for p in pairs])
            if not len(ib):
                continue
            b = gn[np.concatenate([np.asarray(p, np.int64) for p in pairs])]
            eb2 = e[b] ** 2
            ll = np.c_[_log_n2((x[b] - sx[ib]) ** 2 + (y[b] - sy[ib]) ** 2, vs[ib] + eb2),
                       _log_n2((x[b] - ax[ib] - vx[ib] * h) ** 2 + (y[b] - ay[ib] - vy[ib] * h) ** 2, var_w[ib] + eb2),
                       _log_n2((x[b] - ax[ib]) ** 2 + (y[b] - ay[ib]) ** 2, var_d[ib] + eb2)]
            prior = np.log(np.exp(logp[ib]) @ np.linalg.matrix_power(trans, int(h)))
            lmix = logsumexp(prior + np.log(q[b]) + ll, axis=1)
            if o.reverse:     # the earlier localization's offset points at the later
                bx, by, so = ax[ib] + ox[ra[ib]] * h - x[b], ay[ib] + oy[ra[ib]] * h - y[b], osig[ra[ib]]
            else:
                bx, by, so = x[b] + ox[b] * h - ax[ib], y[b] + oy[b] * h - ay[ib], osig[b]
            var_o = so ** 2 * h + ea[ib] ** 2 + eb2
            loff = np.logaddexp(np.log(o.offset_weight) + _log_n2(bx ** 2 + by ** 2, var_o),
                                np.log(1 - o.offset_weight) + log_u)
            gain = lmix + loff - log_u - (h - 1)
            np.maximum.at(best, ib, gain)
        return np.minimum(best, o.look_cap)

    for gi, g in enumerate(groups):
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
            vx = np.where(fit, (df * (hx[A] - mx[:, None])).sum(1) / np.where(fit, sff, 1), sgn * ox[lrow[A]])
            vy = np.where(fit, (df * (hy[A] - my[:, None])).sum(1) / np.where(fit, sff, 1), sgn * oy[lrow[A]])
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
            pairs = tree_of(gi).query_ball_point(np.c_[lx, ly], radius)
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
                if o.reverse:   # the track's end is the later localization: its offset points at the candidate
                    end = lrow[A[k]]
                    bx = lx[k] + ox[end] * gap[k] - x[r]
                    by = ly[k] + oy[end] * gap[k] - y[r]
                    var_o = (osig[end] ** 2) * gap[k] + ea[k] ** 2 + e[r] ** 2
                else:
                    bx = x[r] + ox[r] * gap[k] - lx[k]
                    by = y[r] + oy[r] * gap[k] - ly[k]
                    var_o = (osig[r] ** 2) * gap[k] + ea[k] ** 2 + e[r] ** 2
                loff = np.logaddexp(np.log(o.offset_weight) + _log_n2(bx ** 2 + by ** 2, var_o),
                                    np.log(1 - o.offset_weight) + log_u)
                cost = -(lmix + loff - log_u)            # relative to a candidate scattered at random
                slack = o.look_weight * o.look_cap if o.lookahead else 0.0
                ok = cost < o.max_cost + slack
                ia, ib, cost, lp, lmix = ia[ok], ib[ok], cost[ok], lp[ok], lmix[ok]
                post = np.exp(lp - lmix[:, None])
                if o.lookahead and len(ia):
                    # the link's continuation against the candidate's own as a new track: a walker's frame called
                    # still continues the walk better than alone; a stuck neighbour continues worse on a walk
                    ra = g[ia]
                    kk_ = ib
                    m1 = m[kk_] + 1.0
                    lp1 = np.log(np.maximum(post, 1e-6))
                    f1 = future(t, gi, x[ra], y[ra], e[ra], lp1, (mx[kk_] * m[kk_] + x[ra]) / m1,
                                (my[kk_] * m[kk_] + y[ra]) / m1, e[ra] ** 2 / m1 + o.still_jitter ** 2,
                                vx[kk_], vy[kk_], d_tr[kk_], ra)
                    f0 = future(t, gi, x[ra], y[ra], e[ra], np.log(q[ra]), x[ra], y[ra],
                                e[ra] ** 2 + o.still_jitter ** 2, sgn * ox[ra], sgn * oy[ra], np.full(len(ra), d0), ra)
                    cost = cost - o.look_weight * (f1 - f0)
                    ok = cost < o.max_cost
                    ia, ib, cost, post = ia[ok], ib[ok], cost[ok], post[ok]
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


def link_states_both(frame, x, y, cue: dict, *, loc_err=None, options: StateOptions | None = None) -> np.ndarray:
    """`link_states` forwards and backwards, a link kept only where both runs make it (consecutive localizations of
    one track in both): a link a frame later would have refused is dropped, and the pieces left are for the
    tracklet joins.  Track ids from the links both agree on; a localization in no agreed link is its own track."""
    from dataclasses import replace
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    o = options or StateOptions()
    f = np.asarray(frame, np.int64)
    tf = link_states(f, x, y, cue, loc_err=loc_err, options=replace(o, reverse=False))
    tb = link_states(-f, x, y, cue, loc_err=loc_err, options=replace(o, reverse=True))

    def links(t):
        o_ = np.lexsort((f, t))
        o_ = o_[t[o_] >= 0]
        same = t[o_][1:] == t[o_][:-1]
        a, b = o_[:-1][same], o_[1:][same]
        return np.minimum(a, b) * len(f) + np.maximum(a, b)
    both = np.intersect1d(links(tf), links(tb))
    n = len(f)
    g = coo_matrix((np.ones(len(both)), (both // n, both % n)), shape=(n, n))
    return connected_components(g, directed=False)[1].astype(np.int64)
