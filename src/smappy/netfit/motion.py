"""Moving molecules for netfit's training frames: the tracks plan's step 2 (`docs/decode/tracks-plan.md`).

`simulate.draw_batch` draws molecules that sit still and blink once.  With ``SimulationSettings.motion``
set, a second population is drawn beside them, *tracked* molecules, which live for several frames and
move while they do:

* **Life and light**: alive for a time log-uniform in ``track_frames`` (whole frames), its dye dark in a
  frame with probability ``blink_off``, otherwise lit for the whole frame at the molecule's flux -- a
  fluorescent protein or a dye in a tracking buffer, not a PAINT blink.  The blinkers keep
  ``density_per_40px``; the tracked molecules add ``motion["density_per_40px"]`` alive in a frame.
* **Motion**, one kind per molecule with the shares ``kinds`` (still, walking, diffusing): a walker
  moves at a speed uniform in ``speed_px`` (pixels a frame) along one direction, pausing and resuming as
  a two-state chain per frame (``pause``: the chances to stop and to go on); a diffuser takes Gaussian
  steps of ``step_px`` a frame on each axis (uniform per molecule); z is held, the motion is in the plane,
  as on a coverslip or a microtubule in TIRF.
* **Blur**: each frame drawn as ``substeps`` spots along the path, each with that share of the photons, as
  `simulate.molecules` draws its walkers; the molecule's position in a frame is the mean of its substeps,
  what a localizer estimates and the target.  With ``exposure`` below 1 the substeps are drawn that much
  closer to the frame's mean: the path during the exposure only, as in one colour's own frames under
  alternating excitation.
* **Crossings on purpose**: in a share ``cross_share`` of the movies, ``cross_pairs`` planted pairs -- a
  still molecule (or, with ``cross_walkers``, a second walker) and a walker passing it at a closest
  approach uniform in 0 - ``cross_px`` at a frame of the movie's middle windows.  Placed at random,
  molecules seldom come that close while one moves.

**The state** of a molecule in a frame is 0 still (a paused walker included: the window cannot tell a
pause from a stuck molecule, the plan's step 5), 1 walking, 2 diffusing.  A blinker is still.

**Targets** are as without motion -- the middle frame's lit molecules, at their position in that frame --
so every loss runs unchanged; ``Batch.motion`` adds, per target, its position in every frame of the
window (``xy``, (b, k, T, 2)), whether it is alive there (``alive``, (b, k, T)), its state there
(``state``, (b, k, T)) and its molecule (``track``, (b, k), unique within a batch).  An offset to the
neighbouring frames is ``xy[:, :, mid +- 1] - xy[:, :, mid]``, defined where ``alive``.
"""
from __future__ import annotations

import math

import torch

#: the motion settings' defaults; a job names only what it changes (``SimulationSettings.motion``)
DEFAULTS = {
    "density_per_40px": 15.0,      # tracked molecules alive in a frame, per 40 x 40 pixels
    "track_frames": [4.0, 40.0],   # how long one lives, frames, log-uniform
    "blink_off": 0.1,              # the chance its dye is dark in a frame it is alive
    "kinds": [0.3, 0.5, 0.2],      # still, walking, diffusing
    "speed_px": [0.2, 1.5],        # a walker's speed, pixels a frame
    "pause": [0.1, 0.3],           # a walker's chance to stop, and a paused one's to go on, per frame
    "step_px": [0.2, 1.2],         # a diffuser's step a frame on each axis, its sd, pixels
    "substeps": 5,                 # spots a frame along the path (motion blur)
    # the share of the interval between frames the exposure lasts: 1 the whole of it; alternating excitation
    # read in one colour's own frames is 0.5 or less (a 50 ms exposure every 100 ms) -- the blur that much
    # shorter than the step
    "exposure": 1.0,
    "margin_px": 8.0,              # tracked molecules placed this far beyond the frame: they move in
    "cross_share": 0.5,            # the share of movies with planted crossings
    "cross_pairs": [1, 3],         # how many a movie, uniform
    "cross_px": 3.0,               # their closest approach, uniform from 0, pixels
    "cross_walkers": 0.3,          # the share of planted pairs where both walk
}

STILL, WALKING, DIFFUSING = 0, 1, 2


def settings(motion: dict | None) -> dict | None:
    """The motion settings with their defaults, or None for no motion."""
    if motion is None:
        return None
    unknown = set(motion) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"motion settings: unknown {sorted(unknown)}; known {sorted(DEFAULTS)}")
    return {**DEFAULTS, **motion}


def _u(lo, hi, n, g, device):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=device)


def tracked(m: dict, sim, n: int, L: int, g: torch.Generator, device, cross_frames=None):
    """``n`` movies of ``L`` frames' tracked molecules: a dict of sample (N,), z (N,), flux (N,),
    sub (N, L, K, 2) every substep's x, y, xy (N, L, 2) each frame's mean, alive (N, L), lit (N, L),
    state (N, L).  ``cross_frames`` (lo, hi): the frames a planted crossing may be at."""
    s, K = sim.frame_px, int(m["substeps"])
    margin = float(m["margin_px"])
    side = s + 2 * margin
    lo_t, hi_t = (float(v) for v in m["track_frames"])
    mean_life = math.exp((math.log(hi_t) - math.log(lo_t)) / 2 + math.log(lo_t)) if hi_t > lo_t else lo_t
    # alive in a frame on average: rate per frame x mean life, over a span that lets lives begin before
    # the movie and end after it
    rate = m["density_per_40px"] * (side / 40.0) ** 2 / mean_life
    span = L + hi_t
    counts = torch.poisson(torch.full((n,), rate * span, device=device), generator=g).long()
    sample = torch.repeat_interleave(torch.arange(n, device=device), counts)
    N = len(sample)
    life = lo_t * (hi_t / lo_t) ** torch.rand(N, generator=g, device=device) if hi_t > lo_t else torch.full((N,), lo_t, device=device)
    start = torch.floor(_u(-hi_t, L, N, g, device))
    end = start + torch.ceil(life)
    x0 = _u(-0.5 - margin, s - 0.5 + margin, N, g, device)
    y0 = _u(-0.5 - margin, s - 0.5 + margin, N, g, device)
    kind = torch.multinomial(torch.tensor(m["kinds"], dtype=torch.float32, device=device), N, replacement=True,
                             generator=g) if N else torch.zeros(0, dtype=torch.long, device=device)
    planted = None
    if cross_frames is not None and m["cross_share"] > 0:
        planted = _plant(m, sim, n, L, g, device, cross_frames)
        if planted is not None:
            sample = torch.cat([sample, planted["sample"]])
            start = torch.cat([start, planted["start"]])
            end = torch.cat([end, planted["end"]])
            x0 = torch.cat([x0, planted["x0"]])
            y0 = torch.cat([y0, planted["y0"]])
            kind = torch.cat([kind, planted["kind"]])
            N = len(sample)
    f = torch.arange(L, device=device, dtype=torch.float32)
    alive = (f[None] >= start[:, None]) & (f[None] < end[:, None])
    lit = alive & (torch.rand((N, L), generator=g, device=device) >= m["blink_off"])
    # the paths: displacement per substep, then each frame's mean at the reference frame held at x0, y0
    step = torch.zeros((N, L, K, 2), device=device)
    state = torch.zeros((N, L), dtype=torch.long, device=device)
    walk = kind == WALKING
    if walk.any():
        nw = int(walk.sum())
        speed = _u(*m["speed_px"], nw, g, device)
        theta = _u(0.0, 2 * math.pi, nw, g, device)
        moving = torch.zeros((nw, L), dtype=torch.bool, device=device)
        cur = torch.rand(nw, generator=g, device=device) >= m["pause"][0] / (m["pause"][0] + m["pause"][1])
        p_stop, p_go = m["pause"]
        for t in range(L):
            moving[:, t] = cur
            r = torch.rand(nw, generator=g, device=device)
            cur = torch.where(cur, r >= p_stop, r < p_go)
        v = torch.stack([torch.cos(theta), torch.sin(theta)], 1) * (speed / K)[:, None]
        step[walk] = v[:, None, None, :] * moving[:, :, None, None]
        state[walk] = torch.where(moving, WALKING, STILL)
    dif = kind == DIFFUSING
    if dif.any():
        nd = int(dif.sum())
        sd = _u(*m["step_px"], nd, g, device) / math.sqrt(K)
        step[dif] = torch.randn((nd, L, K, 2), generator=g, device=device) * sd[:, None, None, None]
        state[dif] = DIFFUSING
    if planted is not None:
        # planted molecules: a walker walks every frame, so it reaches the crossing; a still one stays
        P = len(planted["sample"])
        pk = kind[-P:]
        idx = torch.arange(N - P, N, device=device)
        pw = idx[pk == WALKING]
        if len(pw):
            theta = planted["theta"][pk == WALKING]
            speed = planted["speed"][pk == WALKING]
            v = torch.stack([torch.cos(theta), torch.sin(theta)], 1) * (speed / K)[:, None]
            step[pw] = v[:, None, None, :].expand(len(pw), L, K, 2)
            state[pw] = WALKING
        ps = idx[pk == STILL]
        step[ps] = 0
        state[ps] = STILL
    path = torch.cumsum(step.reshape(N, L * K, 2), 1).reshape(N, L, K, 2) - step / 2   # mid-substep
    mean = path.mean(2)                                                                # (N, L, 2)
    r =torch.full((N,), L // 2, dtype=torch.long, device=device)
    if planted is not None:
        r[-len(planted["sample"]):] = planted["frame"]
    origin = mean[torch.arange(N, device=device), r]                                   # (N, 2)
    sub = path - origin[:, None, None, :] + torch.stack([x0, y0], 1)[:, None, None, :]
    xy = sub.mean(2)
    e = float(m.get("exposure", 1.0))
    if e != 1.0:
        sub = xy[:, :, None] + e * (sub - xy[:, :, None])
    flux = _flux(sim, N, g, device)
    z = _u(*sim.z_nm, N, g, device)
    return {"sample": sample, "z": z, "flux": flux, "sub": sub, "xy": xy, "alive": alive, "lit": lit,
            "state": state}


def _plant(m, sim, n, L, g, device, cross_frames):
    """The planted pairs: for each pair a crossing frame c, a still molecule (or a walker) at P at c, and
    a walker at P + d n at c, n perpendicular to its direction, d uniform in [-cross_px, cross_px]; both
    alive the whole movie."""
    s = sim.frame_px
    use = torch.rand(n, generator=g, device=device) < m["cross_share"]
    lo, hi = m["cross_pairs"]
    k = torch.randint(int(lo), int(hi) + 1, (n,), generator=g, device=device) * use
    if int(k.sum()) == 0:
        return None
    movie = torch.repeat_interleave(torch.arange(n, device=device), k)
    q = len(movie)
    c = torch.randint(int(cross_frames[0]), int(cross_frames[1]) + 1, (q,), generator=g, device=device)
    P = torch.stack([_u(4.0, s - 5.0, q, g, device), _u(4.0, s - 5.0, q, g, device)], 1)
    theta_b = _u(0.0, 2 * math.pi, q, g, device)
    speed_b = _u(*m["speed_px"], q, g, device)
    d = _u(-m["cross_px"], m["cross_px"], q, g, device)
    normal = torch.stack([-torch.sin(theta_b), torch.cos(theta_b)], 1)
    B = P + d[:, None] * normal
    a_walks = torch.rand(q, generator=g, device=device) < m["cross_walkers"]
    theta_a = theta_b + _u(math.pi / 4, 7 * math.pi / 4, q, g, device)     # not alongside the other
    speed_a = _u(*m["speed_px"], q, g, device)
    kind_a = torch.where(a_walks, WALKING, STILL)
    zeros = torch.zeros(q, device=device)
    return {"sample": torch.cat([movie, movie]), "start": torch.cat([zeros, zeros]),
            "end": torch.full((2 * q,), float(L), device=device),
            "x0": torch.cat([P[:, 0], B[:, 0]]), "y0": torch.cat([P[:, 1], B[:, 1]]),
            "kind": torch.cat([kind_a, torch.full((q,), WALKING, device=device, dtype=torch.long)]),
            "theta": torch.cat([theta_a, theta_b]), "speed": torch.cat([speed_a, speed_b]),
            "frame": torch.cat([c, c])}


def _flux(sim, n, g, device):
    if sim.photons_range is not None:
        return _u(*sim.photons_range, n, g, device)
    return (sim.photons_mean + sim.photons_sd * torch.randn(n, generator=g, device=device)).clamp_min(
        max(sim.photons_min, 1e-8))


def draw_batch(renderer, sim, cam, batch: int, g: torch.Generator):
    """`simulate.draw_batch` with tracked molecules beside the blinkers (the module's docstring): movies of
    ``window + movie_windows - 1`` frames cut into windows shifted by a frame, the targets each window's
    middle frame's lit molecules, and ``Batch.motion`` their tracks over the window."""
    from .simulate import Batch, _uniform, background_modulation, camera, emitters
    m = settings(sim.motion)
    device = renderer.device
    T, s = sim.window, sim.frame_px
    W = max(1, int(sim.movie_windows))
    n, L = -(-batch // W), T + W - 1
    mid = T // 2
    sb, xb, yb, zb, _, pb = emitters(sim, n, g, device, frames=L)
    tr = tracked(m, sim, n, L, g, device, cross_frames=(mid, mid + W - 1))
    if sim.background_jitter < 0:
        bg = _uniform(*sim.background, n * L, g, device).view(n, L)
    else:
        level = _uniform(*sim.background, n, g, device)[:, None]
        bg = (level * (1 + sim.background_jitter * torch.randn((n, L), generator=g, device=device))).clamp_min(0)
    mod = background_modulation(sim, n, 1, s, g, device)
    image = bg[:, :, None, None].expand(n, L, s, s).contiguous()
    if mod is not None:
        image = image * mod
    view = image.view(n * L, s, s)
    mb, fb = (pb > 0).nonzero(as_tuple=True)
    renderer.draw(view, sb[mb] * L + fb, xb[mb], yb[mb], zb[mb], pb[mb, fb])
    K = tr["sub"].shape[2]
    mt, ft = tr["lit"].nonzero(as_tuple=True)
    if len(mt):
        sub = tr["sub"][mt, ft]                                                    # (q, K, 2)
        rep = lambda v: v.repeat_interleave(K)
        renderer.draw(view, rep(tr["sample"][mt] * L + ft), sub[..., 0].reshape(-1), sub[..., 1].reshape(-1),
                      rep(tr["z"][mt]), rep(tr["flux"][mt] / K))
    movie = camera(image, cam, g)
    idx = torch.arange(W, device=device)[:, None] + torch.arange(T, device=device)[None]     # (W, T)
    frames = movie[:, idx].reshape(n * W, T, s, s)[:batch]
    bgw = bg[:, idx].reshape(n * W, T)[:batch]
    # every molecule, blinkers then tracked: its sample, z, photons, position, alive and state per frame
    nb = len(sb)
    sample = torch.cat([sb, tr["sample"]])
    z = torch.cat([zb, tr["z"]])
    per_frame = torch.cat([pb, tr["flux"][:, None] * tr["lit"]])
    xy = torch.cat([torch.stack([xb, yb], 1)[:, None].expand(nb, L, 2), tr["xy"]])
    alive = torch.cat([pb > 0, tr["alive"]])
    state = torch.cat([torch.zeros((nb, L), dtype=torch.long, device=device), tr["state"]])
    at = xy[:, mid:mid + W]                                                        # (molecules, W, 2)
    inside = (at[..., 0] >= -0.5) & (at[..., 0] < s - 0.5) & (at[..., 1] >= -0.5) & (at[..., 1] < s - 0.5)
    keep = (per_frame[:, mid:mid + W] > max(sim.target_photons_min, 0.0)) & inside
    i, w = keep.nonzero(as_tuple=True)
    ks = sample[i] * W + w
    order = torch.argsort(ks, stable=True)
    i, w, ks = i[order], w[order], ks[order]
    use = ks < batch
    i, w, ks = i[use], w[use], ks[use]
    counts = torch.bincount(ks, minlength=batch)
    k = max(int(counts.max()) if len(ks) else 1, 1)
    rank = torch.arange(len(ks), device=device) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    out_xyz = torch.zeros((batch, k, 3), device=device)
    photons = torch.zeros((batch, k), device=device)
    mask = torch.zeros((batch, k), dtype=torch.bool, device=device)
    here = xy[i, w + mid]
    out_xyz[ks, rank] = torch.stack([here[:, 0], here[:, 1], z[i]], 1)
    photons[ks, rank] = per_frame[i, w + mid]
    window = torch.zeros((batch, k, T), device=device)
    window[ks, rank] = per_frame[i[:, None], idx[w]]
    mask[ks, rank] = True
    track_xy = torch.zeros((batch, k, T, 2), device=device)
    track_xy[ks, rank] = xy[i[:, None], idx[w]]
    track_alive = torch.zeros((batch, k, T), dtype=torch.bool, device=device)
    track_alive[ks, rank] = alive[i[:, None], idx[w]]
    track_state = torch.zeros((batch, k, T), dtype=torch.long, device=device)
    track_state[ks, rank] = state[i[:, None], idx[w]]
    track = torch.full((batch, k), -1, dtype=torch.long, device=device)
    track[ks, rank] = i
    bg_map = None if mod is None else mod.repeat_interleave(W, 0)[:batch] * bgw[:, mid, None, None, None]
    out = Batch(frames, out_xyz, photons, mask, bgw[:, mid], window, bgw, movie if W > 1 else None, W,
                background_map=bg_map)
    out.motion = {"xy": track_xy, "alive": track_alive, "state": track_state, "track": track}
    return out
