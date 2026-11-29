"""Molecules that bind, move and leave: kinesins walking on microtubules,
molecules stuck or diffusing on membranes, the cytosolic haze -- drawn for
camera frames with their motion blur, in two colours.

What a widefield movie of motor proteins in a cell shows, and what a tracking
pipeline has to be benchmarked on: dense, dim spots over a high background,
some walking, some still, some wandering, much of the light a haze of fast
molecules that never make a spot.  A component of kind *molecules* is one class
of them (`MoleculeSettings`), drawn here instead of the structures' stages
(labels, labelling, blinking), into the same `Fluorophores`, `Blinks` and
`Emission` the rest of the scene and the camera read:

* **binding**: ``density`` molecules are bound in a frame on average, as
  `tracks.simulate_tracks` keeps them: those bound at the start, then
  landings at a constant rate, the rate the density over the mean time bound
  (`mean_bound_s`).  A molecule lands on a track (a filament, a tube) at a
  point drawn evenly along all of them, or anywhere in the field;
* **states**, in continuous time: a walker walks toward the end its track
  grew to, at a speed of its own (a gamma draw), pauses (stuck) at ``pause_rate`` and walks on
  at ``resume_rate``, and detaches at ``detach_rate`` while walking and at
  ``detach_paused_rate`` while paused -- two rates, as kinesin's need not be
  equal; at its track's end it stays, stuck, until it detaches.  A stuck
  molecule detaches at ``detach_paused_rate``, a diffusing or cytosolic one at
  ``detach_rate`` -- the cytosolic haze's "detaching" is leaving the focus;
* **motion blur**: the motion is followed on a grid of ``blur_steps`` per frame
  (`AcquisitionSettings`), and the frame's spot is drawn at every step it was
  bound in, its photons shared among them, so a fast molecule is a smear and
  one that lands mid-frame is dimmer.  The position written as the truth is
  the mean over those steps, which is what a fit of the smear finds;
* **labels**: ``sites`` per molecule (a dimer: 2), each carrying colour 1's dye
  with ``p_colour1``, colour 2's with ``p_colour2``, else none, so with a low
  labelling most molecules show one colour and some none (those are not drawn).
  Each dye is a fluorophore of its colour at its molecule's place, as bright as
  a gamma draw makes it, and bleaches after a geometric number of the frames it
  was excited in (``bleach_frames``): with alternating excitation a dye is lit,
  and bleaches, only in its laser's frames.  With *widefield* illumination
  every dye in the cell is lit from the first frame, bound or not, so a
  molecule that lands late has had its dyes lit in the cytosol, may have lost
  them, and the labelling -- the dual-coloured share with it -- falls over the
  movie; with *TIRF or HILO* only the bound are lit, and the pool stays fresh.  Two dyes of one colour are two
  spots on top of each other, twice as bright until one bleaches.

In 3D, in a cell (`CellSettings`): a slab above the coverslip, z from the
focal plane as everywhere in the simulator.  Filaments and tubes lie nearly
flat in it at their heights, a molecule anywhere is on the basal membrane at
the coverslip, and the cytosolic haze diffuses through the whole thickness,
reflected at its faces, so most of it is out of focus -- a wide, dim spot
(`OpticsSettings.defocus`) even for a 2D fit.  The truth per localization
(`camera.camera_truth`, `localizations.localizations`): ``track_id_true``
(the molecule, the same in both colours), ``state_true`` (`STATES`),
``channel`` (the dye's colour) and ``n_dye1_true`` / ``n_dye2_true`` (the
molecule's dyes); per molecule, in the metadata, when it landed and left, its
speed and its track, and the tracks themselves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .kinetics import Blinks, Emission, Fluorophores
from .settings import (
    AcquisitionSettings,
    CellSettings,
    ComponentSettings,
    MoleculeSettings,
)

#: ``state_true`` of a molecule, by the motion it is in at that frame
STATES = {"walking": 0, "stuck": 1, "diffusing": 2, "cytosolic": 3}
WALK, STUCK = STATES["walking"], STATES["stuck"]

#: tracks run this far beyond the field, so a walker reaches the field's edge
#: and leaves it rather than stopping at an end that is only the field's
PATH_MARGIN_NM = 2000.0
#: a track is drawn as straight pieces of this length
PATH_STEP_NM = 50.0


# ------------------------------------------------------------------ the tracks

def make_paths(cell: CellSettings, field_nm: float, rng) -> Dict[str, List[np.ndarray]]:
    """The cell's filaments and tubes, each a polyline (m, 3) nm: in the
    plane a curve through a random point of the field in a random direction,
    its direction turning by a Gaussian angle of variance ``step /
    persistence`` per step (a worm-like chain in 2D), grown both ways until
    it leaves the field by `PATH_MARGIN_NM`; in z nearly flat, as
    microtubules and the ER lie in a flat cell -- at a height above the
    coverslip drawn evenly up to the kind's, tilted by a Gaussian angle of
    ``tilt`` and kept inside the cell (reflected at the coverslip and the
    top).  A track's arc length grows toward the end a walker walks to: the
    direction it was drawn in is its polarity."""
    out = {}
    for kind, n, persistence, height in (
            ("filaments", cell.filaments, cell.filament_persistence_um, cell.filament_height_nm),
            ("tubes", cell.tubes, cell.tube_persistence_um, cell.tube_height_nm)):
        out[kind] = [_curve(field_nm, persistence * 1000.0, height, cell, rng)
                     for _ in range(int(n))]
    return out


def _curve(field_nm: float, persistence_nm: float, height_nm: float, cell: CellSettings,
           rng) -> np.ndarray:
    lo, hi = -PATH_MARGIN_NM, field_nm + PATH_MARGIN_NM
    start = rng.uniform(0, field_nm, 2)
    angle = rng.uniform(0, 2 * np.pi)
    turn = np.sqrt(PATH_STEP_NM / persistence_nm)
    limit = int(4 * (hi - lo) / PATH_STEP_NM)             # a curl cannot run for ever
    halves = []
    for heading in (angle, angle + np.pi):
        a = heading + np.cumsum(rng.normal(0, turn, limit))
        steps = PATH_STEP_NM * np.column_stack([np.cos(a), np.sin(a)])
        points = start + np.cumsum(steps, axis=0)
        outside = np.flatnonzero(((points < lo) | (points > hi)).any(axis=1))
        halves.append(points[:outside[0] + 1] if outside.size else points)
    xy = np.vstack([halves[1][::-1], start[None], halves[0]])
    # height along the arc from the point it was drawn through: flat, tilted
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    s -= s[len(halves[1])]
    slope = np.tan(np.deg2rad(rng.normal(0, cell.tilt_deg)))
    z = rng.uniform(0, min(height_nm, cell.thickness_nm)) + slope * s
    z = cell.coverslip_nm + _reflect(z, np.full(len(z), cell.thickness_nm))
    return np.column_stack([xy, z])


@dataclass
class Tracks:
    """Polylines joined end to end along one arc coordinate, so a position
    on any of them is one `np.interp`: track i covers ``offset[i]`` to
    ``offset[i] + length[i]``, and a gap of one step lies between."""
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray
    arc: np.ndarray
    offset: np.ndarray
    length: np.ndarray

    @classmethod
    def of(cls, curves: List[np.ndarray]) -> "Tracks":
        xs, ys, zs, arcs, offsets, lengths = [], [], [], [], [], []
        at = 0.0
        for c in curves:
            # the arc in the plane: a walker's speed is what a 2D track shows, and
            # a few degrees of tilt change it by a part in a thousand
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c[:, :2], axis=0).T))])
            xs.append(c[:, 0])
            ys.append(c[:, 1])
            zs.append(c[:, 2] if c.shape[1] > 2 else np.zeros(len(c)))
            arcs.append(s + at)
            offsets.append(at)
            lengths.append(s[-1])
            at += s[-1] + PATH_STEP_NM
        if not curves:
            empty = np.zeros(0)
            return cls(empty, empty, empty, empty, empty, empty)
        return cls(np.concatenate(xs), np.concatenate(ys), np.concatenate(zs),
                   np.concatenate(arcs), np.asarray(offsets), np.asarray(lengths))

    def __len__(self) -> int:
        return len(self.length)

    def land(self, n: int, rng):
        """``n`` points drawn evenly along all the tracks: track, arc."""
        if not len(self) or self.length.sum() <= 0:
            raise ValueError("molecules on tracks, but the scene has none: "
                             "set filaments or tubes")
        p = self.length / self.length.sum()
        track = rng.choice(len(self), n, p=p)
        return track, rng.uniform(0, 1, n) * self.length[track]

    def xyz(self, track, arc) -> np.ndarray:
        s = self.offset[track] + np.clip(arc, 0, self.length[track])
        return np.column_stack([np.interp(s, self.arc, self.xs),
                                np.interp(s, self.arc, self.ys),
                                np.interp(s, self.arc, self.zs)])


# ------------------------------------------------------------------ the states

def mean_bound_s(m: MoleculeSettings) -> float:
    """How long a molecule stays bound on average, s (inf if it never
    leaves): for a walker, landing walking, the mean time to detach with
    pauses between, ``T_w (a + d_w) - a T_s = 1``, ``T_s (b + d_s) - b T_w = 1``
    (a the pause rate, b the resume rate, d the detachment rates)."""
    if m.motion == "walking":
        a, b, dw, ds = m.pause_rate_s, m.resume_rate_s, m.detach_rate_s, m.detach_paused_rate_s
        matrix = np.array([[a + dw, -a], [-b, b + ds]])
        if abs(np.linalg.det(matrix)) < 1e-12:
            return float("inf")
        return float(np.linalg.solve(matrix, [1.0, 1.0])[0])
    rate = m.detach_paused_rate_s if m.motion == "stuck" else m.detach_rate_s
    return 1.0 / rate if rate > 0 else float("inf")


def walking_share(m: MoleculeSettings) -> float:
    """The fraction of the bound walkers walking at any moment: the mean
    time a walker walks in its life over its life -- or, if it never leaves,
    the chain's own share ``b / (a + b)``."""
    a, b, dw, ds = m.pause_rate_s, m.resume_rate_s, m.detach_rate_s, m.detach_paused_rate_s
    life = mean_bound_s(m)
    if not np.isfinite(life):
        return b / (a + b) if a + b > 0 else 1.0
    if a + dw <= 0:
        return 1.0
    loop = (a / (a + dw)) * (b / (b + ds)) if b + ds > 0 else 0.0
    return float(min(1.0, (1.0 / (a + dw)) / (1.0 - loop) / life))


def segments(m: MoleculeSettings, t_land, first_state, t_end, rng):
    """Each molecule's life as segments of one state: (molecule, state, t0,
    t1, walked before t0), sorted by molecule then time; a life ends when it
    detaches or at ``t_end``.  Only a walker switches."""
    code = STATES[m.motion]
    walker = code == WALK
    mol = np.arange(len(t_land))
    t = np.asarray(t_land, float).copy()
    state = np.asarray(first_state, np.int64).copy()
    walked = np.zeros(len(mol))
    out = []
    while len(mol):
        if walker:
            switch = np.where(state == WALK, m.pause_rate_s, m.resume_rate_s)
            detach = np.where(state == WALK, m.detach_rate_s, m.detach_paused_rate_s)
        else:
            switch = np.zeros(len(mol))
            detach = np.full(len(mol), m.detach_paused_rate_s if code == STUCK
                             else m.detach_rate_s)
        total = switch + detach
        duration = np.full(len(mol), np.inf)
        moving = total > 0
        duration[moving] = rng.exponential(1.0, int(moving.sum())) / total[moving]
        t1 = np.minimum(t + duration, t_end)
        out.append((mol, state, t, t1, walked))
        goes_on = (t + duration < t_end) & (rng.uniform(0, 1, len(mol)) * total < switch)
        walked = walked + np.where(state == WALK, t1 - t, 0.0)
        mol, t, walked = mol[goes_on], t1[goes_on], walked[goes_on]
        state = np.where(state[goes_on] == WALK, STUCK, WALK)
    if not out:
        empty = np.zeros(0)
        return (np.zeros(0, np.int64), np.zeros(0, np.int64), empty, empty, empty)
    seg = tuple(np.concatenate([o[i] for o in out]) for i in range(5))
    order = np.lexsort((seg[2], seg[0]))
    return tuple(v[order] for v in seg)


# ------------------------------------------------------------------ a component

@dataclass
class MoleculeTruth:
    """One component of molecules, as the scene merges it."""
    fluorophores: Fluorophores
    blinks: Blinks
    emission: Emission
    motion: tuple                  # (displacement (n, 3) nm, state (n,))
    blur: np.ndarray               # (n, K, 3) nm from the row's position, NaN while unbound
    molecule: np.ndarray           # each emission row's molecule, from 0
    dyes: np.ndarray               # (n_fluorophores, 2): its molecule's dyes of each colour
    table: Dict[str, list] = field(default_factory=dict)   # per molecule seen
    n_molecules: int = 0
    extent: np.ndarray = None      # each emission row's size (`MoleculeSettings.size_nm`), nm


def molecule_component(c: ComponentSettings, field_nm: float, n_frames: int,
                       frame_time_ms: float, acquisition: AcquisitionSettings,
                       cell: CellSettings, paths: Dict[str, List[np.ndarray]],
                       rng, footprint=None) -> MoleculeTruth:
    """Every molecule of component ``c`` over the movie (see the module);
    ``footprint`` (`cell.Footprint`) the cell's outline, if it has one."""
    from .cell import Footprint
    from .cell import lit as laser_share
    if footprint is None:
        footprint = Footprint.of(None, field_nm, 0)          # no outline: the whole field
    m = c.molecules
    k = int(acquisition.blur_steps)
    frame_s = frame_time_ms / 1000.0
    dt = frame_s / k                                        # s per blur step
    total_s = n_frames * frame_s
    # per um^2 of the cell, which is the field without an outline
    present = c.structure.density_um2 * footprint.area_um2()
    life = mean_bound_s(m)
    walker = m.motion == "walking"

    # who is bound at the start, and who lands later
    n0 = rng.poisson(present)
    n1 = rng.poisson(present / life * total_s) if np.isfinite(life) else 0
    t_land = np.concatenate([np.zeros(n0), np.sort(rng.uniform(0, total_s, n1))])
    n = len(t_land)
    # the labels: a molecule with no dye is never seen, and is not followed
    u = rng.uniform(0, 1, (n, int(m.sites)))
    colour = np.where(u < m.p_colour1, 1, np.where(u < m.p_colour1 + m.p_colour2, 2, 0))
    n_dye = np.column_stack([(colour == 1).sum(axis=1), (colour == 2).sum(axis=1)])
    if walker:
        # those already bound walk or wait as the chain shares its time; a
        # walker that lands, lands walking
        first = np.where(rng.uniform(0, 1, n) < walking_share(m), WALK, STUCK)
        first[n0:] = WALK
    else:
        first = np.full(n, STATES[m.motion])
    # a gamma of the mean and spread: positive, and a walker seldom crawls,
    # as a normal cut at 0 would make a few
    speed = (_gamma(np.full(n, m.speed_um_s), m.speed_std_um_s / max(m.speed_um_s, 1e-12), rng)
             * 1000.0 if walker else np.zeros(n))          # nm/s
    cytosolic = m.motion == "cytosolic"
    on_track = m.track != "plane" and not cytosolic
    if on_track:
        tracks = Tracks.of(paths[m.track])
        track, arc0 = tracks.land(n, rng)
        start = tracks.xyz(track, arc0)
    else:
        tracks, track, arc0 = None, np.full(n, -1), np.zeros(n)
        # in the cytosol anywhere in the cell, else on the basal membrane
        z = (cell.coverslip_nm + rng.uniform(0, cell.thickness_nm, n) if cytosolic
             else np.full(n, cell.coverslip_nm))
        start = np.column_stack([footprint.random_points(n, rng), z])
    heading = rng.uniform(0, 2 * np.pi, n)                 # a walker off any track

    seen = n_dye.sum(axis=1) > 0
    ids = np.flatnonzero(seen)
    mol, state, t0, t1, walked = segments(m, t_land[ids], first[ids], total_s, rng)
    mol = ids[mol]
    leave = np.full(n, np.nan)
    if len(mol):
        leave[mol] = t1                                     # sorted by time: the last wins

    # the blur steps each followed molecule is bound in: step j is at (j + 1/2) dt
    j0 = np.ceil(t0 / dt - 0.5).astype(np.int64)
    j1 = np.ceil(t1 / dt - 0.5).astype(np.int64)           # exclusive
    count = np.maximum(j1 - j0, 0)
    seg = np.repeat(np.arange(len(mol)), count)
    j = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count) + j0[seg]
    sm = mol[seg]                                           # sorted by molecule, then j
    st = state[seg]
    t = (j + 0.5) * dt
    if walker:
        travel = speed[sm] * (walked[seg] + np.where(st == WALK, t - t0[seg], 0.0))
        if on_track:
            arc = arc0[sm] + travel
            st = np.where(arc >= tracks.length[track[sm]], STUCK, st)   # it waits at the end
            xy = tracks.xyz(track[sm], arc)
        else:
            xy = start[sm] + travel[:, None] * np.column_stack([np.cos(heading[sm]),
                                                                np.sin(heading[sm]),
                                                                np.zeros(len(sm))])
    elif m.motion == "stuck":
        xy = start[sm]
    else:
        sigma = np.sqrt(2.0 * m.d_um2_s * 1e6 * dt)         # nm per axis and step
        begins = np.ones(len(sm), bool)
        begins[1:] = sm[1:] != sm[:-1]
        # along a track (1D), on the membrane (2D) or through the cell (3D)
        step = rng.normal(0, sigma, (len(sm), 1 if on_track else 3 if cytosolic else 2))
        step[begins] = 0.0
        walk = np.cumsum(step, axis=0)
        head = np.maximum.accumulate(np.where(begins, np.arange(len(sm)), 0))
        walk = walk - walk[head]
        if on_track:
            xy = tracks.xyz(track[sm], _reflect(arc0[sm] + walk[:, 0],
                                                tracks.length[track[sm]]))
        else:
            xy = start[sm].copy()
            xy[:, :walk.shape[1]] += walk
            if cytosolic:
                # kept in the cell: reflected at the coverslip and at the top
                xy[:, 2] = cell.coverslip_nm + _reflect(
                    xy[:, 2] - cell.coverslip_nm, np.full(len(xy), cell.thickness_nm))

    # per molecule and frame: the mean position over the steps bound, the
    # share of the frame bound, the state most of them were in, the blur
    frame = j // k
    within = j % k
    change = np.ones(len(sm), bool)
    change[1:] = (sm[1:] != sm[:-1]) | (frame[1:] != frame[:-1])
    group = np.cumsum(change) - 1
    n_groups = int(change.sum())
    steps_in = np.bincount(group, minlength=n_groups)
    mean = np.column_stack([np.bincount(group, weights=xy[:, a], minlength=n_groups)
                            for a in range(3)]) / np.maximum(steps_in, 1)[:, None]
    votes = np.zeros((n_groups, len(STATES)))
    np.add.at(votes, (group, st), 1)
    g_state = votes.argmax(axis=1).astype(np.int32)
    blur = np.full((n_groups, k, 3), np.nan, np.float32)
    blur[group, within] = (xy - mean[group]).astype(np.float32)
    g_mol = sm[change]
    g_frame = frame[change]
    # the share of the frame it was bound, and inside the cell (a cytosolic one
    # may wander out of it: there is no cytosol there)
    g_bound = steps_in / k * footprint.inside(mean[:, 0], mean[:, 1])

    # each dye: its molecule's frames, those its laser lights, until it bleaches
    dye_mol, dye_site = np.nonzero(colour * seen[:, None])
    dye_colour = colour[dye_mol, dye_site]
    n_dyes = len(dye_mol)
    g_start = np.searchsorted(g_mol, np.arange(n))          # g_mol is sorted
    g_count = np.searchsorted(g_mol, np.arange(n), side="right") - g_start
    per = g_count[dye_mol]
    dye = np.repeat(np.arange(n_dyes), per)
    g = np.arange(len(dye)) - np.repeat(np.cumsum(per) - per, per) + g_start[dye_mol][dye]
    lasers = acquisition.lasers(n_frames)
    if lasers is not None:
        lit = lasers[g_frame[g]] == dye_colour[dye]
        dye, g = dye[lit], g[lit]
    bleach = np.where(dye_colour == 1, m.bleach_frames_1, m.bleach_frames_2)
    lasting = rng.geometric(np.minimum(1.0, 1.0 / bleach))  # excited frames before it bleaches
    if getattr(acquisition, "illumination", "widefield") == "widefield":
        # lit since the first frame, bound or not: the frames of its colour so far
        nth = excited_before(lasers, n_frames, dye_colour[dye], g_frame[g])
    else:
        # TIRF or HILO: lit only while bound, the frames it has shone in so far
        nth = np.arange(len(dye)) - np.searchsorted(dye, dye)   # dye is sorted
    alive = nth < lasting[dye]
    dye, g = dye[alive], g[alive]
    brightness = _gamma(np.where(dye_colour == 1, m.photons_1, m.photons_2),
                        m.photons_cv, rng)
    # what its laser gives it where it is: nothing outside the lit disc
    photons = brightness[dye] * g_bound[g] * laser_share(acquisition, dye_colour[dye],
                                                         mean[g, 0], mean[g, 1], field_nm)
    shown = photons > 0
    dye, g, photons = dye[shown], g[shown], photons[shown]

    order = np.argsort(g_frame[g], kind="stable")
    dye, g, photons = dye[order], g[order], photons[order]
    ratio = np.where(dye_colour == 1, m.ratio_1, m.ratio_2)
    fluorophores = Fluorophores(start[dye_mol],
                                dye_mol.astype(np.int64), dye_site.astype(np.int64),
                                None, dye_colour.astype(np.int32), ratio.astype(float))
    first_frame = np.full(n_dyes, float(n_frames))
    last_frame = np.zeros(n_dyes)
    np.minimum.at(first_frame, dye, g_frame[g])
    np.maximum.at(last_frame, dye, g_frame[g] + 1)
    blinks = Blinks(np.arange(n_dyes), first_frame, np.maximum(last_frame, first_frame),
                    brightness, float("nan"), np.zeros((n_dyes, 3)))
    emission = Emission(dye.astype(np.int64), g_frame[g].astype(np.int64), photons,
                        dye.astype(np.int64))
    displacement = mean[g] - start[g_mol[g]]
    table = {}
    if m.motion != "cytosolic":
        # the haze's molecules are many and brief: their truth is per row only
        table = {"molecule": ids.tolist(),
                 "land_frame": (t_land[ids] / frame_s).round(2).tolist(),
                 "leave_frame": (leave[ids] / frame_s).round(2).tolist(),
                 "speed_nm_s": speed[ids].round(1).tolist(),
                 "track": track[ids].tolist(),
                 "n_dye1": n_dye[ids, 0].tolist(), "n_dye2": n_dye[ids, 1].tolist()}
    size = (_lognormal(m.size_nm, m.size_spread, n, rng) if m.size_nm > 0 else np.zeros(n))
    if m.size_nm > 0 and table:
        table["size_nm"] = size[ids].round(1).tolist()
    return MoleculeTruth(fluorophores, blinks, emission, (displacement, g_state[g]),
                         blur[g], g_mol[g].astype(np.int64), n_dye[dye_mol], table, n,
                         size[g_mol[g]])


def excited_before(lasers, n_frames: int, colour, frame) -> np.ndarray:
    """How many frames before ``frame`` lit ``colour``: all of them with
    simultaneous excitation (``lasers`` None), else those of its laser."""
    if lasers is None:
        return np.asarray(frame, np.int64)
    counts = np.zeros((int(lasers.max()) + 2, n_frames + 1), np.int64)
    for c in np.unique(lasers):
        counts[c, 1:] = np.cumsum(lasers == c)
    colour = np.minimum(np.asarray(colour), counts.shape[0] - 1)
    return counts[colour, np.asarray(frame)]


def _reflect(arc, length):
    """Positions on [0, length] of a walk reflected at both ends."""
    span = np.maximum(length, 1e-9)
    folded = np.mod(arc, 2 * span)
    return np.where(folded > span, 2 * span - folded, folded)


def _lognormal(mean: float, cv: float, n: int, rng) -> np.ndarray:
    """``n`` sizes of this mean and coefficient of variation."""
    if cv <= 0:
        return np.full(n, float(mean))
    s2 = np.log1p(cv ** 2)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), n)


def _gamma(mean, cv: float, rng) -> np.ndarray:
    """Brightnesses about ``mean`` with a coefficient of variation ``cv``."""
    mean = np.asarray(mean, float)
    if cv <= 0 or not mean.size:
        return mean.copy()
    shape = 1.0 / cv ** 2
    return rng.gamma(shape, mean / shape)
