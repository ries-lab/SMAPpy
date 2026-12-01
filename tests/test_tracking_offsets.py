"""Linking by a network's predicted offsets and cutting tracks at jumps and walking turns (`smappy.tracking.offsets`,
`smappy.tracking.cut`; docs/tracking-network-plan.md)."""
import numpy as np

from smappy.tracking.cut import cut_tracks
from smappy.tracking.offsets import link_by_offsets, link_layers


def _walker_past_a_stuck_one(seed=0, missing=(), noise=0.05):
    """A walker at 0.5 px a frame passing 0.3 px from a stuck molecule, and the offsets a network would predict."""
    rng = np.random.default_rng(seed)
    f = np.arange(30)
    keep = np.ones(30, bool)
    keep[list(missing)] = False
    wx, sx = f * 0.5, np.full(30, 7.0)
    frame = np.r_[f[keep], f]
    x = np.r_[wx[keep], sx] + rng.normal(0, noise, keep.sum() + 30)
    y = np.r_[np.zeros(keep.sum()), np.full(30, 0.3)] + rng.normal(0, noise, keep.sum() + 30)
    dx = np.r_[np.full(keep.sum(), -0.5), np.zeros(30)]
    dy = np.zeros(len(frame))
    s = np.full(len(frame), 0.15)
    p_still = np.r_[np.zeros(keep.sum()), np.ones(30)]
    return frame, x, y, dx, dy, s, p_still, int(keep.sum())


def test_the_offsets_keep_a_walker_apart_from_the_stuck_molecule_it_passes():
    frame, x, y, dx, dy, s, _, n = _walker_past_a_stuck_one()
    tid = link_by_offsets(frame, x, y, dx, dy, s, s, memory=1)
    assert len(np.unique(tid[:n])) == 1 and len(np.unique(tid[n:])) == 1 and tid[0] != tid[n]


def test_memory_bridges_a_missed_frame_and_one_frame_of_memory_does_not():
    frame, x, y, dx, dy, s, _, n = _walker_past_a_stuck_one(missing=(12, 13))
    assert len(np.unique(link_by_offsets(frame, x, y, dx, dy, s, s, memory=3)[:n])) == 1
    assert len(np.unique(link_by_offsets(frame, x, y, dx, dy, s, s, memory=1)[:n])) == 2


def test_the_still_layer_is_linked_apart_and_marked():
    frame, x, y, dx, dy, s, p_still, n = _walker_past_a_stuck_one()
    tid, layer = link_layers(frame, x, y, dx, dy, s, s, p_still, memory=1, still_memory=10)
    assert (layer[:n] == 0).all() and (layer[n:] == 1).all()
    assert set(tid[:n]).isdisjoint(tid[n:])


def test_a_walk_is_cut_at_a_jump_and_at_a_sharp_turn_but_a_diffuser_is_not_cut_at_its_turns():
    rng = np.random.default_rng(1)
    f = np.arange(40)
    # a walk that jumps by 4 px at frame 20
    x = f * 0.5 + np.where(f >= 20, 4.0, 0.0) + rng.normal(0, 0.05, 40)
    y = rng.normal(0, 0.05, 40)
    tid = np.zeros(40, int)
    assert len(np.unique(cut_tracks(tid, f, x, y, walking=np.ones(40, bool)))) == 2
    # a walk that turns back at frame 20
    xt = np.where(f < 20, f * 0.5, 19 * 0.5 - (f - 19) * 0.5) + rng.normal(0, 0.05, 40)
    assert len(np.unique(cut_tracks(tid, f, xt, y, walking=np.ones(40, bool)))) == 2
    # the same turn, not walking: no turn is judged
    assert len(np.unique(cut_tracks(tid, f, xt, y, walking=np.zeros(40, bool)))) == 1


def test_a_jump_between_two_diffusing_localizations_is_not_cut_and_a_still_molecules_jump_is():
    rng = np.random.default_rng(2)
    f = np.arange(40)
    x = np.where(f >= 20, 4.0, 0.0) + rng.normal(0, 0.05, 40)
    y = rng.normal(0, 0.05, 40)
    tid = np.zeros(40, int)
    assert len(np.unique(cut_tracks(tid, f, x, y, diffusing=np.zeros(40, bool)))) == 2
    assert len(np.unique(cut_tracks(tid, f, x, y, diffusing=np.ones(40, bool)))) == 1


def test_the_still_layer_takes_its_own_gate():
    # a stuck molecule whose steps are ~6 offset sigmas: broken at gate 3, whole at a gate of 30
    rng = np.random.default_rng(3)
    f = np.arange(30)
    x, y = rng.normal(0, 0.4, 30), rng.normal(0, 0.4, 30)
    z, s = np.zeros(30), np.full(30, 0.1)
    p_still = np.ones(30)
    narrow, _ = link_layers(f, x, y, z, z, s, s, p_still, memory=1, still_memory=10)
    wide, _ = link_layers(f, x, y, z, z, s, s, p_still, memory=1, still_memory=10, still_gate=30.0)
    assert len(np.unique(wide)) == 1 < len(np.unique(narrow))
