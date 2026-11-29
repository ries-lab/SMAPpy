"""Walking, pausing and diffusing segments of tracks (`smappy.tracking.processive`)."""
import itertools

import numpy as np
import pytest

from smappy.tracking import processive as P


def _motor(rng, pieces, dt=0.1, speed=500.0, angle=0.4, sigma=25.0):
    """A motor's track: ``pieces`` of (kind, localizations), walking at
    ``speed`` (nm per s) along ``angle`` or paused, seen every ``dt`` s with
    precision ``sigma``.  Returns t, x, y and the true state per localization."""
    v = []
    state = []
    for kind, n in pieces:
        v += [speed * dt if kind == "walk" else 0.0] * n
        state += [P.WALKING if kind == "walk" else P.PAUSED] * n
    along = np.cumsum(np.r_[0.0, v[:-1]])
    t = np.arange(len(v)) * dt
    x = np.cos(angle) * along + rng.normal(0, sigma, len(v))
    y = np.sin(angle) * along + rng.normal(0, sigma, len(v))
    return t, x, y, np.array(state)


def _diffusion(rng, n, d_nm2_s, dt=0.1, sigma=25.0, one_d=False, exposure=0.0, steps=10):
    """Brownian motion, in 2D or along a line, its positions averaged over
    ``exposure`` (motion blur) and seen with precision ``sigma``."""
    fine = dt / steps
    k = n * steps
    walk = np.cumsum(rng.normal(0, np.sqrt(2 * d_nm2_s * fine), (k, 2)), axis=0)
    if one_d:
        walk[:, 1] = 0.0
    walk = walk.reshape(n, steps, 2)
    blur = max(1, round(exposure / fine))
    pos = walk[:, :blur].mean(axis=1)
    return (np.arange(n) * dt, pos[:, 0] + rng.normal(0, sigma, n),
            pos[:, 1] + rng.normal(0, sigma, n))


def test_diffusion_at_no_motion_costs_what_a_pause_does():
    rng = np.random.default_rng(0)
    n = 12
    t = np.sort(rng.uniform(0, 2, n))[None]
    x = rng.normal(0, 30, (1, n))
    y = rng.normal(0, 30, (1, n))
    s2 = rng.uniform(300, 900, (1, n))
    pause_x, _, _ = P.line_costs(t, x, 1 / s2)
    pause_y, _, _ = P.line_costs(t, y, 1 / s2)
    still, _, _ = P.diffusion_costs(t, x, y, s2, [0.0])
    a, b = np.triu_indices(n + 1, 1)
    np.testing.assert_allclose(still[0, a, b], (pause_x + pause_y)[0, a, b], rtol=1e-9,
                               atol=1e-9)


def test_a_line_costs_nothing_and_its_slope_is_the_velocity():
    t = np.arange(8.0)[None]
    _, walk, slope = P.line_costs(t, 3.0 + 40.0 * t, np.ones((1, 8)))
    assert walk[0, 0, 8] == pytest.approx(0.0, abs=1e-6)
    assert slope[0, 2, 7] == pytest.approx(40.0)


def test_pauses_and_walks_are_cut_where_the_motor_changes():
    rng = np.random.default_rng(1)
    pieces = [("pause", 10), ("walk", 20), ("pause", 8), ("walk", 15), ("pause", 10)]
    t, x, y, truth = _motor(rng, pieces)
    seg = P.segment_tracks(np.zeros(len(t), int), t, x, y, 25.0)
    assert list(seg.segments["kind"]) == [P.PAUSE, P.WALK, P.PAUSE, P.WALK, P.PAUSE]
    assert np.mean(seg.state == truth) >= 0.95
    walks = seg.segments["kind"] == P.WALK
    np.testing.assert_allclose(seg.segments["speed"][walks], 500.0, rtol=0.06)
    np.testing.assert_allclose(seg.segments["angle_deg"][walks], np.degrees(0.4), atol=3)
    # the first walk leaves its pause between frames 9 and 10, its line
    # meeting the pause there
    assert seg.segments["start"][1] == pytest.approx(0.9, abs=0.1)
    assert seg.tracks["walking_score"][0] > 50
    assert seg.tracks["walking_share"][0] == pytest.approx(35 / 62, abs=0.06)


def test_a_still_molecule_is_paused_and_scores_nothing():
    rng = np.random.default_rng(2)
    ids = np.repeat(np.arange(40), 30)
    t = np.tile(np.arange(30) * 0.1, 40)
    x = rng.normal(0, 30, len(t)) + ids * 1e4
    y = rng.normal(0, 30, len(t))
    seg = P.segment_tracks(ids, t, x, y, 30.0)
    assert (seg.tracks["n_walks"] == 0).all()
    assert (seg.tracks["walking_score"] == 0).mean() >= 0.95
    assert np.mean(seg.state == P.PAUSED) >= 0.99


@pytest.mark.parametrize("one_d", [False, True])
def test_a_random_walk_is_not_called_walking(one_d):
    """Free diffusion in 2D and along a tube, motion-blurred over half the
    time between localizations, as alternating excitation sees it."""
    rng = np.random.default_rng(3)
    tracks = [_diffusion(rng, 30, 5e4, sigma=25.0, one_d=one_d, exposure=0.05)
              for _ in range(60)]
    ids = np.repeat(np.arange(60), 30)
    t, x, y = (np.concatenate([tr[i] for tr in tracks]) for i in range(3))
    seg = P.segment_tracks(ids, t, x, y, 25.0, exposure=0.05)
    assert (seg.tracks["n_walks"] > 0).mean() <= 0.1
    assert np.mean(seg.state == P.OTHER) >= 0.85
    found = seg.segments["kind"] == P.DIFFUSE
    d = np.where(seg.segments["d_along"] > seg.segments["d_across"],
                 seg.segments["d_along"], seg.segments["d_across"])[found]
    assert 2.5e4 < np.median(d) < 1e5


def test_without_the_blur_correction_blurred_diffusion_looks_smoother():
    """The blur makes steps correlate: modelled, the D found is the truth's."""
    rng = np.random.default_rng(4)
    tracks = [_diffusion(rng, 40, 5e4, sigma=20.0, exposure=0.1) for _ in range(30)]
    ids = np.repeat(np.arange(30), 40)
    t, x, y = (np.concatenate([tr[i] for tr in tracks]) for i in range(3))
    seg = P.segment_tracks(ids, t, x, y, 20.0, exposure=0.1)
    found = seg.segments["kind"] == P.DIFFUSE
    d = np.sqrt(seg.segments["d_along"] * seg.segments["d_across"])[found]
    assert np.median(d) == pytest.approx(5e4, rel=0.3)


def test_a_spike_is_set_aside_and_the_walk_found_around_it():
    rng = np.random.default_rng(5)
    t, x, y, truth = _motor(rng, [("pause", 8), ("walk", 20), ("pause", 8)])
    x[15] += 800.0
    seg = P.segment_tracks(np.zeros(len(t), int), t, x, y, 25.0)
    assert seg.state[15] == P.OTHER and seg.segment[15] == -1
    assert seg.tracks["n_spikes"][0] == 1
    assert list(seg.segments["kind"]) == [P.PAUSE, P.WALK, P.PAUSE]
    keep = np.arange(len(t)) != 15
    assert np.mean(seg.state[keep] == truth[keep]) >= 0.95


def test_a_motor_does_not_turn_back_without_stopping():
    """Out and back with no pause between is not two walks: the turn is
    refused, so the track must stop (or diffuse) at the turn."""
    rng = np.random.default_rng(6)
    v = np.r_[np.full(15, 50.0), np.full(15, -50.0)]
    along = np.cumsum(np.r_[0.0, v[:-1]])
    t = np.arange(30) * 0.1
    x = along + rng.normal(0, 20, 30)
    y = rng.normal(0, 20, 30)
    kinds = P.segment_tracks(np.zeros(30, int), t, x, y, 20.0).segments["kind"]
    free = P.segment_tracks(np.zeros(30, int), t, x, y, 20.0, max_turn_deg=180.0)
    assert list(free.segments["kind"]) == [P.WALK, P.WALK]
    assert not any(a == b == P.WALK for a, b in itertools.pairwise(kinds))


def test_tracks_are_segmented_alike_whatever_else_is_in_the_chunk(monkeypatch):
    rng = np.random.default_rng(7)
    parts = [_motor(rng, [("pause", 5 + i), ("walk", 10 + 2 * i), ("pause", 6)])
             for i in range(6)]
    ids = np.concatenate([np.full(len(p[0]), 10 * i) for i, p in enumerate(parts)])
    t, x, y = (np.concatenate([p[i] for p in parts]) for i in range(3))
    shuffle = rng.permutation(len(t))
    whole = P.segment_tracks(ids[shuffle], t[shuffle], x[shuffle], y[shuffle], 25.0)
    monkeypatch.setattr(P, "CHUNK_CELLS", 1)
    alone = P.segment_tracks(ids[shuffle], t[shuffle], x[shuffle], y[shuffle], 25.0)
    np.testing.assert_array_equal(whole.state, alone.state)
    np.testing.assert_allclose(whole.tracks["walking_score"], alone.tracks["walking_score"])
    assert list(whole.tracks["id"]) == [0, 10, 20, 30, 40, 50]
    # rows in no track, or with no position, are left out
    ids2 = ids.copy()
    ids2[:3] = -1
    x2 = x.copy()
    x2[40] = np.nan
    some = P.segment_tracks(ids2, t, x2, y, 25.0)
    assert (some.state[:3] == -1).all() and some.state[40] == -1


@pytest.mark.slow
def test_the_kinesin_simulation_s_walkers_are_found_and_its_diffusers_refused():
    """The preset's truth spots, one track per molecule and colour, noise at
    each spot's Mortensen precision (benchmarks/kinesin_sim/segmentation.py
    is the full version)."""
    from smappy.plugins import settings_from
    from smappy.plugins.simulate import SimulateSettings, preset_values
    from smappy.simulate import camera, ground_truth, mortensen, source

    s = settings_from(SimulateSettings, preset_values("Kinesin tracking (two colours)"))
    s.seed, s.n_frames, s.field_um = 3, 120, 16.0
    s.components = [c for c in s.components if c.name in ("walkers", "stuck", "diffusing")]
    truth = camera.camera_truth(ground_truth(s), dual=source.dual_of(s))
    c = {k: np.asarray(v) for k, v in truth.columns.items()}
    key = np.stack([c["track_id_true"], c["channel"], c["frame"]], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    c = {k: v[first] for k, v in c.items()}
    sigma = mortensen(c["photons"], c["background"], 125.0, 105.6)
    ok = (np.abs(c["z_nm"]) < 500) & (sigma < 60)
    c, sigma = {k: v[ok] for k, v in c.items()}, sigma[ok]
    rng = np.random.default_rng(0)
    ids = c["track_id_true"].astype(np.int64) * 4 + c["channel"]
    t = c["frame"] * 0.05
    seg = P.segment_tracks(ids, t, c["x_nm"] + rng.normal(0, sigma),
                           c["y_nm"] + rng.normal(0, sigma), sigma, exposure=0.05)
    comp = np.zeros(len(seg.tracks["id"]), int)
    code = np.searchsorted(seg.tracks["id"], ids)
    comp[code] = c["component"]
    n_walking = np.bincount(code, c["state_true"] == 0, minlength=len(comp))
    called = seg.tracks["n_walks"] > 0
    walkers = (comp == 0) & (n_walking >= 6)
    assert walkers.sum() >= 50
    assert called[walkers].mean() >= 0.85
    assert called[comp == 1].mean() <= 0.02
    assert called[comp == 2].mean() <= 0.15
    truth_state = np.where(c["state_true"] >= 2, P.OTHER, c["state_true"])
    assert np.mean(seg.state == truth_state) >= 0.9
