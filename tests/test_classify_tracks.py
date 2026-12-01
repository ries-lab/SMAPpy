"""*Classify tracks* (`plugins/classify_tracks.py`) and `smappy.track_classes`: each track's own
precision, the classes, the two colours paired against chance, the classes in time -- on tracks
drawn with known kinds.  The plugin on *Fit moving spots*' simulated movie is in
`test_fit_tracks.py`, beside the fit it needs."""
import numpy as np
import pytest

from smappy import track_classes as TC

OWN_S = 0.1          # alternating excitation: each colour every 100 ms
NOISE = 60.0         # the real scatter, several times what the fits report


def _tracks(rng):
    """``(tid, own, x, y, err, static, kinds)``: a walker, a stopped one, a diffuser, a short
    one and a static spot, each its own id, positions with `NOISE` and a reported error of
    10 nm."""
    parts, kinds = [], {}

    def add(tid, own, x, y, kind, static=False):
        parts.append((np.full(len(own), tid), own, x + rng.normal(0, NOISE, len(own)),
                      y + rng.normal(0, NOISE, len(own)), np.full(len(own), static)))
        kinds[tid] = kind

    n = 40
    own = np.arange(n)
    add(1, own, 5000 + 600.0 * own * OWN_S, 3000 + 200.0 * own * OWN_S, "walker")
    add(2, own, np.full(n, 20000.0), np.full(n, 3000.0), "stopped")
    add(3, own, 30000 + np.cumsum(rng.normal(0, 250, n)), 3000 + np.cumsum(rng.normal(0, 250, n)),
        "diffusing")
    add(4, np.arange(5), np.full(5, 40000.0), np.full(5, 3000.0), "short")
    add(5, np.arange(0, 150, 5), np.full(30, 50000.0), np.full(30, 3000.0), "stuck", static=True)
    add(6, np.arange(0, 10, 5), np.full(2, 60000.0), np.full(2, 3000.0), "short", static=True)
    tid, own, x, y, static = (np.concatenate(v) for v in zip(*parts))
    return tid, own, x, y, np.full(len(tid), 10.0), static, kinds


def test_a_track_s_precision_is_its_own_scatter_not_the_fit_s_reported_one():
    rng = np.random.default_rng(0)
    n = 200
    own = np.arange(n)
    x = 500.0 * own * OWN_S + rng.normal(0, NOISE, n)       # a walk cancels in second differences
    y = rng.normal(0, NOISE, n)
    s = TC.track_sigma(np.ones(n, np.int64), own, x, y, np.full(n, 10.0))
    assert s[0] == pytest.approx(NOISE, rel=0.15)
    assert np.all(s == s[0])
    # never below the fit's own, and the fit's own where there is too little to measure
    assert TC.track_sigma(np.ones(n, np.int64), own, x, y, np.full(n, 90.0))[0] == 90.0
    assert TC.track_sigma(np.ones(3, np.int64), own[:3], x[:3], y[:3], np.full(3, 10.0))[0] == 10.0


def test_each_kind_of_track_gets_its_class():
    rng = np.random.default_rng(1)
    tid, own, x, y, err, static, kinds = _tracks(rng)
    out = TC.classify(tid, own, x, y, err, OWN_S, 0.05, static=static, static_step=5)
    got = {int(i): TC.CLASSES[c] for i, c in zip(out["id"], out["class"])}
    assert got == kinds
    k = list(out["id"]).index(1)
    assert out["longest_walk_nm"][k] > 1500
    assert out["walk_speed_nm_s"][k] == pytest.approx(np.hypot(600, 200), rel=0.15)
    assert out["sigma_nm"][k] == pytest.approx(NOISE, rel=0.35)
    assert out["span_s"][list(out["id"]).index(5)] == pytest.approx(150 * OWN_S, rel=0.01)


def test_with_the_fit_s_reported_precision_the_walker_reads_as_diffusing():
    # why the classes measure each track's precision: told 10 nm, a walker scattering 60 nm
    # is explained better by diffusion than by lines
    from smappy.tracking.processive import DIFFUSE, segment_tracks
    rng = np.random.default_rng(2)
    n = 40
    own = np.arange(n)
    x = 600.0 * own * OWN_S + rng.normal(0, NOISE, n)
    y = rng.normal(0, NOISE, n)
    seg = segment_tracks(np.ones(n, np.int64), own * OWN_S, x, y, 10.0, exposure=0.05)
    assert np.mean(seg.state == DIFFUSE) > 0.5 or not (seg.segments["kind"] == 0).any()
    out = TC.classify(np.ones(n, np.int64), own, x, y, np.full(n, 10.0), OWN_S, 0.05)
    assert TC.CLASSES[out["class"][0]] == "walker"


def _pair(rng, n=60, lag=0.05, offset=(40.0, -30.0)):
    """A molecule seen in both colours, alternating, walking; and a colour-1 track elsewhere."""
    t0 = np.arange(n) * 2 * 0.05
    t1 = t0 + lag
    walk = lambda t: (5000 + 500.0 * t, 3000 + 100.0 * t)     # noqa: E731
    x0, y0 = walk(t0)
    x1, y1 = walk(t1)
    x1, y1 = x1 + offset[0], y1 + offset[1]
    lone = np.arange(n) * 2 * 0.05 + lag
    t = np.r_[t0, t1, lone]
    x = np.r_[x0, x1, np.full(n, 20000.0)] + rng.normal(0, 30, 3 * n)
    y = np.r_[y0, y1, np.full(n, 3000.0)] + rng.normal(0, 30, 3 * n)
    tid = np.repeat([1, 2, 3], n)
    colour = np.repeat([0, 1, 1], n)
    return tid, colour, t, x, y


def test_the_two_colours_of_one_walking_molecule_pair_and_move_together_and_chance_finds_none():
    rng = np.random.default_rng(3)
    tid, colour, t, x, y = _pair(rng)
    pairs = TC.pair_tracks(tid, colour, t, x, y)
    # every track a molecule, as MINFLUX dual colour's pair_id: the pair one, track 3 its own
    assert pairs.ids.tolist() == [1, 2] and pairs.both.tolist() == [True, False]
    assert pairs.n_pairs == 1 and pairs.n_comoving == 1
    assert pairs.pair_id[tid == 1].tolist() == pairs.pair_id[tid == 2].tolist() == [1] * 60
    assert (pairs.pair_id[tid == 3] == 2).all()
    assert pairs.track_pair == {1: 1, 2: 1, 3: 2}
    assert pairs.values["comoving"].tolist() == [1, 0] and pairs.values["windows"][0] >= 3
    assert pairs.values["separation_nm"][0] == pytest.approx(50, abs=25)
    assert (pairs.values["track_0"][0], pairs.values["track_1"][0]) == (1, 2)
    assert TC.chance_pairs(tid, colour, t, x, y).n_pairs == 0


def test_a_pair_together_but_moving_apart_is_not_co_moving():
    rng = np.random.default_rng(4)
    tid, colour, t, x, y = _pair(rng)
    # both start in one place and walk at 100 nm/s, at right angles: close for the first
    # second and a half, never the same way
    first, second = tid == 1, tid == 2
    x[first] = 5000 + 100.0 * t[first] + rng.normal(0, 20, first.sum())
    y[first] = 3000 + rng.normal(0, 20, first.sum())
    x[second] = 5000 + rng.normal(0, 20, second.sum())
    y[second] = 3000 + 100.0 * t[second] + rng.normal(0, 20, second.sum())
    o = TC.PairOptions(min_fraction=0.1, min_speed_nm_s=50.0, min_travel_nm=50.0)
    pairs = TC.pair_tracks(tid, colour, t, x, y, o)
    assert pairs.n_pairs == 1 and pairs.both[0]
    assert pairs.values["windows"][0] >= 3
    assert pairs.values["comoving"][0] == 0
    assert pairs.values["angle_deg"][0] == pytest.approx(90, abs=25)


def test_the_classes_in_time_count_the_tracks_present_in_each_window():
    tid = np.array([1, 1, 1, 2, 2, 3])
    t = np.array([0.0, 5.0, 12.0, 11.0, 19.0, 25.0])
    edges, counts = TC.classes_in_time(tid, t, np.array([1, 2, 3]), np.array([1, 2, 1]), 10.0)
    assert np.allclose(edges, [0, 10, 20, 30])
    assert counts[:, 1].tolist() == [1, 1, 1]          # walkers: track 1 twice, then track 3
    assert counts[:, 2].tolist() == [0, 1, 0]          # stopped: track 2


def test_the_plugin_writes_classes_and_pairs_and_counts_per_lit_area():
    from smappy.locs import Localizations
    from smappy.plugins import Context
    from smappy.plugins.classify_tracks import ClassifyTracks, ClassifyTracksSettings
    from smappy.track_fit import RECORD
    rng = np.random.default_rng(5)
    tid, colour, t, x, y = _pair(rng)
    frame = np.round(t / 0.05).astype(np.int64)
    locs = Localizations({"x_nm": x.astype(np.float32), "y_nm": y.astype(np.float32),
                          "frame": frame, "track_id": tid, "channel": colour.astype(np.int32),
                          "camera_channel": colour.astype(np.int32),
                          "xy_err_nm": np.full(len(t), 10.0, np.float32),
                          "layer": np.zeros(len(t), np.int8), "lit": np.ones(len(t), np.int8)},
                         {RECORD: {"halves": [{"first": 0, "step": 2, "lit_area_um2": 100.0},
                                              {"first": 1, "step": 2, "lit_area_um2": 50.0}],
                                   "frame_time_s": 0.05, "static_every": 5}})
    result = ClassifyTracks().run(Context(locs=locs), ClassifyTracksSettings())
    out = result.locs
    assert set(np.unique(np.asarray(out["track_class"])[tid == 1])) == {TC.WALKER}
    assert np.asarray(out["pair_id"])[tid == 3].tolist() == [2] * 60   # a molecule of one colour
    v = result.data["region_values"]
    assert v["comoving"].tolist() == [1.0, 1.0, 0.0] and v["dual"].tolist() == v["comoving"].tolist()
    assert v["pair"].tolist() == [1, 1, 2]
    # per molecule: in both colours, co-moving, walking when any of its tracks walks
    mol = result.data["pair_values"]
    assert mol["together"].tolist() == [1, 0] and mol["comoving"].tolist() == [1, 0]
    assert mol["walker"][0] == 1
    assert result.data["pairs"] == {"together": 1, "comoving": 1, "chance_together": 0,
                                    "chance_comoving": 0}
    assert out.metadata["track_pairs"] == {**result.data["pairs"], "chance_shift_nm": 3000.0}
    assert result.data["areas_um2"] == {0: 100.0, 1: 50.0} and result.data["area_from"] == "lit"
    assert "track_id" in result.id_regions and "pair_id" in result.id_regions
    assert "own frames the fit's record" in result.text


def test_a_walk_whose_last_three_fits_lie_together_ends_without_a_stop():
    # a walk at 600 nm/s whose last three fits stand within noise of each other: with the
    # segmentation's own three localizations that end reads as a pause, with five it stays walk
    rng = np.random.default_rng(3)
    n = 25
    own = np.arange(n)
    along = 600.0 * own * OWN_S
    along[-3:] = along[-3]
    tid = np.ones(n, np.int64)
    x = 5000 + along + rng.normal(0, 20, n)
    y = 3000 + rng.normal(0, 20, n)
    err = np.full(n, 20.0)
    from smappy.tracking.processive import PAUSED, segment_tracks
    sig = TC.track_sigma(tid, own, x, y, err)
    three = segment_tracks(tid, own * OWN_S, x, y, sig, exposure=0.05, min_pause=3)
    assert (three.state[-3:] == PAUSED).all()
    out = TC.classify(tid, own, x, y, err, OWN_S, 0.05)
    assert TC.ClassOptions().min_pause == 5
    assert out["class"][0] == TC.WALKER and out["paused_share"][0] == 0.0


def test_the_network_state_turns_a_walker_it_doubts_unclear_and_promotes_a_track_it_calls_walking():
    rng = np.random.default_rng(1)
    tid, own, x, y, err, static, kinds = _tracks(rng)
    # the network doubts the walker (1) and calls the diffuser (3) walking
    p_walk = np.where(tid == 3, 0.9, np.where(tid == 1, 0.1, 0.0))
    opts = TC.ClassOptions(state_gate=0.3, state_promote=0.6)
    out = TC.classify(tid, own, x, y, err, OWN_S, 0.05, opts, static=static, static_step=5, p_walk=p_walk)
    got = {int(i): TC.CLASSES[c] for i, c in zip(out["id"], out["class"])}
    assert got[1] == "unclear" and got[3] == "walker"
    assert got[5] == "stuck" and got[4] == "short"
    assert out["p_walk_mean"][list(out["id"]).index(3)] == pytest.approx(0.9)
    # without the options the state changes nothing
    plain = TC.classify(tid, own, x, y, err, OWN_S, 0.05, static=static, static_step=5, p_walk=p_walk)
    assert {int(i): TC.CLASSES[c] for i, c in zip(plain["id"], plain["class"])} == kinds
