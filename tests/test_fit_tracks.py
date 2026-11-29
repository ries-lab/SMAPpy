"""*Fit moving spots* (`plugins/fit_tracks.py`) and its array functions: the dynamic layer
(`dynamic_layer`), the fits the motion filter admits (`motion_filter.admit`), the walking test
(`traces.walking`) -- on a small simulation of the kinesin preset, with its truth."""
import numpy as np
import pytest

from smappy import dynamic_layer as dl
from smappy import motion_filter as mf
from smappy import traces as T

PRESET = "Kinesin tracking (two colours)"


# ---------------------------------------------------------------------- the array functions
def test_own_frames_from_brightness_follow_the_brighter_half_and_give_the_other_the_rest():
    rng = np.random.default_rng(0)
    n = 60
    lit_first = np.tile([500.0, 7.0], n // 2) * np.linspace(1, 0.5, n)   # bleaching
    # the dim half is brighter under the other laser (the far-red half in the 488 nm frames)
    dim = np.tile([65.0, 12.0], n // 2)
    bright = np.c_[lit_first, dim] + rng.normal(0, 1, (n, 2))
    own, said = dl.own_frames(bright, "auto")
    assert np.array_equal(own[0], np.arange(0, n, 2))
    assert np.array_equal(own[1], np.arange(1, n, 2))
    assert "even" in said[0] and "odd" in said[1]
    # typed, and lit throughout
    own, _ = dl.own_frames(bright, "first 2")
    assert np.array_equal(own[1], np.arange(0, n, 2))
    flat = np.ones((n, 2)) * 100 + rng.normal(0, 1, (n, 2))
    own, said = dl.own_frames(flat, "auto")
    assert all(len(o) == n for o in own) and "every frame" in said[0]


def test_the_sampled_running_median_is_the_exact_one_at_its_samples_and_close_between():
    rng = np.random.default_rng(1)
    t = np.arange(120)[:, None, None]
    stack = (100 + 0.5 * t + rng.normal(0, 3, (120, 8, 9))).astype(np.float32)
    exact = mf._running_median(stack, 10, 1)
    assert np.allclose(dl.running_median(stack, 10, every=1), exact)
    sampled = dl.running_median(stack, 10, every=5)
    assert np.allclose(sampled[::5], exact[::5])
    assert np.sqrt(np.mean((sampled - exact) ** 2)) < 1.0        # the median of 21 frames of noise 3
    static, dynamic, pedestal = dl.layers(stack, 10, 5)
    assert np.allclose(dynamic, stack - static + pedestal, atol=1e-4)
    assert pedestal.shape == stack.shape[1:]


def test_the_pedestal_is_the_level_around_each_pixel_without_its_static_spots():
    # a lit disc on a dark surround, static spots on both: the map is the disc's level inside,
    # the surround's outside, and a spot does not raise it
    yy, xx = np.mgrid[0:120, 0:200]
    level = np.where(np.hypot(xx - 60, yy - 60) < 50, 500.0, 20.0)
    spots = np.zeros_like(level)
    for x, y in ((60, 60), (40, 80), (150, 30), (170, 100)):
        spots += 300 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
    static = np.repeat((level + spots)[None], 5, axis=0).astype(np.float32)
    p = dl.pedestal_map(static)
    assert p[60, 60] == pytest.approx(500, rel=0.01)
    assert p[30, 150] == pytest.approx(20, rel=0.05)
    assert p[100, 170] == pytest.approx(20, rel=0.05)


def test_admit_keeps_the_usual_fits_and_only_dim_ones_near_a_path():
    frame = np.array([0, 0, 0, 1, 1])
    x = np.array([0.0, 1000.0, 5000.0, 0.0, 1000.0])
    y = np.zeros(5)
    usual = np.array([True, False, False, False, False])
    loose = np.array([True, True, True, False, True])
    points = {"frame": np.array([0, 1]), "x": np.array([1100.0, 3000.0]), "y": np.zeros(2),
              "score": np.array([7.0, 5.0]), "vx": np.array([500.0, 0.0]), "vy": np.zeros(2)}
    a = mf.admit(frame, x, y, usual, loose, points, near=200.0)
    # the usual one kept unvouched; the dim one at 100 nm from frame 0's point admitted; the dim
    # one far from it, the one failing the loose filter and the one near a point of another
    # frame are not
    assert a["keep"].tolist() == [True, True, False, False, False]
    assert a["admitted"].tolist() == [False, True, False, False, False]
    assert a["motion_score"][1] == 7.0 and a["vx"][1] == 500.0
    assert np.isnan(a["motion_score"][[0, 2, 3, 4]]).all()


def test_the_walking_test_passes_a_steady_walker_and_fails_a_diffuser_and_a_jump():
    rng = np.random.default_rng(2)
    n = 30
    t = np.arange(n, dtype=float) * 0.1
    walker = np.c_[500.0 * t + rng.normal(0, 15, n), 50.0 * t + rng.normal(0, 15, n)]
    diffuser = np.cumsum(rng.normal(0, 60, (n, 2)), axis=0)
    jump = np.c_[np.r_[np.zeros(n // 2), np.full(n - n // 2, 1500.0)] + rng.normal(0, 15, n),
                 rng.normal(0, 15, n)]
    xy = np.concatenate([walker, diffuser, jump])
    ids = np.repeat([1, 2, 3], n)
    time = np.tile(t, 3)
    r = T.runs(ids, time)
    x, y, tt = xy[r.order, 0], xy[r.order, 1], time[r.order]
    assert T.walking(r, x, y, tt).tolist() == [True, False, False]
    vx, vy = T.line_velocity(r, x, y, tt)
    assert np.hypot(vx[0], vy[0]) == pytest.approx(np.hypot(500, 50), rel=0.05)


# ---------------------------------------------------------------------- a small simulation
@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    """The kinesin preset, small: 160 frames of two 160 px halves, written as a TIFF."""
    from smappy.plugins import Context, settings_from
    from smappy.plugins.simulate import Simulate, SimulateSettings, preset_values
    values = preset_values(PRESET)
    values.update({"n_frames": 160, "camera.size_px": 160, "field_um": 16.9,
                   "cell.footprint_um": 10.0, "cell.filaments": 12, "cell.tubes": 20,
                   "acquisition.blur_steps": 2, "camera.tiff": True})
    s = settings_from(SimulateSettings, values)
    s.seed = 3
    folder = tmp_path_factory.mktemp("kinesin")
    s.camera.path = str(folder / "small.sim.yaml")
    Simulate().run(Context(), s)
    from smappy.io.tiff import open_stack
    return {"recipe": s.camera.path, "tif": str(folder / "small.tif"), "settings": s,
            "truth": open_stack(s.camera.path).truth(), "map": str(folder / "small_2ct.h5")}


def _settings(movie, **parts):
    from smappy.plugins.fit_tracks import TrackFitSettings
    s = TrackFitSettings()
    sim = movie["settings"]
    s.source.path = movie["tif"]
    c = s.camera
    c.conversion, c.offset = sim.camera.conversion, sim.camera.offset
    c.pixelsize_um, c.read_noise_e = sim.optics.pixelsize_nm / 1000, sim.camera.read_noise * sim.camera.conversion
    c.frame_time_ms, c.em_on = sim.frame_time_ms, False
    s.channels.split = "two channels"
    s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
    s.excitation.mode = "auto"
    s.output.save = False
    for name, changes in parts.items():
        for key, value in changes.items():
            setattr(getattr(s, name), key, value)
    return s


def _run(movie, **parts):
    from smappy.plugins import Context
    from smappy.plugins.fit_tracks import FitTracks
    return FitTracks().run(Context(), _settings(movie, **parts))


def _walker_recall(truth, locs):
    """The share of colour 1's true walking spots in focus (|z| <= 300 nm, as the kinesin
    benchmarks' scorer) that a kept fit of the GFP half lies within 200 nm of, in its frame."""
    from scipy.spatial import cKDTree
    t = {k: np.asarray(truth[k]) for k in ("frame", "x_nm", "y_nm", "channel", "state_true",
                                           "component", "z_nm", "photons")}
    w = ((t["channel"] == 1) & (t["component"] == 0) & (t["state_true"] == 0)
         & (np.abs(t["z_nm"]) <= 300) & (t["photons"] >= 1))
    f = np.asarray(locs["frame"])
    mine = np.asarray(locs["camera_channel"]) == 0
    key = 1e7
    tree = cKDTree(np.c_[np.asarray(locs["x_nm"])[mine] + f[mine] * key, np.asarray(locs["y_nm"])[mine]])
    d, _ = tree.query(np.c_[t["x_nm"][w] + t["frame"][w] * key, t["y_nm"][w]], distance_upper_bound=200)
    return float(np.mean(np.isfinite(d))), int(w.sum())


@pytest.mark.slow
def test_own_frames_found_from_brightness_agree_with_the_recipe(movie):
    from smappy.camera import to_photons
    from smappy.io.tiff import open_stack
    from smappy.plugins.fit_tracks import FitTracks
    s = _settings(movie)
    plugin = FitTracks()
    source = open_stack(s.source.path)
    camera = s.camera.resolve(source)
    frames = np.concatenate([b for _, b in source.frames(chunk=200)])
    engine = plugin.engine(s, camera, None, plugin.model(s, camera), source)
    own, _ = dl.own_frames(dl.brightness(engine.halves(to_photons(frames, camera))), "auto")
    sim = movie["settings"]
    lasers = sim.acquisition.lasers(sim.n_frames)
    for c in (0, 1):
        assert np.array_equal(own[c], mf.own_frames(lasers, c + 1))


@pytest.mark.slow
def test_the_dynamic_layer_finds_more_in_focus_walkers_than_a_raw_fit(movie):
    raw = _run(movie, static={"on": False}, motion={"on": False})
    dynamic = _run(movie, motion={"on": False})
    r_raw, n = _walker_recall(movie["truth"], raw.locs)
    r_dyn, _ = _walker_recall(movie["truth"], dynamic.locs)
    assert n > 200
    assert r_dyn > 1.5 * r_raw, (r_raw, r_dyn)            # 0.06 against 0.11 when written
    # a fit without the filter admits nothing
    assert not np.any(np.asarray(dynamic.locs["admitted"]))


@pytest.fixture(scope="module")
def fitted(movie):
    """The whole fitter, the halves overlaid by the simulation's own map (a _2ct.h5)."""
    return _run(movie, beads={"source": "file", "path": movie["map"]})


@pytest.mark.slow
def test_admitted_fits_come_only_near_the_motion_filters_paths(fitted):
    locs = fitted.locs
    admitted = np.asarray(locs["admitted"]) > 0
    assert 0 < admitted.sum() < 0.2 * len(locs)
    # every admitted fit carries the path point it was admitted by: its score and velocity
    score = np.asarray(locs["motion_score"])
    assert np.isfinite(score[admitted]).all()
    assert (score[admitted] >= 4.0).all()
    speed = np.hypot(np.asarray(locs["vx_nm_s"]), np.asarray(locs["vy_nm_s"]))[admitted]
    assert np.median(speed) == pytest.approx(550, rel=0.5)        # the preset's 0.55 um/s
    # and passes the loose filter
    assert (np.asarray(locs["xy_err_nm"])[admitted] <= 60).all()
    assert (np.asarray(locs["sigma_nm"])[admitted] <= 350).all()


@pytest.mark.slow
def test_the_halves_are_overlaid_linked_per_colour_and_the_tracks_are_regions(fitted):
    locs = fitted.locs
    channel = np.asarray(locs["channel"])
    assert set(np.unique(channel)) == {0, 1}
    assert np.array_equal(channel, np.asarray(locs["camera_channel"]))
    # the second half moved onto the first: both colours within the first half's 160 px
    x = np.asarray(locs["x_nm"]) / 105.6
    assert np.percentile(x[channel == 1], 99) < 167
    track = np.asarray(locs["track_id"])
    tracked = track >= 0
    # a track holds one colour
    for t in np.unique(track[tracked])[:200]:
        assert len(np.unique(channel[track == t])) == 1
    table = fitted.id_regions["track_id"]["Fit moving spots"]
    assert len(table.ids) == len(np.unique(track[tracked]))
    v = fitted.data["region_values"]
    for name in ("channel", "n_locs", "frame_first", "frame_last", "duration_s", "displacement_nm",
                 "speed_nm_s", "eccentricity", "walking", "admitted_share"):
        assert name in v
    walking = v["walking"] > 0
    assert walking.sum() >= 10
    # the walkers' speeds are the preset's, 0.55 +- 0.2 um/s
    assert np.median(v["speed_nm_s"][walking]) == pytest.approx(550, rel=0.35)
    # the dynamic layer's tracks are at least the minimum length; the static layer's spots are
    # linked apart, numbered after them, and may be one spot
    static = v["layer"] > 0
    assert (v["n_locs"][~static] >= 5).all()
    assert static.any() and not (walking & static).any()


@pytest.mark.slow
def test_the_static_layer_s_spots_are_kept_apart_and_the_fit_records_its_frames_and_lit_area(fitted):
    from smappy.track_fit import RECORD
    locs = fitted.locs
    layer = np.asarray(locs["layer"])
    track = np.asarray(locs["track_id"])
    # static spots only in the frames where the median was computed exactly: every 5th own frame
    record = locs.metadata[RECORD]
    assert record["static_every"] == 5 and record["static_spots"]
    for c, half in enumerate(record["halves"]):
        assert half["step"] == 2                         # the preset alternates
        m = (layer == 1) & (np.asarray(locs["camera_channel"]) == c)
        own = (np.asarray(locs["frame"])[m] - half["first"]) // half["step"]
        assert m.any() and (own % 5 == 0).all()
        assert 0 < half["lit_area_um2"] <= 16.9 ** 2
    # the static tracks never share an id with a dynamic one
    assert not set(track[(layer == 1) & (track >= 0)]) & set(track[(layer == 0) & (track >= 0)])
    assert set(np.unique(np.asarray(locs["lit"]))) <= {0, 1}


@pytest.mark.slow
def test_the_preview_redraws_a_new_threshold_from_the_score_it_kept(movie):
    import time

    from smappy.plugins import Context
    from smappy.plugins.fit_tracks import FitTracks
    plugin = FitTracks()
    s = _settings(movie)
    first = plugin.preview(Context(), s, 80)
    rows = first.data["halves"]
    assert len(rows) == 2 and all(r["score"] is not None for r in rows)
    s.motion.threshold = 8.0
    started = time.perf_counter()
    again = plugin.preview(Context(), s, 80)
    assert time.perf_counter() - started < 2.0
    for a, b in zip(rows, again.data["halves"]):
        assert len(b["px"]) <= len(a["px"])
        assert np.array_equal(a["score"], b["score"])


@pytest.mark.slow
def test_one_colour_on_the_whole_chip_finds_the_walkers_without_colours_or_beads(movie, tmp_path):
    """The GFP half's own frames as a movie of their own: one colour, every frame lit."""
    import tifffile

    from smappy.io.tiff import open_stack
    frames = np.concatenate([b for _, b in open_stack(movie["tif"]).frames(chunk=200)])
    w = frames.shape[2] // 2
    path = tmp_path / "one_colour.tif"
    tifffile.imwrite(str(path), frames[0::2, :, :w])
    one = _run({**movie, "tif": str(path)}, channels={"split": "whole chip"},
               excitation={"mode": "simultaneous"})
    locs = one.locs
    for column in ("channel", "camera_channel"):
        assert column not in locs
    assert "channel" not in one.data["region_values"]
    assert "colour" not in one.text
    walking = one.data["region_values"]["walking"] > 0
    assert walking.sum() >= 5
    assert np.any(np.asarray(locs["admitted"]) > 0)
    # the same walkers' spots as the two-colour fit's GFP half, frames numbered as the movie's
    truth = movie["truth"]
    shifted = {k: np.asarray(truth[k]) for k in truth.keys()}
    shifted["frame"] = shifted["frame"] // 2
    from smappy.locs import Localizations
    as_half = Localizations({**locs.columns, "camera_channel": np.zeros(len(locs), np.int8)}, {})
    recall, n = _walker_recall(shifted, as_half)
    both = _walker_recall(truth, _run(movie).locs)[0]
    assert recall == pytest.approx(both, abs=0.05), (recall, both)


def _true_state(truth, locs, within_nm: float = 200.0):
    """Each localization's true state (`simulate.molecules.STATES`; -1: no true spot within
    ``within_nm`` in its frame) -- the nearest true spot of its frame."""
    from scipy.spatial import cKDTree
    t = {k: np.asarray(truth[k]) for k in ("frame", "x_nm", "y_nm", "state_true")}
    key = 1e7
    tree = cKDTree(np.c_[t["x_nm"] + t["frame"] * key, t["y_nm"]])
    f = np.asarray(locs["frame"])
    d, i = tree.query(np.c_[np.asarray(locs["x_nm"]) + f * key, np.asarray(locs["y_nm"])],
                      distance_upper_bound=within_nm)
    ok = np.isfinite(d)
    out = np.full(len(f), -1)
    out[ok] = t["state_true"][i[ok]]
    return out


@pytest.mark.slow
def test_classify_tracks_on_the_fit_finds_walkers_stuck_molecules_and_pairs_above_chance(fitted, movie):
    from smappy.plugins import Context
    from smappy.plugins.classify_tracks import ClassifyTracks, ClassifyTracksSettings
    from smappy.simulate.molecules import STATES
    from smappy.track_classes import STUCK, WALKER
    result = ClassifyTracks().run(Context(locs=fitted.locs), ClassifyTracksSettings())
    locs = result.locs
    cls = np.asarray(locs["track_class"])
    state = _true_state(movie["truth"], locs)
    track = np.asarray(locs["track_id"])
    # the walker class: mostly true walkers (the prototype's precision on the preset, 0.71-0.75)
    walkers = np.unique(track[cls == WALKER])
    assert len(walkers) >= 5
    walking = [np.mean(state[track == w] == STATES["walking"]) > 0.5 for w in walkers]
    assert np.mean(walking) >= 0.6
    # the stuck class: the static layer's long-lived spots, on true stuck molecules
    stuck = np.unique(track[cls == STUCK])
    assert len(stuck) >= 3
    assert (np.asarray(locs["layer"])[cls == STUCK] == 1).all()
    on_stuck = [np.mean(state[track == s] == STATES["stuck"]) > 0.5 for s in stuck]
    assert np.mean(on_stuck) >= 0.6
    # some of the preset's molecules carry both dyes: more pairs than chance gives (a few in
    # this small movie; movie 6, 208 against 25)
    pairs = result.data["pairs"]
    assert pairs["together"] > pairs["chance_together"]
    assert result.data["area_from"] == "lit"
