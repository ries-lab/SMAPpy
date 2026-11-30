"""*Track view*: a kymograph along one track, from the raw frames, and the
track's path and position along itself; two colours of a mirrored split
camera read at the same places in the sample."""
import warnings

import numpy as np
import pytest

from smappy import kymograph as K
from smappy import plugins
from smappy.locs import Localizations
from smappy.session import Session

PLUGIN = "Analysis/Tracking/Track view"


def moving_spot(n=60, size=64, speed_px=0.4, angle_deg=30.0, sigma=1.3, amp=100.0):
    """A movie of one Gaussian spot moving in a straight line at ``speed_px``
    per frame, and its positions in pixels."""
    a = np.radians(angle_deg)
    t = np.arange(n)
    x = 20 + speed_px * t * np.cos(a)
    y = 20 + speed_px * t * np.sin(a)
    yy, xx = np.mgrid[:size, :size]
    stack = np.stack([amp * np.exp(-((xx - x[i]) ** 2 + (yy - y[i]) ** 2) / (2 * sigma ** 2))
                      for i in range(n)]).astype(np.float32) + 10.0
    return stack, x, y, t


def test_the_kymograph_s_ridge_moves_at_the_spot_s_speed():
    stack, x, y, t = moving_spot()
    points, s, normals = K.line_points(x, y, t, margin=5.0, step=0.5)
    img = K.sample(stack, K.across_points(points, normals, 1.0))
    assert img.shape == (len(t), len(s))
    ridge = s[np.argmax(img, axis=1)]
    slope = np.polyfit(t, ridge, 1)[0]
    assert slope == pytest.approx(0.4, abs=0.01)          # forward in time: positive
    # the curve reaches the margin past both ends
    along = K.project(x, y, points, s)
    assert s[0] == pytest.approx(along.min() - 5.0, abs=0.5)
    assert s[-1] == pytest.approx(along.max() + 5.0, abs=0.5)


def test_a_track_walking_backwards_still_has_a_positive_speed():
    _, x, y, t = moving_spot()
    points, s, _ = K.line_points(x[::-1], y[::-1], t, margin=2.0, step=0.5)
    along = K.project(x[::-1], y[::-1], points, s)
    assert K.line_speed(t, along)[0] == pytest.approx(0.4, abs=0.02)


def test_the_path_follows_a_bent_track_and_measures_its_arc_length():
    r, n = 15.0, 80
    phi = np.linspace(0, np.pi / 2, n)
    x, y, t = 30 + r * np.cos(phi), 30 + r * np.sin(phi), np.arange(n)
    points, s, normals = K.path_points(x, y, t, margin=3.0, step=0.25, window=3)
    along = K.project(x, y, points, s)
    assert along[-1] - along[0] == pytest.approx(r * np.pi / 2, rel=0.03)
    # the path lies on the arc, its normals point across it
    inner = (s >= 0) & (s <= s.max() - 3.0)
    assert np.abs(np.hypot(points[inner, 0] - 30, points[inner, 1] - 30) - r).max() < 0.3
    radial = (points[inner] - 30) / r
    assert np.abs(np.sum(radial * normals[inner], axis=1)).min() > 0.95
    # the straight line, through the centroid, misses the middle of the arc by a spot width
    line, _, _ = K.line_points(x, y, t, margin=3.0, step=0.25)
    mid = n // 2
    assert np.hypot(*(line - [x[mid], y[mid]]).T).min() > 1.2


def test_a_point_off_the_frame_reads_nan_not_the_edge():
    stack = np.ones((2, 10, 10), np.float32)
    where = np.array([[[5.0, 5.0]], [[20.0, 5.0]]])
    img = K.sample(stack, where)
    assert img[:, 0].tolist() == [1.0, 1.0] and np.isnan(img[:, 1]).all()


def test_each_colour_s_own_frames_are_read_from_its_localizations():
    frames = np.r_[np.arange(0, 100, 2), np.arange(1, 100, 2), [3, 5]]
    colour = np.r_[np.zeros(50), np.ones(50), [0, 0]]
    assert K.own_frames(frames, colour, [0, 1]) == {0: 0, 1: 1}
    # a colour with too few localizations to tell takes the other parity
    assert K.own_frames(np.r_[np.arange(0, 40, 2), [7]], np.r_[np.zeros(20), [1]],
                        [0, 1]) == {0: 0, 1: 1}
    # both in every frame: simultaneous
    every = np.r_[np.arange(50), np.arange(50)]
    assert K.own_frames(every, np.r_[np.zeros(50), np.ones(50)], [0, 1]) == {0: None, 1: None}
    assert K.own_frames(frames, colour, [0, 1], "every frame") == {0: None, 1: None}
    with pytest.raises(ValueError, match="alternating"):
        K.own_frames(every, np.r_[np.zeros(50), np.ones(50)], [0, 1], "alternating")


def test_an_off_frame_s_row_repeats_the_colour_s_last_own_frame():
    window = np.arange(5, 11)
    assert K.held(window, 0).tolist() == [1, 1, 1, 3, 3, 5]      # 6, 6, 6, 8, 8, 10
    assert K.held(window, 1).tolist() == [0, 0, 2, 2, 4, 4]
    assert K.held(window, None).tolist() == list(range(6))


def straight_track_table():
    """Two tracks at 500 nm/s on 50 ms frames, no movie anywhere."""
    t = np.arange(40)
    x = np.r_[1000 + 25.0 * t, 5000 + np.zeros(20)]
    y = np.r_[2000 + np.zeros(40), 5000 + 25.0 * np.arange(20)]
    return Localizations({"x_nm": x, "y_nm": y, "frame": np.r_[t, np.arange(20)],
                          "track_id": np.r_[np.full(40, 1), np.full(20, 2)]},
                         {"camera": {"frame_time_ms": 50.0, "pixelsize_um": 0.1},
                          "pixelsize_nm": 100.0})


def test_without_the_movie_it_draws_the_track_and_says_why_there_is_no_kymograph():
    session = Session(straight_track_table())
    session.show_grouped(0, False)
    cls = plugins.get(PLUGIN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = session.run(cls(), cls.Settings())
    assert r.values["track"] == 1 and r.values["n_locs"] == 40
    assert r.values["speed_nm_s"] == pytest.approx(500.0, rel=1e-6)
    assert r.values["displacement_nm"] == pytest.approx(975.0)
    assert r.values["duration"] == pytest.approx(1.95)
    assert "no kymograph" in r.text
    r = session.run(cls(), cls.Settings(track=2))
    assert r.values["n_locs"] == 20


def test_it_runs_per_region_on_an_roi_of_one_track():
    session = Session(straight_track_table())
    session.show_grouped(0, False)
    project = session.rois
    roi = project.add_roi(next(iter(project.sources)), [0, 0], ids={"track_id": 2},
                          spatial=False)
    cls = plugins.get(PLUGIN)
    assert cls.per_region
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cls().run(project.region_context(roi), cls.Settings())
    assert r.values["track"] == 2 and r.values["speed_nm_s"] == pytest.approx(500.0)


@pytest.fixture(scope="module")
def two_colour(tmp_path_factory):
    """Walkers whose two sites carry the two dyes, lit alternately on a
    mirrored split camera, fitted by halves, overlaid and linked: the
    kinesin workflow on the simulator."""
    from test_simulate_molecules import molecules

    from smappy.plugins import Context
    from smappy.plugins.fit import CameraSettings, GaussianFit, OutputSettings
    from smappy.plugins.overlay_channels import OverlayChannels, OverlaySettings
    from smappy.plugins.simulate import Simulate, SimulateSettings
    from smappy.simulate.settings import (
        AcquisitionSettings,
        CameraOutputSettings,
        OpticsSettings,
    )
    tmp = tmp_path_factory.mktemp("kinesin")
    s = SimulateSettings(
        n_frames=120, frame_time_ms=50, field_um=12, output="camera", background=20, seed=2,
        optics=OpticsSettings(pixelsize_nm=100, sigma_nm=130),
        acquisition=AcquisitionSettings(excitation="alternating"),
        camera=CameraOutputSettings(size_px=120, split=True, load_truth=True,
                                    split_arrangement="right-left mirrored",
                                    path=str(tmp / "k.sim.yaml")),
        components=[molecules(motion="walking", track="plane", density=0.08, speed_um_s=0.6,
                              speed_std_um_s=0.0, pause_rate_s=0.0, detach_rate_s=0.0,
                              detach_paused_rate_s=0.0, photons_1=1500, photons_2=1500,
                              sites=2, p_colour1=0.5, p_colour2=0.5)])
    made = Simulate().run(Context(), s)
    fitter = GaussianFit()
    fit = fitter.Settings()
    fit.source.path = made.written
    fit.output = OutputSettings(path=str(tmp / "k.hdf5"))
    fit.camera = CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1)
    fit.channels.split = "two channels"
    fit.channels.layout = "right-left mirrored"
    fit.channels.main_channel = "left"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        locs = fitter.run(Context(), fit).locs
    locs = OverlayChannels().run(Context(locs=locs), OverlaySettings(
        source="file", path=str(tmp / "k_2ct.h5"), save=False)).locs
    session = Session(locs)
    session.show_grouped(0, False)
    link = plugins.get("Analysis/Tracking/Link tracks")
    session.apply(link(), session.run(link(), link.Settings()))
    return session


def longest_track_roi(session, channel):
    locs = session.locs
    tid, cam = np.asarray(locs["track_id"]), np.asarray(locs["camera_channel"])
    ids, n = np.unique(tid[(tid >= 0) & (cam == channel)], return_counts=True)
    project = session.rois
    return project, project.add_roi(next(iter(project.sources)), [0, 0],
                                    ids={"track_id": int(ids[np.argmax(n)])}, spatial=False)


@pytest.mark.parametrize("channel", [0, 1])
def test_both_halves_kymographs_show_the_dimer_at_the_same_place(two_colour, channel):
    """The second half is mirrored on the chip: read through the overlay's
    map, its ridge lies on the first half's, row by row, whichever half the
    track was found in."""
    project, roi = longest_track_roi(two_colour, channel)
    cls = plugins.get(PLUGIN)
    plugin = cls()
    r = plugin.run(project.region_context(roi), cls.Settings(colours="side by side"))
    assert r.values["speed_nm_s"] == pytest.approx(600.0, rel=0.05)
    assert "channel 0 on even frames, channel 1 on odd frames" in r.text
    assert "both halves" in r.text
    # the images themselves, as the plugin drew them
    kymo = plugin_kymograph(project, roi)
    first, second = kymo["images"]
    lit = np.nanmax(first, axis=1) > np.nanpercentile(first, 90)
    lit &= np.nanmax(second, axis=1) > np.nanpercentile(second, 90)
    assert lit.sum() > 30
    apart = np.abs(np.argmax(first[lit], axis=1) - np.argmax(second[lit], axis=1))
    assert np.median(apart) <= 2                       # half-pixel steps: within 1 px


def plugin_kymograph(project, roi):
    """The kymograph's images, by the plugin's own reading."""
    from smappy.plugins.track_view import TrackView, TrackViewSettings
    plugin = TrackView()
    seen = {}
    original = plugin._kymograph

    def keep(*args, **kwargs):
        seen["kymo"] = original(*args, **kwargs)
        return seen["kymo"]
    plugin._kymograph = keep
    plugin.run(project.region_context(roi), TrackViewSettings())
    return seen["kymo"]


def test_the_figure_draws_with_marks_and_a_path(two_colour):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    project, roi = longest_track_roi(two_colour, 0)
    cls = plugins.get(PLUGIN)
    for settings in (cls.Settings(marks=True), cls.Settings(curve="path",
                                                            colours="side by side")):
        r = cls().run(project.region_context(roi), settings)
        figure = plt.figure(figsize=r.plot.size)
        r.plot.draw(figure)
        assert len(figure.axes) >= r.plot.panels
        plt.close(figure)


def test_two_colours_kymographs_touch_beside_the_merged_one(two_colour):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    project, roi = longest_track_roi(two_colour, 0)
    cls = plugins.get(PLUGIN)
    r = cls().run(project.region_context(roi), cls.Settings())
    assert r.plot.panels == 5                          # two colours, merged, path, position
    figure = plt.figure(figsize=r.plot.size)
    r.plot.draw(figure)
    kymos = figure.axes[:3]
    assert [ax.get_title() for ax in kymos][-1] == "merged"
    boxes = [ax.get_position() for ax in kymos]
    for left, right in zip(boxes, boxes[1:]):
        assert right.x0 == pytest.approx(left.x1, abs=1e-6)     # touching
    assert kymos[0].get_ylabel() and not kymos[1].get_ylabel()
    assert kymos[1].get_ylim() == kymos[0].get_ylim()
    plt.close(figure)


def test_a_molecules_tracks_of_both_colours_are_shown_together():
    from smappy.plugins.track_view import molecule_rows
    track = np.array([1, 1, 1, 2, 2, 3, 3, -1])
    pair = np.array([5, 5, 5, 5, 5, 6, 6, -1])
    rows, molecule = molecule_rows(track, pair, np.array([0, 1, 2]))
    assert molecule == 5 and rows.tolist() == [0, 1, 2, 3, 4]
    # a track in no molecule stays alone
    rows, molecule = molecule_rows(track, np.full(8, -1), np.array([5, 6]))
    assert molecule is None and rows.tolist() == [5, 6]


def test_across_is_the_signed_distance_from_the_track_line():
    from smappy.plugins.track_view import across_track, track_curve
    t = np.arange(20.0)
    # a track walking along the diagonal, every other point 30 nm to its left
    along = t * 50.0
    side = np.where(t % 2 == 0, 30.0, -30.0)
    u, n = np.array([1, 1]) / np.sqrt(2), np.array([-1, 1]) / np.sqrt(2)
    xy = along[:, None] * u + side[:, None] * n + 1000.0
    points, _s, normals, _a = track_curve(xy[:, 0], xy[:, 1], t, "line", 300.0, 100.0)
    across = across_track(xy[:, 0], xy[:, 1], points, normals)
    # the fitted line tilts a little with the zigzag: 30 nm on average
    assert np.mean(np.abs(across)) == pytest.approx(30.0, abs=1.0)
    assert np.all(np.sign(across[::2]) == -np.sign(across[1::2]))
