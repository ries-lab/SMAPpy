"""Molecules that bind, move and leave (`smappy.simulate.molecules`): the
truth the kinesin benchmark is scored on comes back -- speeds, the time
walking and paused, how long they stay, the alternation of the lasers, the
dyes on a dimer, bleaching, the motion blur and the mirrored split camera."""
import numpy as np
import pytest

from smappy.simulate import ground_truth
from smappy.simulate.molecules import (
    STATES,
    Tracks,
    make_paths,
    mean_bound_s,
    walking_share,
)
from smappy.simulate.settings import (
    AcquisitionSettings,
    CameraOutputSettings,
    CellSettings,
    ComponentSettings,
    MoleculeSettings,
    OpticsSettings,
    SceneSettings,
    StructureSettings,
)


def scene(*components, n_frames=400, alternating=False, **shared):
    acquisition = AcquisitionSettings(excitation="alternating" if alternating else "simultaneous")
    return SceneSettings(n_frames=n_frames, frame_time_ms=50.0, field_um=20.0,
                         acquisition=shared.pop("acquisition", acquisition),
                         components=list(components), **shared)


def molecules(name="m", density=0.05, **values):
    """One dye of colour 1 that never bleaches, unless told otherwise."""
    values = {"sites": 1, "p_colour1": 1.0, "p_colour2": 0.0, "bleach_frames_1": 1e9,
              "bleach_frames_2": 1e9, **values}
    return ComponentSettings(name=name, structure=StructureSettings(kind="molecules",
                                                                    density_um2=density),
                             molecules=MoleculeSettings(**values))


def rows(truth):
    """Each emission row: frame, molecule, state, position (nm), colour."""
    em = truth.emission
    xy = truth.positions()[:, :2]
    return (em.frame, truth.track_id, truth.state, xy,
            truth.fluorophores.channel[em.owner])


def test_walkers_walk_at_the_speed_they_were_given():
    s = scene(molecules(motion="walking", speed_um_s=0.6, speed_std_um_s=0.0, pause_rate_s=0,
                        detach_rate_s=0.2, detach_paused_rate_s=0.2), n_frames=300)
    frame, track, state, xy, _ = rows(ground_truth(s))
    order = np.lexsort((frame, track))
    frame, track, state, xy = frame[order], track[order], state[order], xy[order]
    # a whole frame's walk between two frames both walked in, away from either end
    step = (track[1:] == track[:-1]) & (np.diff(frame) == 1) \
        & (state[1:] == STATES["walking"]) & (state[:-1] == STATES["walking"])
    speed = np.hypot(*np.diff(xy, axis=0)[step].T) / 0.05          # nm/s
    assert step.sum() > 500
    assert np.median(speed) == pytest.approx(600, rel=0.03)


def test_the_time_walking_and_paused_follows_the_pause_and_resume_rates():
    m = MoleculeSettings(motion="walking", pause_rate_s=0.5, resume_rate_s=1.0,
                         detach_rate_s=0.0, detach_paused_rate_s=0.0)
    assert walking_share(m) == pytest.approx(2 / 3)
    s = scene(molecules(motion="walking", pause_rate_s=0.5, resume_rate_s=1.0,
                        detach_rate_s=0.0, detach_paused_rate_s=0.0, speed_um_s=0.002,
                        speed_std_um_s=0.0, density=0.2),
              n_frames=1500, cell=CellSettings(filaments=20, filament_persistence_um=20))
    # slow enough that none reaches its track's end, where it would wait
    _, _, state, _, _ = rows(ground_truth(s))
    assert np.mean(state == STATES["walking"]) == pytest.approx(2 / 3, abs=0.04)


def test_the_mean_time_bound_is_what_the_detachment_rates_make_it():
    # a walker that lands walking: 1/(a+dw) walking, then a pause with chance a/(a+dw), ...
    m = MoleculeSettings(motion="walking", pause_rate_s=0.3, resume_rate_s=1.0,
                         detach_rate_s=0.4, detach_paused_rate_s=0.1)
    walk, pause = 1 / 0.7, 1 / 1.1
    # T_w = walk + (0.3/0.7) T_s, T_s = pause + (1/1.1) T_w
    t_w = (walk + 0.3 / 0.7 * pause) / (1 - 0.3 / 0.7 / 1.1)
    assert mean_bound_s(m) == pytest.approx(t_w)
    assert mean_bound_s(MoleculeSettings(motion="stuck", detach_paused_rate_s=0.25)) == 4.0
    assert mean_bound_s(MoleculeSettings(motion="stuck", detach_paused_rate_s=0)) == np.inf
    # and the simulation keeps the density it was given at that balance
    s = scene(molecules(motion="walking", density=0.5, pause_rate_s=0.3, resume_rate_s=1.0,
                        detach_rate_s=0.4, detach_paused_rate_s=0.1), n_frames=600)
    frame, *_ = rows(ground_truth(s))
    per_frame = np.bincount(frame, minlength=600)               # all lit, none bleached
    # a molecule there for part of a frame is in it: a little more than the density
    assert per_frame.mean() == pytest.approx(0.5 * 400, rel=0.06)


def test_each_molecule_is_bound_for_an_exponential_time_of_the_detachment_rate():
    s = scene(molecules(motion="stuck", track="plane", detach_paused_rate_s=2.0, density=0.2),
              n_frames=2000)
    table = ground_truth(s).molecules["m"]
    land, leave = np.asarray(table["land_frame"]), np.asarray(table["leave_frame"])
    whole = (land > 0) & (leave < 2000)                       # neither end cut
    assert whole.sum() > 2000
    assert np.mean(leave[whole] - land[whole]) * 0.05 == pytest.approx(0.5, rel=0.05)


def test_alternating_excitation_shows_each_colour_only_in_its_lasers_frames():
    both = {"p_colour1": 0.5, "p_colour2": 0.5, "sites": 2}
    s = scene(molecules(motion="stuck", track="plane", **both), alternating=True)
    frame, _, _, _, colour = rows(ground_truth(s))
    assert set(frame[colour == 1] % 2) == {0} and set(frame[colour == 2] % 2) == {1}
    s.acquisition.order = "2 1"
    frame, _, _, _, colour = rows(ground_truth(s))
    assert set(frame[colour == 1] % 2) == {1} and set(frame[colour == 2] % 2) == {0}
    s.acquisition.excitation = "simultaneous"
    frame, _, _, _, colour = rows(ground_truth(s))
    assert set(frame[colour == 1] % 2) == {0, 1} == set(frame[colour == 2] % 2)


def test_a_dimer_shows_one_colour_two_or_none_as_its_sites_were_labelled():
    s = scene(molecules(motion="stuck", track="plane", density=10.0, sites=2, p_colour1=0.3,
                        p_colour2=0.3), n_frames=4)
    truth = ground_truth(s)
    table = truth.molecules["m"]
    one, two = np.asarray(table["n_dye1"]), np.asarray(table["n_dye2"])
    assert ((one + two) > 0).all()                          # an unlabelled one is not drawn
    seen = 1 - 0.4 ** 2
    assert len(one) > 3000
    assert np.mean((one > 0) & (two > 0)) == pytest.approx(2 * 0.3 * 0.3 / seen, abs=0.015)
    assert np.mean(one == 2) == pytest.approx(0.3 ** 2 / seen, abs=0.012)
    # a dual-coloured molecule is one track in both colours, its dyes on every row
    _, track, _, _, colour = rows(truth)
    dual = truth.dyes[truth.emission.owner].min(axis=1) > 0
    shared = set(track[dual & (colour == 1)]) & set(track[dual & (colour == 2)])
    assert len(shared) > 0.9 * len(set(track[dual]))


def test_a_dye_bleaches_after_the_frames_it_was_excited_in():
    s = scene(molecules(motion="stuck", track="plane", detach_paused_rate_s=0, density=0.5,
                        bleach_frames_1=20.0), n_frames=400, alternating=True)
    truth = ground_truth(s)
    lit = np.bincount(truth.emission.owner)
    # geometric, mean 20, counted over the frames its laser was on: never in the dark ones
    assert lit.mean() == pytest.approx(20, rel=0.08)
    assert set(truth.emission.frame % 2) == {0}


def test_motion_blur_spreads_a_diffusing_molecule_over_its_exposure():
    d = 2.0                                                    # µm²/s
    s = scene(molecules(motion="cytosolic", d_um2_s=d, detach_rate_s=0.0, density=0.1),
              n_frames=100, acquisition=AcquisitionSettings(blur_steps=20))
    truth = ground_truth(s)
    full = np.isfinite(truth.blur_nm[:, :, 0]).all(axis=1)
    spread = np.nanvar(truth.blur_nm[full][:, :, :2], axis=1).mean()   # per lateral axis, nm²
    # Brownian motion about its own mean over an exposure T: D T / 3 per axis
    assert spread == pytest.approx(d * 1e6 * 0.05 / 3, rel=0.1)
    still = ground_truth(scene(molecules(motion="stuck", track="plane"), n_frames=20))
    assert np.nanmax(np.abs(still.blur_nm)) < 1e-6


def test_a_smear_is_drawn_with_all_its_photons_as_spots_the_plain_drawer_would_draw():
    from smappy.simulate.camera import _blur_spots, _draw, _draw_many
    rng = np.random.default_rng(3)
    n = 200
    frame = rng.integers(0, 4, n)
    xy = rng.uniform(-3, 43, (n, 2))                         # some over the edges
    photons = rng.uniform(100, 1000, n)
    sx, sy = rng.uniform(1.2, 2.5, n), rng.uniform(1.2, 2.5, n)
    one, many = np.zeros((4, 40, 40)), np.zeros((4, 40, 40))
    _draw(one, frame, xy, photons, sx, sy)
    _draw_many(many, frame, xy, photons, sx, sy, block=37)
    np.testing.assert_allclose(many, one, atol=1e-2)       # tails past 4 sigma of the block
    # the steps of a smeared row share its photons, over the steps it was bound in
    truth = ground_truth(scene(molecules(motion="cytosolic", d_um2_s=3.0, detach_rate_s=5.0,
                                         density=0.5), n_frames=10))
    rows_ = np.arange(len(truth.emission))
    row, at, share = _blur_spots(rows_, truth.emission, truth.positions(), truth.blur_nm)
    np.testing.assert_allclose(np.bincount(row, share, len(rows_)), truth.emission.photons)
    centre = np.column_stack([np.bincount(row, at[:, a], len(rows_)) / np.bincount(row)
                              for a in range(3)])
    np.testing.assert_allclose(centre, truth.positions(), atol=1e-2)


def test_the_colours_backgrounds_lie_in_their_halves_while_their_laser_is_on():
    from smappy.simulate.camera import render
    from smappy.simulate.source import dual_of
    s = scene(molecules(density=0.0), n_frames=4, alternating=True, output="camera",
              background=300.0,
              camera=CameraOutputSettings(size_px=50, split=True, conversion=1.0,
                                          offset=100.0, read_noise=0.0,
                                          split_arrangement="right-left mirrored"))
    s.acquisition.background_2 = 10.0
    frames = render(ground_truth(s), dual=dual_of(s)).astype(float) - 100.0
    assert frames.shape == (4, 50, 100)
    left, right = frames[:, :, :50].mean(axis=(1, 2)), frames[:, :, 50:].mean(axis=(1, 2))
    np.testing.assert_allclose(left, [300, 0, 300, 0], atol=2)
    np.testing.assert_allclose(right, [0, 10, 0, 10], atol=0.5)


def test_the_mirrored_split_puts_the_second_half_as_a_mirror_image_on_the_right():
    from smappy.channels import split_halves
    from smappy.simulate.camera import dual_geometry, dual_transformation, split_layout
    s = SceneSettings(camera=CameraOutputSettings(size_px=100, split=True,
                                                  split_arrangement="right-left mirrored"))
    layout = split_layout(s)
    assert layout["shape"] == (100, 200)
    left, right = layout["to_secondary"](np.array([[10.0, 50.0], [90.0, 50.0]]))
    # x mirrored about the half's centre, give or take the splitter's small shift
    assert right[0] < left[0]
    assert left[0] == pytest.approx(200 - 1 - 10, abs=3) and left[1] == pytest.approx(50, abs=2)
    geometry = dual_geometry(100, "right-left mirrored")
    assert geometry["layout"] == "right-left mirrored" and geometry["main_channel"] == "left"
    np.testing.assert_allclose(np.linalg.inv(dual_transformation(100, "right-left mirrored")),
                               np.linalg.inv(layout["transformation"]))
    chips = split_halves({"layout": "right-left mirrored", "main_channel": "left"},
                         (0, 0, 200, 100))
    assert chips.flips[1] == (True, False)


def test_tracks_are_curves_crossing_the_field_that_walkers_follow_toward_their_end():
    paths = make_paths(CellSettings(filaments=5, filament_persistence_um=10, tubes=0),
                       20000.0, np.random.default_rng(1))
    assert len(paths["filaments"]) == 5 and paths["tubes"] == []
    tracks = Tracks.of(paths["filaments"])
    ends = np.array([[c[0, :2], c[-1, :2]] for c in paths["filaments"]]).reshape(-1, 2)
    assert (((ends < 0) | (ends > 20000)).any(axis=1)).all()   # out of the field both ways
    xy = tracks.xyz(np.zeros(3, int), np.array([0.0, 100.0, 1e9]))
    np.testing.assert_allclose(xy[0], paths["filaments"][0][0])
    np.testing.assert_allclose(xy[2], paths["filaments"][0][-1])    # held at its end
    assert np.hypot(*(xy[1] - xy[0])[:2]) == pytest.approx(100, abs=1)


def test_a_walker_that_reaches_its_tracks_end_waits_there_stuck():
    s = scene(molecules(motion="walking", speed_um_s=3.0, speed_std_um_s=0, pause_rate_s=0,
                        detach_rate_s=0, density=0.02),
              n_frames=400, cell=CellSettings(filaments=3, filament_persistence_um=50))
    frame, track, state, xy, _ = rows(ground_truth(s))
    late = frame > 380                                       # 57 µm walked: all at an end
    assert np.mean(state[late] == STATES["stuck"]) > 0.95
    stays = [np.ptp(xy[late & (track == t)], axis=0).max() for t in np.unique(track[late])]
    assert max(stays) < 1.0


def test_the_kinesin_preset_writes_the_truth_a_tracking_benchmark_reads(tmp_path):
    from smappy.plugins import Context, settings_from
    from smappy.plugins.simulate import Simulate, SimulateSettings, preset_values
    settings = settings_from(SimulateSettings, preset_values("Kinesin tracking (two colours)"))
    settings.n_frames = 40
    settings.camera.path = str(tmp_path / "kinesin.sim.yaml")
    settings.camera.load_truth = True
    result = Simulate().run(Context(), settings)
    truth = result.files[0][0]
    for name in ("track_id_true", "state_true", "channel", "n_dye1_true", "n_dye2_true"):
        assert name in truth.columns
    assert set(np.unique(truth["state_true"])) <= set(STATES.values())
    assert set(np.unique(truth["component"])) == {0, 1, 2, 3, 4}       # aggregates too
    md = truth.metadata
    assert md["excitation"]["colour_per_frame"][:4] == [1, 2, 1, 2]
    assert md["states"]["0"] == "walking" and set(md["tracks"]) == {"filaments", "tubes"}
    assert "haze" not in md["molecules"] or not md["molecules"]["haze"]
    from smappy.io.tiff import open_stack
    assert md["cell_outline"]["radius_nm"] == 15000.0
    assert md["lit_discs_um"]["colour_1"] == pytest.approx(14.35)
    source = open_stack(result.written)
    assert source.shape == (390, 780)
    assert next(iter(source.frames(chunk=2)))[1].shape == (2, 390, 780)


def test_a_mirrored_split_fitted_by_halves_and_overlaid_gives_back_the_truth(tmp_path):
    """The kinesin workflow on the simulator's camera: each half fitted on
    its own, the halves overlaid with the map written beside the recipe, and
    every molecule found where it was, in the half of its colour."""
    import warnings

    from scipy.spatial import cKDTree

    from smappy.plugins import Context
    from smappy.plugins.fit import CameraSettings, GaussianFit, OutputSettings
    from smappy.plugins.overlay_channels import OverlayChannels, OverlaySettings
    from smappy.plugins.simulate import Simulate, SimulateSettings
    s = SimulateSettings(
        n_frames=20, frame_time_ms=50, field_um=10, output="camera", background=20,
        optics=OpticsSettings(pixelsize_nm=100, sigma_nm=130),
        camera=CameraOutputSettings(size_px=100, split=True, load_truth=True,
                                    split_arrangement="right-left mirrored",
                                    path=str(tmp_path / "m.sim.yaml")),
        components=[molecules(motion="stuck", track="plane", density=0.15,
                              detach_paused_rate_s=0, photons_1=3000, photons_2=3000,
                              p_colour1=0.5, p_colour2=0.5)])
    made = Simulate().run(Context(), s)
    truth = made.files[0][0]
    fitter = GaussianFit()
    fit = fitter.Settings()
    fit.source.path = made.written
    fit.output = OutputSettings(path=str(tmp_path / "m.hdf5"))
    fit.camera = CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1)
    fit.channels.split = "two channels"
    fit.channels.layout = "right-left mirrored"
    fit.channels.main_channel = "left"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # no camera ROI: the chip's corner
        locs = fitter.run(Context(), fit).locs
    locs = OverlayChannels().run(Context(locs=locs), OverlaySettings(
        source="file", path=str(tmp_path / "m_2ct.h5"), save=False)).locs
    for colour, half in ((1, 0), (2, 1)):
        off, halves = [], []
        for f in range(20):
            t = (truth["frame"] == f) & (truth["channel"] == colour)
            m = locs["frame"] == f
            d, i = cKDTree(np.column_stack([locs["x_nm"][m], locs["y_nm"][m]])).query(
                np.column_stack([truth["x_nm"][t], truth["y_nm"][t]]))
            near = d < 60
            off += list(d[near])
            halves += list(np.asarray(locs["camera_channel"])[m][i[near]])
        assert len(off) > 50
        assert np.sqrt(np.mean(np.square(off))) < 10
        assert set(halves) == {half}


def test_a_varying_background_is_one_cell_seen_in_both_halves_mirrored():
    from smappy.simulate.camera import background_map, render, split_layout
    from smappy.simulate.source import dual_of
    s = scene(molecules(density=0.0), n_frames=20, output="camera", background=200.0,
              camera=CameraOutputSettings(size_px=80, split=True, conversion=1.0,
                                          offset=100.0, read_noise=0.0,
                                          split_arrangement="right-left mirrored"))
    s.acquisition.background_variation = 0.4
    s.acquisition.background_scale_um = 0.5
    varies = background_map(s, split_layout(s))
    left, right = varies[:, :80], varies[:, 80:]
    assert left.mean() == pytest.approx(1.0, abs=0.08)
    assert np.std(np.log(left)) == pytest.approx(0.4, rel=0.05)
    # the second half is the first mirrored in x, give or take the splitter's few pixels
    inner = np.s_[10:70, 10:70]
    assert np.corrcoef(left[inner].ravel(), right[:, ::-1][inner].ravel())[0, 1] > 0.8
    assert abs(np.corrcoef(left[inner].ravel(), right[inner].ravel())[0, 1]) < 0.5
    frames = render(ground_truth(s), dual=dual_of(s)).astype(float) - 100.0
    np.testing.assert_allclose(frames.mean(axis=0) / 200.0, varies, atol=0.1)
    s.acquisition.background_variation = 0.0
    assert background_map(s, split_layout(s)) is None


def test_the_haze_fills_the_cell_in_z_and_the_tracks_lie_flat_in_it():
    cell = CellSettings(coverslip_nm=-400.0, thickness_nm=2000.0, filaments=10, tubes=10,
                        filament_height_nm=1000.0, tube_height_nm=300.0, tilt_deg=3.0)
    s = scene(molecules(name="haze", motion="cytosolic", d_um2_s=5.0, detach_rate_s=0.0,
                        density=0.5),
              molecules(name="walkers", motion="walking", density=0.2),
              n_frames=100, cell=cell)
    truth = ground_truth(s)
    z = truth.positions()[:, 2]
    haze = truth.fluorophores.component[truth.emission.owner] == 0
    assert z[haze].min() >= -400 - 1e-6 and z[haze].max() <= 1600 + 1e-6
    assert np.mean(z[haze]) == pytest.approx(600, abs=60)      # evenly through the cell
    assert np.std(z[haze]) == pytest.approx(2000 / np.sqrt(12), rel=0.1)
    assert (z[~haze] >= -400 - 1e-6).all() and (z[~haze] <= 1600 + 1e-6).all()
    for kind, top in (("filaments", 1000.0), ("tubes", 300.0)):
        for curve in truth.paths[kind]:
            # flat: a few degrees over the curve, starting no higher than the kind's
            assert np.ptp(curve[:, 2]) < 0.1 * np.ptp(curve[:, :2], axis=0).max() + top
            assert (curve[:, 2] >= -400 - 1e-6).all() and (curve[:, 2] <= 1600 + 1e-6).all()


def test_out_of_focus_a_spot_widens_as_a_gaussian_beam_and_keeps_its_photons():
    from smappy.simulate.camera import _widths, defocused_sigma
    from smappy.simulate.localizations import spot_sigma
    optics = OpticsSettings(sigma_nm=120.0, depth_nm=400.0, defocus=True)
    np.testing.assert_allclose(defocused_sigma([0.0, 400.0, -1200.0], 120.0, 400.0),
                               [120.0, 120 * np.sqrt(2), 120 * np.sqrt(10)])
    np.testing.assert_allclose(spot_sigma(np.array([400.0]), optics), [120 * np.sqrt(2)])
    sx, _ = _widths(np.array([400.0]), optics)
    assert sx[0] == pytest.approx(120 * np.sqrt(2) * np.sqrt(2) / optics.pixelsize_nm)
    # off, as every simulation drew it before: the focus's width at any z
    flat = OpticsSettings(sigma_nm=120.0)
    np.testing.assert_allclose(spot_sigma(np.array([0.0, 900.0]), flat), [120.0, 120.0])


def test_widefield_bleaches_the_pool_so_late_landers_are_dimmer_and_tirf_keeps_it_fresh():
    """Widefield lights every dye from the first frame, bound or not: the
    molecules landing late have lost dyes in the cytosol, and fewer are seen.
    TIRF or HILO lights only the bound, so after the first few dwell times
    (nothing was lit before frame 0) as many are seen at the end as midway."""
    def seen(illumination):
        s = scene(molecules(motion="stuck", track="plane", density=0.5,
                            detach_paused_rate_s=2.0, bleach_frames_1=100.0),
                  n_frames=400, acquisition=AcquisitionSettings(illumination=illumination))
        counts = np.bincount(ground_truth(s).emission.frame, minlength=400)
        return counts[180:220].mean(), counts[-40:].mean()
    middle, last = seen("widefield")
    # a molecule bound now has been lit, as a dye, for every frame so far
    assert last / middle == pytest.approx(np.exp(-180 / 100), abs=0.04)
    middle, last = seen("tirf")
    assert last / middle == pytest.approx(1.0, abs=0.06)


def test_frames_of_a_colour_are_counted_from_the_first_frame():
    from smappy.simulate.molecules import excited_before
    lasers = np.resize(np.array([1, 2], np.int32), 6)          # 1 2 1 2 1 2
    np.testing.assert_array_equal(excited_before(lasers, 6, [1, 1, 2, 2], [0, 4, 1, 5]),
                                  [0, 2, 0, 2])
    np.testing.assert_array_equal(excited_before(None, 6, [1, 2], [3, 5]), [3, 5])


def test_a_cells_outline_has_its_area_and_cuts_the_tracks_where_it_ends():
    from smappy.simulate.cell import Footprint
    cell = CellSettings(footprint_um=6.0, roughness=0.15)
    fp = Footprint.of(cell, 20000.0, seed=3)
    xx, yy = np.meshgrid(np.arange(0, 20000, 20.0) + 10, np.arange(0, 20000, 20.0) + 10)
    counted = fp.inside(xx, yy).sum() * 0.02 ** 2                   # um^2
    assert fp.area_um2() == pytest.approx(counted, rel=0.01)
    theta = np.linspace(0, 2 * np.pi, 1000)
    assert np.std(fp.edge(theta)) / fp.radius == pytest.approx(0.15, rel=0.05)
    paths = make_paths(CellSettings(filaments=10), 20000.0, np.random.default_rng(1))
    pieces = fp.clip(paths["filaments"])
    assert pieces and all(fp.inside(p[:, 0], p[:, 1]).all() for p in pieces)
    # no outline: everything inside, the field's area
    whole = Footprint.of(CellSettings(), 20000.0, seed=3)
    assert whole.everywhere and whole.area_um2() == pytest.approx(400.0)


def test_molecules_live_in_the_cell_at_its_density_and_only_its_lit_disc_shines():
    from smappy.simulate.cell import footprint_of
    s = scene(molecules(motion="stuck", track="plane", density=1.0), n_frames=4,
              cell=CellSettings(footprint_um=6.0, roughness=0.1),
              acquisition=AcquisitionSettings(disc_1_um=4.0, disc_edge_um=0.0))
    truth = ground_truth(s)
    fp = footprint_of(s)
    xy = truth.positions()
    assert fp.inside(xy[:, 0], xy[:, 1]).all()
    # lit only within 4 um of the centre, though the cell reaches 6
    assert np.hypot(xy[:, 0] - 10000, xy[:, 1] - 10000).max() <= 4000
    per_frame = np.bincount(truth.emission.frame).mean()
    lit_area = np.pi * 4.0 ** 2
    assert per_frame == pytest.approx(1.0 * lit_area, rel=0.15)


def test_each_half_shows_its_cell_its_outside_and_the_other_lasers_glow():
    from smappy.simulate.camera import render
    from smappy.simulate.source import dual_of
    s = scene(molecules(density=0.0), n_frames=6, alternating=True, output="camera",
              background=400.0, cell=CellSettings(footprint_um=6.0, roughness=0.0),
              optics=OpticsSettings(pixelsize_nm=100.0),
              camera=CameraOutputSettings(size_px=200, split=True, conversion=1.0,
                                          offset=100.0, read_noise=0.0,
                                          split_arrangement="right-left mirrored"))
    a = s.acquisition
    a.background_2, a.outside_1, a.outside_2, a.off_1, a.off_2 = 20.0, 100.0, 5.0, 8.0, 60.0
    a.disc_1_um, a.disc_2_um, a.background_fading_frames = 8.0, 4.0, 10.0
    frames = render(ground_truth(s), dual=dual_of(s)).astype(float) - 100.0
    left, right = frames[:, :, :200], frames[:, :, 200:]
    centre, corner = np.s_[95:105, 95:105], np.s_[0:10, 0:10]
    # colour 1's frames (even): its cell lit, the outside at its level, the right half glowing
    assert left[0][centre].mean() == pytest.approx(400, rel=0.05)
    assert left[0][corner].mean() == pytest.approx(100, rel=0.1)
    assert right[0].mean() == pytest.approx(60, rel=0.05)
    # colour 2's frames (odd): its smaller disc (4 um) inside the cell (6 um)
    assert right[1][centre].mean() == pytest.approx(5 + (20 - 5) * np.exp(-0 / 10.0), rel=0.15)
    ring = np.hypot(*np.mgrid[-100:100, -100:100]) 
    between = (ring > 50) & (ring < 58)                     # outside colour 2's disc, in the cell
    assert right[1][between[:, ::-1]].mean() == pytest.approx(5, abs=1.5)
    assert left[1].mean() == pytest.approx(8, rel=0.1)
    # the cell's part fades with its laser's frames: after two, by exp(-2/10)
    assert left[4][centre].mean() - 100 == pytest.approx(300 * np.exp(-2 / 10.0), rel=0.06)


def test_a_sized_molecule_is_its_spot_widened_by_its_extent():
    from smappy.simulate.camera import render
    s = scene(molecules(motion="stuck", track="plane", density=0.03, size_nm=300.0,
                        size_spread=0.0, photons_1=200000.0, photons_cv=0.0,
                        detach_paused_rate_s=0.0),
              n_frames=1, output="camera", background=0.0,
              optics=OpticsSettings(pixelsize_nm=100.0, sigma_nm=120.0),
              camera=CameraOutputSettings(size_px=200, conversion=1.0, offset=100.0,
                                          read_noise=0.0))
    truth = ground_truth(s)
    assert len(truth.emission) >= 1 and np.allclose(truth.extent_nm, 300.0)
    image = render(truth)[0].astype(float) - 100.0
    at = truth.positions()[:, :2] / 100.0
    apart = np.hypot(at[:, None, 0] - at[None, :, 0], at[:, None, 1] - at[None, :, 1])
    np.fill_diagonal(apart, np.inf)
    room = np.minimum(np.minimum(at, 199 - at).min(axis=1), apart.min(axis=1) / 2)
    x, y = at[np.argmax(room)]                       # the one farthest from edges and others
    assert room.max() > 15
    yy, xx = np.mgrid[0:200, 0:200]
    near = np.hypot(xx - x, yy - y) < 15
    w = image * near
    var = (w * (xx - x) ** 2).sum() / w.sum() * 100.0 ** 2        # nm^2, per axis
    assert np.sqrt(var) == pytest.approx(np.sqrt(120.0 ** 2 + 300.0 ** 2 + 100.0 ** 2 / 12), rel=0.05)
