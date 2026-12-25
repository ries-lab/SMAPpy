"""Projection, slab and engine A: the tilted image is the 2D image of the tilted table."""
from dataclasses import replace
import numpy as np
import pytest

from smappy.locs import Localizations
from smappy.regions import Region
from smappy.render import DisplaySettings, FieldOfView, RenderSettings, normalize, render_locs
from smappy.view3d import Projection, Slab, project_layer, render_layer_3d


def _table(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return Localizations({"x_nm": rng.uniform(0, 1000, n).astype(np.float32),
                          "y_nm": rng.uniform(0, 800, n).astype(np.float32),
                          "z_nm": rng.uniform(-300, 300, n).astype(np.float32),
                          "xy_err_nm": rng.uniform(5, 20, n).astype(np.float32)}, {})


def test_top_view_is_the_2d_image():
    locs = _table()
    proj = Projection(pivot=[500, 400, 0], zoom=5.0)
    fov = proj.fov(200, 160)
    settings, display = RenderSettings(), DisplaySettings()
    rgb, planes = render_layer_3d(locs, np.ones(len(locs), bool), proj, None, fov, settings, display)
    shifted = Localizations({"x_nm": locs["x_nm"] - 500, "y_nm": locs["y_nm"] - 400,
                             "xy_err_nm": locs["xy_err_nm"]}, {})
    ref = render_locs(shifted, fov, settings, display)
    assert np.allclose(planes.weight, ref.weight, atol=1e-5)


def test_rotations_are_what_they_say():
    proj = Projection(azimuth=90)                      # x -> y' ... a quarter turn about z
    xv, yv, d = proj.apply([1.0], [0.0], [0.0])
    assert np.allclose([xv[0], yv[0], d[0]], [0, 1, 0], atol=1e-12)
    proj = Projection(elevation=90)                    # front view: depth is y
    xv, yv, d = proj.apply([0.0], [1.0], [0.0])
    assert np.allclose([xv[0], yv[0], d[0]], [0, 0, 1], atol=1e-12)
    proj.preset("side")
    xv, yv, d = proj.apply([1.0], [0.0], [0.0])
    assert np.allclose(d[0], 1, atol=1e-12)


def test_slab_masks_and_comes_from_regions():
    locs = _table()
    slab = Slab.from_bounds(100, 300, 100, 300, -50, 50)
    m = slab.mask(locs["x_nm"], locs["y_nm"], locs["z_nm"])
    direct = ((locs["x_nm"] >= 100) & (locs["x_nm"] <= 300) & (locs["y_nm"] >= 100)
              & (locs["y_nm"] <= 300) & (np.abs(locs["z_nm"]) <= 50))
    assert (m == direct).all()
    line = Slab.from_region(Region.line((0, 0), (1000, 1000), 100), (-100, 100))
    assert abs(line.angle - 45) < 1e-9 and abs(line.size[0] - 1000 * np.sqrt(2)) < 1e-6
    # points along the diagonal are in, points off it by more than 50 nm are out
    assert line.mask([500, 500], [500, 600], [0, 0]).tolist() == [True, False]
    assert Slab.from_dict(line.to_dict()).size[1] == 100


def test_engine_respects_slab_preview_and_attenuation():
    locs = _table()
    slab = Slab.from_bounds(0, 1000, 0, 800, -50, 50)
    proj = Projection(pivot=[500, 400, 0], zoom=5.0, depth_lambda=100.0)
    table, idx = project_layer(locs, np.ones(len(locs), bool), proj, slab, RenderSettings())
    assert np.abs(locs["z_nm"][idx]).max() <= 50 and "_weight" in table
    assert table["_weight"].max() <= 1.0 and table["_weight"].min() < 0.5
    big = _table(3_000_000)
    small, idx = project_layer(big, np.ones(len(big), bool), proj, None, RenderSettings(), preview=True)
    assert len(small) == 2_000_000


def test_fit_frames_the_slab():
    proj = Projection(azimuth=30, elevation=40)
    slab = Slab.from_bounds(0, 2000, 0, 1000, -200, 200)
    proj.fit(slab, 400, 300)
    c = slab.corners()
    xv, yv, _ = proj.apply(c[:, 0], c[:, 1], c[:, 2])
    fov = proj.fov(400, 300)
    assert xv.min() >= fov.x0 and xv.max() <= fov.x1 and yv.min() >= fov.y0 and yv.max() <= fov.y1


def test_opacity_zero_is_the_plain_sum_and_one_hides_the_back():
    rng = np.random.default_rng(1)
    n = 4000
    # two sheets at different depths, exactly on top of each other in x/y
    x = np.tile(rng.uniform(0, 500, n // 2), 2).astype(np.float32)
    y = np.tile(rng.uniform(0, 500, n // 2), 2).astype(np.float32)
    z = np.r_[np.zeros(n // 2), np.full(n // 2, 300.0)].astype(np.float32)
    locs = Localizations({"x_nm": x, "y_nm": y, "z_nm": z,
                          "xy_err_nm": np.full(n, 10, np.float32)}, {})
    sel = np.ones(n, bool)
    settings, display = RenderSettings(), DisplaySettings()
    proj = Projection(pivot=[250, 250, 150], zoom=5.0)
    fov = proj.fov(120, 120)
    plain = render_layer_3d(locs, sel, proj, None, fov, settings, display)[1]
    composed = render_layer_3d(locs, sel, replace(proj, opacity=0.0, slices=8), None, fov,
                               settings, display)[1]
    assert np.allclose(plain.weight, composed.weight)
    front_only = render_layer_3d(locs[z > 100], np.ones(n // 2, bool), proj, None, fov,
                                 settings, display)[1]
    back_only = render_layer_3d(locs[z < 100], np.ones(n // 2, bool), proj, None, fov,
                                settings, display)[1]
    # a fixed scale at half the front sheet's peak: there the front saturates
    imax = float(front_only.weight.max()) * 0.5
    opaque = render_layer_3d(locs, sel, replace(proj, opacity=1.0, slices=8), None, fov,
                             settings, DisplaySettings(imax=imax))[1]
    assert opaque.weight.sum() < plain.weight.sum()
    # where the front sheet saturates, the back sheet must be gone: the image
    # there is the front sheet, not the back one
    covered = front_only.weight >= imax
    assert covered.any()
    assert np.allclose(opaque.weight[covered], front_only.weight[covered], rtol=1e-4)
    assert not np.allclose(opaque.weight[covered], back_only.weight[covered] + front_only.weight[covered])


def test_render_3d_draws_the_slab_and_the_selection_is_cut_to_it():
    from smappy.session import Session
    from smappy.view3d import render_3d
    locs = _table()
    s = Session(locs)
    s.set_slab(Slab.from_bounds(0, 1000, 0, 800, -100, 100))
    proj = Projection(pivot=s.slab.center, zoom=5.0)
    rgb = render_3d(s.layers, proj, s.slab, proj.fov(200, 160))
    assert rgb.shape == (160, 200, 3) and rgb.max() > 0
    s.select_in_slab = True
    assert np.abs(locs["z_nm"][s.selection(0).mask]).max() <= 100


def test_plugins_see_the_slab_only_while_the_3d_window_shows_it():
    """Ticked, the slab cuts every plugin's selection -- but a closed window
    is a restriction nobody can see, so closing it lifts the cut."""
    from smappy.session import Session
    locs = _table()
    s = Session(locs)
    s.set_slab(Slab.from_bounds(0, 1000, 0, 800, -100, 100))
    everything = int(s.selection(0).mask.sum())
    s.select_in_slab = True
    assert s.selects_slab and s.selection(0).mask.sum() < everything
    s.slab_shown = False                 # what the window does when it closes
    assert not s.selects_slab and s.selection(0).mask.sum() == everything
    assert s.scratch().selects_slab is False      # and a chain's copy agrees
    s.slab_shown = True
    assert s.selection(0).mask.sum() < everything


def test_view_rotation_is_continuous_and_angles_round_trip():
    proj = Projection(azimuth=20, elevation=70, roll=10)
    R = proj.matrix
    proj.set_matrix(R)
    assert np.allclose(proj.matrix, R, atol=1e-9)
    # past the side view and on: no pole, the matrix keeps turning the same way
    proj = Projection()
    before = None
    for _ in range(12):                              # 12 x 30 deg = a full turn
        proj.rotate_view(0.0, 30.0)
        if before is not None:
            step = proj.matrix @ before.T             # the relative rotation
            assert np.allclose(step, _rx_matrix(30.0), atol=1e-9)
        before = proj.matrix
    assert np.allclose(proj.matrix, np.eye(3), atol=1e-9)


def _rx_matrix(deg):
    from smappy.view3d import _rx
    return _rx(deg)


def test_rotated_slab_faces_move_one_at_a_time():
    slab = Slab.from_region(Region.line((0, 0), (1000, 1000), 200), (-100, 100))
    lo, hi = slab.axis_range(0)
    far_face = slab.corners()[[0, 1, 2, 3]].mean(axis=0)      # the -x face centre
    slab.set_axis_range(0, lo, hi + 300)                     # push the +x face out
    assert np.allclose(slab.corners()[[0, 1, 2, 3]].mean(axis=0), far_face)
    assert abs(slab.size[0] - (hi - lo + 300)) < 1e-9
    assert abs(slab.angle - 45) < 1e-9


def test_pivot_moves_without_the_image():
    proj = Projection(azimuth=30, elevation=50, pivot=[0, 0, 0], zoom=2.0)
    xv, yv, _ = proj.apply([100.0], [200.0], [50.0])
    fov0 = proj.fov(100, 100)
    proj.move_pivot([300, -100, 20])
    xv2, yv2, _ = proj.apply([100.0], [200.0], [50.0])
    fov1 = proj.fov(100, 100)
    assert np.allclose(xv - fov0.x0, xv2 - fov1.x0) and np.allclose(yv - fov0.y0, yv2 - fov1.y0)


def test_fixed_roll_is_a_turntable():
    proj = Projection(fix_roll=True)
    for _ in range(10):
        proj.rotate_view(7.0, 3.0)
    assert proj.roll == 0.0 and abs(proj.azimuth - 290) < 1e-9 and abs(proj.elevation - 30) < 1e-9
    # the data's z axis stays vertical on screen: no x' component
    zx, zy, _ = proj.apply([0.0], [0.0], [1.0])
    assert abs(zx[0]) < 1e-9
    free = Projection(fix_roll=False)
    free.rotate_view(30.0, 0.0)
    assert free.roll != 0.0 or free.azimuth != 0.0


def test_a_drag_to_the_right_carries_the_picture_right_in_both_modes():
    """The face towards the viewer must follow the mouse, turntable or trackball."""
    for fix_roll in (True, False):
        proj = Projection(azimuth=0.0, elevation=90.0, fix_roll=fix_roll)
        # the point the camera is looking at, one unit in front of the pivot
        front = proj.matrix.T @ np.array([0.0, 0.0, 1.0])
        proj.rotate_view(10.0, 0.0)                  # drag right
        xv, _, _ = proj.apply(*[[v] for v in front])
        assert xv[0] > 0.05, f"fix_roll={fix_roll}: the front face went left"


def test_the_index_picks_the_same_rows_as_a_walk_over_the_table():
    """The spatial index only avoids reading rows that cannot be in the slab."""
    from smappy.spatial import SpatialIndex
    from smappy.view3d import slab_candidates
    locs = _table(20_000)
    index = SpatialIndex(np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"]))
    select = np.asarray(locs["z_nm"]) > -100            # a filter, not everything
    proj = Projection(azimuth=25, elevation=55, zoom=5.0)
    for slab in (Slab.from_bounds(200, 400, 300, 500, -50, 50),      # a crop
                 Slab.from_bounds(0, 1000, 0, 800, -300, 300),       # the whole table
                 Slab([500, 400, 0], [300, 120, 200], angle=35.0)):  # rotated in plane
        walked = slab_candidates(locs, select, slab, None)
        indexed = slab_candidates(locs, select, slab, index)
        # the index hands back a superset of the slab's rows; the slab decides
        assert set(np.asarray(indexed)) <= set(np.asarray(walked))
        a = project_layer(locs, select, proj, slab, RenderSettings())[1]
        b = project_layer(locs, select, proj, slab, RenderSettings(), index=index)[1]
        assert np.array_equal(np.sort(a), np.sort(b)) and a.size


def test_thinning_keeps_the_count_the_order_and_the_density():
    from smappy.view3d import thinned
    rng = np.random.default_rng(3)
    rows = np.sort(rng.choice(400_000, 300_000, replace=False))
    assert thinned(rows, None) is rows and thinned(rows, 400_000) is rows   # nothing to do
    cut = thinned(rows, 20_000)
    assert cut.size == 20_000                       # exactly the budget, not about it
    assert np.all(np.diff(cut) > 0)                 # ascending: the gather stays tidy
    assert set(cut.tolist()) <= set(rows.tolist())
    # unbiased in space: the sample's density matches the whole, as a draw would
    locs = _table(300_000, seed=5)
    x = np.asarray(locs["x_nm"])[rows % 300_000]
    bins = np.linspace(x.min(), x.max(), 33)
    whole, _ = np.histogram(x, bins=bins)
    part, _ = np.histogram(np.asarray(locs["x_nm"])[cut % 300_000], bins=bins)
    a, b = part / part.sum(), whole / whole.sum()
    assert np.abs(a - b).sum() < 0.05


def test_the_budget_settles_on_the_frame_rate_it_is_asked_for():
    """A fixed point count cannot serve a base M1 and a 3090, so it is timed."""
    from smappy.view3d import PreviewBudget
    from smappy.render import FieldOfView
    fov = FieldOfView(0, 0, 10.0, 450, 350)
    for rate, overhead in ((60e6, 0.004), (6e6, 0.002), (400e6, 0.010)):
        budget, seconds = PreviewBudget(), None
        for _ in range(30):                          # a machine: fixed cost + per point
            drawn = min(budget.points(fov), 20_000_000)
            seconds = overhead + drawn / rate
            budget.record(drawn, seconds)
        assert 1 / seconds > 20, f"{rate:g}: settled at {1 / seconds:.1f} fps"
        # either it is hitting the target, or it is already drawing all it can see
        assert abs(seconds - budget.target) < 0.35 * budget.target \
            or budget.points(fov) >= budget.per_pixel * fov.nx * fov.ny * 0.99


def test_a_preview_is_bounded_by_the_budget_and_a_final_frame_is_not():
    from smappy.session import Session
    from smappy.view3d import PreviewBudget, project_layer, render_3d
    locs = _table(400_000)
    s = Session(locs)
    slab = Slab.from_bounds(0, 1000, 0, 800, -300, 300)
    s.set_slab(slab)
    proj = Projection(pivot=slab.center, zoom=5.0)
    st = s.layers[0].state
    budget = PreviewBudget(per_pixel=0.5, minimum=1000)      # 200x160 -> 16,000
    limit = budget.points(proj.fov(200, 160))
    assert limit < len(st.locs)
    drawn = project_layer(st.locs, st.filter.mask, proj, slab, st.settings,
                          preview=True, index=st.index, budget=limit)[1]
    assert drawn.size <= limit
    whole = project_layer(st.locs, st.filter.mask, proj, slab, st.settings)[1]
    assert whole.size > limit                                 # the final frame is all of it
    rgb = render_3d(s.layers, proj, slab, proj.fov(200, 160), True, budget=budget)
    assert rgb.shape == (160, 200, 3) and rgb.max() > 0
    assert budget.rate is not None                            # and it timed itself


def test_after_a_pan_a_rotation_turns_about_the_middle_of_the_screen():
    """In a large field the slab's centre is off screen once one has panned
    away from it; turning about it swings the data out of the picture."""
    proj = Projection(pivot=[0.0, 0.0, 0.0], zoom=5.0, elevation=30.0)
    proj.offset = np.array([4000.0, -2500.0])            # panned
    target = proj.screen_centre()
    xv, yv, d = proj.apply(*target)
    assert np.allclose([xv, yv, d], [4000.0, -2500.0, 0.0])

    proj.pivot_at_centre()
    assert np.allclose(proj.offset, 0) and np.allclose(proj.pivot, target)
    for _ in range(5):
        proj.rotate_view(17.0, 11.0)
        xv, yv, _ = proj.apply(*target)
        assert np.allclose([xv, yv], proj.offset)       # still in the middle


def test_moving_along_the_sight_brings_the_middle_of_the_screen_nearer():
    proj = Projection(pivot=[0.0, 0.0, 0.0], elevation=40.0, azimuth=25.0,
                      focal=5000.0)
    ahead = np.array(proj.pivot) - proj.view_axis(2) * 500.0     # behind the pivot
    before = proj.apply(*(ahead + proj.view_axis(0) * 100.0))
    proj.move_along_sight(1000.0)
    after = proj.apply(*(ahead + proj.view_axis(0) * 100.0))
    assert after[2] > before[2]                         # nearer the eye
    assert abs(after[0]) > abs(before[0])               # so it looks bigger
    assert proj.apply(*proj.screen_centre())[:2] == pytest.approx((0.0, 0.0), abs=1e-6)


def test_the_sum_is_drawn_on_the_cpu_for_a_small_slab_and_the_gpu_for_a_large_one():
    """*auto* is the plain sum on whichever engine is faster for the slab's
    size; a look the user chose is never changed."""
    from smappy.session import Session
    from smappy.view3d import AUTO_GPU_POINTS, engine_for, snapshot_3d
    s = Session(_table(AUTO_GPU_POINTS + 1000))
    layers = snapshot_3d(s.layers)
    proj = Projection()
    assert proj.engine == "auto"
    assert engine_for(proj, layers, None) == "gpu"                   # the whole table
    small = Slab.from_bounds(0, 50, 0, 50, -100, 100)
    assert engine_for(proj, layers, small) == "cpu"
    assert engine_for(Projection(engine="points"), layers, small) == "points"


def _track_along_z(n=21):
    """One track up the z axis at x = y = 0, from -200 to 200 nm."""
    return Localizations({"x_nm": np.zeros(n, np.float32), "y_nm": np.zeros(n, np.float32),
                          "z_nm": np.linspace(-200, 200, n).astype(np.float32),
                          "frame": np.arange(n), "track_id": np.ones(n, np.int64)}, {})


def test_a_track_along_z_is_a_point_from_above_and_a_vertical_line_from_the_front():
    from smappy.view3d import render_tracks_3d
    locs, keep = _track_along_z(), np.ones(21, bool)
    fov = FieldOfView(-250, -250, 10.0, 50, 50)
    settings, display = RenderSettings(mode="tracks"), DisplaySettings()
    _, top = render_tracks_3d(locs, keep, Projection(), None, fov, settings, display)
    assert (top.weight > 0).sum() <= 4                 # end on: one pixel's corner
    _, front = render_tracks_3d(locs, keep, Projection(elevation=90), None, fov,
                                settings, display)
    # on the boundary between two columns: half a line in each
    rows, cols = np.nonzero(front.weight > 0.4)
    assert set(cols) <= {24, 25}
    assert rows.min() == 5 and rows.max() == 44        # 400 nm tall, at 10 nm a pixel
    # a slab 200 nm deep cuts it to the segments with both ends inside
    _, cut = render_tracks_3d(locs, keep, Projection(elevation=90),
                              Slab([0, 0, 0], [1000, 1000, 200]), fov, settings, display)
    rows, _ = np.nonzero(cut.weight > 0.4)
    assert rows.min() == 15 and rows.max() == 34


def test_a_tracks_layer_is_drawn_as_lines_by_render_3d():
    from smappy.layer_state import LayerSnapshot
    from smappy.view3d import render_3d
    locs = _track_along_z()
    layer = LayerSnapshot(name="t", locs=locs, mask=np.ones(len(locs), bool),
                          settings=RenderSettings(mode="tracks"))
    rgb = render_3d([layer], Projection(elevation=90), None,
                    FieldOfView(-250, -250, 10.0, 50, 50))
    lit = np.nonzero(rgb.sum(axis=2) > 0.5)
    assert lit[0].max() - lit[0].min() >= 38 and lit[1].max() - lit[1].min() <= 2


@pytest.mark.parametrize("focal", [None, 3000.0])
def test_each_pixel_of_an_image_plane_projects_back_onto_itself(focal):
    from smappy.view3d import image_plane_points
    proj = Projection(azimuth=30, elevation=40, focal=focal, pivot=[100, -50, 30])
    fov = proj.fov(60, 40)
    x, y, ok = image_plane_points(proj, fov, 30.0)
    assert ok.all()
    xv, yv, _ = proj.apply(x, y, np.full(x.shape, 30.0))
    u = fov.x0 + (np.arange(fov.nx) + 0.5) * fov.pixelsize
    v = fov.y0 + (np.arange(fov.ny) + 0.5) * fov.pixelsize
    assert np.allclose(xv, u[None, :], atol=1e-6) and np.allclose(yv, v[:, None], atol=1e-6)


def test_an_image_layer_lies_flat_at_the_pivots_height():
    from smappy.images import ImageData
    from smappy.view3d import render_image_3d
    image = ImageData(np.tile(np.arange(10, dtype=np.float32), (10, 1)), 100.0, -500, -500)
    fov = FieldOfView(-250, -250, 10.0, 50, 50)
    display = DisplaySettings()
    _, top = render_image_3d(image, 0, display, Projection(), None, fov)
    assert np.allclose(top.weight[25, ::10], [2, 3, 4, 5, 6])    # the 2D picture
    _, edge = render_image_3d(image, 0, display, Projection(elevation=90), None, fov)
    assert edge.weight.max() == 0                                  # seen edge on
    # a pivot above the slab's top: the plane is outside it and not shown
    above = Projection(pivot=[0, 0, 500])
    _, gone = render_image_3d(image, 0, display, above, Slab([0, 0, 0], [1000, 1000, 400]), fov)
    assert gone.weight.max() == 0
    # tilted, its brightness is the plane's, not what the screen shows of it
    rgb_top, _ = render_image_3d(image, 0, display, Projection(), None, fov)
    rgb_tilt, _ = render_image_3d(image, 0, display, Projection(elevation=60), None, fov)
    assert rgb_tilt.max() <= rgb_top.max() + 1e-6


def test_a_table_with_new_positions_and_the_old_metadata_is_another_table_to_the_caches():
    # a drift correction hands back the same rows, moved, with the metadata
    # copied -- the 3D window's GPU cache took it for the table it had drawn
    import pickle
    from smappy.drift import Drift
    from smappy.view3d import _table_key, table_token
    locs = _table()
    key = _table_key(locs)
    assert _table_key(locs.snapshot()) == key           # a drag's every frame: one upload
    locs.columns["photons"] = np.ones(len(locs), np.float32)
    assert _table_key(locs) == key                       # a column added: the positions kept
    drift = np.zeros((1, 3))
    drift[0] = 30.0
    moved = Drift(drift).apply(_in_frame_zero(locs))
    assert moved.metadata["_gpu_token"] is locs.metadata["_gpu_token"]    # carried over ...
    assert _table_key(moved) != key                                       # ... and not trusted
    assert _table_key(moved.snapshot()) == _table_key(moved)
    # a token pickled with its table holds no columns: a table of its own
    copied = pickle.loads(pickle.dumps(locs))
    carried = copied.metadata["_gpu_token"]
    assert table_token(copied) is not carried
    assert table_token(copied).serial != table_token(locs).serial
    # and that copy, moved in turn, is another table again
    moved_copy = Drift(drift).apply(copied)
    assert _table_key(moved_copy) != _table_key(copied)


def _in_frame_zero(locs):
    """``locs`` with every localization in frame 0, for a one-frame drift."""
    locs.columns["frame"] = np.zeros(len(locs), np.int64)
    return locs
