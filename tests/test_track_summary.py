"""*Tracking summary* (`plugins/track_summary.py`) and its arrays
(`smappy.track_summary`): the movie's frames, boxes and colours, the numbers
per movie, pooling over movies, and the movie played in a result window."""
import numpy as np
import pytest

# the fitted kinesin preset of the fitter's tests: a small two-colour,
# alternating simulation, overlaid by its own bead map
from test_fit_tracks import fitted, movie  # noqa: F401  (fixtures)

from smappy import track_summary as S


# ---------------------------------------------------------------------- the arrays
def test_alternating_frames_pair_up_each_colour_with_its_own():
    pairs = S.frame_pairs(10, {0: 1, 1: 0})
    assert pairs[0].tolist() == [1, 3, 5, 7, 9] and pairs[1].tolist() == [0, 2, 4, 6, 8]
    assert S.frame_pairs(9, {0: 1, 1: 0})[0].tolist() == [1, 3, 5, 7]     # a whole pair each
    assert S.frame_pairs(4, {0: None, 1: None})[1].tolist() == [0, 1, 2, 3]
    assert S.movie_index([0, 1, 2, 7], {0: 0, 1: 1}).tolist() == [0, 0, 1, 3]
    assert S.movie_index([0, 1, 2, 7], {0: None}).tolist() == [0, 1, 2, 7]


def test_the_second_half_is_read_where_the_map_sends_the_first_half_s_pixels():
    # a mirrored split chip: the second half is the first flipped left-right,
    # 20 px further on; a spot at (5, 7) of the first half is at (34, 7)
    n, h, w = 3, 16, 40
    stack = np.zeros((n, h, w), np.float32)
    stack[:, 7, 5] = 100.0
    stack[:, 7, 34] = 50.0
    gx, gy = np.meshgrid(np.arange(20), np.arange(h))
    first = S.colour_images(stack, (gx, gy), lambda p: p)
    second = S.colour_images(stack, (gx, gy), lambda p: np.c_[39 - p[:, 0], p[:, 1]])
    assert first[0, 7, 5] == 100 and second[0, 7, 5] == 50
    assert np.count_nonzero(second[0]) == 1
    # a map off the whole pixels interpolates, and reads 0 off the frame
    half = S.colour_images(stack, (gx, gy), lambda p: np.c_[p[:, 0] + 0.5, p[:, 1]])
    assert half[0, 7, 4] == pytest.approx(50) and half[0, 7, 5] == pytest.approx(50)
    off = S.colour_images(stack, (gx, gy), lambda p: np.c_[p[:, 0] + 30.5, p[:, 1]])
    assert np.isnan(off[0, 0, 19])


def test_a_box_follows_its_walker_between_fits_and_averages_two_in_one_frame():
    ids = np.array([4, 4, 4, 4, 9])
    frame = np.array([0, 2, 2, 6, 3])
    x = np.array([0.0, 2.0, 4.0, 12.0, 50.0])
    y = np.zeros(5)
    boxes = S.box_paths(ids, frame, x, y, {4: 1})
    assert len(boxes) == 1 and boxes[0].kind == 1 and boxes[0].track == 4
    assert boxes[0].frames.tolist() == list(range(7))
    assert boxes[0].x.tolist() == pytest.approx([0, 1.5, 3, 5.25, 7.5, 9.75, 12])


def test_the_cell_is_the_lit_disc_and_an_evenly_lit_half_is_all_cell():
    yy, xx = np.mgrid[0:80, 0:100]
    level = np.where(np.hypot(xx - 50, yy - 40) < 30, 600.0, 120.0)
    mask = S.cell_mask(level, offset=100.0)
    assert mask.sum() == pytest.approx(np.pi * 30 ** 2, rel=0.05)
    flat = 160 + np.random.default_rng(0).normal(0, 3, level.shape)
    assert S.cell_mask(flat, offset=100.0).all()


def test_a_frame_is_green_and_magenta_with_boxes_of_the_walker_s_kind():
    g = np.zeros((2, 20, 30), np.uint8)
    m = np.zeros((2, 20, 30), np.uint8)
    g[:, 5, 5] = 200
    m[:, 5, 6] = 100
    boxes = [S.BoxPath(1, 0, np.array([0]), np.array([10.0]), np.array([10.0])),
             S.BoxPath(2, 2, np.array([0]), np.array([20.0]), np.array([10.0]))]
    film = S.Movie([g, m], boxes, pixel_nm=100.0, zoom=2, box_nm=600.0, stamp=False,
                    bar=False)
    f = film.frame(0)
    assert f.shape == (40, 60, 3)
    assert f[10, 10].tolist() == [0, 200, 0] and f[11, 11].tolist() == [0, 200, 0]
    assert f[10, 12].tolist() == [100, 0, 100]
    # the boxes, 6 px wide at twice the size: the green one round (10, 10)
    centre = (10 + 0.5) * 2 - 0.5
    left = round(centre - 6)
    assert f[round(centre), left].tolist() == [0, 255, 0]
    assert f[round(centre), round((20 + 0.5) * 2 - 0.5 - 6)].tolist() == [255] * 3
    assert film.frame(1)[round(centre), left].tolist() == [0, 0, 0]   # not in frame 1
    grey = S.Movie([g], [], zoom=1, stamp=False, bar=False).frame(0)
    assert grey[5, 5].tolist() == [200, 200, 200]


def test_the_contrast_is_one_scale_for_the_whole_movie():
    # every fifth frame is read for the scale: frames 0 and 5 here
    images = np.full((10, 4, 4), 20.0)
    images[0] = 10.0
    images[5, 0, 0] = 1000.0
    out = S.scale_to_bytes(images, 0.0, 100.0)
    assert out[5, 0, 0] == 255 and out[0, 0, 0] == 0
    assert 0 < out[3, 1, 1] < 10                    # no frame is stretched on its own


def test_densities_run_lengths_and_auto_zoom():
    d = S.densities({"walker": 12, "other": 3}, area_um2=200.0, minutes=0.5)
    assert d["walker_per_um2_min"] == pytest.approx(0.12)
    assert np.isnan(S.densities({"walker": 1}, 200.0, None)["walker_per_um2_min"])
    t = np.arange(10.0)
    ids = np.r_[np.zeros(10, int), np.ones(10, int)]
    x = np.r_[100 * t * np.cos(0.5), np.zeros(10)]
    y = np.r_[100 * t * np.sin(0.5), np.zeros(10)]
    assert S.run_lengths(ids, x, y, [0, 1]).tolist() == pytest.approx([900, 0])
    assert S.auto_zoom(150) == 6 and S.auto_zoom(490) == 2 and S.auto_zoom(300) % 2 == 0


def test_pooling_joins_the_walkers_of_every_movie_and_takes_the_median_of_the_rest(tmp_path):
    import json
    rows = [{"kind": S.KIND, "colour1": {"walkers": 2, "speeds_nm_s": [100.0, 300.0],
                                         "run_lengths_nm": [500.0, 700.0],
                                         "walker_per_um2_min": 0.1}},
            {"kind": S.KIND, "colour1": {"walkers": 1, "speeds_nm_s": [200.0],
                                         "run_lengths_nm": [600.0],
                                         "walker_per_um2_min": 0.3}}]
    pooled = S.pool(rows)["colour1"]
    assert pooled["movies"] == 2 and pooled["speed_nm_s_n"] == 3
    assert pooled["speed_nm_s_median"] == 200 and pooled["run_length_nm_median"] == 600
    assert pooled["walker_per_um2_min_median"] == pytest.approx(0.2)
    for i, row in enumerate(rows):
        (tmp_path / f"m{i}").mkdir()
        (tmp_path / f"m{i}" / "results.json").write_text(json.dumps(
            {"steps": [{"key": "fit", "data": {}}, {"key": "summary", "data": row}]}))
    assert S.pool_batch(tmp_path)["colour1"]["speed_nm_s_n"] == 3


# ---------------------------------------------------------------------- the plugin
def walker_movie(tmp_path, n=40, size=48, speed_px=0.5):
    """One colour on the whole chip: a spot walking right along y = 20 and
    one standing still at (10, 38), with their localizations as tracks."""
    import tifffile

    from smappy.locs import Localizations
    yy, xx = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(1)
    frames = []
    for k in range(n):
        im = 100.0 + 40.0 * (np.hypot(xx - 24, yy - 24) < 22)    # a lit cell
        for x0, y0 in ((6 + speed_px * k, 20.0), (10.0, 38.0)):
            im += 300 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.3 ** 2))
        frames.append(rng.poisson(im))
    path = tmp_path / "walk.tif"
    tifffile.imwrite(str(path), np.asarray(frames, np.uint16))
    k = np.arange(n)
    cols = {"frame": np.r_[k, k], "track_id": np.r_[np.full(n, 1), np.full(n, 2)],
            "x_nm": np.r_[(6 + speed_px * k) * 100.0, np.full(n, 1000.0)],
            "y_nm": np.r_[np.full(n, 2000.0), np.full(n, 3800.0)]}
    meta = {"source": str(path), "pixelsize_nm": [100.0, 100.0],
            "camera": {"offset": 100.0, "conversion": 0.5, "frame_time_ms": 100.0,
                       "pixelsize_um": 0.1}}
    return Localizations(cols, meta), path


def test_the_summary_boxes_the_walker_only_and_counts_it_per_area_and_minute(tmp_path):
    from smappy.plugins import Context
    from smappy.plugins.track_summary import TrackSummary, TrackSummarySettings
    locs, _ = walker_movie(tmp_path)
    s = TrackSummarySettings()
    s.output.zoom, s.output.stamp, s.output.scale_bar = 2, False, False
    s.output.path = str(tmp_path / "boxed.tif")
    r = TrackSummary().run(Context(locs=locs), s)
    film = r.plot.movie
    assert film.n == 40 and [b.track for b in film.boxes] == [1]
    assert film.boxes[0].kind == 0
    p = r.data["colour1"]
    assert p["tracks"] == 2 and p["walkers"] == 1
    assert p["speed_nm_s_median"] == pytest.approx(500, rel=0.02)      # 0.5 px per 100 ms
    assert p["run_length_nm_median"] == pytest.approx(39 * 50, rel=0.02)
    # the lit disc of radius 22 px, at 100 nm: 15.2 um^2 -- its edge blunted
    # by the pedestal's 15 px median, a lot for a disc this small; 4 s
    assert p["area_um2"] == pytest.approx(np.pi * 2.2 ** 2, rel=0.2)
    assert p["walker_per_um2_min"] == pytest.approx(1 / p["area_um2"] / (40 * 0.1 / 60))
    # the background: the disc's 140 counts less the offset 100, at 0.5 e-/count
    assert p["background_photons"] == pytest.approx(20, rel=0.15)
    assert p["dual_share"] == 0 and p["dual_walkers"] == 0
    assert r.data["kind"] == S.KIND and r.data["minutes"] == pytest.approx(4 / 60)
    # the walker is where its box is, in frame 30, and the still spot is not boxed
    f = film.frame(30)
    cx, cy = (6 + 15 + 0.5) * 2 - 0.5, (20 + 0.5) * 2 - 0.5
    assert f[int(cy), int(cx), 1] > 200                                 # the spot
    assert f[round(cy), round(cx - 10), 1] == 255   # the box's left side, 1000 nm wide
    import tifffile
    written = tifffile.imread(r.written)
    assert written.shape == (40, 96, 96, 3)
    assert "1 walk" in r.text


def test_without_the_raw_movie_it_says_where_to_choose_it(tmp_path):
    from smappy.plugins import Context
    from smappy.plugins.track_summary import TrackSummary, TrackSummarySettings
    locs, path = walker_movie(tmp_path, n=12)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="raw frames"):
        TrackSummary().run(Context(locs=locs), TrackSummarySettings())


@pytest.mark.slow
def test_two_colours_are_overlaid_green_and_magenta_and_each_walker_lies_in_its_box(fitted):  # noqa: F811
    from smappy.plugins import Context
    from smappy.plugins.track_summary import TrackSummary, TrackSummarySettings
    s = TrackSummarySettings()
    s.output.stamp = s.output.scale_bar = False
    r = TrackSummary().run(Context(locs=fitted.locs), s)
    film = r.plot.movie
    assert len(film.channels) == 2
    assert film.n == 80                              # 160 alternating frames, a film frame a pair
    kinds = {b.kind for b in film.boxes}
    assert kinds == {0, 1}                            # no pairs yet: green and magenta
    for c in (0, 1):
        p = r.data[f"colour{c + 1}"]
        assert p["walkers"] >= 3
        assert p["speed_nm_s_median"] == pytest.approx(550, rel=0.4)   # the preset's 0.55 um/s
        assert np.isfinite(p["walker_per_um2_min"]) and p["background_photons"] > 0
    # each colour's walker is brighter at its box's centre than around it, in its
    # own channel: the second half is read where the beads' map puts it
    for c in (0, 1):
        contrast = []
        for b in [b for b in film.boxes if b.kind == c][:10]:
            k = len(b.frames) // 2
            f, x, y = b.frames[k], round(b.x[k]), round(b.y[k])
            im = film.channels[c][f].astype(float)
            if 4 <= y < im.shape[0] - 4 and 4 <= x < im.shape[1] - 4:
                contrast.append(im[y - 1:y + 2, x - 1:x + 2].max()
                                - np.median(im[y - 4:y + 5, x - 4:x + 5]))
        assert np.median(contrast) > 10


def test_a_movie_plays_in_the_result_window_and_is_saved_from_it(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from smappy.gui.figures import ResultWindow
    from smappy.plugins import Plot
    QApplication.instance() or QApplication([])
    g = np.zeros((5, 8, 10), np.uint8)
    for k in range(5):
        g[k, 4, 2 * k] = 255
    film = S.Movie([g], [], zoom=2, stamp=False, bar=False)
    window = ResultWindow("movie")
    window.show_plots([Plot(lambda ax: ax.imshow(film.frame(0)), name="movie", movie=film)])
    pane = window.panes["movie"]
    pane.draw()
    player = pane.player
    assert player is not None and player.isVisibleTo(window) and not pane.canvas.isVisibleTo(window)
    assert player.picture.image.width() == 20
    player.play.setChecked(True)
    player._tick()
    player._tick()
    assert player.index == 2 and player.slider.value() == 2
    player.stop()
    player.save_movie(str(tmp_path / "m.gif"))
    assert (tmp_path / "m.gif").exists()
    assert pane.clipboard_image() is not None
    # a figure that is not a movie in the same pane draws again as a figure
    pane.offer(Plot(lambda ax: ax.plot([0, 1]), name="movie"))
    pane.draw()
    assert not player.isVisibleTo(window) and pane.canvas.isVisibleTo(window)
    window.close()


def test_the_classification_s_classes_stuck_count_dual_boxes_and_chance_are_read(tmp_path):
    from smappy.locs import Localizations
    from smappy.plugins import Context
    from smappy.plugins.track_summary import (
        TrackSummary,
        TrackSummarySettings,
        dual_kinds,
    )
    locs, _ = walker_movie(tmp_path)
    track = np.asarray(locs["track_id"])
    # Classify tracks: the walker class 1, the still spot stuck (5)
    cols = {**locs.columns, "track_class": np.where(track == 1, 1, 5).astype(np.int8)}
    meta = {**locs.metadata, "track_classes": list(S.CLASSES),
            "track_pairs": {"together": 3, "comoving": 2, "chance_together": 1,
                            "chance_comoving": 0, "chance_shift_nm": 3000.0},
            "id_regions": {"track_id": [{"label": "Classify tracks", "ids": ["1", "2"],
                                         "values": {"dual": [1, 0]}}]}}
    s = TrackSummarySettings()
    s.output.stamp = s.output.scale_bar = False
    r = TrackSummary().run(Context(locs=Localizations(cols, meta)), s)
    p = r.data["colour1"]
    assert p["walkers"] == 1 and p["stuck"] == 1 and p["dual_walkers"] == 1
    assert p["stuck_per_um2_min"] == pytest.approx(p["walker_per_um2_min"])
    assert r.data["pairs"]["chance_comoving"] == 0 and "2 co-moving" in r.text
    assert [b.kind for b in r.plot.movie.boxes] == [2]               # white: it moves with its partner
    # without the classification's table every walker is its colour's
    tracks = {"ids": np.array([1, 2]), "colour": np.array([0, 1]),
              "walking": np.array([True, True])}
    assert dual_kinds(tracks, None) == {1: 0, 2: 1}
    assert dual_kinds(tracks, {2: 1}) == {1: 0, 2: 2}


def test_the_numbers_table_has_walkers_co_moving_stuck_and_background_per_colour():
    from smappy.plugins.track_summary import number_rows
    p1 = {"walkers": 38, "walker_per_um2_min": 0.42, "dual_walkers": 6,
          "dual_share": 6 / 38, "stuck": 120, "stuck_per_um2_min": 1.3, "tracks": 1302,
          "background_photons": 12.4, "area_um2": 480.2}
    p2 = {**p1, "walkers": 17, "dual_share": 6 / 17, "background_photons": float("nan")}
    data = {"colour1": p1, "colour2": p2,
            "pairs": {"together": 20.0, "comoving": 6.0, "chance_together": 2.0,
                      "chance_comoving": 0.0}}
    header, rows = number_rows(data, [0, 1])
    table = {r[0].strip(): r[1:] for r in rows}
    assert header == ["", "colour 1", "colour 2"]
    assert table["walking tracks"] == ["38", "17"]
    # a share per colour, the co-moving molecules counted once
    assert table["co-moving, share"] == ["0.16", "0.35"]
    assert "co-moving walkers" not in table
    assert table["stuck tracks"] == ["120", "120"]
    assert table["background in the cell (photons/px)"] == ["12.4", "-"]
    assert table["molecules in both colours"] == ["20 (chance 2)", ""]
    assert table["co-moving"] == ["6 (chance 0)", ""]
    # one colour: no co-moving rows, no pairs
    header, rows = number_rows({"colour1": p1}, [0])
    assert header == ["", "tracks"]
    assert not any("co-moving" in r[0] or "pairs" in r[0] for r in rows)


def test_a_co_moving_pair_is_one_box_on_the_mean_of_both_colours():
    # tracks 1 (colour 1) and 2 (colour 2) move together, 2 nm apart; track 3
    # walks alone, track 4 is near track 3 only (apart: its own box)
    ids = np.array([1, 1, 1, 2, 2, 2, 3, 3, 4, 4])
    frame = np.array([0, 1, 2, 1, 2, 3, 0, 1, 0, 1])
    x = np.array([0.0, 1, 2, 3, 4, 5, 50, 51, 60, 61])
    y = np.zeros(10)
    kinds = {1: 2, 2: 2, 3: 0, 4: 1}
    box, out = S.pair_boxes(ids, kinds, {1: 7, 2: 7, 3: 8, 4: 8})
    assert out == {1: 2, 3: 0, 4: 1}
    paths = {b.track: b for b in S.box_paths(box, frame, x, y, out)}
    assert sorted(paths) == [1, 3, 4]
    pair = paths[1]
    assert pair.kind == 2 and pair.frames.tolist() == [0, 1, 2, 3]     # either colour's frames
    assert pair.x.tolist() == pytest.approx([0, 2, 3, 5])               # both averaged
    # without the pairing every walker is its own box, as before
    box, out = S.pair_boxes(ids, kinds, None)
    assert out == kinds and (box == ids).all()


def test_the_numbers_table_keeps_its_rows_close_in_a_tall_window():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from smappy.plugins.track_summary import ROW_INCHES, draw_numbers
    rows = [["walking tracks", "38", "17"], ["  per µm² and min", "0.4", "0.2"]]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    draw_numbers(ax, ["", "colour 1", "colour 2"], rows)
    fig.canvas.draw()                  # the bbox places the cells when drawn
    cells = ax.tables[0].get_celld()
    row_in = cells[1, 0].get_height() * ax.bbox.height / fig.dpi
    assert row_in == pytest.approx(ROW_INCHES)
    plt.close(fig)
