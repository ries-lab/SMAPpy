"""CME lifetime analysis: `smappy.cme`, `smappy.simulate.cme`, *CME events* and *CME analysis*.

The numbers against a simulation with known events: lifetimes, close spots' amplitudes, the
significance at empty places, the brightness over time, the threshold between pits and
abortive structures."""
import numpy as np
import pytest

from smappy import cme


def _image(spots, shape=(40, 40), sigma=1.3, background=20.0, rng=None):
    iy, ix = np.mgrid[:shape[0], :shape[1]]
    mean = np.full(shape, background)
    for x, y, a in spots:
        mean = mean + a * cme.integrated_gaussian(x, y, sigma, ix, iy)
    rng = rng or np.random.default_rng(0)
    return rng.poisson(mean).astype(np.float64), mean


def test_the_integrated_gaussian_holds_all_its_light_when_inside_the_image():
    iy, ix = np.mgrid[:30, :30]
    g = cme.integrated_gaussian(14.3, 15.6, 1.4, ix, iy)
    assert g.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.unravel_index(np.argmax(g), g.shape) == (16, 14)


def test_the_joint_fit_separates_two_spots_closer_than_their_windows():
    rng = np.random.default_rng(1)
    opts = cme.CMEOptions()
    est = []
    for k in range(60):
        img, _ = _image([(18.0, 20.0, 800.0), (21.0, 20.0, 300.0)], rng=rng)
        r = cme.joint_fit(img[None], [0, 0], [18.0, 21.0], [20.0, 20.0], 1.3, opts)
        est.append(r["photons"])
    est = np.array(est)
    # a fit of each window alone would give each the other's light
    assert np.mean(est[:, 0]) == pytest.approx(800, rel=0.05)
    assert np.mean(est[:, 1]) == pytest.approx(300, rel=0.1)
    assert not r["overlap"].any()


def test_a_crowd_of_spots_over_a_sloping_background_is_measured_without_bias():
    # a crowded frame joins every spot into one group; each spot's own background follows the slope
    rng = np.random.default_rng(3)
    shape, sigma = (120, 120), 1.5
    iy, ix = np.mgrid[:shape[0], :shape[1]]
    gx, gy = np.meshgrid(np.arange(12, 110, 7.0), np.arange(12, 110, 7.0))
    x = (gx + rng.uniform(-1, 1, gx.shape)).ravel()
    y = (gy + rng.uniform(-1, 1, gy.shape)).ravel()
    amp = rng.uniform(300, 1500, len(x))
    mean = 10.0 + 0.4 * ix + 0.2 * iy
    for a, xx, yy in zip(amp, x, y):
        mean = mean + a * cme.integrated_gaussian(xx, yy, sigma, ix, iy)
    est = []
    for k in range(20):
        img = rng.poisson(mean).astype(np.float64)
        est.append(cme.joint_fit(img[None], np.zeros(len(x), int), x, y, sigma, cme.CMEOptions())["photons"])
    ratio = np.mean(est, axis=0) / amp
    assert np.median(ratio) == pytest.approx(1.0, abs=0.03)
    assert np.percentile(np.abs(ratio - 1), 90) < 0.1


def test_the_cell_is_where_structures_appear_and_a_crop_inside_it_is_whole():
    rng = np.random.default_rng(4)
    x, y = rng.uniform(0, 200, 3000), rng.uniform(0, 200, 3000)
    assert cme.cell_mask(x, y, (200, 200), 100.0).mean() > 0.97
    # half a field without structures: the cell is the other half, give or take its smoothing
    left = x < 100
    m = cme.cell_mask(x[left], y[left], (200, 200), 100.0)
    assert m[:, :90].mean() > 0.97 and m[:, 115:].mean() < 0.03


def test_a_split_moves_light_and_a_neighbour_that_starts_beside_a_pit_is_no_split():
    # track 0 throughout; track 1 starts beside it at frame 5 taking half its light; track 2
    # starts beside it at frame 10 while track 0 keeps its light
    f = np.arange(20)
    track = np.r_[np.zeros(20), np.ones(15), np.full(10, 2)].astype(int)
    frame = np.r_[f, f[5:], f[10:]]
    x = np.r_[np.full(20, 10.0), np.full(15, 11.5), np.full(10, 8.5)]
    y = np.full(len(x), 10.0)
    photons = np.r_[np.where(f < 5, 2000.0, 1000.0), np.full(15, 1000.0), np.full(10, 900.0)]
    measured = np.zeros(len(x), int)
    assert set(cme.compound_tracks(track, frame, x, y, measured, 2.5).tolist()) == {0, 1, 2}
    assert set(cme.compound_tracks(track, frame, x, y, measured, 2.5, photons=photons).tolist()) == {0, 1}


def test_positions_closer_than_one_sigma_are_fitted_as_one_spot_and_say_so():
    img, _ = _image([(20.0, 20.0, 1000.0)])
    r = cme.joint_fit(img[None], [0, 0], [20.0, 20.4], [20.0, 20.0], 1.3, cme.CMEOptions(),
                      measured=[0, 0])
    assert np.all(r["overlap"])
    assert r["photons"][0] == r["photons"][1] == pytest.approx(1000, rel=0.1)


def test_the_significance_at_empty_places_is_calibrated():
    rng = np.random.default_rng(2)
    stack = rng.poisson(20.0, (200, 40, 40)).astype(np.float64)
    n = 2000
    f = rng.integers(0, 200, n)
    x, y = rng.uniform(8, 32, n), rng.uniform(8, 32, n)
    r = cme.joint_fit(stack, f, x, y, 1.3, cme.CMEOptions())
    share = np.mean(r["p_spot"] < 0.05)
    assert 0.02 < share < 0.08
    assert np.mean(r["photons"]) == pytest.approx(0.0, abs=3 * np.std(r["photons"]) / np.sqrt(n))


def test_the_psf_width_is_the_dim_tracks_not_the_plaques():
    rng = np.random.default_rng(3)
    widths = np.r_[rng.normal(1.3, 0.05, 400), rng.normal(2.3, 0.1, 100)]
    photons = np.r_[rng.uniform(500, 2000, 400), rng.uniform(3000, 5000, 100)]
    track = np.r_[np.arange(400) // 4, 100 + np.arange(100) // 4]
    assert cme.psf_sigma(widths, photons, track) == pytest.approx(1.3, abs=0.08)


def test_the_brightness_curve_comes_back_from_structures_present_throughout():
    rng = np.random.default_rng(4)
    n = 120
    gain = 1 + 0.5 * np.arange(n) / (n - 1)
    track, frame, photons = [], [], []
    for i in range(20):
        level = rng.uniform(500, 3000)
        track.append(np.full(n, i))
        frame.append(np.arange(n))
        photons.append(level * gain * rng.lognormal(0, 0.1, n))
    g, how = cme.gain_curve(np.concatenate(track), np.concatenate(frame),
                            np.concatenate(photons), np.zeros(20 * n, np.int8), n)
    assert "throughout" in how
    assert g[-5:].mean() / g[:5].mean() == pytest.approx(1.5, rel=0.05)


def test_the_threshold_lies_above_the_bulk_of_the_early_maxima():
    rng = np.random.default_rng(5)
    abortive = rng.normal(1000, 150, 2000)
    pits = rng.normal(2500, 300, 300)
    t, mode, spread = cme.ccp_threshold(np.r_[abortive, pits], 95)
    assert mode == pytest.approx(1000, rel=0.08)
    assert spread == pytest.approx(150, rel=0.25)
    assert t == pytest.approx(1000 + 1.645 * 150, rel=0.08)


def test_long_tracks_weigh_more_because_a_movie_holds_them_complete_less_often():
    w = cme.lifetime_weights(np.array([1, 50, 90]), 100, 5)
    assert w == pytest.approx([1.0, 90 / 41, 90 / 1])
    assert np.isnan(cme.lifetime_weights(np.array([95]), 100, 5)[0])


def test_a_track_cut_by_a_long_miss_of_the_peak_finder_is_joined_again():
    # one structure detected in frames 5-14 and 22-30, significant in between
    n, opts = 40, cme.CMEOptions(buffer_frames=3)
    frame = np.r_[np.arange(5, 15), np.arange(22, 31)]
    track = np.r_[np.zeros(10, int), np.ones(9, int)]
    x = np.full(len(frame), 10.0)
    ext = {0: (0, 7)}                                  # track 0 extended through 15-21
    rows = cme.track_rows(track, frame, x, x, n, opts, ext)
    sig = np.ones(len(rows["frame"]), bool)
    assert cme.joins(rows, sig, 2.0, n) == {1: 0}
    sig[(rows["track"] == 0) & (rows["frame"] == 18)] = False
    assert cme.joins(rows, sig, 2.0, n) == {}


def test_two_tracks_on_one_structure_are_one():
    n, opts = 30, cme.CMEOptions()
    frame = np.r_[np.arange(0, 20), np.arange(5, 15)]
    track = np.r_[np.zeros(20, int), np.ones(10, int)]
    x = np.r_[np.full(20, 10.0), np.full(10, 10.5)]
    rows = cme.track_rows(track, frame, x, x, n, opts)
    assert cme.duplicates(rows, 1.3) == {1: 0}
    far = np.r_[np.full(20, 10.0), np.full(10, 14.0)]
    rows = cme.track_rows(track, frame, far, far, n, opts)
    assert cme.duplicates(rows, 1.3) == {}


def test_a_track_is_extended_into_the_significant_frames_beside_it():
    opts = cme.CMEOptions(buffer_frames=4)
    frame = np.arange(10, 20)
    rows = cme.track_rows(np.zeros(10, int), frame, np.full(10, 5.0), np.full(10, 5.0), 40, opts)
    sig = np.isin(rows["frame"], np.r_[8, 9, 20])
    assert cme.extensions(rows, sig) == {0: (2, 1)}


def test_the_categories_follow_their_precedence():
    v = {"lifetime_s": np.array([20.0, 20, 20, 20, 20, 2]),
         "clean_start": np.array([1.0, 0, 1, 1, 1, 1]), "clean_end": np.ones(6),
         "gap_share": np.array([0.0, 0, 0.8, 0, 0, 0]), "compound": np.array([0.0, 0, 0, 1, 0, 0]),
         "visibility": np.array([0.0, 0, 0, 0, 2, 0])}
    names = [cme.CATEGORIES[c] for c in cme.categories(v, 2.0)]
    assert names == ["valid", "not at background", "gaps", "compound", "persistent", "short"]


# ---------------------------------------------------------------------- the simulation
@pytest.fixture(scope="module")
def measured():
    """The default simulation, detected and measured: 150 frames of 128 x 128 pixels -- smaller
    holds too few structures present throughout for the brightness curve."""
    from smappy.camera import to_photons
    from smappy.pipeline import FitSettings, LocalizationEngine
    from smappy.plugins.fit import DetectionSettings
    from smappy.psf import GaussianPSF
    from smappy.simulate.cme import camera_of, simulate_cme
    sim = simulate_cme(seed=0)
    cam = camera_of(sim["settings"])
    eng = LocalizationEngine(cam, DetectionSettings(cutoff=1.0).finder(0), GaussianPSF(sigma=1.3),
                             FitSettings())
    eng.detect(sim["counts"], 0)
    loc = eng.fitted(eng.take())
    px = sim["settings"].pixel_nm
    ox, oy = cam.roi_offset
    out = cme.measure(to_photons(sim["counts"], cam), loc["frame"],
                      np.asarray(loc["x_nm"]) / px - ox, np.asarray(loc["y_nm"]) / px - oy,
                      cme.CMEOptions(), px, sim["settings"].frame_time_s,
                      sigma_fit=np.asarray(loc["sigma_nm"]) / px, photons_fit=loc["photons"],
                      readvar=cam.readout_variance)
    return sim, out


def _matched(sim, out):
    from scipy.spatial import cKDTree
    tr, v = sim["truth"], out["values"]
    tree = cKDTree(np.c_[tr["x_px"], tr["y_px"]])
    match = np.full(len(out["ids"]), -1)
    for i in range(len(out["ids"])):
        best = 0
        for c in tree.query_ball_point([v["x_px"][i], v["y_px"][i]], 1.5):
            o = min(v["frame_last"][i], tr["last"][c]) - max(v["frame_first"][i], tr["first"][c]) + 1
            if o > best:
                best, match[i] = o, c
    return match


@pytest.mark.slow
def test_valid_tracks_have_the_simulated_lifetimes(measured):
    sim, out = measured
    v, tr = out["values"], sim["truth"]
    match = _matched(sim, out)
    valid = cme.categories(v, sim["settings"].frame_time_s) == 0
    m = valid & (match >= 0) & (tr["kind"][np.maximum(match, 0)] == 1)
    assert m.sum() >= 20
    true = (tr["last"][match[m]] - tr["first"][match[m]] + 1) * sim["settings"].frame_time_s
    assert np.median(v["lifetime_s"][m] / true) == pytest.approx(1.0, abs=0.1)
    assert out["sigma"] == pytest.approx(sim["settings"].sigma_px, rel=0.1)


@pytest.mark.slow
def test_the_brightness_rise_is_measured_and_left_in_unless_asked(measured):
    sim, out = measured
    assert out["gain"][-10:].mean() == pytest.approx(sim["gain"][-10:].mean(), rel=0.2)
    rows = out["rows"]
    assert np.allclose(rows["photons"], rows["photons_raw"], equal_nan=True)


@pytest.mark.slow
def test_the_plugins_find_and_classify_the_events_of_a_written_movie(tmp_path):
    from smappy.plugins import Context
    from smappy.plugins.cme_analysis import CMEAnalysis, CMEAnalysisSettings, pool_batch, pooled
    from smappy.plugins.fit_cme import RECORD, CMEEvents, CMEFitSettings
    from smappy.simulate.cme import simulate_cme, write_movie
    sim = simulate_cme(n_frames=100, shape=(96, 96), initiation_rate=0.8, seed=2)
    path = tmp_path / "cme.tif"
    write_movie(path, sim)
    st = sim["settings"]
    s = CMEFitSettings()
    s.source.path = str(path)
    c = s.camera
    c.conversion, c.offset, c.pixelsize_um = st.conversion, st.offset, st.pixel_nm / 1000
    c.read_noise_e, c.frame_time_ms, c.em_on = st.read_noise_e, st.frame_time_s * 1000, False
    s.output.save = False
    fit = CMEEvents().run(Context(), s)
    locs = fit.locs
    assert {"track_id", "measured", "p_spot", "photons", "overlap"} <= set(locs.columns)
    assert locs.metadata[RECORD]["frame_time_s"] == pytest.approx(st.frame_time_s)
    assert "track_id" in fit.id_regions
    res = CMEAnalysis().run(Context(locs=locs), CMEAnalysisSettings())
    row = res.data
    assert row["valid"] > 10 and row["ccp"] > 0 and row["abortive"] > 0
    assert np.all(np.isin(np.asarray(res.locs["cme_class"]), [-1, 0, 1, 2, 3]))
    # pits are the brighter ones and live longer
    assert row["ccp_lifetime_median_s"] > row["abortive_lifetime_median_s"]
    # a batch's folder pooled
    import json
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "results.json").write_text(json.dumps({"steps": [{"data": row}]}))
    p = pool_batch(tmp_path)
    assert p["movies"] == 1 and p["ccp_n"] == row["ccp"]
    assert pooled([row, row])["ccp_n"] == 2 * row["ccp"]


def test_a_track_is_its_class_or_a_plaque_when_it_persists():
    cls = np.array([1, 2, 3, 0, 0, 0])
    category = np.array([0, 0, 0, 5, 1, 4])                 # persistent, not at background, cut
    assert cme.structures(cls, category).tolist() == [1, 2, 3, 4, 0, 0]
    assert cme.STRUCTURES[4] == "plaque"
