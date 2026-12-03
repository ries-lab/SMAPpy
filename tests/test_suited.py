"""Whether a trained model suits the data it localized (`smappy.training.suited`), and how the DECODE fitter says so
before the fit (the Preview's frame background) and after it (the form's notice, `fit_decode.last_verdict`)."""
from types import SimpleNamespace

import numpy as np

from smappy.locs import Localizations
from smappy.plugins.fit_decode import VERDICT_KEY, frame_background_line, last_verdict
from smappy.training import suited

# a model file's record as netfit writes it for a Gaussian model (`netfit.train`): GS4's ranges
META = {"settings": {"simulation": {"photons_range": [1000.0, 8000.0], "background": [10.0, 1000.0]}},
        "psf": {"sigma_nm": [65.0, 270.0], "pixel_nm": [108.0, 108.0], "sigma_ref_nm": 167.5}}
# the registry's entries as `scripts/publish_model.py` lists them
SHIPPED = [{"name": f"GS{k + 1}", "trained_for": {"photons": list(p), "background": list(b), "widths_px": [0.6, 2.5]}}
           for k, (p, b) in enumerate((((60, 500), (1, 80)), ((150, 1200), (2, 200)), ((400, 3200), (5, 400)),
                                       ((1000, 8000), (10, 1000)), ((2500, 20000), (20, 2500))))]
PIXEL = (108.0, 108.0)


def _found(rng, n, photons, background, sigma_nm):
    """Localizations as a fit of on-molecules finds them: a flux uniform over ``photons``, each frame lit for a
    share of it (a blink's first and last frames are partly lit), the background and widths uniform."""
    flux = rng.uniform(*photons, n)
    lit = np.where(rng.random(n) < 0.4, rng.random(n), 1.0)
    return {"photons": flux * lit, "background": rng.uniform(*background, n), "sigma_nm": rng.uniform(*sigma_nm, n)}


def _verdict(cols, pixel=PIXEL, shipped=(), current=""):
    return suited.check(META, cols["photons"], cols["background"], cols["sigma_nm"], pixel, list(shipped), current)


def test_a_model_on_the_data_it_was_trained_for_is_suited():
    rng = np.random.default_rng(1)
    v = _verdict(_found(rng, 5000, (1000, 8000), (20, 500), (100, 200)), shipped=SHIPPED, current="GS4")
    assert v.suited and v.lines() == []
    # its photons' median is well above the range's bottom, as the module's rule counts on
    assert v.data.photons[1] > 2 * 1000


def test_palm_data_on_a_dstorm_model_are_dimmer_and_the_palm_tier_is_offered():
    rng = np.random.default_rng(2)
    cols = _found(rng, 3000, (200, 900), (2, 8), (100, 180))
    v = _verdict(cols, shipped=SHIPPED, current="GS4")
    assert not v.suited
    assert any("dimmer" in s for s in v.said) and any("background is lower" in s for s in v.said)
    assert v.better == "GS2"                    # 150 - 1200 photons on 2 - 200 holds them, GS1 stops at 500
    assert "shipped: GS2" in v.lines()[-1]


def test_a_median_just_below_the_bottom_is_not_called_dimmer():
    # on the grid GS4 still found 0.97 where its found median was 0.8 - 0.9 of its bottom: no dimmer tier did better
    rng = np.random.default_rng(7)
    cols = _found(rng, 3000, (500, 1700), (20, 60), (100, 180))
    v = _verdict(cols)
    assert suited.DIMMER * 1000 < v.data.photons[1] < 1000
    assert not any("dimmer" in s for s in v.said)


def test_data_brighter_than_the_training_pile_at_its_cap_and_are_warned_about():
    rng = np.random.default_rng(3)
    cols = _found(rng, 2000, (1000, 8000), (20, 500), (100, 200))
    cols["photons"][:300] = 1.2 * 8000          # the network's cap (`netfit.network.Scaling.phot_max`)
    v = _verdict(cols, shipped=SHIPPED[:4], current="GS4")
    assert any(s.startswith("15% of the localizations have more photons") for s in v.said)
    # no shipped model holds them: train one, the top past the cap since the data's own top is not known
    assert v.better == "" and v.suggest.photons[1] >= 2 * 1.2 * 8000
    assert "Train a model" in v.lines()[-1]


def test_a_background_piled_at_the_cap_offers_a_brighter_tier():
    """Spots ten times brighter than a dim model's top: it reads them as background it cannot report, piling at
    its cap, with photons inside its range -- only a brighter tier is offered, and a training past both caps."""
    rng = np.random.default_rng(4)
    meta = {**META, "settings": {"simulation": {"photons_range": [150.0, 1200.0], "background": [2.0, 200.0]}}}
    cols = _found(rng, 3000, (400, 1100), (150, 240), (100, 200))
    cols["background"][:1500] = 1.2 * 200
    v = suited.check(meta, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, SHIPPED, "GS2")
    assert any("at the model's cap" in s for s in v.said)
    # the data taken as 1 - 2.5 times GS2's top: GS4's middle (2,800) is nearest their median (1,800)
    assert v.better == "GS4"
    assert v.suggest.photons[1] >= 2 * 1.2 * 1200 and v.suggest.background[1] >= 2 * 1.2 * 200


def test_spots_narrower_in_pixels_than_the_training_are_warned_about():
    """A model sees pixels: 90 nm spots on 160 nm pixels are 0.56 px, below the 0.6 px it was trained on."""
    rng = np.random.default_rng(4)
    cols = _found(rng, 2000, (1000, 8000), (20, 500), (85, 110))
    assert _verdict(cols).suited                # the same spots on 108 nm pixels: 0.8 - 1 px
    narrow = _verdict(cols, pixel=(160.0, 160.0))
    assert any("narrower or wider" in s for s in narrow.said)


def test_the_suggested_training_is_broader_than_the_data():
    data = suited.DataRanges(n=1000, photons=(300.0, 500.0, 900.0), background=(8.0, 12.0, 20.0),
                             widths_px=(0.7, 1.0, 1.4))
    s = suited.suggestion(data, suited.trained_for(META))
    assert s.photons == (150.0, 1800.0) and s.background == (4.0, 40.0)
    # the model's widths kept where they reach further: one width range for every model
    assert s.widths_px[0] < 0.7 and s.widths_px[1] > 2.4


def test_too_few_localizations_say_nothing():
    rng = np.random.default_rng(5)
    assert _verdict(_found(rng, 10, (50, 100), (1, 2), (100, 120))).suited


def test_the_preview_says_when_the_frames_background_is_not_the_trainings():
    frame = np.full((32, 32), 3.0)
    assert "background is about 3.0" in frame_background_line(META, frame)
    assert frame_background_line(META, np.full((32, 32), 100.0)) == ""


def test_after_a_fit_the_form_says_what_the_fit_said_of_its_model():
    locs = Localizations({"photons": np.ones(3, np.float32)})
    locs.metadata[VERDICT_KEY] = {"model": "shipped: GS4", "lines": ["the model may not suit these data: x"]}
    ctx = SimpleNamespace(locs=locs)
    assert last_verdict(ctx, SimpleNamespace(model=SimpleNamespace(path="shipped: GS4"))) == [
        "the model may not suit these data: x"]
    # another model chosen since: the fit said nothing of it
    assert last_verdict(ctx, SimpleNamespace(model=SimpleNamespace(path="shipped: GS2"))) == []
    assert last_verdict(None, SimpleNamespace(model=SimpleNamespace(path="shipped: GS4"))) == []


def _scatter(rng, frames, per_frame, size=64.0):
    f = np.repeat(np.arange(frames), per_frame)
    return f, rng.uniform(0, size, len(f)), rng.uniform(0, size, len(f))


def test_spots_brighter_than_the_training_are_split_and_the_next_tier_up_is_offered():
    """A model on spots brighter than its training reports photons below its top but localizes each spot
    several times: the split, not the photons, says so."""
    rng = np.random.default_rng(6)
    f, x, y = _scatter(rng, 200, 30)
    # each spot found twice more, its wings 0.5 - 1 px away
    a = rng.uniform(0, 2 * np.pi, (2, len(f)))
    r = rng.uniform(0.5, 1.0, (2, len(f)))
    F = np.r_[f, f, f]
    X, Y = np.r_[x, x + r[0] * np.cos(a[0]), x + r[1] * np.cos(a[1])], np.r_[y, y + r[0] * np.sin(a[0]), y + r[1] * np.sin(a[1])]
    n = len(F)
    cols = {"photons": rng.uniform(2000, 7500, n), "background": rng.uniform(200, 300, n),
            "sigma_nm": rng.uniform(110, 160, n)}
    v = suited.check(META, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, SHIPPED, "GS4",
                     positions=(F, X, Y))
    assert any("splits them" in s for s in v.said)
    assert v.better == "GS5"
    # the same photons at the same positions found once each: suited
    one = suited.check(META, cols["photons"][:len(f)], cols["background"][:len(f)], cols["sigma_nm"][:len(f)],
                       PIXEL, SHIPPED, "GS4", positions=(f, x, y))
    assert one.suited


def test_molecules_along_a_line_are_not_taken_for_split_spots():
    """Filaments put neighbours close by: four across the frame, 12 molecules lit on each a frame (a dense dSTORM
    movie), with pairs nearer than 0.8 pixels merged as a fit merges them (a model on such data keeps about 40 %
    of the true pairs within a pixel) -- many close pairs, yet not taken for split spots."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(7)
    f = np.repeat(np.arange(300), 48)
    x = rng.uniform(0, 64, len(f))
    y = 8 + 16 * rng.integers(0, 4, len(f)) + rng.normal(0, 0.3, len(f))
    keep = np.ones(len(f), bool)
    for k in range(300):
        rows = np.flatnonzero(f == k)
        for a, b in cKDTree(np.c_[x[rows], y[rows]]).query_pairs(0.8):
            if keep[rows[a]] and keep[rows[b]]:
                keep[rows[b]] = False
    share, ratio = suited.close_pairs(f[keep], x[keep], y[keep])
    assert ratio > suited.SPLIT_RATIO and share < suited.SPLIT_SHARE


# the same model trained on an sCMOS (no EM gain) and on an EMCCD (`netfit.train`'s record of its camera)
SCMOS = {**META, "settings": {**META["settings"], "camera": {"conversion": 0.5, "offset": 100.0, "em_gain": 0.0}}}
EMCCD = {**META, "settings": {**META["settings"], "camera": {"conversion": 5.0, "offset": 398.6, "em_gain": 100.0}}}


def test_emccd_data_are_halved_for_an_scmos_model_and_scmos_data_doubled_for_an_emccd_one():
    assert suited.noise_scale(SCMOS, 2.0) == 0.5 and suited.noise_scale(EMCCD, 1.0) == 2.0
    assert suited.noise_scale(SCMOS, 1.0) == suited.noise_scale(EMCCD, 2.0) == 1.0
    # a record without its camera (DECODE's port), or two channels: never rescaled
    assert suited.noise_scale(META, 2.0) == 1.0
    assert suited.noise_scale({**SCMOS, "channels": {"kind": "colour"}}, 2.0) == 1.0


def test_an_scmos_model_holds_emccd_data_of_twice_its_photons():
    rng = np.random.default_rng(11)
    cols = _found(rng, 4000, (2000, 16000), (20, 1000), (100, 200))       # EMCCD photons: twice GS4's range
    on_emccd = suited.check(SCMOS, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, excess=2.0)
    assert on_emccd.suited, on_emccd.said
    # read as sCMOS data, the same photons reach past the model's top
    on_scmos = suited.check(SCMOS, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, excess=1.0)
    assert any("more photons than the training drew (8,000" in s for s in on_scmos.said)


def test_the_shipped_scmos_tier_offered_for_emccd_data_is_the_one_whose_doubled_range_holds_them():
    shipped = [{**e, "trained_for": {**e["trained_for"], "excess_noise": 1.0}} for e in SHIPPED]
    rng = np.random.default_rng(12)
    cols = _found(rng, 3000, (400, 2400), (4, 200), (100, 180))              # EMCCD: GS2's 150 - 1 200, doubled
    v = suited.check(SCMOS, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, shipped, "GS4", excess=2.0)
    assert any("dimmer" in s for s in v.said)
    assert v.better == "GS2"
    # on an sCMOS the same photons are not dimmer than GS4's own range
    v = suited.check(SCMOS, cols["photons"], cols["background"], cols["sigma_nm"], PIXEL, shipped, "GS4", excess=1.0)
    assert not any("dimmer" in s for s in v.said)


def test_the_window_engine_hands_an_scmos_model_emccd_photons_halved_and_doubles_what_it_reports():
    from smappy.metadata import CameraMetadata
    from smappy.window_engine import WindowEngine

    class Seen:
        """A predictor that reports one molecule a frame at the frame's mean, and keeps what it was handed."""
        window, metadata = 1, SCMOS

        def __init__(self):
            self.handed = []

        def __call__(self, photons, first_frame=0):
            self.handed.append(np.array(photons))
            n = len(photons) - 2
            mean = photons[1:-1].mean((1, 2))
            return {"frame": np.arange(n) + first_frame, "x_pix": np.full(n, 3.0), "y_pix": np.full(n, 4.0),
                    "z_nm": np.zeros(n), "photons": 100 * mean, "photons_err": 10 * mean, "background": mean,
                    "prob": np.ones(n), "x_err_pix": np.full(n, 0.1), "y_err_pix": np.full(n, 0.1),
                    "z_err_nm": np.ones(n)}

    frames = np.full((6, 8, 8), 100 + 2 * 40, np.uint16)           # 40 photons a pixel at gain 100, 50 e- an ADU
    tables = {}
    for em in (True, False):
        camera = CameraMetadata(conversion=50.0, offset=100, emgain=100.0, em_on=em, pixelsize_um=(0.1, 0.1))
        predictor = Seen()
        engine = WindowEngine(camera, predictor)
        tables[em] = (engine.push(frames, 0), predictor.handed[0][1:-1].mean())
    (emccd, handed_em), (scmos, handed) = tables[True], tables[False]
    assert np.isclose(handed_em, 20.0) and np.isclose(handed, 40 * 100)    # EM: 40 photons, halved; else 4 000
    # what it reports in the camera's photons again; the positions and their errors as reported
    assert np.allclose(emccd["background"], 40.0) and np.allclose(emccd["photons"], 4000.0)
    assert np.allclose(emccd["photons_err"], 400.0)
    assert np.allclose(emccd["x_nm"], scmos["x_nm"]) and np.allclose(emccd["x_err_nm"], scmos["x_err_nm"])
