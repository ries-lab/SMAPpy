"""Whether a trained model suits the data it localized (`smappy.training.suited`), and how the DECODE fitter says so
before the fit (the Preview's frame background) and after it (the form's notice, `fit_decode.last_verdict`)."""
from types import SimpleNamespace

import numpy as np

from smappy.locs import Localizations
from smappy.plugins.fit_decode import frame_background_line, last_verdict, VERDICT_KEY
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


def test_data_brighter_than_the_training_pile_at_its_cap_and_are_warned_about():
    rng = np.random.default_rng(3)
    cols = _found(rng, 2000, (1000, 8000), (20, 500), (100, 200))
    cols["photons"][:300] = 1.2 * 8000          # the network's cap (`netfit.network.Scaling.phot_max`)
    v = _verdict(cols, shipped=SHIPPED[:4], current="GS4")
    assert any(s.startswith("15% of the localizations have more photons") for s in v.said)
    # no shipped model holds them: train one, the top past the cap since the data's own top is not known
    assert v.better == "" and v.suggest.photons[1] >= 2 * 1.2 * 8000
    assert "Train a model" in v.lines()[-1]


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
