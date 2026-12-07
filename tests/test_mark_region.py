"""Mark region and the image mask: an attribute 1 inside a region, 0 outside (`smappy.masks`)."""
import numpy as np
import pytest

from smappy import plugins
from smappy.images import ImageData
from smappy.locs import Localizations
from smappy.masks import image_mask, otsu_threshold
from smappy.session import Session


def _stripe_image(x0=0.0, y0=0.0):
    """A 100 nm-pixel picture, 40 x 40 pixels, bright (1000) in columns 10 to 19 and dim (100)
    elsewhere, with a little noise: a 'mitochondrion' 1 µm wide."""
    rng = np.random.default_rng(1)
    data = np.full((40, 40), 100.0) + rng.normal(0, 10, (40, 40))
    data[:, 10:20] = 1000.0 + rng.normal(0, 30, (40, 10))
    return ImageData(data.astype(np.float32), pixelsize=100.0, x0=x0, y0=y0, name="widefield")


def _table(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-500, 4500, n), rng.uniform(0, 4000, n)
    return Localizations({"x_nm": x.astype(np.float32), "y_nm": y.astype(np.float32),
                          "frame": np.arange(n), "photons": np.full(n, 1000.0, np.float32)}, {})


def test_otsus_threshold_falls_between_the_two_levels():
    image = _stripe_image()
    level = otsu_threshold(image.data)
    assert 200 < level < 900
    with pytest.raises(ValueError, match="flat"):
        otsu_threshold(np.ones((5, 5)))


def test_the_mask_is_the_bright_stripe_and_nothing_beyond_the_image():
    image = _stripe_image(x0=0.0)
    x = np.array([1500.0, 500.0, 3000.0, -200.0, 4200.0])
    y = np.full(5, 2000.0)
    inside, level = image_mask(x, y, image)
    assert inside.tolist() == [True, False, False, False, False]
    # a threshold at 0 takes the whole image, never what lies beyond it
    everything, _ = image_mask(x, y, image, threshold=0.0)
    assert everything.tolist() == [True, True, True, False, False]


def test_mark_region_writes_the_attribute_and_its_mean_is_the_share_inside(tmp_path):
    session = Session(_table())
    session.add_image(_stripe_image())
    plugin = plugins.get("Analysis/Process/Mark region")()
    settings = plugins.settings_from(plugin.Settings, {"region": "image"})
    result = session.run(plugin, settings)
    session.apply(plugin, result)
    locs = session.locs
    x = np.asarray(locs["x_nm"])
    mark = np.asarray(locs["in_mask"])
    truth = (x >= 1000) & (x < 2000)
    assert np.mean((mark == 1) == truth) > 0.99
    # the share inside: a tenth of a 5 µm wide field of 1 µm stripe... over the image's 4 µm
    assert abs(result.data["inside"] / result.data["total"] - truth.mean()) < 0.01
    # the merge rule is the mean: a blink carries the share of it inside
    from smappy.mathparse import recipes
    assert any(r["field"] == "in_mask" and r.get("grouped") == "mean" for r in recipes(locs))
    # a typed level, and the form's state
    state = plugin.describe(session.context(), settings)
    assert state.shown["image"] and not state.active["image.level"]
    assert ("widefield", "widefield") in state.choices["image.image"]


def test_mark_region_refuses_to_write_over_a_measured_attribute():
    session = Session(_table())
    session.add_image(_stripe_image())
    plugin = plugins.get("Analysis/Process/Mark region")()
    settings = plugins.settings_from(plugin.Settings, {"region": "image", "attribute": "photons"})
    with pytest.raises(ValueError, match="attribute of the table"):
        session.run(plugin, settings)


def test_remove_localizations_takes_the_image_as_its_region_too():
    session = Session(_table())
    session.add_image(_stripe_image())
    plugin = plugins.get("Analysis/Process/Remove Localizations")()
    settings = plugins.settings_from(plugin.Settings, {"region": "image", "which": "outside"})
    result = session.run(plugin, settings)
    x = np.asarray(result.locs["x_nm"])
    assert np.mean((x >= 1000) & (x < 2000)) > 0.99
