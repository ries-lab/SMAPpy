"""How much of the computer SMAPpy may use: the profiles, the switch, and that
each limit reaches where the work is done (`smappy.resources`)."""
import sys

import numpy as np
import pytest

from smappy import resources
from smappy.resources import Profile


@pytest.fixture
def app():
    from smappy.gui import make_app
    return make_app()


@pytest.fixture
def restored():
    """Every core and normal priority again after the test, the switch off."""
    before = resources._stored()
    yield
    resources._store(before)
    resources.apply(resources.DEFAULTS[resources.FULL])


def test_a_profile_caps_the_threads_of_every_extension_and_all_lifts_it(restored):
    import importlib
    if resources.cores() < 3:
        pytest.skip("needs three cores to leave two free")
    resources.apply(Profile(free_cores=2))
    for name in resources.EXTENSIONS:
        assert importlib.import_module(f"smappy.{name}").default_threads() == resources.cores() - 2
    resources.apply(Profile())
    for name in resources.EXTENSIONS:
        assert importlib.import_module(f"smappy.{name}").default_threads() == 0


def test_a_profile_never_leaves_fewer_than_one_thread():
    assert resources.threads(Profile(free_cores=10 ** 6)) == 1


def test_the_switch_is_kept_and_chooses_the_shared_profile(restored):
    resources.set_profile(resources.SHARED, Profile(free_cores=1, low_priority=False,
                                                    memory_share=0.3))
    resources.set_shared(True)
    assert resources.shared()
    assert resources.active() == Profile(free_cores=1, low_priority=False, memory_share=0.3)
    resources.set_shared(False)
    assert resources.active() == resources.profile(resources.FULL)


def test_a_fit_capped_to_one_thread_finds_the_same_localizations(restored):
    """The cap changes how the work is split, never the numbers."""
    from smappy.psf import GaussianPSF
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:11, :11]
    rois = np.stack([200 * np.exp(-((x - 5 - dx) ** 2 + (y - 5 - dy) ** 2) / 2.6) + 10
                     for dx, dy in rng.uniform(-1, 1, (64, 2))])
    rois = rng.poisson(rois).astype(np.float32)
    model = GaussianPSF(1.2)
    every = model.fit(rois, 30).theta
    resources.apply(Profile(free_cores=10 ** 6))
    one = model.fit(rois, 30).theta
    np.testing.assert_array_equal(every, one)


def test_the_memory_limit_clips_what_smappy_counts_as_total_and_available():
    gb = 2 ** 30
    total, available = resources.limit_memory(32 * gb, 20 * gb, Profile(memory_share=0.25))
    assert total == 8 * gb
    assert available <= 8 * gb
    assert resources.limit_memory(32 * gb, 20 * gb, Profile()) == (32 * gb, 20 * gb)


def test_a_fit_reads_fewer_frames_at_once_under_a_memory_limit(monkeypatch):
    gb = 2 ** 30
    monkeypatch.setattr("smappy.undo.system_memory", lambda: (16 * gb, 8 * gb))
    chip = (2048, 2048)
    assert resources.frames_per_block(200, chip, p=Profile()) == 200
    shared = resources.frames_per_block(200, chip, p=Profile(memory_share=0.5))
    # 4 GB for blocks, 16 MB a frame, six blocks in flight
    assert shared == int(0.5 * 8 * gb // (4 * 2048 * 2048 * 6))
    assert 1 <= shared < 200
    assert resources.frames_per_block(200, (64, 64), p=Profile(memory_share=0.5)) == 200


def test_the_undo_history_is_sized_within_the_limit(restored, monkeypatch):
    from smappy import undo
    gb = 2 ** 30
    monkeypatch.setattr(undo, "system_memory", lambda: (32 * gb, 20 * gb))
    resources.apply(Profile(memory_share=0.25))
    assert undo.memory()[0] == 8 * gb
    assert undo.budget() == int(8 * gb * undo.DEFAULT_FRACTION)


@pytest.mark.skipif(sys.platform.startswith("linux"),
                    reason="Linux cannot raise the priority again without privilege")
def test_low_priority_can_be_switched_back():
    assert resources.set_priority(True) is None
    assert resources.set_priority(False) is None


def test_this_process_knows_how_much_memory_it_holds():
    held = resources.resident()
    assert held is None or 10 * 2 ** 20 < held < 2 ** 40


def test_the_switch_and_the_preferences_follow_each_other(app, restored):
    from smappy.gui.share_switch import ProfilesEditor, ShareSwitch
    bar = ShareSwitch()
    page = ProfilesEditor()
    page.switch.setChecked(True)
    assert resources.shared() and bar.isChecked()
    bar.setChecked(False)
    assert not resources.shared() and not page.switch.isChecked()
    share = page.fields[resources.SHARED][2]
    share.setValue(40)
    assert resources.profile(resources.SHARED).memory_share == pytest.approx(0.4)


def test_a_batch_follows_a_switch_flipped_in_another_window(restored):
    """Another process writes the configuration file; `follow` reads it again."""
    from smappy import config
    resources.apply(resources.profile(resources.FULL))
    data = dict(config.load(reload=True))
    data[resources._KEY] = {**dict(data.get(resources._KEY) or {}), "shared": True}
    config.config_file().write_text(__import__("yaml").safe_dump(data))
    resources.follow()
    assert resources.active() == resources.profile(resources.SHARED)


@pytest.mark.parametrize("path", ["Localize/Gaussian 2D", "Localize/Spline 3D",
                                  "Localize/DECODE", "Localize/Track fit",
                                  "Analysis/Tracking/Workflow/Kinesin tracking",
                                  "Analysis/Tracking/Workflow/Kinesin tracking (network)"])
def test_every_fitter_and_workflow_that_fits_has_the_switch_under_its_sources_more(
        app, restored, path):
    """The tick alone, in the source part's *more*, beside *frames per block*; never a setting."""
    from smappy import plugins
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.session import Session
    cls = plugins.get(path)
    panel = PluginPanel(cls, Session())
    assert len(panel.share_switches) == 1
    switch = panel.share_switches[0]
    more = next(form.more_section for part in cls.share_switch
                for form in [panel._part_form(part)])
    assert more.isAncestorOf(switch)
    switch.setChecked(True)
    assert resources.shared()
    assert "shared" not in str(panel.form.value()) and "share_switch" not in str(panel.form.value())
