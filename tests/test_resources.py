"""How much of the computer SMAPpy's long work may use: the tiers, the switch,
that each limit reaches where the work is done -- and only there: the window
and the renderer are never limited (`smappy.resources`)."""
import sys
import threading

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


def in_a_thread(work):
    """``work()``'s value from a thread of its own: a lowered thread on Linux stays lowered."""
    out = {}

    def run():
        try:
            out["value"] = work()
        except BaseException as error:          # noqa: BLE001 -- raised again below
            out["error"] = error
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_a_profile_caps_the_threads_of_every_job_and_never_the_window(restored):
    import importlib
    if resources.cores() < 3:
        pytest.skip("needs three cores to leave two free")
    resources.apply(Profile(free_cores=2))
    for name in resources.EXTENSIONS:
        module = importlib.import_module(f"smappy.{name}")
        assert module.job_limits()[0] == resources.cores() - 2
        assert module.default_threads() == 0          # outside a job: every core
    assert resources.threads() == resources.cores()

    def inside():
        with resources.job():
            return resources.threads(), importlib.import_module("smappy._render").in_job()
    assert in_a_thread(inside) == (resources.cores() - 2, True)
    resources.apply(Profile())
    for name in resources.EXTENSIONS:
        assert importlib.import_module(f"smappy.{name}").job_limits()[0] == 0


def test_a_jobs_cxx_workers_and_pools_take_its_priority_and_the_window_keeps_its_own(restored):
    """The point of jobs: a fit beside an acquisition runs low, the picture does not."""
    from concurrent.futures import ThreadPoolExecutor

    from smappy import _fit3d
    resources.apply(Profile(priority=resources.LOWEST))
    outside = _fit3d.worker_priorities(2)
    window = resources.thread_priority()

    def inside():
        with resources.job():
            own = resources.thread_priority()
            workers = _fit3d.worker_priorities(2)
            with ThreadPoolExecutor(1, initializer=resources.carry()) as pool:
                pooled = pool.submit(lambda: (resources.thread_priority(),
                                              _fit3d.worker_priorities(2))).result()
        return own, workers, pooled
    own, workers, (pooled, pooled_workers) = in_a_thread(inside)
    assert len(set(workers)) == 1 and workers[0] != outside[0]
    assert own == workers[0] == pooled == pooled_workers[0]
    assert _fit3d.worker_priorities(2) == outside               # after the job: as before
    assert resources.thread_priority() == window


def test_a_job_under_normal_priority_lowers_nothing(restored):
    from smappy import _fit3d
    resources.apply(Profile())
    outside = _fit3d.worker_priorities(2)

    def inside():
        with resources.job():
            return _fit3d.worker_priorities(2)
    assert in_a_thread(inside) == outside


def test_a_profile_never_leaves_fewer_than_one_thread():
    assert resources.threads(Profile(free_cores=10 ** 6)) == 1


def test_the_switch_is_kept_and_chooses_the_limited_tier_last_chosen(restored):
    resources.set_profile(resources.HALF, Profile(free_cores=1, priority=resources.LOWER,
                                                  memory_share=0.3))
    resources.set_tier(resources.HALF)
    resources.set_shared(False)
    assert not resources.shared() and resources.tier() == resources.FULL
    resources.set_shared(True)
    assert resources.tier() == resources.HALF
    assert resources.active() == Profile(free_cores=1, priority=resources.LOWER, memory_share=0.3)
    resources.set_shared(False)
    assert resources.active() == resources.profile(resources.FULL)
    resources.set_limited_tier(resources.LITTLE)
    assert not resources.shared() and resources.limited_tier() == resources.LITTLE


def test_a_configuration_from_before_tiers_reads_as_the_acquisition_tier(restored):
    resources._store({"shared": True, "shared_profile": {"free_cores": 3, "low_priority": True,
                                                         "memory_share": 0.4}})
    assert resources.tier() == resources.ACQUISITION
    assert resources.profile() == Profile(free_cores=3, priority=resources.LOWEST,
                                          memory_share=0.4)
    resources._store({"shared": False})
    assert resources.tier() == resources.FULL and resources.limited_tier() == resources.ACQUISITION


def test_the_tiers_limit_more_from_all_of_it_to_an_acquisition():
    d = resources.DEFAULTS
    order = [resources.FULL, resources.LITTLE, resources.HALF, resources.ACQUISITION]
    shares = [d[t].memory_share for t in order]
    levels = [resources.PRIORITIES.index(d[t].priority) for t in order]
    assert shares == sorted(shares, reverse=True) and levels == sorted(levels)
    assert d[resources.FULL] == Profile()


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

    def capped():
        with resources.job():
            return model.fit(rois, 30).theta
    np.testing.assert_array_equal(every, in_a_thread(capped))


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
                    reason="Linux cannot raise a thread's priority again without privilege")
def test_a_lowered_thread_is_put_back():
    def lowered():
        before = resources.thread_priority()
        back = resources.lower_thread(resources.LOWEST)
        during = resources.thread_priority()
        assert back() is None
        return before, during, resources.thread_priority()
    before, during, after = in_a_thread(lowered)
    assert during != before and after == before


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
    page.limited.setCurrentIndex(page.limited.findData(resources.HALF))
    assert resources.tier() == resources.FULL                  # off: only remembered
    bar.setChecked(True)
    assert resources.tier() == resources.HALF


def test_the_status_bar_gauge_chooses_the_tier_from_its_menu(app, restored):
    from smappy.gui.share_switch import ShareChip
    chip = ShareChip()
    menu = chip.tier_menu()
    labels = [a.text() for a in menu.actions()]
    assert labels == [resources.TIER_LABELS[t] for t in resources.TIERS]
    menu.actions()[2].trigger()
    assert resources.tier() == resources.HALF and chip.isChecked()
    assert "half" in chip.toolTip()


def test_a_batch_follows_a_switch_flipped_in_another_window(restored):
    """Another process writes the configuration file; `follow` reads it again."""
    from smappy import config
    resources.apply(resources.profile(resources.FULL))
    data = dict(config.load(reload=True))
    data[resources._KEY] = {**dict(data.get(resources._KEY) or {}), "tier": resources.ACQUISITION}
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
