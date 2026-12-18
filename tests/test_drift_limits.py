"""A drift larger than its estimate can find: said, and offered again wider.

COMET's curve is held within twice the max drift and RCC looks for each
peak within it; a drift beyond either comes back too small, without an
error.  These check that it is said, on which axis, and that the offer to
run again widens what ran out -- and that a drift within reach is neither
missed nor warned about.
"""
from dataclasses import replace

import numpy as np
import pytest

from smappy import drift as dm
from smappy import rcc
from smappy.locs import Localizations
from smappy.plugins import Context


def wandering(axis: int, range_nm: float, n_frames: int = 6000, n_sites: int = 1500,
              per: int = 20, seed: int = 1):
    """Sites at random in 10 um x 10 um x 600 nm, each blinking at random
    frames, the sample drifting along ``axis`` by ``range_nm`` in a straight
    line over the movie: the table and the drift per frame."""
    rng = np.random.default_rng(seed)
    site = np.column_stack([rng.uniform(0, 10000, n_sites), rng.uniform(0, 10000, n_sites),
                            rng.uniform(-300, 300, n_sites)])
    which = np.repeat(np.arange(n_sites), per)
    frame = np.sort(rng.integers(0, n_frames, which.size))
    rng.shuffle(which)
    drift = np.zeros((n_frames, 3))
    drift[:, axis] = range_nm * np.arange(n_frames) / n_frames
    xyz = site[which] + drift[frame] + rng.normal(0, 1, (which.size, 3)) * [8, 8, 6]
    table = Localizations({"x_nm": xyz[:, 0], "y_nm": xyz[:, 1], "z_nm": xyz[:, 2],
                           "frame": frame, "xy_err_nm": np.full(which.size, 8.0),
                           "z_err_nm": np.full(which.size, 6.0)}, {"units": "nm"})
    return table, drift


def comet(**changes):
    return dm.DriftSettings(**{"max_drift_nm": 100.0, "split_half": False, "group": False,
                               "spline_knot_frames": 600, **changes})


def error(found, truth, axis):
    d = found.drift[:len(truth)] - found.drift[0]
    return float(np.sqrt(np.mean((d[:, axis] - truth[:, axis]) ** 2)))


def test_comet_says_which_axis_ran_into_twice_its_max_drift():
    table, _ = wandering(0, 500.0)
    found = dm.estimate_drift(table, comet())
    assert found.limited == {"x": 200.0}
    said = dm.limit_warning(found)
    assert "x at 200 nm" in said and "max drift" in said and "axial" not in said


def test_a_drift_of_twice_the_max_drift_is_followed_and_not_warned_about():
    """Pairs within the max drift chain one time to the next: a smooth drift
    beyond it is still found, as long as the curve's box holds it."""
    table, truth = wandering(0, 200.0)
    found = dm.estimate_drift(table, comet())
    assert found.limited == {}
    assert dm.limit_warning(found) == ""
    assert error(found, truth, 0) < 10.0


def test_z_has_a_limit_of_its_own_which_widens_without_widening_x_and_y():
    table, truth = wandering(2, 500.0)
    held = dm.estimate_drift(table, comet())
    assert held.limited == {"z": 200.0}
    assert "max axial drift" in dm.limit_warning(held)
    assert error(held, truth, 2) > 40.0

    free = dm.estimate_drift(table, comet(axial_max_drift_nm=300.0))
    assert free.limited == {}
    assert error(free, truth, 2) < 30.0


def test_the_time_window_fit_says_it_as_well():
    table, _ = wandering(2, 500.0)
    found = dm.estimate_drift(table, comet(spline=False, segmentation_var=600))
    assert found.limited == {"z": 200.0}


def test_running_again_doubles_only_what_ran_out_and_auto_stands_for_max_drift():
    settings = dm.DriftSettings(max_drift_nm=300.0)
    wider, changes = dm.widened(settings, {"z": 600.0})
    assert changes == {"axial_max_drift_nm": 600.0}
    assert wider.max_drift_nm == 300.0
    wider, changes = dm.widened(settings, {"x": 600.0, "y": 600.0})
    assert changes == {"max_drift_nm": 600.0}
    # RCC's first pass widens its own range, on auto RCC's default
    wider, changes = dm.widened(settings, {"RCC xy": 500.0})
    assert changes == {"rcc_prepass_max_drift_nm": 2 * rcc.RCCSettings().max_drift_nm}


def test_rcc_says_its_peaks_ran_out_of_the_search_only_where_the_curve_is_wrong():
    """A drift of 1.3x the search is carried by the nearer pairs and found;
    one of 5x is outvoted by the pairs whose peaks sit at the edge."""
    settings = rcc.RCCSettings(max_drift_nm=100.0, axial_max_drift_nm=100.0,
                               split_half=False, group=False)
    near, truth = wandering(0, 130.0)
    found = rcc.estimate_drift_rcc(near, settings)
    assert found.limited == {}
    assert error(found, truth, 0) < 5.0
    far, _ = wandering(0, 500.0)
    assert rcc.estimate_drift_rcc(far, settings).limited == {"xy": 100.0}
    deep, _ = wandering(2, 500.0)
    assert rcc.estimate_drift_rcc(deep, settings).limited == {"z": 100.0}


def test_the_comet_plugin_warns_and_offers_to_run_again_with_twice_the_max_drift():
    from smappy.plugins.drift_comet import CometDrift

    table, _ = wandering(0, 500.0)
    plugin = CometDrift()
    settings = replace(plugin.Settings(), **vars(comet()))
    ctx = Context(locs=table)
    result = plugin.run(ctx, settings)
    assert any("max drift" in w for w in ctx.warnings)
    again = result.again
    assert again is not None and again.plugin == ""
    assert again.changes == {"max_drift_nm": 200.0}
    assert again.choices[0].settings.max_drift_nm == 200.0
    assert "undone first" in again.text

    near, _ = wandering(0, 150.0)
    assert plugin.run(Context(locs=near), settings).again is None


def test_after_the_fit_offers_comet_on_the_fitted_table_with_its_own_settings():
    from smappy.plugins.after_fit import AfterFitSettings, finish_localizations
    from smappy.plugins.drift_comet import CometLayerSettings

    table, _ = wandering(0, 500.0)
    warned = []
    finished = finish_localizations(
        table, replace(AfterFitSettings(), drift="comet", comet=comet(), fourpi_z=False,
                       assign_colors=False), warn=warned.append)
    again = finished.again
    assert again is not None and again.plugin == "Analysis/Drift/COMET"
    assert isinstance(again.choices[0].settings, CometLayerSettings)
    assert again.changes == {"max_drift_nm": 200.0}
    assert "as it is now" in again.text
    assert any(w.startswith("COMET") and "max drift" in w for w in warned)


def test_the_panel_undoes_the_run_and_runs_again_with_only_the_widened_field(monkeypatch):
    pytest.importorskip("PySide6")
    from dataclasses import dataclass

    from PySide6.QtWidgets import QApplication

    from smappy.gui.plugin_panel import PluginPanel
    from smappy.params import param
    from smappy.plugins import Plugin, PreflightChoice, Result, RunAgain
    from smappy.session import Session

    app = QApplication.instance() or QApplication([])

    @dataclass
    class WanderSettings:
        max_drift_nm: float = param(100.0, label="max drift")
        other: float = param(1.0, label="other")

    seen = []

    class Wander(Plugin):
        changes_locs = True
        path = "Test/Wander"
        name = "Wander"
        grouping = "ungrouped"
        Settings = WanderSettings

        def run(self, ctx, settings):
            seen.append((len(ctx.locs), settings))
            again = None
            if settings.max_drift_nm < 200:
                wider = replace(settings, max_drift_nm=200.0, other=99.0)
                again = RunAgain(text="ran out", plugin="",
                                 choices=[PreflightChoice("Run again", settings=wider)],
                                 changes={"max_drift_nm": 200.0})
            return Result(locs=ctx.locs[1:], settings=settings, again=again)

    table, _ = wandering(0, 10.0, n_sites=50, per=2)
    session = Session(table)
    panel = PluginPanel(Wander, session)
    asked = []

    def choose(self, title, question):
        asked.append(question.text)
        return question.choices[0] if question.choices else None

    monkeypatch.setattr(PluginPanel, "ask_choice", choose)

    def finish():
        for _ in range(2):
            while panel._thread is not None and panel._thread.isRunning():
                app.processEvents()
            app.processEvents()

    panel.run()
    finish()
    assert asked == ["ran out"]
    assert len(seen) == 2
    # the second ran on the table the first one started from, not on its output
    assert seen[1][0] == seen[0][0] == len(table)
    assert seen[1][1].max_drift_nm == 200.0
    assert seen[1][1].other == 1.0              # the form's, not the offer's
    assert len(session.locs) == len(table) - 1
    assert session.undo_entries()[0].label == "Wander"
