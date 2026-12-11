"""A chain's interface: the few settings it asks, the steps folded away."""

from smappy import chain
from smappy.chain import ChainSpec, Step, chain_class


def stats_chain(interface=None):
    return ChainSpec(steps=[Step(plugin="Analysis/Drift/RCC"),
                            Step(plugin="Analysis/Measure/Localization Statistics")],
                     interface=dict(interface or {}))


def test_the_interface_is_written_with_the_chain_and_read_back(tmp_path):
    spec = stats_chain({"rcc.n_timepoints": "drift windows", "rcc.max_drift_nm": ""})
    path = chain.write(spec, tmp_path / "simple.chain.yaml")
    assert "interface:" in path.read_text()
    assert chain.read(path).interface == spec.interface
    # names alone take the fields' own labels
    listed = ChainSpec.from_dict({"steps": [{"plugin": "Analysis/Drift/RCC"}],
                                  "interface": ["rcc.n_timepoints"]})
    assert chain_class(listed).interface() == {"rcc.n_timepoints": "time windows"}


def test_the_form_asks_the_interface_at_the_top_and_hides_no_step():
    # the steps are folded by the chain panel's *steps* section, not hidden
    cls = chain_class(stats_chain({"rcc.n_timepoints": "drift windows"}))
    state = cls().describe(None, cls.Settings())
    assert state.keys == {"rcc.n_timepoints": "drift windows"}
    assert "rcc" not in state.shown and "localization_statistics" not in state.shown


def test_a_chain_without_an_interface_is_as_it_was():
    cls = chain_class(stats_chain())
    state = cls().describe(None, cls.Settings())
    assert not state.keys and "rcc" not in state.shown


def test_a_name_the_chain_no_longer_has_is_left_out_and_a_rename_is_followed():
    cls = chain_class(stats_chain({"rcc.n_timepoints": "", "rcc.gone": "x", "rcc": "a part",
                                   "removed_step.bins": ""}))
    assert list(cls.interface()) == ["rcc.n_timepoints"]
    before = ["rcc", "localization_statistics"]
    renamed = chain.renamed_interface({"rcc.n_timepoints": "w"}, before, ["drift", before[1]])
    assert renamed == {"drift.n_timepoints": "w"}


def test_the_choices_are_every_steps_settings_down_through_its_parts():
    cls = chain_class(stats_chain())
    choices = {key: dict(rows) for key, _, rows in chain.interface_choices(cls)}
    assert "rcc.n_timepoints" in choices["rcc"]
    assert not any(path.endswith(chain.GROUPING_FIELD) for rows in choices.values()
                   for path in rows)


def test_a_workflow_offers_its_fitters_training_window_and_takes_the_model_it_chose():
    # the tracking fitter's *Train a model...* in the network workflow, beside the key parameters (its step is
    # folded under *steps*): the window gets the fit step's settings, and the model chosen lands in that step
    import pytest
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from smappy import plugins
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.session import Session
    QApplication.instance() or QApplication([])
    cls = plugins.get("Analysis/Tracking/Workflow/Kinesin tracking (network)")
    assert ("fit.model", "Train a model...", "decode training") in cls.part_windows
    session = Session()
    asked = {}

    def opener(settings=None, set_values=None):
        asked.update(settings=settings, set_values=set_values)
    opener.sets_values = True
    session.window_openers["decode training"] = opener
    panel = PluginPanel(cls, session)
    button = panel.part_window_buttons["Train a model..."]
    assert panel.form.keys_section.content.isAncestorOf(button)
    panel.form.set_keys({})                                      # cleared keys keep it
    assert panel.form.keys_foot.isAncestorOf(button)
    button.click()
    assert hasattr(asked["settings"].tracks, "still_memory")       # the fit step's own settings
    asked["set_values"]({"model.path_2": "/models/far_red/model.safetensors"})
    assert panel.form.value().fit.model.path_2 == "/models/far_red/model.safetensors"
    panel.deleteLater()


def test_an_unrecognised_camera_puts_the_microscope_and_missing_numbers_among_the_key_parameters(tmp_path):
    # a crop saved again without Micro-Manager's metadata: the microscope, folded in the step,
    # is asked at the top -- what the OME header still says (the pixel) is not asked
    from pathlib import Path

    import numpy as np
    import tifffile
    movie = tmp_path / "cell_MMStack_Pos0.ome.tif"
    tifffile.imwrite(movie, np.zeros((4, 16, 16), np.uint16), ome=True,
                     metadata={"axes": "TYX", "PhysicalSizeX": 0.127, "PhysicalSizeY": 0.127,
                               "TimeIncrement": 2.0, "TimeIncrementUnit": "s"})
    import smappy.plugins as plugins
    spec = chain.read(Path(plugins.__file__).parent / "cme_lifetimes.chain.yaml")
    cls = chain_class(spec)
    settings = cls.Settings()
    settings.fit.source.path = str(movie)
    keys = cls().describe(None, settings).keys
    assert keys["fit.source.path"] == "movie"                   # the chain's own first
    assert keys["fit.camera.microscope"] == "microscope"
    assert "fit.camera.camera" not in keys
    assert {"fit.camera.conversion", "fit.camera.offset"} <= set(keys)
    assert "fit.camera.pixelsize_um" not in keys and "fit.camera.frame_time_ms" not in keys
    settings.fit.camera.microscope = "M5"                      # brings its camera: all known
    assert not any(k.startswith("fit.camera.") for k in cls().describe(None, settings).keys)


def test_choosing_the_microscope_among_the_key_parameters_removes_it_only_after_its_own_event(tmp_path):
    # the combo box that took the click goes with the keys it changed: deleted at once, inside its
    # own mouse event, it segfaulted (QComboBoxPrivateContainer::eventFilter, 2026-12-11)
    import pytest
    pytest.importorskip("PySide6")
    from pathlib import Path

    import numpy as np
    import shiboken6
    import tifffile
    from PySide6.QtWidgets import QApplication

    import smappy.plugins as plugins
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.session import Session
    app = QApplication.instance() or QApplication([])
    movie = tmp_path / "cell_MMStack_Pos0.ome.tif"
    tifffile.imwrite(movie, np.zeros((4, 16, 16), np.uint16), ome=True,
                     metadata={"axes": "TYX", "PhysicalSizeX": 0.127, "PhysicalSizeY": 0.127})
    cls = chain_class(chain.read(Path(plugins.__file__).parent / "cme_lifetimes.chain.yaml"))
    panel = PluginPanel(cls, Session())
    panel.form.set_values({"fit.source.path": str(movie)})
    form = panel.form
    form.set_keys(cls().describe(None, form.value()).keys)
    proxy = form.key_fields["fit.camera.microscope"]
    form.set_values({"fit.camera.microscope": "M5"})
    form.set_keys(cls().describe(None, form.value()).keys)     # what the panel does on the edit
    assert "fit.camera.microscope" not in form.key_fields
    assert shiboken6.isValid(proxy)                              # not inside its own event
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not shiboken6.isValid(proxy)
    assert form.value().fit.camera.microscope == "M5"
    panel.deleteLater()
