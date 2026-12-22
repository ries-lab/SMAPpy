"""Chains in the GUI: built in their own panel, kept in the workspace until
saved, saved into the tree; the layers editor; the batch window's job and its
reading of the runner's lines."""
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from smappy import batch, chain, plugins
from smappy.chain import ChainSpec, Step
from smappy.session import Session
from smappy.workspace import Instance, Tab, Workspace

from test_batch_foundations import blinks


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def new_chain_tab(app, session):
    from smappy.gui.plugin_tab import PluginTab
    tab = PluginTab(Tab(name="A"), session)
    tab.add_chain()
    instance = tab.tab.instances[0]
    return tab, instance, tab.slots[instance.id].panel


def test_a_new_chain_is_built_in_its_own_panel_and_kept_inline(app):
    from smappy.gui.chain_panel import ChainPanel
    tab, instance, panel = new_chain_tab(app, Session(blinks()))
    assert isinstance(panel, ChainPanel) and panel.edit.isChecked()
    spec = panel.current_spec()
    spec.steps += [Step(plugin="Analysis/Process/Layers"),
                   Step(plugin="Analysis/Measure/Localization Statistics",
                        values={"bins": 33})]
    assert panel._apply(spec)
    assert [s["plugin"] for s in instance.chain["steps"]] == \
        ["Analysis/Process/Layers", "Analysis/Measure/Localization Statistics"]
    assert panel.form.value().localization_statistics.bins == 33
    # moving keeps what the form holds
    panel.form.set_values({"localization_statistics.bins": 44})
    panel.select((1,))
    panel.move_step(-1)
    assert instance.chain["steps"][0]["values"]["bins"] == 44
    # the workspace keeps the chain being built, and reads it back
    tab.save_values()
    back = Workspace.from_dict(Workspace(tabs=[tab.tab]).to_dict())
    assert back.tabs[0].instances[0].chain["steps"][0]["plugin"] == \
        "Analysis/Measure/Localization Statistics"
    assert back.prune(list(plugins.refs())) == []      # not pruned for being unsaved


def test_a_saved_chain_becomes_its_file_in_the_tree(app, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    tab, instance, panel = new_chain_tab(app, Session(blinks()))
    spec = panel.current_spec()
    spec.steps.append(Step(plugin="Analysis/Measure/Localization Statistics"))
    panel._apply(spec)
    target = plugins.chains_dir() / "gui_saved.chain.yaml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    try:
        assert panel.save_chain() == target
        assert instance.plugin == "Analysis/Chains/Gui Saved" and instance.chain is None
        assert chain.read(target).steps[0].plugin == \
            "Analysis/Measure/Localization Statistics"
        assert tab.sections[0].title == "Gui Saved"
    finally:
        target.unlink(missing_ok=True)
        plugins.discover(force=True)


def test_the_layers_editor_reads_back_what_it_was_given_and_the_session(app):
    from smappy.gui.params import LayersField
    from smappy.plugins.chain_layers import ChainLayers
    spec = ChainLayers.specs()["layers"]
    field = LayersField(spec)
    given = [{"grouped": True, "start": "empty",
              "bounds": [{"field": "photons", "lo": 0.01, "quantile": True}]},
             {"grouped": False, "start": "defaults",
              "bounds": [{"field": "xy_err_nm", "hi": 20.0, "required": True}]}]
    field.set(given)
    assert field.value() == given
    session = Session(blinks())
    session.layers[0].set_bound("photons", 100.0, None)
    field.session = session
    field.take_from_session()
    taken = field.value()
    assert taken[0]["grouped"] is True and taken[0]["start"] == "empty"
    assert {"field": "photons", "lo": 100.0} in taken[0]["bounds"]


def test_the_batch_window_writes_the_job_it_shows(app, tmp_path):
    from smappy.gui.batch_window import BatchWindow
    from smappy.batch import Input
    window = BatchWindow()
    window.set_chain(ChainSpec(steps=[Step(plugin="Analysis/Measure/Localization Statistics",
                                           label="stats")]))
    window.add_input(Input(folder=str(tmp_path), filter="*640* & !*bead*"))
    window.add_input(Input(file=str(tmp_path / "a.h5"), overrides={"stats.bins": 12}))
    window.figures.setCurrentIndex(window.figures.findData("svg"))
    job = window.job()
    assert [i.to_dict() for i in job.inputs] == [
        {"folder": str(tmp_path), "filter": "*640* & !*bead*"},
        {"file": str(tmp_path / "a.h5"), "overrides": {"stats.bins": 12}}]
    assert job.output.figures == "svg" and job.chain.steps[0].label == "stats"
    window.job_path = tmp_path / "j.batch.yaml"
    window.save_job(ask=False)
    again = BatchWindow()
    again.load_job(tmp_path / "j.batch.yaml")
    assert again.job().to_dict()["inputs"] == job.to_dict()["inputs"]


def test_the_batch_windows_paste_adds_the_copied_plugins_as_steps_with_their_settings(app):
    from smappy import handoff
    from smappy.gui.batch_window import BatchWindow
    window = BatchWindow()
    text = handoff.settings_text(handoff.plugin_settings(
        [("Analysis/Drift/RCC", {"n_timepoints": 7}, "")]))
    assert window.paste_settings(text) == "added: RCC"           # no chain yet: one started
    window.paste_settings(text)
    steps = window.current_chain().steps
    assert [s.plugin for s in steps] == ["Analysis/Drift/RCC"] * 2
    assert steps[0].values["n_timepoints"] == 7 and steps[1].values["n_timepoints"] == 7
    with pytest.raises(ValueError, match="no plugin's settings"):
        window.paste_settings("not settings")
    window.close()


def test_the_batch_window_follows_the_runners_lines(app, tmp_path):
    from smappy.gui.batch_window import BatchWindow
    from smappy.batch import Input
    window = BatchWindow()
    (tmp_path / "d").mkdir()
    window.add_input(Input(folder=str(tmp_path / "d")))
    window.add_input(Input(file=str(tmp_path / "x.h5")))
    for line in ["SMAPPY_JOBS\t3",
                 f"SMAPPY_START\t1/3\t{tmp_path / 'd' / 'a.h5'}",
                 "SMAPPY_PROGRESS\t1/3\tloading",
                 f"SMAPPY_DONE\t1/3\t{tmp_path / 'out' / 'a'}",
                 f"SMAPPY_START\t2/3\t{tmp_path / 'd' / 'b.h5'}",
                 "SMAPPY_FAILED\t2/3\tOSError: broken",
                 f"SMAPPY_START\t3/3\t{tmp_path / 'x.h5'}",
                 f"SMAPPY_DONE\t3/3\t{tmp_path / 'out' / 'x'}",
                 f"SMAPPY_REPORT\t{tmp_path / 'out' / 'batch_report.json'}"]:
        window.handle_line(line)
    assert window.tree.topLevelItem(0).text(2) == "1 done, 1 failed"
    assert window.tree.topLevelItem(1).text(2) == "done"
    assert window.progress.value() == 3
    assert window.report_path.name == "batch_report.json"


def test_a_second_run_counts_its_files_afresh(app, tmp_path, monkeypatch):
    from smappy.gui.batch_window import BatchWindow
    from smappy.batch import Input
    window = BatchWindow()
    (tmp_path / "d").mkdir()
    window.add_input(Input(folder=str(tmp_path / "d")))
    lines = [f"SMAPPY_START\t1/1\t{tmp_path / 'd' / 'a.h5'}",
             f"SMAPPY_DONE\t1/1\t{tmp_path / 'out' / 'a'}"]
    for line in lines:
        window.handle_line(line)
    assert window.tree.topLevelItem(0).text(2) == "1 done"
    # the second run, all of it but the subprocess
    import smappy.gui.batch_window as module

    class Process:
        MergedChannels = None

        def __init__(self, *a):
            self.readyReadStandardOutput = self.finished = self

        def connect(self, *a):
            pass

        def setProcessChannelMode(self, *a):
            pass

        def setProcessEnvironment(self, *a):
            pass

        def start(self, *a):
            pass

    monkeypatch.setattr(module, "QProcess", Process)
    monkeypatch.setattr(window, "validate", lambda need_files=True: True)
    monkeypatch.setattr(window, "save_job", lambda ask=True: tmp_path / "j.batch.yaml")
    window.run()
    for line in (lines[0], f"SMAPPY_SKIP\t1/1\t{tmp_path / 'd' / 'a.h5'}\tdone before"):
        window.handle_line(line)
    assert window.tree.topLevelItem(0).text(2) == "1 skipped"



def test_a_watch_is_started_by_the_toggle_and_asked_to_stop_before_it_is_ended(
        app, tmp_path, monkeypatch):
    from smappy.gui.batch_window import BatchWindow
    from smappy.batch import Input
    import smappy.gui.batch_window as module
    window = BatchWindow()
    (tmp_path / "d").mkdir()
    window.add_input(Input(folder=str(tmp_path / "d")))
    window.trends.setText("stats.*, n_localizations")
    assert window.job().output.trends == ["stats.*", "n_localizations"]
    started, written, ended = [], [], []

    class Process:
        MergedChannels = None

        def __init__(self, *a):
            self.readyReadStandardOutput = self.finished = self

        def connect(self, *a):
            pass

        def setProcessChannelMode(self, *a):
            pass

        def setProcessEnvironment(self, *a):
            pass

        def start(self, program, args):
            started.extend(args)

        def write(self, data):
            written.append(data)

    monkeypatch.setattr(module, "QProcess", Process)
    monkeypatch.setattr(module, "stop_process", lambda p: ended.append(p))
    monkeypatch.setattr(window, "validate", lambda need_files=True: not need_files)
    monkeypatch.setattr(window, "save_job", lambda ask=True: tmp_path / "j.batch.yaml")
    window.watch.setChecked(True)
    window.run()
    assert started[:3] == ["-m", "smappy.cli.batch", "watch"]
    for line in (f"SMAPPY_WATCHING\t{tmp_path / 'd'}",
                 f"SMAPPY_START\t1\t{tmp_path / 'd' / 'a.h5'}",
                 f"SMAPPY_DONE\t1\t{tmp_path / 'out' / 'a'}"):
        window.handle_line(line)
    assert window.tree.topLevelItem(0).text(2) == "1 done"
    window.stop()
    assert written == [b"stop\n"] and not ended      # asked, after the file in hand
    window.stop()
    assert len(ended) == 1                           # the second Stop ends it


def test_a_block_is_built_in_the_panel_with_its_steps_under_it(app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    from smappy.chain import Block
    from smappy.locs import Localizations
    import numpy as np
    rng = np.random.default_rng(0)
    n = 300
    locs = Localizations({"x_nm": rng.normal(0, 30, n) + np.repeat([0, 5000, 9000], 100),
                          "y_nm": rng.normal(0, 30, n), "frame": np.arange(n),
                          "photons": rng.gamma(4, 400, n), "xy_err_nm": rng.uniform(5, 15, n),
                          "cluster_id": np.repeat([1, 2, 3], 100)}, {})
    session = Session(locs)
    session.show_grouped(0, False)
    tab, instance, panel = new_chain_tab(app, session)
    assert "cluster_id" in panel._id_columns() and "frame" not in panel._id_columns()
    monkeypatch.setattr(QInputDialog, "getItem",
                        staticmethod(lambda *a, **k: ("each cluster_id", True)))
    panel.add_block()
    spec = panel.current_spec()
    assert isinstance(spec.steps[0], Block) and spec.steps[0].regions == "cluster_id"
    # with the block selected, a new step goes into it
    panel.select((0,))
    from smappy.gui import chooser
    monkeypatch.setattr(chooser, "choose_plugin",
                        lambda *a, **k: "Analysis/Measure/Localization Statistics")
    panel.add_step()
    spec = panel.current_spec()
    assert spec.steps[0].steps[0].plugin == "Analysis/Measure/Localization Statistics"
    # the block's section, and its step's inside it
    assert [path for path, *_ in panel.step_sections()] == [(0,), (0, 0)]
    # with the defaults it has on the view
    assert panel.form.value().for_each_cluster_id.localization_statistics.precision_fit \
        == "histogram"
    # check times it and says what it found
    panel.select((0,))
    assert panel.check_button.isEnabled()
    panel.check_block()
    assert "over 3 regions" in panel.checked.text()
    # and the chain's file says it as a block
    assert instance.chain["steps"][0]["regions"] == "cluster_id"


def test_the_batch_windows_folders_show_what_the_chain_reads_and_follow_a_change_of_chain(
        app, tmp_path):
    """A folder unfolds into the data sets of the chain's kind; another chain,
    another kind, and the same folder shows the others.  A file of the other
    kind stays, said to be skipped; the filter and unticking narrow a folder."""
    import numpy as np
    import tifffile
    from PySide6.QtCore import Qt
    from smappy.gui.batch_window import BatchWindow
    from smappy.io.formats import save
    from smappy.simulate import simulate
    for name in ("a_MMStack.ome.tif", "a_MMStack_1.ome.tif", "b_640.tif"):
        tifffile.imwrite(tmp_path / name, np.zeros((2, 4, 4), np.uint16),
                         photometric="minisblack")
    save(simulate(n_frames=50, seed=1), tmp_path / "b_640_locs.h5")
    window = BatchWindow()
    window.add_paths([str(tmp_path), str(tmp_path / "b_640.tif")])
    folder, stack = window.tree.topLevelItem(0), window.tree.topLevelItem(1)

    def children():
        return [folder.child(i).text(0) for i in range(folder.childCount())]
    assert "localization files" in window.kind_line.text()
    assert children() == ["b_640_locs.h5"] and stack.text(2) == "skipped"
    window.set_chain(ChainSpec(steps=[Step(plugin="Localize/Gaussian 2D", label="fit")]))
    assert "raw camera images" in window.kind_line.text()
    assert children() == ["a_MMStack.ome.tif", "b_640.tif"]      # the series once
    assert folder.text(2) == "2 data sets" and stack.text(2) == ""
    folder.setText(1, "*640*")
    assert children() == ["b_640.tif"]
    folder.setText(1, "(*640*")
    assert folder.text(2) == "filter error" and "not closed" in folder.toolTip(2)
    folder.setText(1, "")
    folder.child(0).setCheckState(0, Qt.Unchecked)
    assert folder.text(2) == "1 data set"
    assert window.inputs()[0].exclude == ["a_MMStack.ome.tif"]


def test_the_batch_window_greys_the_snapshots_and_keeps_min_frames_in_the_job(app, tmp_path):
    import numpy as np
    import tifffile
    from smappy.gui.batch_window import BatchWindow
    for name, n in (("movie.tif", 5), ("snap.tif", 1)):
        tifffile.imwrite(tmp_path / name, np.zeros((n, 4, 4), np.uint16),
                         photometric="minisblack")
    window = BatchWindow()
    window.set_chain(ChainSpec(steps=[Step(plugin="Localize/Gaussian 2D", label="fit")]))
    window.add_paths([str(tmp_path)])
    folder = window.tree.topLevelItem(0)
    lines = lambda: [(folder.child(i).text(0), folder.child(i).text(2))
                     for i in range(folder.childCount())]
    assert lines() == [("movie.tif", ""), ("snap.tif", "skipped")]
    assert folder.text(2) == "1 data set, 1 too short"
    window.min_frames.setValue(6)
    assert folder.text(2) == "0 data sets, 2 too short"
    window.min_frames.setValue(3)
    job = tmp_path / "job.batch.yaml"
    batch.write_job(window.job(), job)
    again = BatchWindow()
    again.load_job(job)
    assert again.min_frames.value() == 3 and again.inputs()[0].min_frames == 3


def test_a_chain_with_an_interface_shows_what_it_asks_and_folds_its_steps(app):
    """*interface...* ticks a step's setting: it is shown at the top under its label, the steps
    fold away into the folded *steps* section, and an edit there is the step's own value, saved."""
    from smappy.gui.chain_interface import InterfaceDialog
    tab, instance, panel = new_chain_tab(app, Session(blinks()))
    spec = panel.current_spec()
    spec.steps.append(Step(plugin="Analysis/Measure/Localization Statistics"))
    panel._apply(spec)
    dialog = InterfaceDialog(panel.cls, {})
    assert "localization_statistics.bins" in dialog.items
    dialog.choose("localization_statistics.bins", label="histogram bins")
    assert panel.edit_interface(dialog)
    assert instance.chain["interface"] == {"localization_statistics.bins": "histogram bins"}
    panel.panel.refresh_derived()
    form = panel.form
    assert list(form.key_fields) == ["localization_statistics.bins"]
    # rebuilt with the interface: *steps* folded, the steps inside it
    form = panel.form
    assert panel.steps_section is not None and not panel.steps_section.button.isChecked()
    assert not form.sections["localization_statistics"].isVisibleTo(panel)
    form.key_fields["localization_statistics.bins"].set(21)
    form._key_edited("localization_statistics.bins", form.key_fields["localization_statistics.bins"])
    assert panel.current_spec().steps[0].values["bins"] == 21
    # unfolded, the steps are there with their ticks, everything in them kept
    panel.steps_section.set_expanded(True)
    section = form.sections["localization_statistics"]
    assert section.isVisibleTo(panel) and section.tick.isChecked()
    assert section.parent() is not form    # inside *steps*, not beside it
    # and *steps* stays open across a rebuild
    panel._apply(panel.current_spec())
    assert panel.steps_section.button.isChecked()


def test_a_chain_without_an_interface_opens_with_its_steps_unfolded(app):
    _tab, _instance, panel = new_chain_tab(app, Session(blinks()))
    spec = panel.current_spec()
    spec.steps.append(Step(plugin="Analysis/Measure/Localization Statistics"))
    panel._apply(spec)
    assert panel.steps_section.button.isChecked()
    assert panel.form.sections["localization_statistics"].isVisibleTo(panel)


def test_switching_a_step_off_leaves_every_section_open_or_folded_as_it_was(app):
    # the rebuild for the tick opened the step it was in, folded or not (2026-11)
    _tab, instance, panel = new_chain_tab(app, Session(blinks()))
    spec = panel.current_spec()
    spec.steps += [Step(plugin="Analysis/Process/Layers"),
                   Step(plugin="Analysis/Measure/Localization Statistics")]
    assert panel._apply(spec)
    sections = {p: s for p, _, _, s in panel.step_sections()}
    sections[(0,)].set_expanded(True)
    sections[(1,)].set_expanded(False)
    sections[(1,)].tick.setChecked(False)
    assert instance.chain["steps"][1].get("enabled") is False
    opened = {p: s.button.isChecked() for p, _, _, s in panel.step_sections()}
    assert opened == {(0,): True, (1,): False}


def test_adding_a_per_region_step_opens_the_chooser_on_the_analysis_branch(app, monkeypatch):
    from smappy.gui import chooser
    from smappy.gui.chooser import PluginTree
    tree = PluginTree(opened="Analysis")
    tops = {tree.topLevelItem(i).text(0): tree.topLevelItem(i)
            for i in range(tree.topLevelItemCount())}
    analysis = tops.pop("Analysis")
    assert analysis.isExpanded()                     # its groups shown, folded
    assert not any(analysis.child(i).isExpanded() for i in range(analysis.childCount()))
    assert not any(item.isExpanded() for item in tops.values())
    tree.filter("statistics")
    tree.filter("")                                  # emptied: as it opened
    assert analysis.isExpanded()
    assert not any(PluginTree().topLevelItem(i).isExpanded()
                   for i in range(PluginTree().topLevelItemCount()))
    # the per-region steps' *add* asks for it; a chain's own does not
    from smappy.gui.roi_tab import ROIHeader
    asked = []
    monkeypatch.setattr(chooser, "choose_plugin",
                        lambda *a, **k: asked.append(k.get("opened")) or None)
    ROIHeader(Session(blinks())).steps.panel.add_step()
    _tab, _instance, panel = new_chain_tab(app, Session(blinks()))
    panel.add_step()
    assert asked == ["Analysis", ""]
