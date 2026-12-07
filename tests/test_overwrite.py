"""Asking before a run writes over a file that is there (`smappy.overwrite`)."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from smappy import overwrite
from smappy.locs import Localizations
from smappy.plugins import Plugin, Result, param
from smappy.session import Session


def table(n=50):
    rng = np.random.default_rng(0)
    return Localizations({"x_nm": rng.uniform(0, 1000, n), "y_nm": rng.uniform(0, 1000, n),
                          "frame": np.arange(n), "photons": np.full(n, 500.0)})


@dataclass
class OutSettings:
    path: str = param("", label="file", kind="save_file", help="where")


@dataclass
class WriterSettings:
    out: OutSettings = field(default_factory=OutSettings)
    note: str = param("x", help="not a file")


class Writer(Plugin):
    """Writes one line to the file its nested *file* field names."""
    changes_locs = False
    path = "Test/Writer"
    name = "Writer"
    Settings = WriterSettings

    def run(self, ctx, settings):
        Path(settings.out.path).write_text("new")
        return Result(text="written")


def test_the_free_name_counts_on_and_keeps_double_endings(tmp_path):
    (tmp_path / "pic.png").write_text("")
    assert overwrite.free_name(tmp_path / "pic.png") == tmp_path / "pic_2.png"
    (tmp_path / "pic_2.png").write_text("")
    assert overwrite.free_name(tmp_path / "pic.png") == tmp_path / "pic_3.png"
    assert overwrite.free_name(tmp_path / "pic_2.png") == tmp_path / "pic_3.png"
    assert overwrite.free_name(tmp_path / "run.ome.tif").name == "run_2.ome.tif"
    assert overwrite.free_name(tmp_path / "a_locs.hdf5").name == "a_locs_2.hdf5"
    # two files of one run never take the same new name
    assert overwrite.free_name(tmp_path / "pic.png", [tmp_path / "pic_3.png"]).name == "pic_4.png"


def test_a_run_over_a_file_there_is_asked_and_keeping_it_writes_under_a_free_name(tmp_path):
    there = tmp_path / "result.txt"
    there.write_text("theirs")
    session = Session(table())
    settings = WriterSettings(out=OutSettings(path=str(there)))
    question = overwrite.question(Writer(), None, settings, session)
    assert question is not None and question.run_label == "Overwrite"
    assert "result.txt" in question.text
    keep = question.choices[0]
    assert keep.settings.out.path == str(tmp_path / "result_2.txt")
    assert settings.out.path == str(there)                     # the form's own untouched
    # nothing to ask where the file is new, or the session wrote it itself
    assert overwrite.question(Writer(), None, WriterSettings(out=OutSettings(
        path=str(tmp_path / "new.txt"))), session) is None
    overwrite.remember_run(Writer(), None, settings, session)
    assert overwrite.question(Writer(), None, settings, session) is None
    # nobody to ask: kept, and the new name reported
    kept, moved = overwrite.kept(Writer(), None, settings, Session(table()))
    assert kept.out.path.endswith("result_2.txt") and moved == [(there, tmp_path / "result_2.txt")]


def test_a_fit_asks_about_its_own_locs_file_beside_the_movie(tmp_path):
    from smappy import plugins
    movie = tmp_path / "cells.tif"
    movie.write_bytes(b"")
    fit = plugins.get("Localize/Gaussian 2D")()
    settings = fit.Settings()
    settings.source.path = str(movie)
    assert fit.writes(None, settings) == [("output.path", tmp_path / "cells_locs.hdf5")]
    (tmp_path / "cells_locs.hdf5").write_bytes(b"")
    question = overwrite.question(fit, None, settings, Session(table()))
    assert question.choices[0].settings.output.path.endswith("cells_locs_2.hdf5")
    settings.output.save = False
    assert fit.writes(None, settings) == []


def test_the_panel_asks_at_run_and_keep_runs_with_the_new_name(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from smappy.gui.plugin_panel import PluginPanel

    app = QApplication.instance() or QApplication([])
    there = tmp_path / "result.txt"
    there.write_text("theirs")
    panel = PluginPanel(Writer, Session(table()))
    panel.form.set(WriterSettings(out=OutSettings(path=str(there))))
    asked = []

    def keep(self, title, question):
        asked.append(question)
        return question.choices[0]
    monkeypatch.setattr(PluginPanel, "ask_choice", keep)
    panel.run()
    for _ in range(200):
        app.processEvents()
        if not panel.busy and (tmp_path / "result_2.txt").exists():
            break
    assert asked and there.read_text() == "theirs"
    assert (tmp_path / "result_2.txt").read_text() == "new"
    assert panel.form.value().out.path.endswith("result_2.txt")  # the form shows what ran

    # cancel: nothing runs
    (tmp_path / "result_3.txt").write_text("theirs too")
    panel.form.set(WriterSettings(out=OutSettings(path=str(tmp_path / "result_3.txt"))))
    monkeypatch.setattr(PluginPanel, "ask_choice", lambda self, title, q: None)
    panel.run()
    app.processEvents()
    assert (tmp_path / "result_3.txt").read_text() == "theirs too"
