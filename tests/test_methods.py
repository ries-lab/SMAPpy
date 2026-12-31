"""The methods summary (`smappy.methods`) and the papers behind it (`smappy.citations`)."""
import dataclasses

import numpy as np
import pytest

from smappy import citations, methods, plugins
from smappy.io.formats import FileInfo
from smappy.locs import Localizations
from smappy.plugins import Cite, Plugin, Result
from smappy.session import Session

RCC, COMET, FIND = "Analysis/Drift/RCC", "Analysis/Drift/COMET", "Analysis/Regions/Find clusters"
WANG, ESTER, LEVET = "10.1364/OE.22.015982", "ester1996", "10.1038/nmeth.3579"


def table(n=50, **metadata):
    rng = np.random.default_rng(0)
    return Localizations({"x_nm": rng.uniform(0, 1000, n), "y_nm": rng.uniform(0, 1000, n),
                          "frame": np.arange(n)}, dict(metadata))


def opened(session, name="a.h5", append=False, **metadata):
    session.add_file(table(**metadata), FileInfo(name=name, path=f"/data/{name}", format="smappy", n=50),
                     append=append)
    return session


def ran(session, path, changes=True, **values):
    """The plugin at ``path`` as if it had run: its result applied, its work not done."""
    cls = plugins.get(path)
    settings = plugins.settings_from(cls.Settings, values)
    locs = Localizations(dict(session.locs.columns), dict(session.locs.metadata)) if changes else None
    session.apply(cls(), Result(locs=locs, text="done", settings=settings))


def names(origin):
    return [s.plugin for s in origin.steps]


def keys(found):
    return [p["key"] for p, _ in found.papers()]


# ------------------------------------------------------------------ papers
def test_every_paper_a_plugin_cites_has_a_reference_and_every_reference_is_cited():
    known, used = set(citations.references()), {citations.SMAPPY}
    for path, cls in plugins.available().items():
        for cite in cls.cites:
            assert cite.key in known, (path, cite.key)
            assert cite.what, (path, cite.key)
            used.add(cite.key)
            for name in cite.when:
                spec = plugins.param_specs(cls.Settings)
                for part in name.split("."):
                    assert part in spec, f"{path} cites by {name}, which it has no setting for"
                    choices, spec = spec[part].info.choices, spec[part].children or {}
                if isinstance(choices, tuple):
                    values = [c[0] if isinstance(c, tuple) else c for c in choices]
                    wanted = cite.when[name]
                    for value in wanted if isinstance(wanted, tuple) else (wanted,):
                        assert value in values, (path, name, value)
    used |= {key for key, _ in methods.MADE_BY.values()} | {
        "10.64898/2026.07.24.740199", "10.1038/s41592-023-01775-5"}     # `DecodeFit.papers`
    assert known == used


def test_every_cited_paper_is_on_the_plugins_page():
    """The page explains what the summary only names."""
    from smappy import docs
    for path, cls in plugins.available().items():
        page = docs.page_for(cls) if cls.cites else None
        for cite in cls.cites:
            if citations.doi(cite.key):
                body = page.body.replace("%28", "(").replace("%29", ")")
                assert cite.key in body, (path, cite.key)


def test_the_paper_follows_the_method_that_was_chosen():
    cls = plugins.get(FIND)
    for algorithm, wanted, other in (("dbscan", ESTER, LEVET), ("voronoi", LEVET, ESTER)):
        found = [c["key"] for c in citations.cited(cls, cls.Settings(algorithm=algorithm))]
        assert wanted in found and other not in found


def test_a_setting_the_plugin_no_longer_has_leaves_no_paper_out():
    assert Cite("x", when={"gone": True}).applies(plugins.get(RCC).Settings())


def test_the_bibtex_names_the_plugin_with_its_paper():
    session = opened(Session())
    ran(session, RCC)
    text = methods.as_bibtex(methods.summary(session))
    assert "@article{Wang2014," in text and f"doi = {{{WANG}}}" in text
    assert "note = {RCC" in text and "Schnitzbauer, Joerg and" in text
    assert text.count("@") == len(keys(methods.summary(session)))


def test_a_users_plugin_gives_its_own_reference():
    class Mine(Plugin):
        path, name, changes_locs = "User/Mine", "Mine", False
        cites = (Cite("10.1/x", "the idea", reference="Smith J. A method. J Meth 1, 2 (2020)."),)
    session = opened(Session())
    session.apply(Mine(), Result(text="1"))
    text = methods.as_text(methods.summary(session))
    assert "Smith 2020" in text
    assert "Smith J. A method. J Meth 1, 2 (2020). https://doi.org/10.1/x" in text


# ------------------------------------------------------------ what was done
def test_an_undone_correction_is_not_in_the_summary_and_a_redone_one_is():
    session = opened(Session())
    ran(session, RCC)
    ran(session, COMET)
    session.undo()
    found = methods.summary(session)
    assert names(found.files[0]) == [RCC]
    assert WANG in keys(found) and "10.64898/2026.03.27.714864" not in keys(found)
    session.redo()
    assert names(methods.summary(session).files[0]) == [RCC, COMET]
    session.undo(2)
    assert names(methods.summary(session).files[0]) == []


def test_measurements_are_listed_once_and_are_not_in_the_log():
    session = opened(Session())
    before = list(session.history)
    for _ in range(3):
        ran(session, "Analysis/Measure/Localization Precision", changes=False)
    ran(session, "Analysis/Measure/Localization Precision", changes=False, pairwise=False)
    assert session.history == before
    assert [e["runs"] for e in session.analyses] == [3, 1]
    assert "settings" not in session.analyses[0]
    assert {"10.1016/j.bpj.2022.06.036", "10.1007/s00418-014-1192-3"} <= set(
        keys(methods.summary(session)))


def test_looking_at_the_history_or_saving_is_no_analysis():
    session = opened(Session())
    ran(session, "Analysis/Process/History", changes=False)
    ran(session, "File/Export/Image", changes=False)
    assert session.analyses == []


def test_a_chains_measuring_step_is_an_analysis_and_its_correction_processing():
    session = opened(Session())
    session.log("Chain/Mine", "", changed=True, steps=[
        {"plugin": RCC, "values": {}, "version": "1", "changed": True},
        {"plugin": FIND, "values": {"algorithm": "voronoi"}, "version": "4", "changed": False}])
    found = methods.summary(session)
    assert names(found.files[0]) == [RCC]
    assert [s.plugin for s in found.analyses] == [FIND]
    assert LEVET in keys(found) and ESTER not in keys(found)


# ------------------------------------------------------------ several files
@pytest.fixture
def two():
    """File a, RCC-corrected; b added, which COMET had corrected and DBSCAN
    been run on; then both transformed."""
    other = opened(Session(), "b.h5")
    ran(other, COMET)
    ran(other, FIND, changes=False)
    session = opened(Session(), "a.h5")
    ran(session, RCC)
    carried = other.file_metadata()
    opened(session, "b.h5", append=True, history=carried["history"], analyses=carried["analyses"])
    ran(session, "Analysis/Process/Transform")
    return session


def test_a_file_added_keeps_its_own_history(two):
    a, b = methods.summary(two).files
    assert (a.name, b.name) == ("a.h5", "b.h5")
    assert names(a) == [RCC, "Analysis/Process/Transform"]
    assert names(b) == [COMET, "Analysis/Process/Transform"]
    assert [s.plugin for s in b.analyses] == [FIND] and not a.analyses
    assert ESTER in keys(methods.summary(two))


def test_the_histories_survive_saving_and_opening_and_joining_again(two, tmp_path):
    two.save(tmp_path / "both.h5", gui_state=False)
    again = Session()
    again.load(tmp_path / "both.h5")
    assert [names(f) for f in methods.summary(again).files] == [
        names(f) for f in methods.summary(two).files]
    third = opened(Session(), "c.h5")
    third.load(tmp_path / "both.h5", append=True)
    files = methods.summary(third).files
    assert [f.name for f in files] == ["c.h5", "a.h5", "b.h5"]
    assert [names(f)[:1] for f in files] == [[], [RCC], [COMET]]


def test_removing_a_file_takes_its_history_and_undo_brings_it_back(two):
    two.remove_file(0)
    assert [f.name for f in methods.summary(two).files] == ["b.h5"]
    assert WANG not in keys(methods.summary(two))
    two.undo()
    assert [f.name for f in methods.summary(two).files] == ["a.h5", "b.h5"]


def test_undoing_the_adding_of_a_file_takes_it_out(two):
    two.undo(2)
    files = methods.summary(two).files
    assert [f.name for f in files] == ["a.h5"] and names(files[0]) == [RCC]


def test_combined_files_are_each_named_with_what_was_done_to_them(two):
    two.run(plugins.get("Analysis/Process/Combine files")(),
            plugins.get("Analysis/Process/Combine files").Settings())
    ran(two, COMET)
    a, b = methods.summary(two).files
    assert names(a)[0] == RCC and names(b)[0] == COMET
    assert names(a)[-1] == names(b)[-1] == COMET


def test_the_log_shows_what_was_done_to_an_added_file(two):
    from smappy.plugins.history import as_csv, as_text
    text = as_text(two.history)
    assert "done to it before" in text and COMET in text
    assert f"add b.h5: {COMET}" in as_csv(two.history)


def test_a_long_log_keeps_the_histories_of_the_files_added(two):
    from smappy.session import MAX_HISTORY
    for k in range(MAX_HISTORY + 5):
        two.log("note", str(k))
    kept = two.file_metadata()["history"]
    assert any(e.get("history") for e in kept) and len(kept) == MAX_HISTORY + 1


# ------------------------------------------------------------------- fits
def test_a_fit_starts_the_record_again_and_brings_its_own_steps():
    session = opened(Session())
    ran(session, COMET)
    session.log("Localize/Gaussian 2D", "", changed=True, settings={}, version="1", steps=[
        {"what": RCC, "settings": {}, "changed": True}])
    origin, = methods.summary(session).files
    assert origin.fit.plugin == "Localize/Gaussian 2D" and names(origin) == [RCC]


def test_a_fitted_file_from_before_names_its_fitter_by_what_it_recorded():
    session = opened(Session(), psf_model="SplinePSF(27x27x100 grid, dz=10 nm)")
    assert methods.summary(session).files[0].fit.plugin == "Localize/Spline 3D"
    assert "10.1038/nmeth.4661" in keys(methods.summary(session))


def test_a_file_of_another_program_cites_it_after_being_saved_here(tmp_path):
    session = Session()
    session.add_file(table(), FileInfo(name="p.hdf5", path="/p.hdf5", format="Picasso", n=50))
    session.save(tmp_path / "p.h5", gui_state=False)
    again = Session()
    again.load(tmp_path / "p.h5")
    assert "read from a Picasso file" in methods.as_text(methods.summary(again))


def test_a_real_fit_with_a_correction_after_it_says_so_here_and_in_its_file(tmp_path):
    """Whichever file is opened later -- the one the fit wrote or the session saved."""
    import tifffile
    from test_fit_finish import drifting_movie

    from smappy.plugins.fit import (CameraSettings, DetectionSettings, FinishSettings, GaussianFit,
                                    GaussianFitSettings, OutputSettings, SourceSettings)
    from smappy.rcc import RCCSettings
    stack = tmp_path / "movie.tif"
    tifffile.imwrite(stack, drifting_movie())
    session = opened(Session())
    ran(session, COMET)                 # on the table the fit replaces
    session.run(GaussianFit(), GaussianFitSettings(
        source=SourceSettings(path=str(stack)),
        camera=CameraSettings(conversion=1.0, offset=100.0, pixelsize_um=0.1),
        detection=DetectionSettings(cutoff_mode="absolute", cutoff=40.0),
        output=OutputSettings(path=str(tmp_path / "fit.h5"), raw_frames=0),
        finish=FinishSettings(drift="rcc", rcc=RCCSettings(n_timepoints=8))))
    session.save(tmp_path / "saved.h5", gui_state=False)
    reopened = []
    for name in ("fit.h5", "saved.h5"):
        reopened.append(Session())
        reopened[-1].load(tmp_path / name)
    for which in (session, *reopened):
        found = methods.summary(which)
        origin, = found.files
        assert origin.fit.plugin == "Localize/Gaussian 2D" and origin.fit.version
        assert names(origin) == [RCC]
        assert {"10.1038/nmeth.1449", WANG} <= set(keys(found))
        assert "10.64898/2026.03.27.714864" not in keys(found)


# --------------------------------------------------------------- where shown
def test_the_history_plugin_writes_the_methods_and_the_papers(tmp_path):
    session = opened(Session())
    ran(session, RCC)
    cls = plugins.get("Analysis/Process/History")
    result = session.run(cls(), cls.Settings(show="methods"))
    assert "Wang et al. 2014" in result.text
    session.run(cls(), cls.Settings(path=str(tmp_path / "m.bib")))
    assert "@article{Wang2014," in (tmp_path / "m.bib").read_text(encoding="utf-8")


def test_file_properties_has_the_methods_page():
    pytest.importorskip("PySide6")
    from smappy.gui import make_app
    make_app()
    from smappy.gui.dialogs import FilePropertiesDialog
    session = opened(Session())
    ran(session, RCC)
    dialog = FilePropertiesDialog(session)
    assert [dialog.pages.tabText(i) for i in range(2)] == ["Files", "Methods"]
    assert "Wang et al. 2014" in dialog.methods_text.toPlainText()
    dialog.deleteLater()


def test_a_summary_of_no_session_file_says_so():
    assert "no file is open" in methods.as_text(methods.summary(Session()))


def test_a_step_is_plain_data_in_the_file():
    import json
    session = opened(Session())
    ran(session, FIND, changes=False)
    assert json.loads(json.dumps(session.analyses)) == session.analyses
    assert dataclasses.is_dataclass(methods.step_from(session.analyses[0]))
