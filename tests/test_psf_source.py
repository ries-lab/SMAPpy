"""*PSF model*, the one selector of the spline fitters (`smappy.calibrate.psf_source`): what each choice fits
with, what the form shows for it, and that nothing is learnt unasked."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from smappy.calibrate import depth, microscope_psf
from smappy.calibrate.psf_source import react
from smappy.calibration_list import Entry
from smappy.plugins import Context, PreflightQuestion
from smappy.plugins import fit as fit_module
from smappy.plugins.fit import (ChannelsSettings, DualModelSettings, DualSplineFit, DualSplineFitSettings, SourceSettings, SplineFit,
                                SplineFitSettings, SplineModelSettings)
from smappy.plugins.fit_4pi import FourPiFit, FourPiFitSettings, FourPiModelSettings

SCOPE = {"name": "No-beads scope", "states": {},
         "values": {"NA": 1.43, "astigmatism_nm": 80.0, "pixel_nm": [127.0, 116.0], "wavelength_nm": 680.0,
                    "n_immersion": 1.518}}


@pytest.fixture
def movie(tmp_path, monkeypatch):
    """A movie on a microscope that keeps no pupil, with nothing listed for it."""
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    path = tmp_path / "movie.tif"
    path.write_bytes(b"")
    for cls in (SplineFit, DualSplineFit):
        monkeypatch.setattr(cls, "_scope", lambda self, settings: (SCOPE, False))
        monkeypatch.setattr(cls, "unknown_camera", lambda self, settings: None)
        monkeypatch.setattr(cls, "found_calibrations", lambda self, settings: [])
    return str(path)


def _listed(monkeypatch, *entries, pupils=()):
    monkeypatch.setattr(SplineFit, "found_calibrations", lambda self, settings: list(entries))
    monkeypatch.setattr(fit_module, "carries_model", lambda path: object() if path in pupils else None)


def _spline(movie, **model):
    return SplineFitSettings(source=SourceSettings(path=movie), model=SplineModelSettings(**model))


def test_the_model_says_where_it_comes_from_and_learns_only_in_situ():
    assert SplineModelSettings().mode == "auto" and SplineModelSettings().learning == "nothing"
    assert SplineModelSettings(calibration="beads.h5").start == "file"          # a path alone is a file
    learnt = SplineModelSettings(source="insitu")
    assert (learnt.mode, learnt.start, learnt.learning) == ("insitu", "", "phase")
    assert SplineModelSettings(source="insitu", calibration="beads.h5").start == "file"
    assert SplineModelSettings(source="insitu", start_from="microscope").start == "microscope"
    assert FourPiModelSettings(source="insitu", calibration="m.h5").start == "file"


def test_the_three_fitters_offer_the_same_selector_with_their_own_choices():
    offered = {cls.__name__: [c[0] for c in cls.specs()["model"].children["source"].info.choices]
               for cls in (SplineFit, DualSplineFit, FourPiFit)}
    assert offered == {"SplineFit": ["", "file", "microscope", "insitu"], "DualSplineFit": ["", "file", "microscope", "insitu"],
                       "FourPiFit": ["file", "insitu"]}
    for cls in (SplineFit, DualSplineFit, FourPiFit):
        fields = [n for n in cls.specs()["model"].children if n in ("source", "start_from", "calibration", "learn")]
        assert fields == [n for n in ("source", "start_from", "calibration", "learn") if n in fields]
        assert cls.specs()["model"].children["source"].info.label == "PSF model"


@pytest.mark.parametrize("plugin, settings, model", [
    (SplineFit, SplineFitSettings, SplineModelSettings), (DualSplineFit, DualSplineFitSettings, DualModelSettings),
    (FourPiFit, FourPiFitSettings, FourPiModelSettings)])
def test_learn_is_shown_only_in_situ(plugin, settings, model):
    for source, shown in (("file", False), ("insitu", True)):
        state = plugin().describe(None, settings(model=model(source=source)))
        assert state.shown["model.learn"] is shown


def test_an_edit_keeps_a_path_only_while_it_is_read():
    chosen = SplineModelSettings(source="", calibration="beads.h5")
    assert react("calibration", chosen) == {"source": "file"}
    assert react("source", replace(chosen, source="microscope")) == {"calibration": ""}
    assert react("source", replace(chosen, source="insitu")) == {"start_from": "file"}     # refine these beads
    assert react("calibration", SplineModelSettings(source="insitu", calibration="b.h5")) == {"start_from": "file"}
    assert react("calibration", SplineModelSettings(source="file")) == {"source": ""}       # cleared: auto
    # the beads' focus is not in situ's to choose
    settings = SplineFitSettings(model=SplineModelSettings(source="insitu", focus="calibrated"))
    assert SplineFit().react("model.source", settings) == {"model.focus": "edge"}


def test_in_situ_starts_from_a_pupil_calibration_then_the_microscope(movie, monkeypatch):
    plugin = SplineFit()
    average, pupil = Entry("average.h5"), Entry("pupil.h5")
    _listed(monkeypatch, (average, True), (pupil, True), pupils=("pupil.h5",))
    assert plugin.psf_start(_spline(movie))[1] == "average.h5"
    assert plugin.psf_start(_spline(movie, source="insitu"))[1] == "pupil.h5"        # a bead average has no pupil
    _listed(monkeypatch, (average, True), (pupil, False), pupils=("pupil.h5",))      # another microscope's
    assert plugin.psf_start(_spline(movie, source="insitu"))[0] == "microscope"


def test_in_situ_without_the_optics_says_what_is_missing(movie, monkeypatch):
    bare = {**SCOPE, "values": {k: v for k, v in SCOPE["values"].items() if k != "NA"}}
    monkeypatch.setattr(SplineFit, "_scope", lambda self, settings: (bare, False))
    settings = _spline(movie, source="insitu")
    with pytest.raises(ValueError, match="nothing to start from.*no NA"):
        SplineFit().with_calibration(settings)
    assert "no NA" in SplineFit().describe(None, settings).notice.text


def test_auto_with_nothing_listed_offers_in_situ_and_never_learns_unasked(movie):
    settings = _spline(movie)
    asked = SplineFit().preflight(Context(), settings)
    assert isinstance(asked, PreflightQuestion) and asked.run_label == "" and "in theory" in asked.text
    assert asked.choices[0].settings.model.source == "insitu"
    with pytest.raises(ValueError, match="in situ"):                     # a batch, asked nothing, stops
        SplineFit().with_calibration(settings)
    assert SplineFit().preflight(Context(), replace(settings, source=replace(settings.source, live=True))) is None


def _two_arms(monkeypatch, layout="right-left", main="left", scope=SCOPE):
    """The movie on a split chip of two arms; returns the settings of a form left as it opens."""
    camera = SimpleNamespace(microscope=None, em_on=False, roi=(0, 0, 200, 100))
    monkeypatch.setattr(DualSplineFit, "resolution", lambda self, s: SimpleNamespace(camera_metadata=lambda: camera))
    arms = [{"name": "t", "side": "left", "wavelength_nm": 670.0}, {"name": "r", "side": "right", "wavelength_nm": 710.0}]
    monkeypatch.setattr(DualSplineFit, "_scope", lambda self, settings: ({**scope, "channels": arms}, False))
    return ChannelsSettings(layout=layout, main_channel=main)


def test_two_channels_in_situ_start_from_the_microscopes_two_arms_and_take_the_map_from_the_movie(movie, monkeypatch):
    settings = DualSplineFitSettings(source=SourceSettings(path=movie), channels=_two_arms(monkeypatch),
                                     model=DualModelSettings(source="insitu"))
    plugin = DualSplineFit()
    assert plugin.psf_start(settings)[0] == "microscope"
    drawn = []
    monkeypatch.setattr(microscope_psf, "dual_calibration_path", lambda rec, split, em, scope: drawn.append(rec) or
                        microscope_psf.dual_path_for(rec, split, em))
    state = plugin.describe(None, settings)
    assert not drawn and state.shown["model.sample"]                            # a form draws nothing
    assert "in theory" in state.hints["model.calibration"] and "map between" in state.notice.text
    ctx = Context()
    used = plugin.with_calibration(settings, ctx)
    assert used.model.registration.map == "movie" and used.model.start_from == "file" and not ctx.warnings
    assert [r["optics"]["wavelength_nm"] for r in drawn[0]["channels"]] == [670.0, 710.0]
    assert plugin._insitu_key(settings) == plugin._insitu_key(used)             # the preflight asks about the Run's
    # a map chosen by hand stays
    typed = replace(settings, model=replace(settings.model, registration=replace(settings.model.registration,
                                                                                 map="file", path="map_2ct.h5")))
    assert plugin.with_calibration(typed).model.registration.map == "file"
    # auto offers it, and "fit without learning" fits what learning would have started from
    asked = plugin.preflight(Context(), replace(settings, model=DualModelSettings()))
    assert asked.choices[0].settings.model.source == "insitu"
    assert plugin._unlearnt(settings).model.source == "microscope"


def test_two_channels_without_an_arrangement_say_what_is_missing(movie, monkeypatch):
    channels = _two_arms(monkeypatch, layout="microscope", main="microscope")
    settings = DualSplineFitSettings(source=SourceSettings(path=movie), channels=channels,
                                     model=DualModelSettings(source="insitu"))
    with pytest.raises(ValueError, match="nothing to start from.*choose the layout"):
        DualSplineFit().with_calibration(settings)


@pytest.mark.parametrize("dual", [False, True])
def test_a_theory_without_astigmatism_warns_that_z_may_be_upside_down(movie, monkeypatch, dual):
    flat = {**SCOPE, "values": {k: v for k, v in SCOPE["values"].items() if k != "astigmatism_nm"}}
    cls, settings = SplineFit, _spline(movie, source="insitu")
    if dual:
        cls = DualSplineFit
        settings = DualSplineFitSettings(source=SourceSettings(path=movie), model=DualModelSettings(source="insitu"),
                                         channels=_two_arms(monkeypatch, scope=flat))
    else:
        monkeypatch.setattr(SplineFit, "_scope", lambda self, settings: (flat, False))
    monkeypatch.setattr(cls, "microscope_file", lambda self, settings, rec, draw=True: "theory.h5")
    ctx = Context()
    cls().with_calibration(settings, ctx)
    assert any("upside down" in w for w in ctx.warnings)


def test_a_fit_left_with_the_theory_after_learning_warns(movie, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from smappy.io import calibration as io_calibration
    monkeypatch.setattr(io_calibration, "load_spline_calibration", lambda path: SimpleNamespace())
    monkeypatch.setattr(depth, "has_model", lambda cal: True)
    monkeypatch.setattr(microscope_psf, "is_theory", lambda cal: True)
    settings = _spline(movie, source="insitu", start_from="file", calibration=str(tmp_path / "theory.h5"))
    for fallback, warned in (("phase", True), (None, False)):
        found = depth.AutoDepth(600.0, 10.0, 0.1, 50, method="in situ", fallback=fallback)
        monkeypatch.setattr(SplineFit, "found_focus", lambda self, *a, f=found: f)
        plugin, ctx = SplineFit(), Context()
        plugin._may_learn = True
        used = plugin.with_focus(ctx, settings, None, None, None).model
        assert used.source == "file" and used.focus == "calibrated" and "sample_depth" in used.calibration
        assert any("uncalibrated" in w for w in ctx.warnings) is warned


def test_a_pixel_typed_in_the_form_is_the_optics_where_the_entry_has_none(monkeypatch):
    values = {k: v for k, v in SCOPE["values"].items() if k != "pixel_nm"}
    camera = SimpleNamespace(microscope={**SCOPE, "values": values}, em_on=False, pixelsize_um_xy=(0.127, 0.116))
    monkeypatch.setattr(SplineFit, "resolution", lambda self, s: SimpleNamespace(camera_metadata=lambda: camera))
    scope, _ = SplineFit()._scope(SplineFitSettings())
    assert scope["values"]["pixel_nm"] == pytest.approx([127.0, 116.0]) and "pixel_nm" not in values


def test_in_situ_with_no_start_asks_nothing_and_the_microscope_says_why_it_cannot_be_drawn(movie, monkeypatch):
    bare = {**SCOPE, "values": {k: v for k, v in SCOPE["values"].items() if k != "NA"}}
    monkeypatch.setattr(SplineFit, "_scope", lambda self, settings: (bare, False))
    assert SplineFit().preflight(Context(), _spline(movie, source="insitu")) is None
    assert "no NA" in SplineFit().describe(None, _spline(movie, source="microscope")).notice.text
