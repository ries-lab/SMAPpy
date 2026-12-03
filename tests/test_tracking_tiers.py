"""*Fit moving spots (network)* on *auto*: each half given the shipped tracking model its own frames call for --
the background and spots measured (`track_net.half_levels`), the lowest tier that holds them (`choose_tier`)."""
import json

import numpy as np
import pytest

from smappy.track_net import HalfLevels, choose_tier, half_levels

#: the shipped tiers' ranges (docs/tracking-network-plan.md §8), as the registry lists them
TIERS = [{"photons": [30.0, 600.0], "background": [3.0, 60.0]},
         {"photons": [150.0, 3000.0], "background": [20.0, 600.0]},
         {"photons": [200.0, 8000.0], "background": [100.0, 3000.0]}]
DIM, MID, BRIGHT = range(3)


def spots_movie(background, photons, frames=60, size=64, per_frame=12, sigma=1.2, bleach=0.0, seed=1):
    """Poisson frames of Gaussian spots on a flat background, which may decay by ``bleach`` over the movie."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    out = np.empty((frames, size, size))
    for f in range(frames):
        img = np.full((size, size), background * (1 + bleach * (1 - f / (frames - 1))))
        for x, y in rng.uniform(6, size - 6, (per_frame, 2)):
            img += photons / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
        out[f] = rng.poisson(img)
    return out


def test_the_levels_are_the_backgrounds_and_the_spots_photons_a_movie_was_drawn_with():
    levels = half_levels(spots_movie(500.0, 1600.0))
    assert levels.background == pytest.approx(500.0, rel=0.05)
    assert levels.photons == pytest.approx(1600.0 * 0.93, rel=0.15)      # the box holds 93 % of a spot


def test_a_bleaching_movie_s_lift_above_its_median_frame_is_not_read_as_photons():
    # the GFP halves of the M5 movies read 7 000 - 9 800 photons a spot without the ring, their fits 750 - 3 800
    flat, bleached = half_levels(spots_movie(500.0, 1600.0)), half_levels(spots_movie(500.0, 1600.0, bleach=0.6))
    assert bleached.photons == pytest.approx(flat.photons, rel=0.15)


@pytest.mark.parametrize("background, photons, tier", [
    (15.0, 200.0, DIM),          # a far-red dye: under the mid tier's bottom edges
    (500.0, 1600.0, MID),        # GFP on a cell's background
    (800.0, 4000.0, MID),        # above the mid tier's tops, not far: a model there did as well (§8)
    (1500.0, 5000.0, BRIGHT)])
def test_each_half_gets_the_lowest_tier_whose_bottom_edges_lie_under_its_data(background, photons, tier):
    k, said = choose_tier(half_levels(spots_movie(background, photons)), TIERS)
    assert k == tier and said.startswith("chosen for background")


def test_a_background_under_a_tiers_bottom_edge_takes_the_tier_below_and_one_far_above_its_top_the_next():
    # KM, background from 15, lost 8 - 26 % of the far-red walkers on 10 - 18.5 (docs/tracking-network-plan.md §8)
    assert choose_tier(HalfLevels(12.0, 16.0, 250.0, 500), TIERS)[0] == DIM
    assert choose_tier(HalfLevels(25.0, 80.0, 250.0, 500), TIERS)[0] == DIM       # within 1.5 times its top
    assert choose_tier(HalfLevels(60.0, 120.0, 250.0, 500), TIERS)[0] == MID


def test_data_no_tier_holds_get_the_nearest_and_are_told_to_train_one():
    k, said = choose_tier(HalfLevels(9.0, 10.0, 5000.0, 500), TIERS)       # bright spots on almost nothing
    assert "no shipped model was trained for" in said and "Train a model" in said
    assert k in (DIM, MID)


def test_too_few_spots_choose_by_the_background_alone():
    levels = half_levels(spots_movie(15.0, 200.0, per_frame=0))
    assert levels.photons is None and choose_tier(levels, TIERS)[0] == DIM


@pytest.fixture
def tiers_listed(tmp_path, monkeypatch):
    path = tmp_path / "shipped_models.json"
    models = [{"name": name, "kind": "tracking", "file": f"models/tracking/{name}.safetensors", "sha256": "0" * 64,
               "bytes": 1, "urls": ["https://example.org"], "description": name, "trained_for": t}
              for name, t in zip(("tracking dim", "tracking mid", "tracking bright"), TIERS)]
    path.write_text(json.dumps({"models": models}), encoding="utf-8")
    monkeypatch.setenv("SMAPPY_SHIPPED_MODELS", str(path))
    return path


def test_an_empty_model_field_is_auto_for_its_half_said_in_grey_and_the_menu_lists_the_tiers(tiers_listed, tmp_path,
                                                                                               monkeypatch):
    # both fields alike on two channels: nothing typed, "auto: ..." inside each (Jonas, 2026-12-03)
    from smappy.plugins import settings_from
    from smappy.plugins.fit_tracks_net import (
        AUTO,
        FitTracksNet,
        NetTrackFitSettings,
        tracking_model_problem,
    )
    settings = settings_from(NetTrackFitSettings, {"channels.split": "two channels"})
    assert settings.model.path == "" and settings.model.path_2 == ""
    assert tracking_model_problem("") is None and tracking_model_problem(AUTO) is None    # the word read the same
    state = FitTracksNet().describe(None, settings)
    for name in ("model.path", "model.path_2"):
        assert state.hints[name].startswith("auto: ")           # the widget's menu puts auto first, so worded
        assert [v for v, _ in state.choices[name]] == ["shipped: tracking dim", "shipped: tracking mid",
                                                        "shipped: tracking bright"]
    empty = tmp_path / "none.json"
    empty.write_text(json.dumps({"models": []}), encoding="utf-8")
    monkeypatch.setenv("SMAPPY_SHIPPED_MODELS", str(empty))
    assert "no shipped tracking models" in tracking_model_problem("")


@pytest.mark.parametrize("split, path, path_2, expected", [
    ("whole chip", "", "/mine_other.safetensors", ["auto"]),              # one half: the second field unread
    ("two channels", "", "", ["auto", "auto"]),                             # each half its own tier
    ("two channels", "/mine.safetensors", "", ["/mine.safetensors", "auto"]),
    ("two channels", "", "/mine_other.safetensors", ["auto", "/mine_other.safetensors"])])
def test_each_half_gets_its_fields_model_or_on_an_empty_one_the_tier_chooser(tiers_listed, monkeypatch, split, path,
                                                                            path_2, expected):
    from smappy import shipped_models
    from smappy.netfit import predict
    from smappy.plugins import fit_decode, fit_tracks_net, settings_from

    class Loaded:
        window, device, threshold, metadata = 3, "cpu", 0.5, {}

        def __init__(self, path, *a, **k):
            self.path = path
    monkeypatch.setattr(fit_decode, "torch_here", lambda: True)
    monkeypatch.setattr(fit_decode, "model_file", lambda p: p)
    monkeypatch.setattr(predict, "Predictor", Loaded)
    monkeypatch.setattr(shipped_models, "resolve", lambda p, report=None: p)
    monkeypatch.setattr(fit_tracks_net, "tracking_model_problem", lambda p: None)
    s = settings_from(fit_tracks_net.NetTrackFitSettings, {"channels.split": split, "model.path": path,
                                                           "model.path_2": path_2})
    got = fit_tracks_net.FitTracksNet().model(s, None)
    assert ["auto" if isinstance(m, fit_tracks_net.TierChooser) else m.path for m in got] == expected
    choosers = {id(m) for m in got if isinstance(m, fit_tracks_net.TierChooser)}
    assert len(choosers) <= 1                       # the tiers loaded once, each half choosing for itself


class _Stub:
    """A `Predictor` that finds nothing: the engine's choice is what is tested, not a network."""
    device, threshold, metadata = "cpu", 0.5, {}

    def __init__(self, window):
        self.window = window

    def __call__(self, stack):
        return {k: np.zeros(0) for k in ("frame", "x_pix", "y_pix", "x_err_pix", "y_err_pix", "z_nm", "z_err_nm",
                                         "photons", "photons_err", "background", "prob")}


def test_the_engine_resolves_auto_on_each_halfs_own_frames_and_records_the_choice(tiers_listed):
    from smappy.camera import CameraMetadata
    from smappy.plugins.fit_tracks_net import TierChooser, tracking_tiers
    from smappy.track_net import NetTrackEngine
    stubs = [_Stub(1), _Stub(2), _Stub(3)]
    chooser = TierChooser(tracking_tiers(), stubs)
    assert chooser.window == 3
    camera = CameraMetadata(conversion=1.0, offset=0.0, pixelsize_um=0.1)
    engine = NetTrackEngine(camera, [chooser], excitation="simultaneous")
    engine.push(spots_movie(15.0, 200.0, frames=40), 0)
    engine.end()
    assert engine.predictors[0] is stubs[DIM]
    assert [c for c, _ in engine.chosen] == [0] and "shipped: tracking dim" in engine.chosen[0][1]
