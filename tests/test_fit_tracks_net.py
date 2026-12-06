"""*Fit moving spots (network)* (`plugins.fit_tracks_net`, `smappy.track_net`; docs/tracking-network-plan.md).

The network here is untrained (8 features), so the plugin tests are of the plumbing: each half read in its own
frames, the cue columns carried onto the chip, the linking, the region table.  That the trained models' tracks
are good is the benchmarks' (`benchmarks/kinesin_sim/linkcheck.py`, `classshare.py`)."""
import numpy as np
import pytest
import tifffile

torch = pytest.importorskip("torch")

from smappy import plugins
from smappy.locs import Localizations
from smappy.netfit import network
from smappy.netfit.network import Scaling
from smappy.netfit.settings import SimulationSettings, TrainingSettings
from smappy.netfit.train import METHOD, trained_on
from smappy.plugins import Context
from smappy.track_net import CUE_COLUMNS, LinkOptions, link_table
from smappy.training import model_file

SCALING = Scaling(input_offset=100.0, input_scale=100.0, phot_max=10000.0, z_max=1000.0, bg_max=200.0)
PATH = "Localize/Track fit network"


def _write(path, track=True):
    s = TrainingSettings()
    s.parts.backbone.settings["features"] = 8
    if track:
        s.parts.backbone.settings["track"] = {"offsets": True, "state": 3, "sigma_floor_px": 0.05}
    torch.manual_seed(0)
    model = network.build(s.parts, 3).eval()
    sim = SimulationSettings(photons_range=(500.0, 8000.0), background=(10.0, 80.0))
    meta = {"method": METHOD, "settings": s.to_dict(), "scaling": SCALING.__dict__, "window": 3,
            "calibration_em_on": False, "calibration_source": "", "epoch": 1, "epochs": 1,
            "trained_on": trained_on(sim)}
    model_file.write(path, {k: v.numpy() for k, v in model.state_dict().items()}, meta)
    return path


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(1)
    movie = rng.poisson(110, (16, 24, 48)).astype(np.uint16)
    movie[0::2, :, :24] += 200        # the left half lit in even frames, the right in odd: alternating
    movie[1::2, :, 24:] += 200
    tifffile.imwrite(tmp_path / "movie.tif", movie, photometric="minisblack")
    return {"model": _write(tmp_path / "track.safetensors"), "plain": _write(tmp_path / "plain.safetensors", False),
            "tif": tmp_path / "movie.tif"}


def _settings(files, **more):
    from smappy.gui.live_session import fit_settings
    values = {"source.path": str(files["tif"]), "camera.conversion": 1.0, "camera.offset": 0.0,
              "camera.pixelsize_um": 0.1, "camera.em_on": False, "camera.frame_time_ms": 50.0,
              # both halves the test's model: an empty field is auto, the shipped models (downloaded)
              "model.path": str(files["model"]), "model.path_2": str(files["model"]),
              "model.device": "cpu", "model.threshold": 0.0,
              "model.batch": 4, "output.path": "", "output.raw_frames": 0,
              "channels.split": "two channels", "channels.layout": "right-left", "channels.main_channel": "left",
              "excitation.mode": "auto"}
    values.update(more)
    return fit_settings(PATH, values)


def test_each_half_is_read_in_its_own_frames_with_the_cues_on_the_chip_and_the_tracks_are_regions(files):
    result = plugins.get(PATH)().run(Context(), _settings(files))
    locs = result.locs
    assert len(locs)
    for name in CUE_COLUMNS + ("track_id", "layer", "camera_channel", "channel", "frame", "x_nm", "lit"):
        assert name in locs, name
    half, frame = np.asarray(locs["camera_channel"]), np.asarray(locs["frame"])
    # the left half only in its lit (even) frames, the right in odd ones; the window's ends have none
    assert set(frame[half == 0] % 2) == {0} and set(frame[half == 1] % 2) == {1}
    assert (np.asarray(locs["x_nm"])[half == 1] >= 2400 - 1e-3).all()
    p = np.c_[locs["p_still"], locs["p_walk"], locs["p_diff"]]
    np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-4)
    assert "track_id" in result.id_regions
    table = result.id_regions["track_id"]["Fit moving spots (network)"]
    assert "p_walk_mean" in table.values and "walking" in table.values


def test_a_model_trained_without_moving_molecules_is_refused_with_the_reason(files):
    with pytest.raises(ValueError, match="without moving molecules"):
        plugins.get(PATH)().run(Context(), _settings(files, **{"model.path": str(files["plain"])}))


def test_the_form_shows_the_second_model_and_beads_only_for_two_channels(files):
    plugin = plugins.get(PATH)()
    two = plugin.describe(None, _settings(files))
    one = plugin.describe(None, _settings(files, **{"channels.split": "whole chip"}))
    assert two.shown["model.path_2"] and not one.shown["model.path_2"]
    assert not one.shown["beads"]


def test_link_table_links_each_colour_apart_and_keeps_the_still_layer_out_of_moving_tracks():
    # one walker per colour along x, and a still molecule beside colour 0's walker
    f = np.arange(20)
    rows = []
    for colour in (0, 1):
        rows.append(dict(x=1000 + 50.0 * f, y=np.full(20, 1000.0 + 3000 * colour), frame=f, ch=colour,
                         dx=-0.5, still=0.0, walk=1.0))
    rows.append(dict(x=np.full(20, 1500.0), y=np.full(20, 1100.0), frame=f, ch=0, dx=0.0, still=1.0, walk=0.0))
    cols = {k: [] for k in ("x_nm", "y_nm", "frame", "channel") + CUE_COLUMNS}
    for r in rows:
        n = len(r["frame"])
        cols["x_nm"].append(r["x"]); cols["y_nm"].append(r["y"]); cols["frame"].append(r["frame"])
        cols["channel"].append(np.full(n, r["ch"]))
        cols["off_dx_px"].append(np.full(n, r["dx"])); cols["off_dy_px"].append(np.zeros(n))
        cols["off_sx_px"].append(np.full(n, 0.1)); cols["off_sy_px"].append(np.full(n, 0.1))
        cols["p_still"].append(np.full(n, r["still"])); cols["p_walk"].append(np.full(n, r["walk"]))
        cols["p_diff"].append(np.zeros(n))
    locs = Localizations({k: np.concatenate(v) for k, v in cols.items()})
    out, n = link_table(locs, locs["frame"], LinkOptions(), 100.0)
    tid, layer = np.asarray(out["track_id"]), np.asarray(out["layer"])
    assert n == 3
    assert len(np.unique(tid[:20])) == 1 and len(np.unique(tid[20:40])) == 1 and tid[0] != tid[20]
    assert (layer[40:] == 1).all() and set(tid[40:]).isdisjoint(tid[:40])


def test_the_tracks_part_links_by_the_states_both_ways_by_default_and_by_the_offsets_on_request():
    from smappy.plugins.fit_tracks_net import NetTracksSettings
    from smappy.track_net import linker_shown
    from smappy.tracking.states import StateOptions
    o = NetTracksSettings().options()
    assert o.states and o.states_both
    assert StateOptions(**o.states_more) == StateOptions()          # the part's defaults are the tuned linker's
    old = NetTracksSettings(linker="offsets").options()
    assert not old.states and old.layers and old.memory == 1 and old.still_memory == 10
    shown = linker_shown(NetTracksSettings())
    assert shown["link_cost"] and shown["track_memory"] and not shown["gate"] and not shown["memory"]
