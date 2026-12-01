"""The shipped kinesin tracking chain (`plugins/kinesin_tracking.chain.yaml`):
a two-colour widefield movie in, its tracks classified and the walkers
counted per area and minute out."""
import numpy as np
import pytest

# the kinesin preset of the fitter's tests: a small two-colour, alternating
# simulation with its own bead map
from test_fit_tracks import movie  # noqa: F401  (fixture)

from smappy import plugins

PATH = "Analysis/Tracking/Workflow/Kinesin tracking"


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_chain_is_shipped_and_asks_what_differs_between_data_sets_the_movie_first():
    found = plugins.get(PATH)
    assert set(found.Settings().__dataclass_fields__) >= {"fit", "classes", "summary"}
    assert len(found.interface()) == 10
    assert next(iter(found.interface())) == "fit.source.path"


@pytest.mark.slow
def test_the_chain_takes_a_movie_to_its_walkers_classes_and_pairs(movie):  # noqa: F811
    from smappy.plugins import Context, settings_from
    sim = movie["settings"]
    chain = plugins.get(PATH)
    s = settings_from(chain.Settings, {
        "fit.source.path": movie["tif"], "fit.output.save": False,
        "fit.camera.conversion": sim.camera.conversion, "fit.camera.offset": sim.camera.offset,
        "fit.camera.pixelsize_um": sim.optics.pixelsize_nm / 1000,
        "fit.camera.read_noise_e": sim.camera.read_noise * sim.camera.conversion,
        "fit.camera.frame_time_ms": sim.frame_time_ms, "fit.camera.em_on": False,
        "fit.channels.split": "two channels", "fit.channels.layout": "right-left mirrored",
        "fit.channels.main_channel": "left", "fit.excitation.mode": "auto",
        "fit.beads.source": "file", "fit.beads.path": movie["map"],
        "summary.output.stamp": False, "summary.output.scale_bar": False})
    result = chain().run(Context(), s)
    steps = [r["label"] for r in result.data["steps"]]
    assert steps == ["fit", "layers", "classes", "walkers", "summary"]
    assert "track_class" in result.locs and "pair_id" in result.locs
    # the summary read the classification: walkers in both colours, counted
    # per area and minute, and the pairs against their chance control
    summary = result.data["results"]["summary"].data
    for c in (1, 2):
        assert summary[f"colour{c}"]["walkers"] >= 3
        assert summary[f"colour{c}"]["walker_per_um2_min"] > 0
    assert sum(summary[f"colour{c}"]["stuck"] for c in (1, 2)) >= 10
    # every fit classified: the default filter (sigma <= 180 nm) would drop the
    # fitter's dim, wide fits and with them half the walkers
    counts = result.data["results"]["classes"].data["counts"]
    assert sum(k["walker"] for k in counts.values()) >= 10
    pairs = summary["pairs"]
    assert pairs["comoving"] >= pairs["chance_comoving"]
    # an ROI per walking molecule -- a track, or both colours' tracks of a pair -- of
    # Classify tracks' pair_id, as MINFLUX dual colour's; its colours keyword from the pairing
    made = result.data["results"]["walkers"].rois
    tid = np.asarray(result.locs["track_id"])
    pid = np.asarray(result.locs["pair_id"])
    walking = np.asarray(result.locs["track_class"]) == 1
    molecules = {int(p) for p in np.unique(pid[walking]) if p >= 0}
    assert len(made) == len(molecules) >= 6
    assert {r.ids["pair_id"] for r in made} == molecules
    words = {r.ids["pair_id"]: r.annotations["colours"] for r in made}
    assert set(words.values()) <= {"single", "dual", "apart"}
    for p, word in words.items():
        colours = np.unique(np.asarray(result.locs["channel"])[pid == p])
        assert (len(colours) == 2) == (word != "single")
        assert (len(np.unique(tid[pid == p])) == 1) == (word == "single")
    assert result.roi_project is not None
    # the region tables of the tracks went on with the result
    assert "Classify tracks" in result.id_regions["track_id"]


def test_the_key_settings_show_only_what_the_recording_uses(app):
    # one colour asks no registration; two ask where it comes from, and
    # then only the file or the bead movies, as the fit step shows them
    from PySide6.QtWidgets import QWidget

    from smappy.gui.plugin_panel import PluginPanel
    from smappy.session import Session
    window = QWidget()
    panel = PluginPanel(plugins.get(PATH), Session(), window)
    form = panel.form

    def shown():
        return [p for p, w in form.key_fields.items()
                if form._keys_form.isRowVisible(w)]

    beads = ["fit.beads.source", "fit.beads.path", "fit.beads.beads"]
    assert not set(beads) & set(shown())
    assert {"fit.source.path", "fit.motion.speed_min_um_s",
            "classes.classes.stuck_s"} <= set(shown())
    for values, expected in (({"fit.channels.split": "two channels",
                               "fit.beads.source": "file"}, ["fit.beads.source", "fit.beads.path"]),
                             ({"fit.beads.source": "movies"}, ["fit.beads.source", "fit.beads.beads"])):
        form.set_values(values)
        panel.refresh_derived()
        assert [p for p in shown() if p in beads] == expected
    window.deleteLater()


def test_the_chains_form_raises_no_warning_before_its_first_run():
    # walker comes from Classify tracks' region table, which no step has made
    # yet when the form is drawn: said in grey, never as a fault (2026-11-30)
    chain = plugins.get(PATH)
    state = chain().describe(None, chain.Settings())
    assert state.notice is None or state.notice.kind != "warning", state.notice.text


def test_the_network_chain_is_shipped_and_asks_for_the_models_beside_the_movie():
    found = plugins.get("Analysis/Tracking/Workflow/Kinesin tracking (network)")
    assert set(found.Settings().__dataclass_fields__) >= {"fit", "classes", "summary"}
    assert next(iter(found.interface())) == "fit.source.path"
    assert {"fit.model.path", "fit.model.path_2"} <= set(found.interface())


class _Network:
    """A stand-in for a trained tracking network (`netfit.predict.Predictor`'s interface): in every own frame of
    a half, three walkers moving 0.6 px a frame and two stuck molecules, with the offsets and states a good
    network would give -- what comes after the network, the chain's steps, on clean cues."""
    window, device, threshold, metadata = 0, "cpu", 0.5, {}

    def __call__(self, stack):
        n = len(stack)
        h, w = stack.shape[-2:]
        f = np.arange(n)
        cols = {k: [] for k in ("frame", "x_pix", "y_pix", "off_dx_pix", "p_walk", "p_still")}
        for k in range(3):                                   # walkers along x, 0.6 px a frame
            cols["frame"].append(f); cols["x_pix"].append(10 + 0.6 * f % (w - 20))
            cols["y_pix"].append(np.full(n, 20.0 + 30 * k)); cols["off_dx_pix"].append(np.full(n, -0.6))
            cols["p_walk"].append(np.ones(n)); cols["p_still"].append(np.zeros(n))
        for k in range(2):                                   # stuck molecules
            cols["frame"].append(f); cols["x_pix"].append(np.full(n, 30.0 + 60 * k))
            cols["y_pix"].append(np.full(n, h - 20.0)); cols["off_dx_pix"].append(np.zeros(n))
            cols["p_walk"].append(np.zeros(n)); cols["p_still"].append(np.ones(n))
        out = {k: np.concatenate(v) for k, v in cols.items()}
        m = len(out["frame"])
        rng = np.random.default_rng(0)
        out["x_pix"] = out["x_pix"] + rng.normal(0, 0.05, m)
        out["y_pix"] = out["y_pix"] + rng.normal(0, 0.05, m)
        out.update(off_dy_pix=np.zeros(m), off_sx_pix=np.full(m, 0.1), off_sy_pix=np.full(m, 0.1),
                   p_diff=np.zeros(m), x_err_pix=np.full(m, 0.1), y_err_pix=np.full(m, 0.1),
                   z_nm=np.zeros(m), z_err_nm=np.full(m, 30.0), photons=np.full(m, 500.0),
                   photons_err=np.full(m, 50.0), background=np.full(m, 20.0), prob=np.ones(m))
        return out


@pytest.mark.slow
def test_the_network_chain_runs_its_steps_and_classifies_with_the_networks_state(movie, monkeypatch):  # noqa: F811
    """The steps after the network on clean cues (`_Network`): the walkers linked whole and called walkers,
    the stuck molecules stuck, the classes reading the network's state.  The trained models' numbers are the
    benchmarks' (docs/tracking-network-plan.md)."""
    from smappy.plugins import Context, settings_from
    from smappy.plugins.fit_tracks_net import FitTracksNet
    monkeypatch.setattr(FitTracksNet, "model", lambda self, settings, camera: [_Network()])
    sim = movie["settings"]
    chain = plugins.get("Analysis/Tracking/Workflow/Kinesin tracking (network)")
    s = settings_from(chain.Settings, {
        "fit.source.path": movie["tif"], "fit.output.save": False,
        "fit.camera.conversion": sim.camera.conversion, "fit.camera.offset": sim.camera.offset,
        "fit.camera.pixelsize_um": sim.optics.pixelsize_nm / 1000,
        "fit.camera.read_noise_e": sim.camera.read_noise * sim.camera.conversion,
        "fit.camera.frame_time_ms": sim.frame_time_ms, "fit.camera.em_on": False,
        "fit.channels.split": "two channels", "fit.channels.layout": "right-left mirrored",
        "fit.channels.main_channel": "left", "fit.excitation.mode": "auto", "fit.model.path": "stand-in",
        "fit.beads.source": "file", "fit.beads.path": movie["map"], "summary.output.stamp": False, "summary.output.scale_bar": False})
    result = chain().run(Context(), s)
    assert [r["label"] for r in result.data["steps"]] == ["fit", "layers", "classes", "walkers", "summary"]
    assert {"track_class", "p_walk", "layer", "pair_id"} <= set(result.locs.keys())
    assert "the network's state" in result.data["results"]["classes"].text
    table = result.id_regions["track_id"]["Classify tracks"].values
    cls, colour = np.asarray(table["class"]), np.asarray(table.get("channel", np.zeros(len(table["class"]))))
    for c in (0, 1):                     # each half: its three walkers, its two stuck molecules
        assert (cls[colour == c] == 1).sum() == 3 and (cls[colour == c] == 5).sum() == 2
