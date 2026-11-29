"""The shipped kinesin tracking chain (`plugins/kinesin_tracking.chain.yaml`):
a two-colour widefield movie in, its tracks classified and the walkers
counted per area and minute out."""
import pytest

# the kinesin preset of the fitter's tests: a small two-colour, alternating
# simulation with its own bead map
from test_fit_tracks import movie  # noqa: F401  (fixture)

from smappy import plugins

PATH = "Analysis/Tracking/Workflow/Kinesin tracking"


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
    assert steps == ["fit", "layers", "classes", "summary"]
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
    # the region tables of the tracks went on with the result
    assert "Classify tracks" in result.id_regions["track_id"]
