"""The one walk over the layers a plugin measures (`smappy/layer_tables.py`)."""
import numpy as np
import pytest

from smappy.locs import Localizations
from smappy.plugins import Context, Selection


def two_channels(n=(300, 500)):
    from smappy.session import Session
    rng = np.random.default_rng(3)
    total = sum(n)
    columns = {"x_nm": rng.uniform(0, 5000, total).astype(np.float32),
               "y_nm": rng.uniform(0, 5000, total).astype(np.float32),
               "frame": rng.integers(0, 1000, total),
               "channel": np.repeat(np.arange(len(n)), n)}
    session = Session(Localizations(columns, {"units": "nm"}))
    for _ in range(len(n) - 1):
        session.add_layer(like=0)
    for i, layer in enumerate(session.layers):
        layer.set_bound("channel", i - 0.5, i + 0.5)
        layer.name = f"channel {i + 1}"
    return session


def test_each_visible_layer_is_measured_as_it_shows_it_named_and_coloured():
    session = two_channels()
    found = session.context().layers()
    assert [(f.index, f.name, len(f)) for f in found] == [(0, "channel 1", 300),
                                                          (1, "channel 2", 500)]
    assert found[0].colour != found[1].colour and all(f.colour for f in found)
    assert [f.suffix for f in found] == ["", "_L2"]
    assert set(np.asarray(found[1].locs["channel"])) == {1}
    session.layers[0].visible = False                     # hidden: not measured
    again = session.context().layers()
    assert [f.name for f in again] == ["channel 2"] and again[0].suffix == ""


def test_together_joins_the_visible_layers_selections_into_one():
    session = two_channels()
    (joined,) = session.context().layers("together")
    assert joined.name == "channel 1 + channel 2" and len(joined) == 800
    session.layers[1].visible = False
    (one,) = session.context().layers("together")
    assert one.name == "channel 1" and len(one) == 300


def test_one_layer_by_its_place_and_a_missing_one_named():
    session = two_channels()
    (second,) = session.context().layers(1)
    assert second.name == "channel 2" and len(second) == 500
    session.layers[1].visible = False                     # what the view hides, no plugin reads
    with pytest.raises(ValueError, match=r"layer 2 \(channel 2\) is hidden"):
        session.context().layers(1)
    session.layers[1].visible = True
    with pytest.raises(ValueError, match="no localization layer 5; there are 1 "
                                         r"\(channel 1\), 2 \(channel 2\)"):
        session.context().layers(4)


def test_a_thin_layer_is_left_out_and_said_and_nothing_left_is_refused():
    session = two_channels((50, 500))
    warned = []
    ctx = session.context()
    ctx.warn = warned.append
    found = ctx.layers(min_n=100, purpose="a precision")
    assert [f.name for f in found] == ["channel 2"] and found[0].suffix == ""
    assert "channel 1: 50 localizations, too few for a precision" in warned[0]
    with pytest.raises(ValueError, match="channel 1 50, channel 2 500"):
        ctx.layers(min_n=1000, purpose="a precision")


def test_two_layers_of_one_name_are_told_apart():
    session = two_channels()
    for layer in session.layers:
        layer.name = "dye"
    assert [f.name for f in session.context().layers()] == ["dye", "dye (2)"]


def test_without_a_session_the_contexts_own_selection_is_measured():
    locs = two_channels().locs
    mask = np.asarray(locs["channel"]) == 0
    (own,) = Context(locs=locs, selection=Selection(mask, name="half")).layers()
    assert own.index is None and own.name == "half" and len(own) == 300 and own.colour


def test_each_layer_is_read_grouped_or_not_as_the_plugin_asks():
    session = two_channels()
    session.show_grouped(0, True)
    found = session.context(grouping="ungrouped").layers()
    assert found[0].table is session.locs and found[1].table is session.locs


# ------------------------------------------- a plugin's *layer*: Context.on

def test_on_narrows_the_context_to_the_layer_its_setting_names():
    session = two_channels()
    ctx = session.context()
    assert len(ctx.on("").selection) == 300                  # the first visible
    second = ctx.on("2")
    assert second.layer == 1 and len(second.selection) == 500
    assert len(second.ungrouped()[1]) == 500
    together = ctx.on("together")
    assert len(together.selection) == 800 and len(together.ungrouped()[1]) == 800
    session.layers[0].visible = False
    assert len(session.context().on("").selection) == 500    # layer 1 hidden: layer 2
    assert len(session.context().on("together").selection) == 500
    with pytest.raises(ValueError, match="layer 1 .* is hidden"):
        session.context().on("1")


def test_a_plugin_with_a_layer_field_is_run_on_that_layer():
    from dataclasses import dataclass
    from smappy.plugins import Plugin, Result, layer_param

    @dataclass
    class CountSettings:
        use_layer: str = layer_param("together")

    class Count(Plugin):
        Settings = CountSettings
        changes_locs = False

        def run(self, ctx, settings):
            return Result(values={"n": len(ctx.selection)})

    session = two_channels()
    assert session.run(Count(), CountSettings()).values["n"] == 800
    assert session.run(Count(), CountSettings("2")).values["n"] == 500
    assert session.run(Count(), CountSettings("")).values["n"] == 300


def test_the_layer_field_is_shown_only_while_several_layers_are_visible():
    from dataclasses import dataclass
    from smappy.plugins import layer_field_state, layer_param, param_specs

    @dataclass
    class S:
        use_layer: str = layer_param()

    session = two_channels()
    state = layer_field_state(session.context(), param_specs(S))
    assert state.shown == {"use_layer": True}
    assert [c for c, _ in state.choices["use_layer"]] == ["together", "", "1", "2"]
    session.layers[1].visible = False
    assert layer_field_state(session.context(), param_specs(S)).shown == {"use_layer": False}


def test_the_panel_shows_the_layer_field_only_with_two_visible_layers_and_runs_on_it():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.plugins.clusters import FindClusters
    session = two_channels()
    panel = PluginPanel(FindClusters, session)
    panel.show()
    field = panel.form.fields["use_layer"]
    assert field.isVisibleTo(panel)
    assert panel.form.value().use_layer == "together"
    session.layers[1].visible = False
    panel._describe()
    assert not field.isVisibleTo(panel)
    panel.close()
