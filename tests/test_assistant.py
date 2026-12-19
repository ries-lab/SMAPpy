"""The assistant's tools and the MCP server that serves them."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from smappy import plugins
from smappy.assistant import index, knowledge
from smappy.assistant.protocol import Server
from smappy.assistant.tools import INSTRUCTIONS, Assistant, Image, ToolError

# a small simulation: a second or so for everything a test does with it
SIMULATION = {"n_frames": 5000}
STATISTICS = "Analysis/Measure/Localization Statistics"
CLUSTERS = "Analysis/Regions/Find clusters"


def simulated(tmp_path, mode="act"):
    assistant = Assistant(output=tmp_path / "out", knowledge_folder=tmp_path / "kb")
    assistant.call("run_plugin", {"path": "File/Simulate/Simulate",
                                  "settings": SIMULATION, "apply": True})
    assistant.mode = mode
    return assistant


# ------------------------------------------------------------------ the tools

def test_every_tool_has_a_description_and_a_schema_its_signature_agrees_with():
    specs = Assistant.specs()
    assert {"session_state", "find_plugins", "read_doc", "read_source", "run_plugin",
            "scan", "remember", "recall"} <= set(specs)
    for spec in specs.values():
        assert spec.description, spec.name
        schema = spec.schema()
        assert set(schema["required"]) <= set(schema["properties"]), spec.name
        json.dumps(schema)


def test_trying_a_plugin_changes_nothing_and_applying_it_does(tmp_path):
    a = simulated(tmp_path)
    table = a.session.locs
    tried = a.call("run_plugin", {"path": "Analysis/Drift/RCC",
                                  "settings": {"n_timepoints": 5}})
    assert not tried["applied"] and tried["changed_table"]
    assert a.session.locs is table and not a.session.can_undo
    applied = a.call("run_plugin", {"path": "Analysis/Drift/RCC",
                                    "settings": {"n_timepoints": 5}, "apply": True})
    assert applied["applied"] and a.session.locs is not table and a.session.can_undo
    a.call("undo")
    assert a.session.locs is table


def test_in_suggest_mode_a_change_is_a_proposal_and_the_session_stays(tmp_path):
    a = simulated(tmp_path, mode="suggest")
    table, ranges = a.session.locs, dict(a.session.layers[0].ranges)
    answer = a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True,
                                   "reason": "the image is smeared"})
    assert answer["proposed"]["reason"] == "the image is smeared"
    a.call("set_filter", {"column": "photons", "lo": 500})
    assert a.session.locs is table and a.session.layers[0].ranges == ranges
    assert [p["tool"] for p in a.call("list_proposals")] == ["run_plugin", "set_filter"]
    # trying still works: that is how a suggestion is made
    assert "result" in a.call("run_plugin", {"path": STATISTICS})


def test_a_setting_the_plugin_does_not_have_is_refused_with_the_ones_it_has(tmp_path):
    a = simulated(tmp_path)
    with pytest.raises(ToolError, match="n_timepoints"):
        a.call("run_plugin", {"path": "Analysis/Drift/RCC", "settings": {"windows": 5}})
    with pytest.raises(ToolError, match="no plugin"):
        a.call("run_plugin", {"path": "Analysis/Drift/RCX"})
    with pytest.raises(ToolError, match="takes"):
        a.call("session_state", {"verbose": True})


def test_files_are_written_where_the_user_asks_but_only_data_and_never_in_system_folders(tmp_path):
    """A picture saved where the user chose had been refused as outside the
    output folder (2026-11), and the script written around it overwrote the
    user's pictures."""
    a = simulated(tmp_path)
    a.call("run_plugin", {"path": "File/Export/Image",
                          "settings": {"path": str(tmp_path / "elsewhere" / "view.png")}})
    assert (tmp_path / "elsewhere" / "view.png").is_file()
    with pytest.raises(ToolError, match="writes a file"):
        a.call("run_plugin", {"path": "File/Export/Image"})
    a.call("run_plugin", {"path": "File/Export/Image", "settings": {"path": "view.png"}})
    assert (tmp_path / "out" / "view.png").is_file()
    # never a script or a setting, never in a hidden or a system folder
    for path in (tmp_path / "run.sh", Path.home() / ".zshrc.png",
                 Path.home() / "Library" / "LaunchAgents" / "x.png", Path("/etc/x.png")):
        with pytest.raises(ToolError, match="SMAPpy writes only|hidden|system"):
            a.call("run_plugin", {"path": "File/Export/Image", "settings": {"path": str(path)}})
    exporting = ("steps:\n  - plugin: File/Export/Image\n    values: {path: %s}\n")
    with pytest.raises(ToolError, match="absolute"):
        a.call("run_chain", {"chain": exporting % "chain.png"})
    a.call("run_chain", {"chain": exporting % (tmp_path / "chain.png")})
    assert (tmp_path / "chain.png").is_file()
    assert Path(a.call("save", {"path": "table.h5"})["saved"]).is_file()


def test_a_file_there_is_kept_without_a_window_and_overwritten_only_on_the_users_word(tmp_path):
    a = simulated(tmp_path)
    theirs = tmp_path / "theirs.png"
    theirs.write_bytes(b"the user's picture")
    answer = a.call("run_plugin", {"path": "File/Export/Image", "settings": {"path": str(theirs)}})
    # no window to ask in: kept, and the picture written under the next free name
    assert theirs.read_bytes() == b"the user's picture"
    assert (tmp_path / "theirs_2.png").is_file() and "theirs_2.png" in answer["files"][0]
    # SMAPpy's dialog: the user's click, whatever the model says
    asked = []
    a.ask_overwrite = lambda paths: asked.append(paths) or "cancel"
    with pytest.raises(ToolError, match="cancelled"):
        a.call("run_plugin", {"path": "File/Export/Image",
                              "settings": {"path": str(theirs)}, "confirm": True})
    assert asked and theirs.read_bytes() == b"the user's picture"
    a.ask_overwrite = lambda paths: "overwrite"
    answer = a.call("run_plugin", {"path": "File/Export/Image", "settings": {"path": str(theirs)}})
    assert theirs.read_bytes() != b"the user's picture" and "agreed" in answer["files"][0]
    # written now, it is the session's: written again without asking
    a.ask_overwrite = lambda paths: pytest.fail("asked about a file the session wrote")
    a.call("run_plugin", {"path": "File/Export/Image", "settings": {"path": str(theirs)}})


def test_the_data_is_never_overwritten_and_a_calibration_goes_beside_its_beads(tmp_path):
    """A calibration saved beside its beads had been refused (2026-11)."""
    import shutil
    a = simulated(tmp_path)
    a.ask_overwrite = lambda paths: "overwrite"          # even then
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(a.call("save", {"path": "table.h5"})["saved"], data / "measured.h5")
    a.call("load", {"path": str(data / "measured.h5")})
    a.call("save", {"path": str(data / "measured_drift.h5")})          # beside it: new
    assert (data / "measured_drift.h5").is_file()
    a.call("save", {"path": str(data / "measured_drift.h5")})          # its own, again
    with pytest.raises(ToolError, match="open in the session"):
        a.call("save", {"path": str(data / "measured.h5")})            # the data itself
    from smappy import plugins
    beads = tmp_path / "beads" / "stack1"
    beads.mkdir(parents=True)
    cls = plugins.get("Localize/PSF calibration")
    settings = a._settings(cls, {"stacks": str(beads),
                                 "save_as": str(beads.parent / "stack1_3Dcal.h5")})
    assert a._writes(cls, settings) == [beads.parent / "stack1_3Dcal.h5"]


def test_a_plugins_question_comes_back_before_it_runs_and_confirm_runs_it(tmp_path,
                                                                          monkeypatch):
    a = simulated(tmp_path)
    cls = plugins.get(STATISTICS)
    asking = type("Asking", (cls,), {"preflight": lambda self, ctx, s: "this takes hours"})
    asking.path = STATISTICS
    monkeypatch.setattr(Assistant, "_plugin", lambda self, path: asking)
    answer = a.call("run_plugin", {"path": STATISTICS})
    assert answer["question"] == "this takes hours" and "result" not in answer
    assert "result" in a.call("run_plugin", {"path": STATISTICS, "confirm": True})


def test_session_state_counts_the_blinks_a_grouped_layer_shows(tmp_path):
    a = simulated(tmp_path)
    layer = a.call("session_state")["layers"][0]
    assert layer["grouped"] and layer["rows_are"] == "blinks"
    assert 0 < layer["shown"] <= layer["rows"] < len(a.session.locs)
    tighter = a.call("set_filter", {"column": "photons", "lo": 2000})
    assert tighter["shown"] < layer["shown"]
    a.call("set_grouped", {"on": False})
    assert a.call("session_state")["layers"][0]["rows"] == len(a.session.locs)


def test_a_scan_tries_each_value_and_sets_their_numbers_side_by_side(tmp_path):
    a = simulated(tmp_path)
    scan = a.call("scan", {"path": STATISTICS, "field": "bins", "values": [20, 80]})
    assert [row["bins"] for row in scan["rows"]] == [20, 80]
    assert all("stats.photons.n0" in row for row in scan["rows"])
    assert not a.session.can_undo


def test_figures_and_the_picture_come_back_as_png(tmp_path):
    a = simulated(tmp_path)
    run = a.call("run_plugin", {"path": STATISTICS})
    assert run["figures"]
    made = a.call("figure", {"result": run["result"], "index": 0})
    assert isinstance(made, Image) and made.png.startswith(b"\x89PNG")
    assert a.call("picture", {"pixelsize_nm": 40}).png.startswith(b"\x89PNG")
    with pytest.raises(ToolError, match="no result"):
        a.call("figure", {"result": "r999"})


def test_held_bytes_counts_an_array_once_through_views_and_closures_not_the_shared():
    from smappy.assistant.tools import held_bytes
    big = np.zeros(1_000_000)                  # 8 MB
    view = big[::2]

    def draw():
        return big.sum() + view.sum()
    result = {"plot": draw, "parts": [view, big[10:]], "small": np.zeros(10)}
    assert held_bytes(result) == big.nbytes + 80
    assert held_bytes(result, shared={id(big)}) == 80


def test_heavy_results_are_let_go_past_the_memory_limit_and_can_be_forgotten(
        tmp_path, monkeypatch):
    """Issue #172: fifty kept PSF calibrations, gigabytes each, took a GUI to
    71 GB.  Results are held to MAX_RESULT_BYTES, the newest always kept."""
    from smappy.assistant import tools
    a = simulated(tmp_path)
    monkeypatch.setattr(tools, "held_bytes", lambda result, shared=(): 2 ** 30)
    ids = [a.call("run_plugin", {"path": STATISTICS})["result"] for _ in range(4)]
    assert [k.id for k in a.results] == ids[-2:]          # 2 GB: two of 1 GB
    with pytest.raises(ToolError, match="let go.*run it again"):
        a.call("figure", {"result": ids[0]})
    state = a.call("session_state", {})
    assert state["results_kept"]["n"] == 2
    assert state["results_kept"]["memory_mb"] == 2048
    with pytest.raises(ToolError, match="no kept result r999"):
        a.call("forget_results", {"results": ["r999"]})
    gone = a.call("forget_results", {"results": [ids[-2]]})
    assert gone["forgotten"] == [ids[-2]] and gone["freed_mb"] == 1024
    assert a.call("forget_results", {})["kept_n"] == 0
    monkeypatch.setattr(tools, "held_bytes", lambda result, shared=(): 5 * 2 ** 30)
    one = a.call("run_plugin", {"path": STATISTICS})["result"]
    assert [k.id for k in a.results] == [one]            # over the limit, still kept
    assert a.call("figure", {"result": one}).png.startswith(b"\x89PNG")


def test_a_chain_is_validated_tried_and_saved_where_the_tree_finds_it(tmp_path,
                                                                    monkeypatch):
    a = simulated(tmp_path)
    chain = ("steps:\n  - plugin: Analysis/Measure/Localization Statistics\n"
             "  - plugin: Analysis/Drift/RCC\n    values: {n_timepoints: 5}\n")
    assert a.call("validate_chain", {"chain": chain})["ok"]
    bad = a.call("validate_chain", {"chain": chain.replace("n_timepoints", "windows")})
    assert not bad["ok"] and "n_timepoints" in " ".join(bad["problems"])
    ran = a.call("run_chain", {"chain": chain})
    assert set(ran["steps"]) == {"localization_statistics", "rcc"}
    assert not a.session.can_undo
    monkeypatch.setattr(plugins, "chains_dir", lambda: tmp_path / "chains")
    try:
        a.call("save_chain", {"chain": chain, "name": "Stats and drift"})
        assert "Analysis/Chains/Stats And Drift" in plugins.refs("Analysis/Chains")
    finally:
        monkeypatch.undo()
        plugins.discover(force=True)


def test_a_preset_fills_the_settings_and_the_values_given_beside_it_win(tmp_path):
    """As in the form: the plugin's react fills every setting from the preset.
    It used to be ignored, and Simulate made its demo scene instead."""
    a = Assistant(output=tmp_path / "out", knowledge_folder=tmp_path / "kb")
    a.call("run_plugin", {"path": "File/Simulate/Simulate", "apply": True,
                          "settings": {"preset": "Nuclear pores (Nup96)",
                                       "n_frames": 2000}})
    assert a.session.locs.metadata["structure"] == ["npc"]
    assert a.session.locs.metadata["n_frames"] == 2000


PORES_IN_BLOCK = """
steps:
  - plugin: Analysis/Regions/Segment regions
    values: {circle.shape: ring, circle.min_radius_nm: 55.0, circle.max_radius_nm: 55.0,
             keep: "n_ring >= 4"}
  - block: each pore
    steps:
      - plugin: Analysis/Measure/Circle fit
        values: {scale_nm: 20.0}
"""


def test_a_chain_with_a_block_is_validated_into_the_blocks_steps_and_runs(tmp_path):
    a = Assistant(output=tmp_path / "out", knowledge_folder=tmp_path / "kb")
    a.call("run_plugin", {"path": "File/Simulate/Simulate", "apply": True,
                          "settings": {"preset": "Nuclear pores (Nup96)",
                                       "n_frames": 3000}})
    assert a.call("validate_chain", {"chain": PORES_IN_BLOCK})["ok"]
    bad = a.call("validate_chain", {"chain": PORES_IN_BLOCK.replace("scale_nm", "scale")})
    assert not bad["ok"]
    assert "'each pore'" in " ".join(bad["problems"]) and "scale_nm" in " ".join(bad["problems"])
    ran = a.call("run_chain", {"chain": PORES_IN_BLOCK})
    assert set(ran["steps"]) == {"segment_regions", "each_pore"}
    assert ran["steps"]["each_pore"]["data"]["regions"] > 20


def test_describe_gives_the_fields_by_their_flat_names_and_what_the_form_says(tmp_path):
    a = simulated(tmp_path)
    described = a.call("describe_plugin", {"path": "Analysis/Drift/RCC"})
    assert "n_timepoints: int" in described["fields"]
    assert described["changes_table"] and described["reads"] == "ungrouped"
    assert isinstance(described["form"], dict)
    assert not a.call("describe_plugin", {"path": STATISTICS})["changes_table"]


def test_pages_and_source_are_read_by_path_or_by_dotted_name(tmp_path):
    a = Assistant(output=tmp_path)
    assert "## What it does" in a.call("read_doc", {"path": "Analysis/Drift/RCC"})
    assert "blink" in a.call("read_doc", {"path": "Panels/Glossary"})
    module = a.call("read_source", {"name": "Analysis/Drift/RCC"})
    assert module["file"].endswith("drift_rcc.py")
    function = a.call("read_source", {"name": "smappy.rcc.estimate_drift_rcc"})
    assert function["text"].startswith("def estimate_drift_rcc")
    long = a.call("read_source", {"name": "smappy.session"})
    assert long["next_offset"] == len(long["text"]) < long["length"]
    with pytest.raises(ToolError):
        a.call("read_source", {"name": "os.path"})


# ------------------------------------------------------------------ the index

def test_the_index_holds_every_plugin_and_finds_one_by_what_it_is_for():
    paths = {e.path for e in index.entries()}
    assert set(plugins.refs()) <= paths and "Panels/Glossary" in paths
    assert "Analysis/Drift/RCC" in [e["path"] for e in index.search("drift correction")[:4]]
    assert index.search("drift from beads")[0]["path"] == "Analysis/Drift/Fiducials"
    assert index.search("the and of") == []


def test_purpose_is_the_opening_of_what_it_does_without_markup():
    body = ("## What it does\n\nFinds [drift](https://x.org) in *time*.\n\n"
            "Second.\n\nThird.\n\n## How it works\n\nNo.")
    assert index.purpose(body) == "Finds drift in time. Second."


# -------------------------------------------------------------- the knowledge

def test_notes_are_kept_found_by_their_words_and_never_overwritten(tmp_path):
    first = knowledge.remember(tmp_path, "RCC windows", "Use 10 windows for 5 min.",
                               ["drift"])
    second = knowledge.remember(tmp_path, "RCC windows", "Or 20.")
    knowledge.remember(tmp_path, "Cluster radius", "DBSCAN at 30 nm.")
    assert first != second and first.read_text().count("Use 10") == 1
    found = knowledge.recall(tmp_path, "drift windows")
    assert {n["name"] for n in found[:2]} == {first.stem, second.stem}
    assert knowledge.recall(tmp_path, "dbscan")[0]["title"] == "Cluster radius"
    assert len(knowledge.recall(tmp_path)) == 3
    assert knowledge.forget(tmp_path, first.stem) == first and not first.exists()
    assert knowledge.forget(tmp_path, "../elsewhere") is None


# ---------------------------------------------------------------- the protocol

def _ask(server, method, params=None, ident=1):
    line = json.dumps({"jsonrpc": "2.0", "id": ident, "method": method,
                       "params": params or {}})
    return json.loads(server.handle_line(line))


def test_the_server_answers_initialize_list_and_call_as_mcp_says(tmp_path):
    server = Server(Assistant(output=tmp_path), instructions=INSTRUCTIONS)
    init = _ask(server, "initialize", {"protocolVersion": "2025-06-18",
                                       "clientInfo": {"name": "test"}})["result"]
    assert init["protocolVersion"] == "2025-06-18"
    assert "tools" in init["capabilities"] and init["instructions"]
    assert _ask(server, "initialize", {"protocolVersion": "1999-01-01"}
                )["result"]["protocolVersion"] == "2025-11-25"
    assert server.handle_line(json.dumps(
        {"jsonrpc": "2.0", "method": "notifications/initialized"})) is None
    listed = _ask(server, "tools/list")["result"]["tools"]
    # headless there is no view to move, no window and no menu: `show`,
    # `open_plugin`, `open_window`, the actions, reading the windows and a guide are the GUI's
    assert {t["name"] for t in listed} == set(Assistant.specs()) - {
        "show", "open_plugin", "open_window", "list_actions", "do_action",
        "read_gui", "set_gui", "focus_gui", "write_guide", "read_guide"}
    called = _ask(server, "tools/call", {"name": "list_plugins",
                                         "arguments": {"prefix": "Analysis/Drift"}})
    assert not called["result"]["isError"]
    assert "Analysis/Drift/RCC" in called["result"]["content"][0]["text"]


def test_a_long_page_comes_back_as_its_outline_and_one_section_on_request(tmp_path):
    from smappy.assistant.tools import LONG_PAGE
    a = Assistant(output=tmp_path)
    outline = a.call("read_doc", {"path": "Panels/Render tab"})
    assert len(outline) < LONG_PAGE and "## What it does" in outline
    assert "read_doc(path, section=...)" in outline and "- Controls (" in outline
    controls = a.call("read_doc", {"path": "Panels/Render tab", "section": "controls"})
    assert controls.startswith("## Controls") and "## References" not in controls
    # a phrase under no heading of its own: the section that says it
    said = a.call("read_doc", {"path": "Panels/Render tab", "section": "Copy settings"})
    assert "Copy settings" in said and len(said) < len(outline)
    assert len(a.call("read_doc", {"path": "Panels/Render tab", "section": "all"})) > LONG_PAGE
    # a short page is whole, as before
    short = a.call("read_doc", {"path": "Analysis/Process/Collapse by id"})
    assert "read_doc(path, section=...)" not in short and short.count("\n## ") >= 2
    with pytest.raises(ToolError, match="no section"):
        a.call("read_doc", {"path": "Analysis/Drift/RCC", "section": "zzz-nothing"})


def test_a_refused_call_is_a_tool_error_the_model_reads_not_a_protocol_error(tmp_path):
    server = Server(Assistant(output=tmp_path))
    answer = _ask(server, "tools/call", {"name": "read_doc",
                                         "arguments": {"path": "Analysis/Drift/RCX"}})
    assert answer["result"]["isError"]
    assert "no plugin" in answer["result"]["content"][0]["text"]
    assert _ask(server, "nonsense")["error"]["code"] == -32601
    assert json.loads(server.handle_line("{not json"))["error"]["code"] == -32700


def test_a_real_mcp_client_lists_the_tools_and_gets_a_picture(tmp_path):
    pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def session():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "smappy.assistant.server", "--output", str(tmp_path),
                  "--knowledge", str(tmp_path / "kb")],
            env={**os.environ, "SMAPPY_CONFIG_DIR": str(tmp_path / "config")})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                tools = await client.list_tools()
                await client.call_tool("run_plugin", {"path": "File/Simulate/Simulate",
                                                      "settings": SIMULATION,
                                                      "apply": True})
                picture = await client.call_tool("picture", {"pixelsize_nm": 40})
                return {t.name for t in tools.tools}, picture

    names, picture = anyio.run(session)
    # every tool but those that need the running GUI, which a model would
    # only keep trying (`tool`'s ``needs``)
    gui_only = {n for n, s in Assistant.specs().items() if s.function._needs}
    assert gui_only >= {"show", "open_plugin", "open_window"}
    assert names == set(Assistant.specs()) - gui_only
    assert not picture.is_error and picture.content[0].type == "image"


def test_own_code_is_recorded_in_the_history_and_the_log_with_its_script(tmp_path):
    """Recorded in suggest mode too: it is a record of what was done, not a
    change to the data, and the user should see it in either mode."""
    a = simulated(tmp_path, mode="suggest")
    a.own_code = tmp_path / "assistant" / "own-code.md"
    script = tmp_path / "ratio.py"
    script.write_text("print('ratio of cluster sizes')\n")
    answer = a.call("record_own_code", {
        "what": "ratio of cluster sizes between the halves of the field",
        "why": "Compare groups compares files, not halves of one",
        "used": [CLUSTERS], "script": str(script)})
    entry = a.session.history[-1]
    assert entry["what"] == "own code" and "halves of the field" in entry["text"]
    assert "Compare groups compares files" in entry["text"]
    assert entry["used"] == [CLUSTERS] and entry["script"] == str(script)
    log = Path(answer["file"]).read_text()
    assert "## " in log and f"- built on: {CLUSTERS}" in log
    copy = Path(answer["copy"])
    assert copy.parent == a.own_code.parent / "own-code"
    assert copy.read_text() == script.read_text()
    a.call("record_own_code", {"what": "a figure", "why": "a layout for a paper"})
    assert Path(answer["file"]).read_text().count("\n## ") == 2          # appended
    assert "- built on: no plugin" in Path(answer["file"]).read_text()
    with pytest.raises(ToolError, match="list_plugins"):
        a.call("record_own_code", {"what": "x", "why": "y", "used": ["Analysis/Nope"]})
    with pytest.raises(ToolError, match="why no plugin"):
        a.call("record_own_code", {"what": "x", "why": " "})


def test_the_best_plugins_found_come_with_settings_a_run_takes(tmp_path):
    a = simulated(tmp_path)
    found = a.call("find_plugins", {"query": "find clusters dbscan"})
    sketched = [f for f in found if "settings" in f]
    assert sketched == [f for f in found if f["kind"] == "plugin"]      # every one
    clusters = next(f for f in sketched if f["path"] == CLUSTERS)
    fields = a.call("describe_plugin", {"path": CLUSTERS})["fields"]
    names = [n for n in clusters["settings"] if n != "..."]
    assert names and all(n in fields for n in names)
    # the defaults as given run as they are
    settings = {n: v for n, v in clusters["settings"].items() if n != "..."}
    assert a.call("run_plugin", {"path": CLUSTERS, "settings": settings})["result"]


def test_a_word_the_query_negates_counts_for_nothing():
    """"Without beads" once put the bead plugins above COMET and RCC."""
    assert index.search("drift correction without beads") == index.search("drift correction")
    assert index.search("drift correction, no fiducials or beads") == index.search(
        "drift correction")
    assert index.wanted_words("clusters without noise in the nucleus") == ["clust", "nucleus"]
    top = [e["path"] for e in index.search("drift correction without beads", 4)]
    assert "Analysis/Drift/COMET" in top and "Analysis/Drift/RCC" in top


def test_the_function_index_finds_what_code_of_ones_own_would_rewrite():
    """An agent wrote in numpy which beads to trust and a table collapsed
    per id; the functions that do it are found by the question's words."""
    a = Assistant()
    found = a.call("find_functions", {"queries": [
        "which beads are bad", "combine localizations of a group into one row",
        "link localizations into tracks"]})
    assert [f["query"] for f in found] == ["which beads are bad",
                                           "combine localizations of a group into one row",
                                           "link localizations into tracks"]
    names = [[e["name"] for e in f["found"][:5]] for f in found]
    assert "smappy.beads.select_beads" in names[0]
    assert "smappy.group.combine" in names[1]
    assert "smappy.tracking.link.link_tracks" in names[2]
    beads = next(e for e in found[0]["found"] if e["name"] == "smappy.beads.select_beads")
    assert beads["signature"].startswith("(t, positions, bead, names=None, *, knot=10.0")
    assert beads["doc"] == "Choose the beads and fit the drift they agree on."
    # a name it gives is one read_source takes
    assert "def select_beads" in a.call("read_source", {"name": beads["name"]})["text"]


def test_the_function_index_leaves_out_the_private_the_gui_and_the_plugin_classes():
    from smappy.assistant import functions
    names = [e.name for e in functions.entries()]
    assert not [n for n in names if any(p.startswith("_") for p in n.split("."))]
    assert not [n for n in names if n.startswith(("smappy.gui.", "smappy.assistant."))]
    clusters = [e for e in functions.entries() if e.name.startswith("smappy.plugins.clusters.")]
    assert clusters and all(e.kind == "function" for e in clusters)
    assert "smappy.plugins.clusters.dbscan" in {e.name for e in clusters}


def test_a_docstrings_first_sentence_is_not_its_first_line_nor_cut_at_an_abbreviation():
    from smappy.assistant.functions import first_sentence
    assert first_sentence("Each bead's offset\nand one spline.  Then more.") == \
        "Each bead's offset and one spline."
    assert first_sentence("Voronoi (Levet et al. 2015), e.g. this.  Next") == \
        "Voronoi (Levet et al. 2015), e.g. this."
    assert first_sentence("A label per point, 1, 2, ...; -1 none.\n\nMore.") == \
        "A label per point, 1, 2, ...; -1 none."


def test_the_function_index_imports_nothing_it_lists():
    """Parsed, never imported: torch and the GUI stay unloaded."""
    import subprocess

    import smappy
    code = ("import sys; from smappy.assistant import functions; "
            "assert functions.search('which beads are bad'); "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('smappy', 'numpy', 'scipy', 'torch', 'PySide6')))")
    env = {**os.environ, "PYTHONPATH": str(Path(smappy.__file__).parents[1])}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True).stdout
    assert eval(out) == ["smappy", "smappy.assistant", "smappy.assistant.functions",
                         "smappy.assistant.index"]


def test_the_instructions_put_the_plugins_first_and_name_tools_that_exist():
    assert "Plugins first" in INSTRUCTIONS
    for name in ("find_plugins", "find_functions", "record_own_code", "run_plugin",
                 "validate_chain"):
        assert name in INSTRUCTIONS and name in Assistant.specs()


def test_the_instructions_fit_where_claude_code_cuts_them_with_the_guis_note():
    """Claude Code keeps the first 4096 characters of a server's
    instructions; the GUI's note and where the code is had been cut off."""
    pytest.importorskip("PySide6")
    from smappy.assistant.tools import INSTRUCTIONS_LIMIT, source_note
    from smappy.gui.assistant_server import GUI_NOTE
    # a Windows user's site-packages is longer than this checkout's path
    margin = 120
    assert len(INSTRUCTIONS + source_note() + GUI_NOTE) + margin <= INSTRUCTIONS_LIMIT


def test_find_plugins_takes_several_phrasings_and_answers_with_the_sentences(tmp_path):
    a = Assistant(output=tmp_path)
    hits = a.call("find_plugins", {"queries": ["drift from selected origamis",
                                               "undrift from picked"]})
    top = hits[0]
    assert top["path"] == "Analysis/Drift/Fiducials" and top["found_by"] == 2
    assert top["matches"] and "settings" in top
    assert a.call("find_plugins", {"query": "Ripley's K"})[0]["path"] == \
        "Analysis/Measure/Spatial statistics"
    with pytest.raises(ToolError, match="queries"):
        a.call("find_plugins", {})


def test_the_assistants_folder_holds_the_plugin_catalog(tmp_path):
    from smappy.assistant import launch
    launch.prepare_folder(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "@@" not in text
    assert "\nAnalysis/Drift/RCC [RCC drift correction]: " in text


def test_a_missing_tool_is_noted_for_the_developers_and_goes_with_a_bug_report(tmp_path):
    import zipfile
    from smappy import diagnostics
    from smappy.assistant import knowledge
    a = Assistant(output=tmp_path, knowledge_folder=tmp_path / "kb")
    assert a.missing_tools == knowledge.missing_tools_file()     # in the config folder
    noted = a.call("note_missing_tool", {
        "asked": "open the analysis plugin",
        "workaround": "proposed a run, whose button opened it",
        "tool": "open a plugin's window filled in"})
    text = Path(noted["file"]).read_text()
    assert "## " in text and "open a plugin's window filled in" in text
    assert "- asked: open the analysis plugin" in text and "- SMAPpy " in text
    a.call("note_missing_tool", {"asked": "b", "workaround": "c", "tool": "d"})
    assert Path(noted["file"]).read_text().count("\n## ") == 2   # appended
    with zipfile.ZipFile(diagnostics.bug_report(tmp_path / "report.zip")) as z:
        assert "open the analysis plugin" in z.read("assistant-missing-tools.md").decode()
    Path(noted["file"]).unlink()


def test_a_choice_is_taken_by_its_value_or_its_label_and_an_unknown_one_refused(tmp_path):
    from smappy import plugins
    from smappy.batch import _flat_specs
    a = Assistant(output=tmp_path, knowledge_folder=tmp_path / "kb")
    assert a.settings_for("Analysis/Regions/Segment regions",
                          {"method": "circle"}).method == "circle"
    spec = _flat_specs(plugins.get("Analysis/Regions/Segment regions").specs())["method"]
    choices = spec.info.choices() if callable(spec.info.choices) else spec.info.choices
    value, label = next((v, l) for v, l in choices if v != l)
    assert a.settings_for("Analysis/Regions/Segment regions",
                          {"method": label.upper()}).method == value
    with pytest.raises(ToolError, match="method: no 'nonsense'"):
        a.settings_for("Analysis/Regions/Segment regions", {"method": "nonsense"})


def test_describe_lists_the_names_a_preset_may_take_so_none_is_guessed(tmp_path):
    a = Assistant(output=tmp_path, knowledge_folder=tmp_path / "kb")
    options = a.call("describe_plugin", {"path": "File/Simulate/Simulate"})["options"]
    assert "Nuclear pores (Nup96)" in options["preset"]


def test_the_state_says_where_the_running_code_is_and_its_version(tmp_path):
    """A coding agent was not told where an installed SMAPpy's code is, and
    grepping it is what it is best at."""
    import smappy
    from smappy.assistant.tools import source_note
    a = Assistant(output=tmp_path, knowledge_folder=tmp_path / "kb")
    state = a.call("session_state")["smappy"]
    folder = Path(state["source"])
    assert folder == Path(smappy.__file__).resolve().parent
    assert (folder / "plugins" / "drift_rcc.py").exists() and state["version"]
    assert str(folder) in source_note() and f"v{state['version']}" in source_note()


# ------------------------------------------------------------ images and layers

def _image_file(tmp_path, frames=1):
    import numpy as np
    import tifffile
    path = tmp_path / "wf.tif"
    tifffile.imwrite(path, np.arange(frames * 16, dtype=np.uint16).reshape(frames, 4, 4),
                     imagej=True, resolution=(10, 10),
                     metadata={"unit": "um", "axes": "TYX"})
    return path


def test_load_opens_an_image_as_a_source_and_refuses_a_stack_as_raw_data(tmp_path):
    a = simulated(tmp_path)
    layers = len(a.session.layers)
    answer = a.call("load", {"path": str(_image_file(tmp_path))})
    assert [im["pixel_nm"] for im in answer["images"]] == [100.0]
    assert len(a.session.layers) == layers                 # a source, in no layer
    assert "wf.tif" in [im["name"] for im in a.call("session_state")["images"]]
    many = tmp_path / "movie"
    many.mkdir()
    timelapse = str(_image_file(many, frames=60))
    with pytest.raises(ToolError, match="raw camera data.*open_as='image'"):
        a.call("load", {"path": timelapse})
    # said to be an image, it is one, whatever its frames
    answer = a.call("load", {"path": timelapse, "open_as": "image"})
    assert [im["frames"] for im in answer["images"]] == [60]


def test_set_layer_shows_an_image_in_a_new_layer_in_green_and_sets_render_settings(tmp_path):
    a = simulated(tmp_path)
    a.call("load", {"path": str(_image_file(tmp_path))})
    n = len(a.session.layers)
    answer = a.call("set_layer", {"layer": n, "image": "wf.tif", "lut": "green",
                                  "contrast": 2})
    layer = a.session.layers[n]
    assert answer["layer"] == n and layer.is_image and layer.image.name == "wf.tif"
    assert layer.display.lut == "green" and layer.display.contrast == 2.0
    a.call("set_layer", {"layer": 0, "render": {"mode": "gauss", "sigma": 15,
                                                "sigma_settings.factor": 1.5}})
    settings = a.session.layers[0].state.settings
    assert (settings.mode, settings.sigma, settings.sigma_settings.factor) == ("gauss", 15, 1.5)
    with pytest.raises(ToolError, match="unknown LUT"):
        a.call("set_layer", {"layer": 0, "lut": "purple"})
    with pytest.raises(ToolError, match="has no 'nope'"):
        a.call("set_layer", {"layer": 0, "render": {"nope": 1}})
    with pytest.raises(ToolError, match="shows localizations"):
        a.call("set_layer", {"layer": 0, "image": "wf.tif"})


def test_in_suggest_mode_loading_an_image_and_colouring_a_layer_are_proposals(tmp_path):
    a = simulated(tmp_path, mode="suggest")
    path = str(_image_file(tmp_path))
    a.call("load", {"path": path})
    a.call("set_layer", {"layer": 0, "lut": "green"})
    assert not any(im.name == "wf.tif" for im in a.session.images)
    assert a.session.layers[0].get_display().lut != "green"
    assert [p["tool"] for p in a.call("list_proposals")] == ["load", "set_layer"]
    for proposal in a.proposals:                  # the user's yes makes them
        a.carry_out(proposal.id)
    assert any(im.name == "wf.tif" for im in a.session.images)
    assert a.session.layers[0].get_display().lut == "green"


# ---------------------------------------------------------- the drawn ROI

def test_the_drawn_roi_is_reported_apart_from_the_roi_managers_and_set_by_a_tool(tmp_path):
    a = simulated(tmp_path)
    state = a.call("session_state")
    assert state["roi"] is None and state["roi_manager_rois"] == 0
    (x0, x1), (y0, y1) = state["extent_nm"]["x"], state["extent_nm"]["y"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    drawn = a.call("set_roi", {"kind": "rect",
                               "points": [[x0, y0], [cx, cy]]})["roi"]
    assert drawn["kind"] == "rect" and drawn["corners"][1] == [round(cx, 1), round(cy, 1)]
    whole = state["layers"][0]["shown"]
    assert 0 < drawn["shown_in_roi"][0] < whole
    assert a.call("session_state")["roi"]["shown_in_roi"][0] == drawn["shown_in_roi"][0]
    circle = a.call("set_roi", {"kind": "circle", "points": [[cx, cy]],
                                "radius": (x1 - x0) / 10})["roi"]
    assert circle["radius"] == round((x1 - x0) / 10, 1)
    with pytest.raises(ToolError, match="radius"):
        a.call("set_roi", {"kind": "circle", "points": [[cx, cy]]})
    # an ellipse, kept in the ROI manager as an ellipse it edits
    answer = a.call("set_roi", {"kind": "ellipse", "points": [[cx, cy]],
                                "axes": [(x1 - x0) / 8, (x1 - x0) / 16], "tilt": 20, "keep": True})
    assert answer["roi"]["kind"] == "ellipse" and answer["kept"]["shape"] == "ellipse"
    assert a.call("session_state")["roi_manager_rois"] == 1
    with pytest.raises(ToolError, match="axes"):
        a.call("set_roi", {"kind": "ellipse", "points": [[cx, cy]]})
    assert a.call("set_roi", {"clear": True})["roi"] is None
    assert a.session.roi is None


def test_set_roi_is_a_proposal_in_suggest_mode_headless(tmp_path):
    a = simulated(tmp_path, mode="suggest")
    answer = a.call("set_roi", {"kind": "rect", "points": [[0, 0], [1000, 1000]]})
    assert "proposed" in answer and a.session.roi is None


def test_read_values_reads_the_rows_inside_the_drawn_roi(tmp_path):
    a = simulated(tmp_path)
    a.call("set_grouped", {"on": False})
    state = a.call("session_state")
    (x0, x1), (y0, y1) = state["extent_nm"]["x"], state["extent_nm"]["y"]
    xm = (x0 + x1) / 2
    a.call("set_roi", {"kind": "rect", "points": [[x0, y0], [xm, y1]]})
    read = a.call("read_values", {"columns": ["frame", "x_nm"]})
    locs = a.session.locs
    inside = ((locs["x_nm"] >= x0) & (locs["x_nm"] <= xm)
              & (locs["y_nm"] >= y0) & (locs["y_nm"] <= y1)
              & a.session.layers[0].filter.mask)
    assert read["rows"] == int(inside.sum()) and "drawn" in read["from"]
    frames = read["columns"]["frame"]
    assert frames["n"] == read["rows"]
    assert sum(frames["histogram"]["counts"]) == read["rows"]
    assert read["columns"]["x_nm"]["max"] <= xm
    everything = a.call("read_values", {"columns": ["frame"], "where": "all"})
    assert everything["rows"] == len(locs)
    with pytest.raises(ToolError, match="no attribute"):
        a.call("read_values", {"columns": ["nonsense"]})
    picture = a.call("read_values", {"columns": ["frame"], "plot": True})
    assert isinstance(picture, Image) and picture.png.startswith(b"\x89PNG")
    assert json.loads(picture.caption)["rows"] == read["rows"]


def test_read_values_counts_the_clusters_in_the_drawn_roi(tmp_path):
    a = simulated(tmp_path)
    a.call("run_plugin", {"path": CLUSTERS, "apply": True})
    state = a.call("session_state")
    (x0, x1), (y0, y1) = state["extent_nm"]["x"], state["extent_nm"]["y"]
    xm = (x0 + x1) / 2
    a.call("set_roi", {"kind": "rect", "points": [[x0, y0], [xm, y1]]})
    a.call("set_grouped", {"on": False})
    a.call("set_filter", {"column": "cluster_id", "lo": 1})
    read = a.call("read_values", {"columns": ["cluster_id"]})
    locs = a.session.locs
    x, y, ids = (np.asarray(locs[c]) for c in ("x_nm", "y_nm", "cluster_id"))
    inside = (x >= x0) & (x <= xm) & (y >= y0) & (y <= y1) & (ids >= 1)
    expected = np.unique(ids[inside]).size
    assert expected > 1
    assert read["columns"]["cluster_id"]["n_unique"] == expected


def test_a_try_that_writes_only_into_its_own_folder_runs_in_suggest_mode(tmp_path):
    """A try whose files a next step needs became a proposal, and the
    assistant ran SMAPpy's functions from a script of its own instead, where
    suggest mode could not see it (usage logs, 2026-12).  Its own folder is
    its scratch; a file anywhere else, or an applied run, stays a proposal."""
    a = simulated(tmp_path, mode="suggest")
    own = tmp_path / "assistant"
    assert a.call("session_state")["own_folder"] is None
    # no folder of its own (headless): a try that writes is proposed
    answer = a.call("run_plugin", {"path": "File/Export/Image",
                                   "settings": {"path": str(own / "view.png")}})
    assert "proposed" in answer and not (own / "view.png").exists()
    a.own_folder = lambda: own              # as the GUI's server sets it
    assert a.call("session_state")["own_folder"] == str(own)
    answer = a.call("run_plugin", {"path": "File/Export/Image",
                                   "settings": {"path": str(own / "view.png")}})
    assert "proposed" not in answer and (own / "view.png").is_file()
    elsewhere = tmp_path / "data" / "view.png"
    answer = a.call("run_plugin", {"path": "File/Export/Image",
                                   "settings": {"path": str(elsewhere)}})
    assert "proposed" in answer and not elsewhere.exists()
    answer = a.call("run_plugin", {"path": "File/Export/Image", "apply": True,
                                   "settings": {"path": str(own / "applied.png")}})
    assert "proposed" in answer and not (own / "applied.png").exists()
    chain = "steps:\n  - plugin: File/Export/Image\n    values: {path: %s}\n"
    a.call("run_chain", {"chain": chain % (own / "chain.png")})
    assert (own / "chain.png").is_file()
    assert "proposed" in a.call("run_chain", {"chain": chain % (tmp_path / "chain.png")})
