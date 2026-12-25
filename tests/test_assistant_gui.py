"""The assistant's tools from the running GUI: the socket, the queue, the pane
and ``smappy-mcp --attach``."""
import functools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from smappy.assistant import attach  # noqa: E402

SIMULATION = {"n_frames": 5000}


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class Viewer:
    """The 2D view as `RenderViewer` is, without a window."""

    def __init__(self):
        self.box = ((0.0, 4000.0), (0.0, 3000.0))

    def frame(self, xrange, yrange):
        self.box = (tuple(xrange), tuple(yrange))

    def reset(self):
        self.box = ((0.0, 20000.0), (0.0, 15000.0))

    def current(self):
        (x0, x1), _ = self.box
        return (*self.box, (x1 - x0) / 800)


def wait_for(condition, seconds=10.0):
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def server(app, tmp_path):
    from smappy.gui.assistant_server import AssistantServer
    from smappy.session import Session
    made = AssistantServer(Session(), Viewer(), registry=tmp_path / "gui")
    made.assistant.knowledge = tmp_path / "kb"
    yield made
    made.stop()


def simulate(server):
    """Data to work on, made straight on the session: not through a panel,
    whose run would end after this returns."""
    a = server.assistant
    (mode, a.mode), (runner, a.runner) = (a.mode, "act"), (a.runner, None)
    a.call("run_plugin", {"path": "File/Simulate/Simulate", "settings": SIMULATION,
                          "apply": True})
    a.mode, a.runner = mode, runner


class Client:
    """A client on the GUI's socket, in this thread: the server's queue runs
    while it waits."""

    def __init__(self, address):
        from PySide6.QtNetwork import QLocalSocket
        self.socket = QLocalSocket()
        self.socket.connectToServer(address)
        assert wait_for(lambda: self.socket.state() == QLocalSocket.ConnectedState)
        self.buffer = b""
        self.n = 0

    def send(self, method, params=None):
        self.n += 1
        message = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}
        self.socket.write((json.dumps(message) + "\n").encode())
        self.socket.flush()
        return self.n

    def answer(self, seconds=30.0):
        def complete():
            self.buffer += bytes(self.socket.readAll().data())
            return b"\n" in self.buffer
        assert wait_for(complete, seconds), "no answer"
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def call(self, name, arguments=None):
        self.send("tools/call", {"name": name, "arguments": arguments or {}})
        return self.answer()["result"]


# ------------------------------------------------------------------ the socket

def test_a_client_on_the_socket_gets_the_tools_and_each_call_runs_on_the_gui_thread(
        server, tmp_path, monkeypatch):
    assert server.start() and server.listening
    entries = attach.listening(tmp_path / "gui")
    assert [e["server"] for e in entries] == [server.address]
    threads = []
    original = type(server.assistant).session_state

    @functools.wraps(original)          # keeps the mark that makes it a tool
    def recorded(self):
        threads.append(threading.current_thread())
        return original(self)
    monkeypatch.setattr(type(server.assistant), "session_state", recorded)
    client = Client(server.address)
    client.send("initialize", {"protocolVersion": "2025-06-18",
                               "clientInfo": {"name": "test", "version": "1"}})
    hello = client.answer()["result"]
    assert "running SMAPpy GUI" in hello["instructions"]
    from smappy.assistant.tools import source_folder
    assert str(source_folder()) in hello["instructions"]      # where its code is
    assert server.client_names() == ["test 1"]
    client.send("tools/list")
    names = {t["name"] for t in client.answer()["result"]["tools"]}
    # no `open_plugin` here: the bare server has no windows to open
    assert {"show", "session_state", "run_plugin"} <= names
    state = json.loads(client.call("session_state")["content"][0]["text"])
    assert state["mode"] == "suggest"
    assert threads == [threading.main_thread()]
    assert server.calls[-1][1:] == ("session_state", True)
    server.stop()
    assert attach.listening(tmp_path / "gui") == []
    assert wait_for(lambda: client.socket.state() != type(client.socket).ConnectedState)


def test_lines_are_answered_in_order_and_one_that_breaks_does_not_stop_the_queue(
        server, monkeypatch):
    server.start()
    client = Client(server.address)

    @functools.wraps(type(server.assistant).list_proposals)
    def broken(self):
        raise RuntimeError("a bug")
    monkeypatch.setattr(type(server.assistant), "list_proposals", broken)
    # three at once, in one write: the queue takes them one per tick
    for name in ("list_proposals", "session_state", "nonexistent"):
        client.send("tools/call", {"name": name, "arguments": {}})
    first, second, third = (client.answer() for _ in range(3))
    assert [a["id"] for a in (first, second, third)] == [1, 2, 3]
    assert first["result"]["isError"] and "a bug" in first["result"]["content"][0]["text"]
    assert not second["result"]["isError"]
    assert third["result"]["isError"]
    client.socket.write(b"not json\n")
    assert client.answer()["error"]["code"] == -32700
    assert not client.call("session_state")["isError"]


def test_the_name_given_to_attach_picks_a_window_by_its_session_or_process():
    entries = [{"session": "cells A", "pid": 11}, {"session": "beads", "pid": 12},
               {"session": "cells B", "pid": 13}]
    assert attach.choose(entries) == entries
    assert attach.choose(entries, "beads") == [entries[1]]
    assert attach.choose(entries, "13") == [entries[2]]
    assert attach.choose(entries, "Cells") == [entries[0], entries[2]]
    assert attach.choose(entries, "nuclei") == []


# ------------------------------------------------------------------ the modes

def test_with_the_gui_attached_view_changes_are_made_in_suggest_mode(server):
    simulate(server)
    a = server.assistant
    assert a.mode == "suggest"
    shown = a.call("set_filter", {"column": "photons", "lo": 500})
    assert shown["filter"]["photons"][0] == 500 and not a.proposals
    a.call("set_grouped", {"on": True})
    assert server.session.layers[0].grouped and not a.proposals
    view = a.call("show", {"x_nm": 1000, "y_nm": 2000, "width_nm": 400})["view"]
    assert view["x_nm"] == [800, 1200] and view["y_nm"] == [1850, 2150]
    assert a.call("show", {"everything": True})["view"]["x_nm"] == [0, 20000]
    with pytest.raises(Exception, match="one of"):
        a.call("show", {"x_nm": 1, "everything": True})
    # a change of the data is still a proposal
    a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True})
    assert [p.tool for p in a.proposals] == ["run_plugin"]


def blinking_table(n):
    import numpy as np
    from smappy.locs import Localizations
    rng = np.random.default_rng(0)
    return Localizations({
        "x_nm": rng.uniform(0, 1e5, n).astype(np.float32),
        "y_nm": rng.uniform(0, 1e5, n).astype(np.float32),
        "frame": np.sort(rng.integers(0, 15000, n)),
        "photons": rng.uniform(100, 900, n).astype(np.float32),
        "xy_err_nm": rng.uniform(5, 60, n).astype(np.float32)}, {"units": "nm"})


def test_a_large_table_grouped_by_the_assistant_is_merged_and_the_answer_waits(server):
    """Set without a word to the session, nobody merged the blinks: 0 rows and
    an empty picture for as long as the assistant asked (usage logs, 2026-12)."""
    from smappy.gui.merging import IN_PLACE, merger_for
    from smappy.gui.render_tab import RenderTab
    session, a = server.session, server.assistant
    tab = RenderTab(session)
    session.show_grouped(0, False)
    session.set_locs(blinking_table(IN_PLACE + 1000))
    session.show_grouped(0, False)
    session.changed("layer")
    assert not tab.grouped.isChecked()
    assert wait_for(lambda: not merger_for(session, tab).busy)

    server.start()
    client = Client(server.address)
    client.send("tools/call", {"name": "set_grouped", "arguments": {"on": True}})
    assert wait_for(lambda: merger_for(session, tab).busy)
    # meanwhile: no count of 0, and no empty picture
    assert tab.grouped.isChecked()
    shown = a.call("session_state")["layers"][0]
    assert shown["rows"] is None and "being merged" in shown["merging"]
    for tool, arguments in (("read_values", {"columns": ["photons"]}), ("picture", {})):
        with pytest.raises(Exception, match="being merged"):
            a.call(tool, arguments)

    answer = json.loads(client.answer()["result"]["content"][0]["text"])
    assert answer["grouped"] and answer["rows_are"] == "blinks" and "merging" not in answer
    assert answer["rows"] == len(session.layers[0].locs) > 0.9 * IN_PLACE
    assert a.call("read_values", {"columns": ["photons"]})["rows"] == answer["shown"]


def test_the_render_tab_shows_the_filter_and_grouping_the_assistant_set(server):
    from smappy.gui.render_tab import RenderTab
    session, a = server.session, server.assistant
    session.set_locs(blinking_table(3000))
    tab = RenderTab(session)
    told = []
    session.on_change(told.append)
    tab.filter._select("xy_err_nm")
    a.call("set_filter", {"column": "xy_err_nm", "hi": 10})
    assert tab.filter.hi.value() == 10
    assert told == ["layer"]                    # what the picture redraws on
    for on in (False, True, False):
        a.call("set_grouped", {"on": on})
        assert tab.grouped.isChecked() == on
    # a number being typed stays: the layer still has the bounds shown
    tab.filter.lo.setText("7")
    session.changed("layer")
    assert tab.filter.lo.text() == "7"
    a.call("set_filter", {"column": "xy_err_nm", "remove": True})
    assert tab.filter.hi.value() is None


def test_headless_there_is_no_show_and_a_filter_stays_a_proposal(tmp_path):
    from smappy.assistant.tools import Assistant
    a = Assistant(mode="suggest", output=tmp_path, knowledge_folder=tmp_path / "kb")
    assert "show" in Assistant.specs() and "show" not in a.tools()
    with pytest.raises(Exception, match="no tool 'show'"):
        a.call("show", {"everything": True})


def test_show_frames_an_roi_of_the_roi_manager_by_its_number(server):
    simulate(server)
    project = server.session.rois
    roi = project.add_roi(next(iter(project.sources)), [5000.0, 6000.0])
    shown = server.assistant.call("show", {"roi": roi.number})["view"]
    half = project.size_nm / 2 + 0.1 * project.size_nm     # the margin
    assert shown["x_nm"] == pytest.approx([5000 - half, 5000 + half], abs=1)
    with pytest.raises(Exception, match="no ROI 99"):
        server.assistant.call("show", {"roi": 99})


# ------------------------------------------------------------------ the pane

@pytest.fixture
def controls(server, app, monkeypatch):
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    monkeypatch.setattr(assistant_pane, "preferences", lambda: dict(assistant_pane.DEFAULTS))
    # never the developer's own Terminal: an assistant open there would be
    # raised by the test, and a start skipped for it
    monkeypatch.setattr(launch, "raise_terminal", lambda: False)
    monkeypatch.setattr(launch, "terminal_running", lambda *a, **k: False)
    made = assistant_pane.AssistantControls(server.session, server)
    yield made
    for window in made._windows.values():
        window.close()


def test_a_proposed_run_opens_filled_in_and_running_it_there_carries_it_out(controls):
    from smappy.gui.assistant_pane import ProposalList
    server = controls.server
    simulate(server)
    listed = ProposalList(controls)
    a = server.assistant
    ident = a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True,
                                  "settings": {"n_timepoints": 7},
                                  "reason": "the structure smears along x"})["proposed"]["id"]
    server.changed.emit()
    assert not listed.empty.isVisibleTo(listed)
    assert listed.text.text() == "Run RCC drift correction"
    # the card is the step written out: why and the values
    assert "the structure smears along x" in listed.why.text()
    assert "n_timepoints = 7" in listed.why.text()
    assert not listed.page.isVisibleTo(listed)          # one: no pager
    window = controls.open_proposal(ident).window()
    assert window.panel.form.value().n_timepoints == 7
    assert a.proposal(ident).status == "opened" and not server.session.can_undo
    # the user changes a setting and runs it from the panel
    settings = window.panel.form.value()
    settings.n_timepoints = 6
    window.panel.form.set(settings)
    window.panel.run()
    assert wait_for(lambda: a.proposal(ident).status == "done", 60)
    done = a.call("list_proposals")[0]
    assert done["ran_with"]["n_timepoints"] == 6 and done["result"].startswith("r")
    assert a.call("figure", {"result": done["result"]})
    assert server.session.can_undo
    assert listed.empty.isVisibleTo(listed)


def test_open_plugin_opens_its_window_filled_in_and_proposes_nothing(controls):
    """"Open Tracking analysis" in a chat: the window, not a proposal to run."""
    a = controls.server.assistant
    assert a.mode == "suggest" and "open_plugin" in a.tools()
    opened = a.call("open_plugin", {"path": "Analysis/Drift/RCC",
                                    "settings": {"n_timepoints": 7}})
    assert opened["opened"] and not a.proposals
    window = controls._windows["Analysis/Drift/RCC"]
    assert window.isVisible() and window.panel.form.value().n_timepoints == 7
    assert not controls.server.session.can_undo          # nothing ran
    with pytest.raises(Exception, match="no plugin"):
        a.call("open_plugin", {"path": "Analysis/Nothing"})


def test_several_proposals_are_paged_the_newest_shown_and_the_next_after_one_goes(
        controls):
    from smappy.gui.assistant_pane import ProposalList
    simulate(controls.server)
    listed = ProposalList(controls)
    a = controls.server.assistant
    ids = [a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True,
                                 "settings": {"n_timepoints": n}})["proposed"]["id"]
           for n in (4, 5, 6)]
    controls.changed.emit()
    assert listed.current == ids[-1] and listed.page.text() == "3 / 3"
    assert listed.page.isVisibleTo(listed) and not listed.next.isEnabled()
    listed.previous.click()
    assert listed.current == ids[1] and "n_timepoints = 5" in listed.why.text()
    listed.dismiss.click()              # dealt with: the next takes its place
    assert listed.current == ids[2] and listed.page.text() == "2 / 2"
    listed.previous.click()
    listed.go.click()                   # Open: the first one's window, filled in
    window = controls._windows["Analysis/Drift/RCC"]
    assert window.panel.form.value().n_timepoints == 4
    assert a.proposal(ids[0]).status == "opened" and "(opened)" in listed.text.text()


def test_a_preset_named_loosely_fills_the_window_and_a_wrong_one_is_refused(controls):
    """"Simulate NPCs" opened Simulate with preset "Nuclear pores", which is
    no preset's name: the form showed it as missing and simulated the demo's
    ring and cross."""
    a = controls.server.assistant
    a.call("open_plugin", {"path": "File/Simulate/Simulate",
                           "settings": {"preset": "nuclear pores"}})
    form = controls._windows["File/Simulate/Simulate"].panel.form.value()
    assert form.preset == "Nuclear pores (Nup96)"
    assert form.components[0].structure.preset == "npc"      # the scene, filled
    with pytest.raises(Exception, match="Nuclear pores \\(Nup96\\)"):
        a.call("open_plugin", {"path": "File/Simulate/Simulate",
                               "settings": {"preset": "mitochondria"}})


def test_a_proposal_is_done_from_the_list_dismissed_and_the_switch_followed(controls):
    from smappy.gui.assistant_pane import ProposalList
    server = controls.server
    simulate(server)
    a = server.assistant
    a.mode = "act"
    controls.show_runs(False)           # applied at once, to have one to undo
    a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True,
                          "settings": {"n_timepoints": 5}})
    listed = ProposalList(controls)
    listed.suggest.setChecked(True)
    assert a.mode == "suggest"
    undo = a.call("undo")["proposed"]["id"]
    other = a.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True})["proposed"]["id"]
    controls.do_proposal(undo)
    assert not server.session.can_undo and a.proposal(undo).status == "done"
    controls.dismiss(other)
    assert a.proposal(other).status == "dismissed" and controls.live() == []
    assert a.mode == "suggest"
    listed.act.setChecked(True)
    assert a.mode == "act"


def test_the_toolbar_button_says_who_is_connected_the_mode_and_what_waits(controls):
    from PySide6.QtWidgets import QWidget
    from smappy.gui.assistant_pane import AssistantButton
    picture = QWidget()
    picture.resize(900, 700)
    picture.show()
    button = AssistantButton(lambda: controls, host=picture)
    button.attach(controls)
    overlay = button.overlay
    assert button.text() == "Assistant \u25be" and not overlay.isVisible()
    controls.server.start()
    client = Client(controls.server.address)
    client.send("initialize", {"clientInfo": {"name": "claude-code", "version": "2"}})
    client.answer()
    assert button.text() == "\u25cf claude-code \u00b7 suggest \u25be"
    simulate(controls.server)
    proposed = client.call("run_plugin", {"path": "Analysis/Drift/RCC", "apply": True})
    ident = json.loads(proposed["content"][0]["text"])["proposed"]["id"]
    # a proposal opens the list, inside the picture's window, top right
    assert overlay.isVisible() and overlay.parent() is picture
    assert overlay.geometry().right() < picture.width() and overlay.y() < 20
    assert button.text().endswith("\u00b7 1 \u25be") and button.styleSheet() == ""
    overlay.collapse()                  # to look at the whole picture first
    assert "bold" in button.styleSheet()        # it still says something waits
    button.toggle()
    assert overlay.isVisible() and button.styleSheet() == ""
    controls.dismiss(ident)             # the last one dealt with: it folds away
    assert not overlay.isVisible() and button.text() == "\u25cf claude-code \u00b7 suggest \u25be"
    picture.close()


def test_start_assistant_brings_a_connected_one_forward_rather_than_a_second(
        controls, monkeypatch):
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    started, raised = [], []
    monkeypatch.setattr(assistant_pane, "preferences",
                        lambda: {**assistant_pane.DEFAULTS, "client": "claude"})
    monkeypatch.setattr(launch, "start", lambda *a, **k: started.append(a) or "started")
    open_terminal = []                  # no terminal of SMAPpy's is open yet
    monkeypatch.setattr(launch, "raise_terminal",
                        lambda: raised.append(1) or bool(open_terminal))
    controls.start()
    assert len(started) == 1 and controls.server.listening
    client = Client(controls.server.address)
    client.send("initialize", {"clientInfo": {"name": "claude-code"}})
    client.answer()
    controls.start()
    assert len(started) == 1 and len(raised) == 2
    assert "connected already" in controls.message


def test_start_in_a_second_window_calls_the_running_assistant_there_and_starts_none(
        controls, monkeypatch):
    from smappy.assistant import attach, launch
    from smappy.gui import assistant_pane
    started = []
    monkeypatch.setattr(assistant_pane, "preferences",
                        lambda: {**assistant_pane.DEFAULTS, "client": "claude"})
    monkeypatch.setattr(launch, "start", lambda *a, **k: started.append(a) or "started")
    monkeypatch.setattr(launch, "terminal_running", lambda *a, **k: True)
    controls.session.rename("second")
    controls.start()
    asked = attach.handover(controls.server.registry)
    assert not started and controls.server.listening
    assert asked["server"] == controls.server.address and asked["session"] == "second"
    assert "comes to this window" in controls.message
    controls.server.stop()


def test_the_windows_an_assistant_can_go_to_are_the_others_that_listen_and_run(tmp_path):
    from smappy.assistant import attach
    where = tmp_path / "gui"
    attach.announce("here", "this one", where, key="a")
    attach.announce("there", "the other", where, key="b")
    gone = json.loads((where / "b.json").read_text())
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (where / "c.json").write_text(json.dumps({**gone, "server": "crashed", "pid": dead.pid}))
    assert [e["session"] for e in attach.others("here", where)] == ["the other"]
    # a hand-over request is not mistaken for a window that listens
    attach.request_handover("there", "the other", where)
    assert {e["server"] for e in attach.listening(where)} == {"here", "there", "crashed"}
    assert attach.handover(where)["server"] == "there"


def test_after_a_restart_start_brings_the_open_terminal_forward_to_reconnect(
        controls, monkeypatch):
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    started = []
    monkeypatch.setattr(assistant_pane, "preferences",
                        lambda: {**assistant_pane.DEFAULTS, "client": "claude"})
    monkeypatch.setattr(launch, "start", lambda *a, **k: started.append(a) or "started")
    monkeypatch.setattr(launch, "raise_terminal", lambda: True)
    controls.start()                    # nobody connected, but its terminal is open
    assert not started and controls.server.listening
    assert "comes to this window in a moment" in controls.message
    controls._check_reconnected()       # and if it does not
    assert "/mcp" in controls.message
    client = Client(controls.server.address)    # it comes late, after /mcp say
    client.send("initialize", {"clientInfo": {"name": "claude-code"}})
    client.answer()
    assert controls.message == ""       # nothing left saying it did not come
    controls.server.stop()


def test_the_first_start_asks_which_assistant_and_where_it_works_and_starts_it(
        controls, monkeypatch, tmp_path):
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    prefs = dict(assistant_pane.DEFAULTS)
    monkeypatch.setattr(assistant_pane, "preferences", lambda: dict(prefs))
    monkeypatch.setattr(assistant_pane, "save_preferences", prefs.update)
    monkeypatch.setattr(launch, "default_folder", lambda: tmp_path / "SMAPpy assistant")
    started = []
    monkeypatch.setattr(launch, "start", lambda key, folder, *a, **k:
                        started.append((key, folder, k["also"])) or "ok")
    controls.start()
    chooser = controls.chooser
    assert chooser.isVisible() and chooser.chosen() == "claude" and not started
    # the default is offered, and kept as "", so that it follows the default
    assert chooser.folder.text() == str(tmp_path / "SMAPpy assistant")
    chooser.buttons["codex"].setChecked(True)
    chooser.start()
    data = controls.server.assistant.output
    assert started == [("codex", tmp_path / "SMAPpy assistant", [data])]
    assert prefs["client"] == "codex" and prefs["folder"] == ""
    assert not chooser.isVisible()
    controls.server.stop()
    # a folder of the user's own is kept, and started in
    prefs["client"] = ""
    controls.start()
    controls.chooser.folder.setText(str(tmp_path / "mine"))
    controls.chooser.start()
    assert prefs["folder"] == str(tmp_path / "mine")
    assert started[-1][1] == tmp_path / "mine"
    controls.server.stop()


def test_the_assistant_starts_in_its_own_folder_with_the_datas_beside_it(tmp_path):
    from smappy.assistant import launch
    work, data = tmp_path / "work", tmp_path / "data"
    data.mkdir()
    launch.start("claude", work, tmp_path / "settings", 4242, run=lambda *a: None,
                 also=[data, work])
    assert work.is_dir()                # made the first time
    name = "start-claude." + ("cmd" if sys.platform.startswith("win") else "sh")
    script = (tmp_path / "settings" / name).read_text(encoding="utf-8")
    assert str(data) in script and script.count("--add-dir") == 2   # the code and the data
    config = tmp_path / "settings" / "mcp-gui.json"
    command = launch.client_command("claude", config, also=[data])
    assert command[command.index(str(data)) - 1] == "--add-dir"
    assert launch.default_folder().name == "SMAPpy assistant"


def test_the_folder_gets_smappys_agents_md_and_a_claude_md_of_the_users_own(tmp_path):
    from smappy.assistant import launch
    from smappy.assistant.tools import source_folder
    work = tmp_path / "work"
    work.mkdir()
    launch.prepare_folder(work)
    agents, claude = work / "AGENTS.md", work / "CLAUDE.md"
    assert str(source_folder()) in agents.read_text(encoding="utf-8")
    assert claude.read_text(encoding="utf-8").startswith("@AGENTS.md")
    # the user's notes are kept; SMAPpy's own file follows the version
    claude.write_text("@AGENTS.md\nour cameras: an iXon\n", encoding="utf-8")
    agents.write_text(agents.read_text(encoding="utf-8").replace("data", "old"),
                      encoding="utf-8")
    launch.prepare_folder(work)
    assert "iXon" in claude.read_text(encoding="utf-8")
    assert "The data" in agents.read_text(encoding="utf-8")
    # a folder of the user's with an AGENTS.md of its own: never written over
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("# my project\n", encoding="utf-8")
    launch.prepare_folder(project)
    assert (project / "AGENTS.md").read_text(encoding="utf-8") == "# my project\n"


def test_the_settings_window_keeps_the_client_and_shows_its_own_command(controls, monkeypatch):
    from smappy.gui import assistant_pane
    kept = {}
    monkeypatch.setattr(assistant_pane, "save_preferences", kept.update)
    window = assistant_pane.AssistantSettings(controls.session, controls)
    assert not window.command.isVisibleTo(window)
    window.client.setCurrentIndex(window.client.findData("command"))
    assert kept["client"] == "command" and window.command.isVisibleTo(window)
    assert not window.pre_allow.isVisibleTo(window) and not window.other.isVisibleTo(window)
    window.client.setCurrentIndex(window.client.findData("claude"))
    assert window.pre_allow.isVisibleTo(window) and not window.command.isVisibleTo(window)
    # one started by hand: what to give it, and only then
    window.client.setCurrentIndex(window.client.findData("manual"))
    assert window.other.isVisibleTo(window) and not window.pre_allow.isVisibleTo(window)
    assert not window.folder.isVisibleTo(window)
    # no terminal of SMAPpy's to close for one started by hand; for Codex,
    # closed at quit unless unticked
    assert not window.close_terminal.isVisibleTo(window)
    window.client.setCurrentIndex(window.client.findData("codex"))
    assert window.close_terminal.isVisibleTo(window) and window.close_terminal.isChecked()
    window.close_terminal.setChecked(False)
    assert kept["close_terminal"] is False
    # the mode it starts in: both choices in sight
    window.start_act.setChecked(True)
    assert kept["mode"] == "act"
    window.start_suggest.setChecked(True)
    assert kept["mode"] == "suggest"
    window.close()


def test_one_started_by_hand_is_listened_for_and_nothing_is_started(controls, monkeypatch):
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    monkeypatch.setattr(assistant_pane, "preferences",
                        lambda: {**assistant_pane.DEFAULTS, "client": "manual"})
    started = []
    monkeypatch.setattr(launch, "start", lambda *a, **k: started.append(a))
    controls.start()
    assert controls.server.listening and not started
    assert "Start your assistant" in controls.message
    controls.server.stop()


def test_the_output_folder_follows_the_first_file_until_the_user_sets_one(server, tmp_path):
    simulate(server)
    a = server.assistant
    # a simulation is no file on disk: not "." beside its label, but home
    assert a.output == Path.home()
    a.mode = "act"
    server.set_output(str(tmp_path / "out"))
    assert a.output == tmp_path / "out" and server.output_pinned
    saved = Path(a.call("save", {"path": "x.h5"})["saved"])
    server.set_output(None)
    server.session.load(saved)
    assert not server.output_pinned and a.output == saved.parent


# ------------------------------------------------------------- starting one

def test_claude_code_starts_with_the_server_on_its_command_line(tmp_path, monkeypatch):
    from smappy.assistant import launch
    monkeypatch.delenv("PYTHONPATH", raising=False)
    config = launch.write_config(tmp_path / "settings", pid=4242)
    entry = json.loads(config.read_text())["mcpServers"]["smappy-gui"]
    assert entry == {"command": sys.executable,
                     "args": ["-m", "smappy.assistant.server", "--attach", "4242"]}
    from smappy.assistant.tools import source_folder
    assert launch.client_command("claude", config) == [
        "claude", "--mcp-config", str(config), "--add-dir", str(source_folder()),
        "--allowedTools", "mcp__smappy-gui"]
    assert "--allowedTools" not in launch.client_command("claude", config, pre_allow=False)
    codex = launch.client_command("codex", config)
    assert codex[0] == "codex" and f'mcp_servers.smappy_gui.command={json.dumps(sys.executable)}' in codex
    own = launch.client_command("command", config, own="agent --mcp {config} -- {server}")
    assert own.startswith("agent --mcp ") and own.endswith("--attach 4242")
    with pytest.raises(ValueError, match="braces"):
        launch.client_command("command", config, own="agent {nonsense}")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="a shell script; Windows runs a .cmd")
def test_the_terminal_offers_to_install_a_missing_client_and_welcomes_the_user(tmp_path):
    from smappy.assistant import launch
    ran = []
    line = launch.start("claude", tmp_path / "work dir", tmp_path / "settings", 4242,
                        bounds=(10, 20, 500, 800), run=ran.append)
    assert "started" in line
    file = tmp_path / "settings" / "start-claude.sh"
    script = file.read_text()
    assert "cd '" + str(tmp_path / "work dir") + "'" in script
    assert "Install it now? [Y/n]" in script and "claude.ai/install.sh | bash" in script
    assert "Ask here what you need:" in script
    assert script.rstrip().split("\n")[-1].startswith("exec claude --mcp-config ")
    if sys.platform == "darwin":
        assert ran[0][0] == "osascript" and "{10, 20, 500, 800}" in ran[0][2]
    # not installed, and the user says no: nothing is installed, and they are
    # told the one line that would.  (Answered, never left to the default yes:
    # a test must not reach a real installer.)
    assert (tmp_path / "work dir").is_dir()    # the start made it
    empty = tmp_path / "bin"
    empty.mkdir()
    out = subprocess.run(["/bin/sh", str(file)], input="n\n", capture_output=True,
                         text=True, env={"PATH": str(empty), "HOME": str(tmp_path)})
    assert out.returncode == 1
    assert "Claude Code is not installed on this computer yet." in out.stdout
    assert "Not installed." in out.stdout and "claude.ai/install.sh" in out.stdout
    # installed: the welcome, then the client
    fake = empty / "claude"
    fake.write_text("#!/bin/sh\necho CLAUDE \"$@\"\n")
    fake.chmod(0o755)
    out = subprocess.run(["/bin/sh", str(file)], capture_output=True, text=True,
                         env={"PATH": f"{empty}:/bin:/usr/bin", "HOME": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert "Ask here what you need:" in out.stdout and "CLAUDE --mcp-config" in out.stdout


@pytest.mark.skipif(sys.platform.startswith("win"), reason="a shell script; Windows runs a .cmd")
def test_quitting_the_last_smappy_ends_the_assistant_and_no_other_program(tmp_path):
    from smappy.assistant import launch
    settings = tmp_path / "settings"
    launch.start("claude", tmp_path / "work", settings, 4242, run=lambda *a, **k: None)
    record = launch.pid_file(settings)
    assert not record.exists()          # written by the script, as it starts the client
    fake = tmp_path / "bin" / "claude"  # a client that runs until it is ended
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nwhile :; do sleep 0.05; done\n")
    fake.chmod(0o755)
    # a session of its own, as a terminal gives it
    client = subprocess.Popen(["/bin/sh", str(settings / "start-claude.sh")],
                              env={"PATH": f"{fake.parent}:/bin:/usr/bin",
                                   "HOME": str(tmp_path)},
                              stdout=subprocess.DEVNULL, start_new_session=True)
    try:
        end = time.monotonic() + 10
        while not record.exists() and time.monotonic() < end:
            time.sleep(0.05)
        assert int(record.read_text().split()[0]) == client.pid    # exec kept it
        time.sleep(0.2)                 # the exec done: its command line the client's
        # another window's Start finds it running, and moves it rather than
        # starting a second
        assert launch.terminal_running(settings)
        assert launch.close_terminal(settings)
        assert client.wait(timeout=10) != 0 and not record.exists()
        assert not launch.terminal_running(settings)
        assert not launch.close_terminal(settings)      # once
    finally:
        if client.poll() is None:
            client.kill()
    # a number taken by another program since: left alone
    record.write_text(f"{os.getpid()} /dev/none\n")
    assert not launch.terminal_running(settings)
    assert not launch.close_terminal(settings)


def test_the_windows_script_is_read_in_utf8_keeps_its_percent_signs_and_returns_from_npm(
        tmp_path, monkeypatch):
    from smappy.assistant import launch
    monkeypatch.setattr(sys, "platform", "win32")
    folder = tmp_path / "Jürgen 100%"
    ran = []
    launch.start("codex", folder, tmp_path / "settings", 4242,
                 run=lambda command, **k: ran.append(command))
    written = (tmp_path / "settings" / "start-codex.cmd").read_bytes()
    # cmd reads a batch file in the OEM code page until told otherwise
    lines = written.decode("utf-8").split("\r\n")
    assert lines[:3] == ["@echo off", "chcp 65001 >nul",
                         'cd /d "' + str(folder)[:-1] + '%%"']
    assert b"\r\r\n" not in written
    # npm is npm.cmd: without call the script ends inside it
    assert "call npm install -g @openai/codex" in lines
    assert lines[-2].startswith("codex -c ")
    # started directly, in a console of its own, so that its process is known
    # and quitting SMAPpy can close it (`launch.close_terminal`)
    assert ran[0][:2] == ["cmd", "/k"] and "title SMAPpy assistant" in lines


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="cmd.exe runs it")
def test_cmd_runs_the_start_script_in_a_folder_named_with_an_umlaut_and_a_percent_sign(tmp_path):
    from smappy.assistant import launch
    folder = tmp_path / "Jürgen 100%"
    folder.mkdir()
    # a command of the user's own, `cd`, prints where the script went
    launch.start("command", folder, tmp_path / "settings", 4242, own="cd",
                 run=lambda command: None)
    out = subprocess.run(["cmd", "/c", str(tmp_path / "settings" / "start-command.cmd")],
                         capture_output=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert str(folder) in out.stdout.decode("utf-8").splitlines()


def test_for_the_claude_app_the_server_goes_into_the_folders_mcp_json(tmp_path):
    from smappy.assistant import launch
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    ran = []
    if sys.platform.startswith("linux"):
        with pytest.raises(RuntimeError):
            launch.start("claude-app", tmp_path, tmp_path / "s", 4242, run=ran.append)
    else:
        line = launch.start("claude-app", tmp_path, tmp_path / "s", 4242, run=ran.append)
        assert "Code session" in line
    servers = json.loads((tmp_path / ".mcp.json").read_text())["mcpServers"]
    assert set(servers) == {"other", "smappy-gui"}
    # no process number: the file outlives this SMAPpy
    assert servers["smappy-gui"]["args"][-1] == "--attach"


# --------------------------------------------------------- smappy-mcp --attach

def _attach(*args):
    return subprocess.Popen([sys.executable, "-m", "smappy.assistant.server", "--attach",
                             *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=dict(os.environ))


@pytest.mark.slow
def test_smappy_mcp_attach_forwards_a_client_to_the_running_window(server, tmp_path,
                                                                     monkeypatch):
    # the forwarder reads the registry from the configuration folder
    monkeypatch.setattr(server, "registry", None)
    server.start()
    process = _attach()
    lines = []
    reader = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
    reader.start()
    for n, (method, params) in enumerate((
            ("initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "fwd"}}),
            ("tools/call", {"name": "session_state", "arguments": {}})), 1):
        process.stdin.write((json.dumps({"jsonrpc": "2.0", "id": n, "method": method,
                                         "params": params}) + "\n").encode())
    process.stdin.flush()
    assert wait_for(lambda: len(lines) >= 2, 60), process.stderr.read1(4000)
    hello, state = (json.loads(line) for line in lines[:2])
    assert hello["result"]["serverInfo"]["name"] == "smappy"
    assert json.loads(state["result"]["content"][0]["text"])["mode"] == "suggest"
    assert server.client_names() == ["fwd"]
    process.stdin.close()               # the client went: the forwarder ends
    assert wait_for(lambda: process.poll() is not None, 20)
    assert process.returncode == 0
    assert wait_for(lambda: not server.clients)
    server.stop()                       # while the registry is the configuration's


@pytest.mark.slow
def test_the_forwarder_outlives_smappy_and_attaches_again_when_it_is_back(
        server, monkeypatch):
    """Quitting SMAPpy left the client's forwarder dead -- and Python aborting
    as it went.  Now the client is told SMAPpy is gone, and goes on once a
    SMAPpy listens again."""
    from smappy.gui.assistant_server import AssistantServer
    monkeypatch.setattr(server, "registry", None)
    server.start()
    process = _attach()
    lines = []
    threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True).start()

    def ask(n, method, params):
        process.stdin.write((json.dumps({"jsonrpc": "2.0", "id": n, "method": method,
                                         "params": params}) + "\n").encode())
        process.stdin.flush()
        assert wait_for(lambda: len(lines) >= n, 60), process.stderr.read1(4000)
        return json.loads(lines[n - 1])

    ask(1, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "fwd"}})
    call = {"name": "session_state", "arguments": {}}
    assert not ask(2, "tools/call", call)["result"]["isError"]
    server.stop()                       # SMAPpy quits
    gone = ask(3, "tools/call", call)["result"]
    assert gone["isError"] and "not running" in gone["content"][0]["text"]
    assert process.poll() is None       # still there for the client
    again = AssistantServer(server.session, parent=None)
    again.start()                       # SMAPpy is back
    assert wait_for(lambda: again.client_names() == ["fwd"], 20)
    back = ask(4, "tools/call", call)["result"]
    assert not back["isError"] and len(lines) == 4   # the replayed hello not seen
    process.stdin.close()
    assert wait_for(lambda: process.poll() is not None, 20)
    assert process.returncode == 0      # not an abort
    again.stop()


@pytest.mark.slow
def test_the_assistant_moves_to_the_window_that_asks_and_is_told_where_it_is(
        server, monkeypatch):
    """Several SMAPpy windows, one assistant: *Start assistant* in another
    window moves it there, the first window staying open, and the model
    reads in the next answer which window it is in now -- and again when
    that window is closed and it goes back."""
    from smappy.gui.assistant_server import AssistantServer
    from smappy.session import Session
    monkeypatch.setattr(server, "registry", None)
    server.session.rename("first")
    server.key = "first"
    server.start()
    process = _attach()
    lines = []
    threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True).start()

    def ask(n, method, params):
        process.stdin.write((json.dumps({"jsonrpc": "2.0", "id": n, "method": method,
                                         "params": params}) + "\n").encode())
        process.stdin.flush()
        assert wait_for(lambda: len(lines) >= n, 60), process.stderr.read1(4000)
        result = json.loads(lines[n - 1])["result"]
        return result.get("content", result)

    def state(content):
        return json.loads(content[-1]["text"])

    ask(1, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "fwd"}})
    call = {"name": "session_state", "arguments": {}}
    second = Session()
    second.rename("second")
    other = AssistantServer(second)
    other.key = "second"
    other.start()
    try:
        here = ask(2, "tools/call", call)
        assert len(here) == 1 and state(here)["window"]["session"] == "first"
        assert state(here)["window"]["other_windows"] == ["second"]
        other.call_assistant_here()
        assert wait_for(lambda: other.client_names() == ["fwd"] and not server.clients, 20)
        assert server.listening             # the first window stays open
        moved = ask(3, "tools/call", call)
        assert state(moved)["window"]["session"] == "second"
        assert "now connected to the SMAPpy window 'second'" in moved[0]["text"]
        assert "no longer to 'first'" in moved[0]["text"]
        assert "started the assistant in this window" in moved[0]["text"]
        assert len(ask(4, "tools/call", call)) == 1     # said once
        other.stop()                        # that window is closed: back to the first
        assert wait_for(lambda: server.client_names() == ["fwd"], 20)
        back = ask(5, "tools/call", call)
        assert state(back)["window"]["session"] == "first"
        assert "'first'" in back[0]["text"] and "which was closed" in back[0]["text"]
    finally:
        process.stdin.close()
        process.wait(timeout=20)
        other.stop()
        server.stop()


@pytest.mark.slow
def test_attach_with_no_window_listening_says_how_to_allow_it(tmp_path):
    process = _attach("no such session")
    _, err = process.communicate(timeout=60)
    assert process.returncode == 1
    assert b"no SMAPpy window" in err



def test_open_window_opens_the_roi_manager_on_an_roi_and_the_3d_view(app, tmp_path):
    """"Open the ROI manager for me": a window that is not a plugin, which
    open_plugin had to refuse (noted as a missing tool, 2026-10-26)."""
    from smappy.assistant.tools import Assistant
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    a = control._assistant().server.assistant
    a.knowledge = tmp_path / "kb"
    simulate(control._assistant().server)
    assert "ROI manager" in a.call("session_state")["windows"]
    project = session.rois
    roi = project.add_roi(next(iter(project.sources)), [5000.0, 6000.0])
    assert a.call("open_window", {"name": "roi manager", "roi": roi.number}) == {
        "opened": "ROI manager", "roi": roi.number}
    manager = control.roi_tab.manager
    assert manager.isVisible() and manager.active == roi.id
    a.call("open_window", {"name": "3D view"})
    assert control.view3d_window is not None and control.view3d_window.isVisible()
    with pytest.raises(Exception, match="no 'mitochondria'.*ROI manager"):
        a.call("open_window", {"name": "mitochondria"})
    with pytest.raises(Exception, match="no ROI 99"):
        a.call("open_window", {"name": "ROI manager", "roi": 99})
    assert not a.proposals
    assert "open_window" not in Assistant(output=tmp_path, knowledge_folder=tmp_path).tools()
    for window in (manager, control.view3d_window, render, control):
        window.close()


# ------------------------------------------------------ the menus' actions

def _control_window(tmp_path):
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    a = control._assistant().server.assistant
    a.knowledge = tmp_path / "kb"
    simulate(control._assistant().server)
    return control, render, a


def test_every_menu_item_is_an_action_or_left_out_with_a_reason(app, tmp_path):
    """What a user can click, the assistant can do -- or someone decided it
    should not and said why (`assistant_actions.LEFT_OUT`)."""
    from smappy.gui.assistant_actions import LEFT_OUT, actions_of, menu_items
    control, render, a = _control_window(tmp_path)
    actions = actions_of(control)
    items = menu_items(control)
    assert "File/Open" in items and "Render/Add image layer" in actions
    assert sorted(set(items) - set(actions) - set(LEFT_OUT)) == []
    assert sorted(set(LEFT_OUT) - set(items)) == []           # nothing stale
    assert {"list_actions", "do_action"} <= set(a.tools())
    for window in (render, control):
        window.close()


def test_every_plugins_window_button_is_an_action_or_a_window_the_assistant_opens():
    from smappy import plugins
    from smappy.gui.assistant_actions import WINDOW_BUTTONS
    named = set()
    for path, ref in plugins.refs().items():
        if ref.root != "builtin":
            continue
        cls = plugins.get(path)
        if getattr(cls, "window", None):
            named.add(cls.window)
        named.update(opener for _, opener in getattr(cls, "window_buttons", ()) or ())
        named.update(opener for _, _, opener in getattr(cls, "part_windows", ()) or ())
    assert "add files" in named
    assert sorted(named - set(WINDOW_BUTTONS)) == []


def test_the_assistant_adds_an_image_and_shows_it_in_a_new_green_layer(app, tmp_path):
    """File > Add, + > image layer, its LUT: the clicks the assistant could not
    make (2026-10-30), made as actions."""
    import numpy as np
    import tifffile
    control, render, a = _control_window(tmp_path)
    session = control.session
    path = tmp_path / "wf.tif"
    tifffile.imwrite(path, np.ones((32, 32), np.uint16), imagej=True,
                     resolution=(10, 10), metadata={"unit": "um"})
    a.mode = "suggest"
    proposed = a.call("do_action", {"name": "File/Add", "arguments": {"path": str(path)}})
    assert proposed["proposed"]["tool"] == "do_action"
    assert not any(im.name == "wf.tif" for im in session.images)
    # what only changes the view is done in suggest mode too
    assert a.call("do_action", {"name": "View/Tab", "arguments": {"name": "Render"}})
    assert control.tabs.tabText(control.tabs.currentIndex()) == "Render"
    a.mode = "act"
    a.call("do_action", {"name": "File/Add", "arguments": {"path": str(path)}})
    layers = len(session.layers)
    assert [im.name for im in session.images if im.name == "wf.tif"] == ["wf.tif"]
    added = a.call("do_action", {"name": "render/add image layer",
                                 "arguments": {"image": "wf.tif"}})
    assert added["answer"] == {"layer": layers, "image": "wf.tif"}
    a.call("set_layer", {"layer": layers, "lut": "green"})
    assert session.layers[layers].get_display().lut == "green"
    with pytest.raises(Exception, match="no argument colour"):
        a.call("do_action", {"name": "Render/Add image layer",
                             "arguments": {"colour": "green"}})
    with pytest.raises(Exception, match="no file"):
        a.call("do_action", {"name": "File/Add", "arguments": {"path": "nowhere.tif"}})
    # a count that leaves it open is never asked of the assistant: the count
    # decides and the answer says so, or open_as says which
    timelapse = tmp_path / "timelapse.tif"
    tifffile.imwrite(timelapse, np.ones((100, 8, 8), np.uint16), imagej=True,
                     resolution=(10, 10), metadata={"unit": "um", "axes": "TYX"})
    control.image_or_stack = lambda *_: pytest.fail("a dialog for the assistant")
    control.fit_file = lambda path: True
    told = a.call("do_action", {"name": "File/Add", "arguments": {"path": str(timelapse)}})
    assert "100 frames, taken as raw data to fit" in told["answer"]
    a.call("do_action", {"name": "File/Add",
                         "arguments": {"path": str(timelapse), "open_as": "image"}})
    assert [im.n_frames for im in session.images if im.name == "timelapse.tif"] == [100]
    for window in (render, control):
        window.close()


# ------------------------------------------------- act mode through the panels

def test_in_act_mode_a_run_goes_through_its_panel_and_is_answered_when_it_ends(controls):
    """Act mode used to run plugins straight on the session: nothing in the
    GUI showed which plugin or settings, no progress, no Stop, the window
    held.  Now the run is the user's own click, watched."""
    server = controls.server
    simulate(server)
    server.assistant.mode = "act"
    server.start()
    client = Client(server.address)
    client.send("initialize", {"clientInfo": {"name": "claude-code"}})
    client.answer()
    # two calls at once: the second waits for the first run's end
    client.send("tools/call", {"name": "run_plugin", "arguments": {
        "path": "Analysis/Drift/RCC", "apply": True, "settings": {"n_timepoints": 6}}})
    client.send("tools/call", {"name": "session_state", "arguments": {}})
    assert wait_for(lambda: "Analysis/Drift/RCC" in controls._windows)
    window = controls._windows["Analysis/Drift/RCC"]
    assert window.isVisible() and window.panel.form.value().n_timepoints == 6
    ran = client.answer(120)
    assert ran["id"] == 2
    answer = json.loads(ran["result"]["content"][0]["text"])
    assert answer["applied"] and answer["changed_table"] and server.session.can_undo
    state = client.answer()
    assert state["id"] == 3 and "RCC" in " ".join(
        json.loads(state["result"]["content"][0]["text"])["undo"])
    server.stop()


def test_a_pinned_plugin_runs_in_its_tab_with_its_section_open(app, tmp_path):
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    controls = control._assistant()
    a = controls.server.assistant
    a.knowledge = tmp_path / "kb"
    a.mode = "act"
    simulate(controls.server)
    path = "Analysis/Measure/Localization Statistics"
    pinned = control._pinned(path)
    assert pinned is not None, "pinned in the shipped GUI's Analysis tab"
    index, tab, instance = pinned
    control.tabs.setCurrentIndex(0)
    outcome = []
    later = a.call("run_plugin", {"path": path, "apply": True})
    later.then(lambda value, why: outcome.append((value, why)))
    assert control.tabs.currentIndex() == index               # its tab in front
    assert tab.open_instance() == instance.id                   # its section open
    assert wait_for(lambda: outcome, 120)
    value, why = outcome[0]
    assert why is None and value["applied"] and value["figures"]
    render.close()
    control.close()


def test_with_the_panels_switched_off_a_run_goes_straight_to_the_session(controls):
    server = controls.server
    simulate(server)
    server.assistant.mode = "act"
    controls.show_runs(False)
    answer = server.assistant.call("run_plugin", {"path": "Analysis/Drift/RCC",
                                                  "apply": True})
    assert isinstance(answer, dict) and answer["applied"] and not controls._windows


def test_the_terminal_goes_beside_the_picture_as_tall_and_narrows_but_never_leaves_the_screen():
    from PySide6.QtCore import QRect
    from smappy.gui.assistant_pane import TERMINAL_MIN, TERMINAL_WIDTH, terminal_column
    screen = QRect(0, 25, 2560, 1415)
    picture = QRect(600, 25, 900, 1000)
    assert terminal_column(picture, screen) == (1500, 25, 1500 + TERMINAL_WIDTH, 1025)
    narrow = QRect(0, 25, 1500 + 400, 1415)            # room for 400 only: narrowed
    assert terminal_column(picture, narrow) == (1500, 25, 1900, 1025)
    tight = QRect(0, 25, 1500 + TERMINAL_MIN - 1, 1415)  # less than the least: over the picture
    left, top, right, bottom = terminal_column(picture, tight)
    assert right == 1500 + TERMINAL_MIN - 1 and right - left == TERMINAL_WIDTH
    assert (top, bottom) == (25, 1025)
    assert terminal_column(None, screen) == (2560 - TERMINAL_WIDTH, 25, 2560, 1440)


def test_on_linux_the_terminal_is_placed_where_its_geometry_option_takes_a_place(monkeypatch):
    from smappy.assistant import launch
    monkeypatch.setattr(launch.shutil, "which", lambda name: name == "xterm")
    command = launch._linux_terminal(Path("/tmp/s.sh"), "t", (1500, 25, 1980, 1025))
    assert command[:3] == ["xterm", "-geometry", "+1500+25"]
    assert launch._linux_terminal(Path("/tmp/s.sh"), "t")[:2] == ["xterm", "-T"]


def test_the_terminals_bounds_are_read_back_for_the_workspace(monkeypatch):
    from smappy.assistant import launch
    monkeypatch.setattr(launch.sys, "platform", "darwin")
    answer = subprocess.CompletedProcess([], 0, stdout="1500, 25, 1980, 1025\n")
    assert launch.terminal_bounds(run=lambda *a, **k: answer) == (1500, 25, 1980, 1025)
    closed = subprocess.CompletedProcess([], 0, stdout="\n")      # Terminal not running
    assert launch.terminal_bounds(run=lambda *a, **k: closed) is None
