"""Plugins from installed packages (an entry point names their folder), and
the optional ones the Plugins menu offers to install (`optional_plugins`)."""
import re
import sys
from pathlib import Path

import pytest

PLUGIN = '''
from dataclasses import dataclass
from smappy.plugins import Plugin, Result, register

@dataclass
class ThingSettings:
    pass

@register("Analysis/Measure/Fake thing")
class Thing(Plugin):
    Settings = ThingSettings
    changes_locs = False

    def run(self, ctx, settings):
        return Result(text="thing")
'''


def fake_distribution(site: Path, name: str, entry: str = "", package: str = "") -> None:
    """``name``'s metadata in ``site``, naming ``entry`` as its plugin folder;
    ``package`` a package whose import fails, so a test sees it was never run."""
    info = site / f"{name}-0.1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n")
    if entry:
        (info / "entry_points.txt").write_text(f"[smappy.plugin_roots]\nthings = {entry}\n")
    if package:
        top = site / package
        top.mkdir()
        (top / "__init__.py").write_text("raise RuntimeError('imported to find its plugins')\n")
        folder = top / "plugins" / "Analysis" / "Measure"
        folder.mkdir(parents=True)
        (folder / "thing.py").write_text(PLUGIN)


@pytest.fixture
def site(tmp_path, monkeypatch):
    from smappy import plugins
    folder = tmp_path / "site"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    yield folder
    monkeypatch.undo()
    import importlib
    importlib.invalidate_caches()
    plugins.discover(force=True)          # the other tests' tree, without the fakes


def test_a_packages_plugin_folder_is_a_root_found_without_importing_the_package(site):
    from smappy import plugins
    fake_distribution(site, "fakethings", "fakepkg.plugins", package="fakepkg")
    roots = plugins.roots()
    labels = [label for label, _ in roots]
    assert ("package fakethings", site / "fakepkg" / "plugins") in roots
    # after the shipped plugins, before the user's own folder, which may shadow it
    assert labels.index("builtin") < labels.index("package fakethings") < labels.index("user")
    refs = plugins.discover(force=True)
    assert refs["Analysis/Measure/Fake thing"].root == "package fakethings"
    assert "fakepkg" not in sys.modules
    assert not [p for p in plugins.problems() if "fakethings" in p.message]


def test_an_entry_point_whose_package_is_gone_is_a_diagnostic_not_an_error(site):
    from smappy import plugins
    fake_distribution(site, "gonethings", "gonepkg.plugins")
    assert not [r for r in plugins.roots() if r[0] == "package gonethings"]
    plugins.discover(force=True)
    (problem,) = [p for p in plugins.problems() if "gonethings" in p.message]
    assert "'gonepkg' is not installed" in problem.message


def test_a_preferences_folder_that_is_the_packages_is_listed_once(site, monkeypatch, tmp_path):
    from smappy import config, plugins
    fake_distribution(site, "fakethings", "fakepkg.plugins", package="fakepkg")
    alias = tmp_path / "alias"
    alias.symlink_to(site / "fakepkg" / "plugins")       # /tmp and /private/tmp, say
    monkeypatch.setattr(config, "plugin_roots", lambda: [alias])
    folders = [Path(d).resolve() for _, d in plugins.roots()]
    assert folders.count((site / "fakepkg" / "plugins").resolve()) == 1
    plugins.discover(force=True)
    assert not [p for p in plugins.problems() if "shadows" in p.message and "fake" in p.message]


def test_an_optional_plugin_is_offered_until_its_distribution_is_installed(site, monkeypatch):
    from smappy import optional_plugins
    entry = optional_plugins.OptionalPlugin(
        name="Fake", group="Analysis/Measure", description="fakes", distribution="fakeoptional",
        extra="fake", homepage="https://example.org")
    monkeypatch.setattr(optional_plugins, "OPTIONAL_PLUGINS", [entry])
    assert optional_plugins.missing() == [entry]
    fake_distribution(site, "fakeoptional")
    import importlib
    importlib.invalidate_caches()
    assert optional_plugins.installed(entry) and optional_plugins.missing() == []


def test_it_installs_with_the_installer_install_pytorch_uses():
    from smappy import optional_plugins
    from smappy.torch_install import installer
    entry = optional_plugins.find("LocMoFit")
    assert optional_plugins.install_command(entry) == [*installer(), "LocMoFitPy"]


def test_every_optional_plugin_is_an_extra_of_its_distribution_so_an_update_keeps_it():
    from smappy import optional_plugins
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    for entry in optional_plugins.OPTIONAL_PLUGINS:
        match = re.search(rf"^{re.escape(entry.extra)}\s*=\s*\[(.*)\]", text, flags=re.M)
        assert match, f"no extra {entry.extra!r} in pyproject.toml for {entry.name}"
        assert re.findall(r'"([A-Za-z0-9._-]+)', match.group(1)) == [entry.distribution]


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_plugins_menu_shows_a_missing_one_at_its_place_and_opens_its_window(
        app, monkeypatch):
    from smappy import optional_plugins
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    entry = optional_plugins.OptionalPlugin(
        name="Fake", group="Analysis/Measure", description="fakes", distribution="fakeoptional",
        extra="fake", homepage="https://example.org")
    monkeypatch.setattr(optional_plugins, "OPTIONAL_PLUGINS", [entry])
    session = Session()
    control = ControlWindow(session, RenderWindow(session))
    control._fill_plugins_menu()

    def submenu(menu, title):
        return next(a.menu() for a in menu.actions() if a.text() == title)

    measure = submenu(submenu(control.plugins_menu, "Analysis"), "Measure")
    names = [a.text() for a in measure.actions()]
    assert "Fake (not installed)" in names                  # at the place it will have
    item = next(a for a in measure.actions() if a.text() == "Fake (not installed)")
    item.trigger()
    window = control._install_windows["Fake"]
    assert window.isVisible() and window.entry is entry
    assert control.open_optional_install(entry) is window             # one per plugin
    window.close()
    control.close()


def _wait_until(app, done, seconds=60):
    import time
    end = time.time() + seconds
    while not done() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert done()


def test_the_window_runs_the_install_and_says_it_is_in_the_menu(app, monkeypatch):
    from smappy import optional_plugins
    from smappy.gui import optional_install
    entry = optional_plugins.find("LocMoFit")
    there = {"yes": False}
    monkeypatch.setattr(optional_install, "installed", lambda e: there["yes"])

    def pretend(e):
        there["yes"] = True                       # what pip would have done
        return [sys.executable, "-c", "print('Successfully installed LocMoFitPy-0.1.0')"]

    monkeypatch.setattr(optional_install, "install_command", pretend)
    window = optional_install.OptionalInstallWindow(entry)
    assert window.install_button.isEnabled() and window.status.text() == ""
    window.install_button.click()
    assert window.install_button.text() == "Stop installing"
    _wait_until(app, lambda: not window.installer.running)
    assert window.status.text() == "LocMoFit is installed: it is in the Plugins menu"
    assert not window.install_button.isEnabled()
    window.close()


def test_a_failed_install_says_its_exit_code_and_pips_last_line(app, monkeypatch):
    from smappy import optional_plugins
    from smappy.gui import optional_install
    entry = optional_plugins.find("LocMoFit")
    monkeypatch.setattr(optional_install, "installed", lambda e: False)
    script = "print('ERROR: No matching distribution found for LocMoFitPy'); raise SystemExit(3)"
    monkeypatch.setattr(optional_install, "install_command",
                        lambda e: [sys.executable, "-c", script])
    window = optional_install.OptionalInstallWindow(entry)
    window.install_button.click()
    _wait_until(app, lambda: not window.installer.running)
    assert window.status.text() == ("the install stopped (exit code 3): "
                                    "ERROR: No matching distribution found for LocMoFitPy")
    assert window.install_button.text() == "Install" and window.install_button.isEnabled()
    window.close()


def test_an_installer_that_cannot_start_ends_rather_than_hanging(app, monkeypatch):
    from smappy.gui.installer import Installer
    installer = Installer()
    lines, codes = [], []
    installer.line.connect(lines.append)
    installer.done.connect(codes.append)
    installer.start(["/no/such/program-for-smappy"], "installing nothing")
    _wait_until(app, lambda: not installer.running, seconds=10)
    assert codes == [-1] and "could not start" in lines[-1]
