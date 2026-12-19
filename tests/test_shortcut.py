"""The desktop icon `smappy-gui --desktop-icon` makes (`smappy.shortcut`)."""
import struct
import sys

import pytest

from smappy import shortcut


def test_the_icon_file_holds_every_size_up_to_256_as_png():
    data = (shortcut.ICONS / "smappy.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind) == (0, 1) and count >= 4
    sides = []
    for i in range(count):
        side, _, _, _, _, _, size, offset = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
        assert data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n" and offset + size <= len(data)
        sides.append(side or 256)
    assert {16, 32, 48, 256} <= set(sides)


def test_the_windows_shortcut_starts_this_python_with_the_gui_and_smappys_icon():
    script = shortcut.windows_script(r"C:\it's\python.exe", shortcut.ICONS / "smappy.ico")
    assert "GetFolderPath('Desktop')" in script                  # where Windows says, OneDrive or not
    assert r"'C:\it''s\python.exe'" in script                     # quoted for PowerShell
    assert "'-m smappy.cli.gui'" in script and "smappy.ico,0'" in script


@pytest.mark.skipif(sys.platform != "win32", reason="the shell's shortcut object is Windows'")
def test_on_windows_the_shortcut_is_made_and_reads_back(tmp_path):
    import subprocess
    made = shortcut.make(tmp_path)
    assert made == tmp_path / "SMAPpy.lnk" and made.is_file()
    read = subprocess.run(["powershell", "-NoProfile", "-Command",
                           f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{made}'); "
                           "$s.TargetPath; $s.IconLocation"], capture_output=True, text=True).stdout.split("\n")
    assert read[0].strip().lower() == sys.executable.lower() and read[1].strip().endswith("smappy.ico,0")


@pytest.mark.skipif(sys.platform != "linux", reason="a freedesktop.org launcher")
def test_on_linux_the_launcher_goes_in_the_menu_and_on_the_desktop(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    (tmp_path / "Desktop").mkdir()
    made = shortcut.make(tmp_path)
    assert made == tmp_path / "Desktop" / "smappy.desktop"
    entry = (tmp_path / ".local" / "share" / "applications" / "smappy.desktop").read_text()
    assert f'Exec="{sys.executable}" -m smappy.cli.gui %F' in entry and "smappy_256.png" in entry


def test_the_mac_icon_file_holds_every_size_as_png_with_lengths_that_add_up():
    data = shortcut.icns()
    assert data[:4] == b"icns" and struct.unpack_from(">I", data, 4)[0] == len(data)
    kinds, at = [], 8
    while at < len(data):
        kind, size = data[at:at + 4], struct.unpack_from(">I", data, at + 4)[0]
        assert data[at + 8:at + 16] == b"\x89PNG\r\n\x1a\n"
        kinds.append(kind)
        at += size
    assert at == len(data) and {b"ic07", b"ic08", b"ic09", b"ic14"} <= set(kinds)


def test_the_mac_app_starts_this_python_with_smappys_icon_and_logs_its_output(tmp_path):
    made = shortcut.mac_app(tmp_path / "SMAPpy.app", "/some where/python")
    program = made / "Contents" / "MacOS" / "SMAPpy"
    assert program.stat().st_mode & 0o111
    text = program.read_text()
    assert "python='/some where/python'" in text and "Library/Logs/SMAPpy" in text
    assert shortcut.named_python(made) == "/some where/python"
    plist = (made / "Contents" / "Info.plist").read_text()
    assert "<key>CFBundleIconFile</key><string>smappy</string>" in plist
    assert (made / "Contents" / "Resources" / "smappy.icns").read_bytes()[:4] == b"icns"
    shortcut.mac_app(made, "/other/python")                 # made again over an older one
    assert "/other/python" in program.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="the desktop is Windows' to name there")
def test_an_icon_made_is_found_so_the_first_start_does_not_offer_it_again(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    (tmp_path / "Desktop").mkdir()
    assert not shortcut.exists(tmp_path)
    if sys.platform == "darwin":
        shortcut.mac_app(tmp_path / "Desktop" / "SMAPpy.app", sys.executable)
    else:
        shortcut.make(tmp_path)
    assert shortcut.exists(tmp_path)


@pytest.fixture
def own_config(tmp_path, monkeypatch):
    from smappy import config
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    config.load(reload=True)
    yield
    monkeypatch.undo()
    config.load(reload=True)


def test_the_first_start_asks_once_whatever_the_answer(own_config, monkeypatch):
    from PySide6.QtWidgets import QMessageBox, QWidget
    from smappy import config
    from smappy.gui import desktop_icon, make_app
    make_app()
    monkeypatch.setattr(shortcut, "exists", lambda home=None: False)
    made, asked = [], []
    monkeypatch.setattr(shortcut, "make", lambda home=None: made.append(1) or "/d/SMAPpy.app")
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

    def answer(box):                               # "No, thanks", without a person
        asked.append(box.text())
        box.setProperty("answered", True)
        return 0
    monkeypatch.setattr(QMessageBox, "exec", answer)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: None)
    window = QWidget()
    offer = desktop_icon.FirstStartOffer(window)
    offer.start()                                  # the tests' offscreen platform: never
    assert not offer.timer.isActive()
    assert desktop_icon.due()
    offer._ask()
    assert asked == ["Put an icon on the desktop that starts SMAPpy?"] and not made
    assert config.get(desktop_icon.OFFERED) is True and not desktop_icon.due()
    offer._ask()                                   # asked once: not again
    assert len(asked) == 1
    window.deleteLater()


# ------------------------------------------------- an icon that outlives its Python

def test_the_icon_names_the_environments_plain_python_where_it_is_the_same_interpreter(tmp_path):
    versioned = tmp_path / "bin" / "python3.12"
    versioned.parent.mkdir()
    versioned.write_text("")
    assert shortcut.stable_python(str(versioned)) == str(versioned)      # no plain one beside it
    if sys.platform == "win32":
        return                                                          # no symbolic links needed there
    (tmp_path / "bin" / "python").symlink_to("python3.12")
    assert shortcut.stable_python(str(versioned)) == str(tmp_path / "bin" / "python")
    other = tmp_path / "other" / "python3.12"                            # another interpreter beside
    other.parent.mkdir()
    other.write_text("")
    (other.parent / "python").write_text("")
    assert shortcut.stable_python(str(other)) == str(other)


def test_a_mac_icon_made_before_december_2026_is_read_for_its_python(tmp_path):
    program = tmp_path / "SMAPpy.app" / "Contents" / "MacOS" / "SMAPpy"
    program.parent.mkdir(parents=True)
    program.write_text('#!/bin/sh\nlogs="$HOME/Library/Logs/SMAPpy"\nmkdir -p "$logs"\n'
                       'exec "/Users/x/miniforge3/bin/python3.12" -m smappy.cli.gui >"$logs/gui.log" 2>&1\n')
    assert shortcut.named_python(tmp_path / "SMAPpy.app") == "/Users/x/miniforge3/bin/python3.12"
    program.write_text("#!/bin/sh\necho someone else's\n")
    assert shortcut.named_python(tmp_path / "SMAPpy.app") is None
    entry = tmp_path / "smappy.desktop"
    entry.write_text(shortcut.desktop_entry("/opt/py env/bin/python", shortcut.ICONS / "x.png"))
    assert shortcut.named_python(entry) == "/opt/py env/bin/python"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows' shortcut is made by PowerShell")
def test_an_icon_whose_python_is_gone_is_made_again_and_one_that_works_is_left(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    (tmp_path / "Desktop").mkdir()
    assert shortcut.repair(tmp_path, python=sys.executable) is None      # no icon: nothing to do
    icon = shortcut.make(tmp_path, python="/gone/bin/python3.12")
    renewed = shortcut.repair(tmp_path, python=sys.executable)
    assert renewed == icon and shortcut.named_python(icon) == sys.executable
    assert shortcut.runs_smappy(sys.executable) and not shortcut.runs_smappy("/gone/bin/python3.12")
    other = tmp_path / "other python"                  # a second SMAPpy that works: its choice
    other.symlink_to(sys.executable)
    shortcut.make(tmp_path, python=str(other))
    assert shortcut.repair(tmp_path, python="/this/python") is None
    assert shortcut.named_python(icon) == str(other)


# The Mac launcher is a shell script; run it with stand-ins for Python, the login shell and
# osascript, so it starts no SMAPpy and shows no dialog.

def _stub(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture
def launcher(tmp_path):
    stubs = tmp_path / "stubs dir"
    stubs.mkdir()
    _stub(stubs / "osascript", '#!/bin/sh\necho "$@" > "$HOME/dialog"\n')

    plain = tmp_path / "bin"                 # a shebang's path holds no space
    plain.mkdir()

    def python(name, finds_smappy=True, spaced=True):
        return _stub((stubs if spaced else plain) / name, "#!/bin/sh\n"
                     f'[ "$1" = "-c" ] && exit {0 if finds_smappy else 1}\n'
                     'echo "started $0 $*"\n')

    def run(recorded, shell_finds=""):
        import subprocess
        app = shortcut.mac_app(tmp_path / "SMAPpy.app", str(recorded))
        shell = _stub(stubs / "login shell", f"#!/bin/sh\necho 'Last login: today'\necho '{shell_finds}'\n")
        done = subprocess.run([str(app / "Contents" / "MacOS" / "SMAPpy")], capture_output=True, text=True,
                              env={"HOME": str(tmp_path), "SHELL": str(shell),
                                   "PATH": f"{stubs}:/usr/bin:/bin"}, timeout=30, check=False)
        log = (tmp_path / "Library" / "Logs" / "SMAPpy" / "gui.log").read_text()
        dialog = tmp_path / "dialog"
        return done.returncode, log, dialog.read_text() if dialog.exists() else None
    run.python = python
    run.stubs = stubs
    return run


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script")
def test_the_mac_launcher_starts_the_python_it_names(launcher):
    python = launcher.python("python")
    code, log, dialog = launcher(python)
    assert code == 0 and log.strip() == f"started {python} -m smappy.cli.gui" and dialog is None


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script")
def test_where_its_python_is_gone_the_mac_launcher_starts_the_terminals_smappy_gui(launcher):
    python = launcher.python("python3.13", spaced=False)
    gui = _stub(launcher.stubs / "smappy-gui", f"#!{python}\nprint('a console script')\n")
    code, log, dialog = launcher("/gone/bin/python3.12", shell_finds=str(gui))
    assert code == 0 and log.strip() == f"started {python} -m smappy.cli.gui" and dialog is None
    no_smappy = launcher.python("python3.11", finds_smappy=False, spaced=False)        # its Python lost SMAPpy
    _stub(gui, f"#!{no_smappy}\n")
    code, log, dialog = launcher("/gone/bin/python3.12", shell_finds=str(gui))
    assert code == 1 and "started" not in log and dialog is not None


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script")
def test_where_no_smappy_is_found_the_mac_launcher_says_so_in_a_dialog(launcher):
    code, log, dialog = launcher(launcher.python("python", finds_smappy=False))
    assert code == 1
    assert "could not start" in log and "smappy-gui --desktop-icon" in log
    assert "display dialog" in dialog and "could not start" in dialog


def test_the_renewal_at_start_says_what_it_did_and_never_raises(monkeypatch, capsys):
    from smappy.gui import desktop_icon, make_app
    make_app()
    assert desktop_icon.start_repair() is None                 # the tests' offscreen platform: never
    monkeypatch.setattr(shortcut, "repair", lambda: "/d/SMAPpy.app")
    desktop_icon.repair_quietly()
    assert "renewed" in capsys.readouterr().out

    def fails():
        raise OSError("read-only desktop")
    monkeypatch.setattr(shortcut, "repair", fails)
    desktop_icon.repair_quietly()
    assert "not renewed: read-only desktop" in capsys.readouterr().out
