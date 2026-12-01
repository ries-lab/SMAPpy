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
    assert 'exec "/some where/python" -m smappy.cli.gui' in text and "Library/Logs/SMAPpy" in text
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
