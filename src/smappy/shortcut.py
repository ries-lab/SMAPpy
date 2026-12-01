"""``smappy-gui --desktop-icon``: an icon on the desktop that starts SMAPpy, with SMAPpy's own picture.

The install guide used to make the Windows shortcut with one line of PowerShell, which set the target
and nothing else, so the desktop showed the launcher's generic program icon (October 2026).  The icon
lives inside the installed package, whose folder differs between a uv tool, a venv and conda, so the
installed SMAPpy is what knows where it is -- hence a command of its own rather than a longer line.

The icon starts this Python with ``-m smappy.cli.gui``, which is the ``smappy-gui`` command itself,
without depending on where a launcher was put.  It keeps the console window: its output is how a
problem at start-up is seen and reported.

* Windows: ``SMAPpy.lnk`` on the desktop with ``smappy.ico``, made through the shell's own COM object
  in PowerShell, so nothing is needed beyond Windows; the desktop is the one Windows names (OneDrive
  moves it).
* Linux: ``smappy.desktop`` in ``~/.local/share/applications``, which puts it in the applications
  menu, and a copy on the desktop when there is one.
* macOS: ``SMAPpy.app`` on the desktop, a bundle of three files -- a shell script that starts this
  Python, an ``Info.plist`` and the icon as ``.icns``, written here from the PNGs (`icns`), so neither
  AppKit nor Xcode's ``iconutil`` is needed.  A ``SMAPpy.command``, which the guide made before, keeps
  Terminal's icon: Finder shows a script's icon by its kind, and giving a file a custom one needs
  AppKit (December 2026).  An app opens no Terminal window, so the output goes to
  ``~/Library/Logs/SMAPpy/gui.log``, the last start's, which Console.app shows too.
"""
from __future__ import annotations

import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

ICONS = Path(__file__).resolve().parent / "data" / "icons"


def _quote_ps(text: str) -> str:
    return "'" + str(text).replace("'", "''") + "'"


def windows_script(python: str, icon: Path, folder: Path | None = None) -> str:
    """The PowerShell that makes the shortcut in ``folder`` (the desktop) and prints its path."""
    where = _quote_ps(folder) if folder else "([Environment]::GetFolderPath('Desktop'))"
    return "; ".join([
        # the path printed back in UTF-8: in the ANSI code page a desktop in a
        # user folder named with an umlaut came back garbled
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8",
        f"$p = Join-Path {where} 'SMAPpy.lnk'",
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($p)",
        f"$s.TargetPath = {_quote_ps(python)}",
        "$s.Arguments = '-m smappy.cli.gui'",
        f"$s.IconLocation = {_quote_ps(str(icon) + ',0')}",
        "$s.WorkingDirectory = $HOME",
        "$s.Description = 'SMAPpy: single-molecule localization microscopy'",
        "$s.Save()",
        "Write-Output $p"])


def desktop_entry(python: str, icon: Path) -> str:
    """A freedesktop.org launcher; ``%F`` passes files dropped on it to the GUI."""
    return "\n".join([
        "[Desktop Entry]", "Type=Application", "Name=SMAPpy",
        "Comment=Single-molecule localization microscopy",
        f'Exec="{python}" -m smappy.cli.gui %F', f"Icon={icon}",
        "Terminal=false", "Categories=Science;Education;", ""])


# PNG sizes in an .icns and the type each is stored under: the side in pixels,
# the @2x types taking the doubled picture (Apple's icon family, `ic07`-`ic14`;
# 16 and 32 as PNG are `icp4`/`icp5`, which Finder reads since 10.7; the
# sizes are an `iconutil` iconset's, which reads this file back).
ICNS_TYPES = ((b"icp4", 16), (b"icp5", 32), (b"ic11", 32), (b"ic12", 64),
              (b"ic07", 128), (b"ic08", 256), (b"ic13", 256), (b"ic09", 512), (b"ic14", 512))


def icns(folder: Path = ICONS) -> bytes:
    """An Apple icon file from ``smappy_<side>.png``: each entry its four-letter type, its length
    with the eight bytes of header, and the PNG as it is."""
    entries = b""
    for kind, side in ICNS_TYPES:
        png = (folder / f"smappy_{side}.png").read_bytes()
        entries += kind + struct.pack(">I", len(png) + 8) + png
    return b"icns" + struct.pack(">I", len(entries) + 8) + entries


def info_plist() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>SMAPpy</string>
  <key>CFBundleDisplayName</key><string>SMAPpy</string>
  <key>CFBundleIdentifier</key><string>org.smappy.launcher</string>
  <key>CFBundleExecutable</key><string>SMAPpy</string>
  <key>CFBundleIconFile</key><string>smappy</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"""


def mac_script(python: str) -> str:
    """The bundle's program: this Python's GUI, its output kept in a log since no Terminal shows
    it.  ``exec``, so the process Finder started is SMAPpy's and the Dock shows one icon."""
    quoted = python.replace('"', '\\"')
    return ("#!/bin/sh\n"
            'logs="$HOME/Library/Logs/SMAPpy"\n'
            'mkdir -p "$logs"\n'
            f'exec "{quoted}" -m smappy.cli.gui >"$logs/gui.log" 2>&1\n')


def mac_app(path: Path, python: str) -> Path:
    """Write the bundle at ``path`` (an older one there is overwritten) and return it."""
    contents = path / "Contents"
    (contents / "MacOS").mkdir(parents=True, exist_ok=True)
    (contents / "Resources").mkdir(parents=True, exist_ok=True)
    (contents / "Info.plist").write_text(info_plist(), encoding="utf-8")
    (contents / "Resources" / "smappy.icns").write_bytes(icns())
    program = contents / "MacOS" / "SMAPpy"
    program.write_text(mac_script(python), encoding="utf-8")
    program.chmod(0o755)
    os.utime(path)                     # Finder looks at the icon again when the bundle changes
    return path


def where(home: Path | None = None) -> Path | None:
    """Where `make` puts the icon on this machine's desktop, None where it cannot tell
    without asking Windows (whose desktop may be OneDrive's): then `exists` asks."""
    system = platform.system()
    home = home or Path.home()
    if system == "Darwin":
        return home / "Desktop" / "SMAPpy.app"
    if system == "Windows":
        return None
    return home / "Desktop" / "smappy.desktop"


def exists(home: Path | None = None) -> bool:
    """Whether the icon is there already -- made by `make`, or by hand under its name, so the
    first start does not offer it (`gui.desktop_icon`).  On Linux the applications menu's
    entry counts too, since a desktop folder is not always there."""
    found = where(home)
    if found is not None:
        if platform.system() not in ("Darwin", "Windows"):
            apps = Path(os.environ.get("XDG_DATA_HOME", (home or Path.home()) / ".local" / "share"))
            return found.exists() or (apps / "applications" / "smappy.desktop").exists()
        return found.exists()
    import ctypes
    try:
        buffer = ctypes.create_unicode_buffer(260)
        ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buffer)   # CSIDL_DESKTOPDIRECTORY
        desktop = Path(buffer.value) if buffer.value else (home or Path.home()) / "Desktop"
    except (AttributeError, OSError):
        desktop = (home or Path.home()) / "Desktop"
    return (desktop / "SMAPpy.lnk").exists()


def make(home: Path | None = None) -> Path:
    """Make the icon for this machine and return where it is; ``home`` stands in for the user's
    folder (on Windows, for the desktop itself), so a test writes nowhere real."""
    python = sys.executable
    system = platform.system()
    if system == "Windows":
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                               windows_script(python, ICONS / "smappy.ico", home)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip() or "PowerShell could not make the shortcut")
        return Path(done.stdout.strip().splitlines()[-1])
    home = home or Path.home()
    if system == "Darwin":
        return mac_app(home / "Desktop" / "SMAPpy.app", python)
    entry = desktop_entry(python, ICONS / "smappy_256.png")
    apps = Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "applications"
    apps.mkdir(parents=True, exist_ok=True)
    path = apps / "smappy.desktop"
    path.write_text(entry, encoding="utf-8")
    path.chmod(0o755)
    desktop = home / "Desktop"
    if desktop.is_dir():
        (desktop / "smappy.desktop").write_text(entry, encoding="utf-8")
        (desktop / "smappy.desktop").chmod(0o755)
        return desktop / "smappy.desktop"
    return path
