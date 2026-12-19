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

**An icon outlives the Python it was made with** (December 2026): it names that Python by its path,
and on a Mac it broke most times SMAPpy's environment changed under it -- a conda update to a new
Python deletes ``python3.12``, an environment made again or a switch to another install leaves the
path empty -- after which a double-click did nothing visible.  Three things now keep it working:

* the icon names the environment's plain ``python`` where that is the same interpreter as
  ``python3.12`` (`stable_python`), so a new Python version in the same environment is followed;
* the Mac launcher checks that Python can find SMAPpy, and if not, starts the ``smappy-gui`` the
  login shell finds (Finder's own PATH is the system's), or says in a dialog what happened rather
  than nothing (`mac_script`);
* every start of SMAPpy renews an icon whose Python no longer runs SMAPpy (`repair`), so whichever
  way SMAPpy is started next, the icon works again after it.  An icon that starts another SMAPpy
  that works -- a second installation -- is left alone.
"""
from __future__ import annotations

import os
import platform
import re
import shlex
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
    it.  ``exec``, so the process Finder started is SMAPpy's and the Dock shows one icon.

    Where that Python is gone or no longer finds SMAPpy, the ``smappy-gui`` of the user's login
    shell (whose PATH is the Terminal's; Finder's is the system's) or of ``~/.local/bin`` (uv's
    and pipx's) is started instead -- through the Python its first line names, checked first,
    since a failed ``exec`` ends the script before anything could be said -- and the SMAPpy it
    starts renews the icon (`repair`).  Where none is found, a dialog says so: a launcher that
    fails shows nothing otherwise."""
    return f"""#!/bin/sh
# SMAPpy's launcher, written by `smappy-gui --desktop-icon` (smappy/shortcut.py).
python={shlex.quote(python)}
logs="$HOME/Library/Logs/SMAPpy"
mkdir -p "$logs"
log="$logs/gui.log"
finds_smappy() {{
  [ -x "$1" ] && "$1" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('smappy') is None)" >/dev/null 2>&1
}}
start() {{
  exec "$1" -m smappy.cli.gui >"$log" 2>&1
}}
finds_smappy "$python" && start "$python"
# that Python is gone: the smappy-gui the Terminal would start
found=$("${{SHELL:-/bin/zsh}}" -lic 'command -v smappy-gui' </dev/null 2>/dev/null | tail -n 1)
for gui in "$found" "$HOME/.local/bin/smappy-gui"; do
  case "$gui" in /*) ;; *) continue ;; esac
  [ -x "$gui" ] || continue
  interpreter=$(head -n 1 "$gui" | sed -n 's/^#![[:space:]]*\\([^[:space:]]*\\).*/\\1/p')
  case "$interpreter" in
    */python*) finds_smappy "$interpreter" && start "$interpreter" ;;
    /*) [ -x "$interpreter" ] && exec "$gui" >"$log" 2>&1 ;;
  esac
done
message="SMAPpy could not start: the Python this icon was made with, $python, is gone, and no other SMAPpy was found.

Install SMAPpy again, then type  smappy-gui --desktop-icon  in the Terminal to renew this icon."
echo "$message" >"$log"
osascript -e 'on run argv' -e 'display dialog (item 1 of argv) with title "SMAPpy" buttons {{"OK"}} default button 1 with icon caution' -e 'end run' "$message" >/dev/null 2>&1
exit 1
"""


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


def stable_python(executable: str | None = None) -> str:
    """The name of this Python that lasts longest: the environment's plain ``python`` (or
    ``python3``) beside it where that is the same interpreter, else the executable as it is.

    ``sys.executable`` is how Python was started, often ``.../bin/python3.12`` -- a console
    script's first line names it so -- and a conda update to Python 3.13 deletes that file while
    ``bin/python`` moves along.  Symbolic links are compared, never followed into the path
    written: a venv's ``bin/python`` points out of the venv, and the venv is what holds SMAPpy."""
    executable = executable or sys.executable
    here = Path(executable)
    for name in ("python", "python3"):
        plain = here.with_name(name)
        if plain == here:
            return executable
        try:
            if plain.exists() and os.path.samefile(plain, here):
                return str(plain)
        except OSError:
            pass
    return executable


def _windows_desktop(home: Path | None = None) -> Path:
    """The desktop Windows names (OneDrive may have moved it), ``home/Desktop`` where it names none."""
    import ctypes
    try:
        buffer = ctypes.create_unicode_buffer(260)
        ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buffer)   # CSIDL_DESKTOPDIRECTORY
        if buffer.value:
            return Path(buffer.value)
    except (AttributeError, OSError):
        pass
    return (home or Path.home()) / "Desktop"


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


def _linux_entries(home: Path | None = None) -> list:
    """The applications menu's entry and the desktop's copy, those of them there are."""
    home = home or Path.home()
    apps = Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "applications"
    return [path for path in (apps / "smappy.desktop", home / "Desktop" / "smappy.desktop")
            if path.exists()]


def exists(home: Path | None = None) -> bool:
    """Whether the icon is there already -- made by `make`, or by hand under its name, so the
    first start does not offer it (`gui.desktop_icon`).  On Linux the applications menu's
    entry counts too, since a desktop folder is not always there."""
    found = where(home)
    if found is None:
        return (_windows_desktop(home) / "SMAPpy.lnk").exists()
    if platform.system() == "Darwin":
        return found.exists()
    return bool(_linux_entries(home))


def make(home: Path | None = None, python: str | None = None) -> Path:
    """Make the icon for this machine and return where it is; ``home`` stands in for the user's
    folder (on Windows, for the desktop itself), so a test writes nowhere real."""
    python = python or stable_python()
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


# --------------------------------------------------------- an icon whose Python has gone

def named_python(icon: Path) -> str | None:
    """The Python an icon starts, None for one SMAPpy did not make or cannot read.

    A Mac launcher names it in its ``python=`` line, one made before December 2026 in its
    ``exec`` line; a Linux entry in ``Exec``; a Windows shortcut is its target, which only the
    shell's COM object reads."""
    try:
        if icon.suffix == ".app":
            text = (icon / "Contents" / "MacOS" / "SMAPpy").read_text(encoding="utf-8")
            for line in text.splitlines():
                if line.startswith("python="):
                    words = shlex.split(line[len("python="):])
                    return words[0] if words else None
            old = re.search(r'^exec "((?:[^"\\]|\\.)*)" -m smappy\.cli\.gui', text, re.MULTILINE)
            return old.group(1).replace('\\"', '"') if old else None
        if icon.suffix == ".desktop":
            text = icon.read_text(encoding="utf-8")
            found = re.search(r'^Exec="([^"]*)" -m smappy\.cli\.gui', text, re.MULTILINE)
            return found.group(1) if found else None
        if icon.suffix == ".lnk":
            done = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
                  f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({_quote_ps(icon)}); "
                  "if ($s.Arguments -eq '-m smappy.cli.gui') { $s.TargetPath }")],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
                check=False)
            target = done.stdout.strip()
            return target or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def runs_smappy(python: str) -> bool:
    """Whether that Python is there and finds SMAPpy: what the icon needs, asked without
    importing SMAPpy, so it takes a tenth of a second."""
    if not python or not Path(python).is_file():
        return False
    try:
        return subprocess.run(
            [python, "-c", ("import importlib.util, sys; "
                            "sys.exit(importlib.util.find_spec('smappy') is None)")],
            capture_output=True, timeout=30, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _icons(home: Path | None = None) -> list:
    system = platform.system()
    if system == "Windows":
        found = (home or _windows_desktop()) / "SMAPpy.lnk"
        return [found] if found.exists() else []
    if system == "Darwin":
        found = (home or Path.home()) / "Desktop" / "SMAPpy.app"
        return [found] if found.exists() else []
    return _linux_entries(home)


def repair(home: Path | None = None, python: str | None = None) -> Path | None:
    """Make the icon again for this Python where the one there starts a Python that no longer
    runs SMAPpy; where it was made again, the icon, else None.  An icon of SMAPpy's that starts
    another SMAPpy that works is left as it is: that is a choice, not a fault."""
    python = python or stable_python()
    for icon in _icons(home):
        named = named_python(icon)
        if named is None or named == python:
            continue
        try:
            if Path(named).exists() and os.path.samefile(named, python):
                continue
        except OSError:
            pass
        if runs_smappy(named):
            continue
        return make(home, python)
    return None
