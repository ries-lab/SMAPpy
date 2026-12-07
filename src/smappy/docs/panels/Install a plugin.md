---
title: Install a plugin
summary: A plugin maintained outside SMAPpy, shown in the Plugins menu as *(not installed)*, installed into SMAPpy's Python with one click.
widget: smappy.gui.optional_install.OptionalInstallWindow
covers: [smappy.optional_plugins.install_command, smappy.optional_plugins.installed, smappy.plugins.package_roots, smappy.gui.installer.Installer]
---

## What it does

A few analyses are maintained in packages of their own, apart from SMAPpy,
because they need large dependencies that a plain SMAPpy does not carry.
LocMoFit, which fits geometric models (rings, caps and combinations of
them) to each ROI, is one: it brings JAX, about 0.2 GB.

Until such a package is installed, the Plugins menu shows its plugin at the
place it will have, with *(not installed)* after its name -- LocMoFit under
*Analysis > Measure*.  Choosing it opens this window, which says what the
plugin is, what it brings and where its code lives, and installs it.

## How it works

**Installing.**  *Install* runs pip in SMAPpy's own Python, in a process of
its own, so SMAPpy stays usable while it downloads.  Where that Python has no
pip -- SMAPpy installed as a uv tool -- uv's pip installs into it instead.
This is how the PSF calibration's *Install PyTorch* installs.

**Afterwards.**  The plugin is in the Plugins menu the next time the menu
opens, in place of the *(not installed)* item: no restart is needed.
SMAPpy finds the package's plugins without loading the package, so its
large dependencies are only loaded when its plugin is first used.

**Updates of SMAPpy keep it.**  Every plugin offered here is also an extra
of SMAPpy (`pip install "smappy-smlm[locmofit]"` installs it from a
terminal), and *Help > Check for updates*' *Update and restart* reinstalls
SMAPpy with the extras whose packages are present.  Only a
`uv tool upgrade smappy-smlm` typed by hand drops it, as it drops a
PyTorch added afterwards.

**Which packages.**  The list is short and reviewed: installing a package
runs its code, so a package is added to it by a pull request to SMAPpy, and
the window installs a name from PyPI, never an address typed in.

## Controls

### Install

Pressed again while pip runs, it stops the install.  The line below shows
pip's progress, then the result: that the plugin is in the Plugins menu, or
pip's exit code and its last line.  The most common failure is a Python the
package does not support yet -- LocMoFit needs Python 3.12 to 3.15 -- which
pip's last line says.

## Output

The package, installed into the Python that runs SMAPpy, and its plugin in
the Plugins menu.  SMAPpy does not update it: the package's own plugin, or a
`pip install --upgrade` of the package, does.
