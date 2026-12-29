# SMAPpy

SMAPpy is software for single-molecule localization microscopy (SMLM) in
Python. It takes raw camera frames to localizations and super-resolution
images, with a graphical interface, command-line tools and a Python API. It is
a Python port of [SMAP](https://github.com/jries/SMAP).

## Install

    pip install smappy-smlm

The GUI is included. Binary wheels are available for Python 3.12-3.14 on macOS,
Linux and Windows, so nothing needs to be compiled. The package is called
`smappy-smlm` on PyPI; in Python you `import smappy`.

**I need more help.** Never used a terminal or `pip`?
[Installing SMAPpy, step by step](docs/install-step-by-step.md) walks through
it on a Mac or Windows computer, from opening the terminal to starting the GUI,
and says what to ask an AI assistant that can do it for you.

With [uv](https://docs.astral.sh/uv/) you can install the GUI as a standalone
tool, or run it without installing:

    uv tool install smappy-smlm
    uvx --from smappy-smlm smappy-gui

Some plugins are maintained in packages of their own, with dependencies a
plain SMAPpy does not carry: LocMoFit (*Analysis → Measure*) brings JAX. The
Plugins menu shows each at its place, *(not installed)*, and installs it
with a click; from a terminal, ask for its extra:

    pip install "smappy-smlm[locmofit]"

To install from a checkout, which builds the C++ extensions (pip 21.3 or newer):

    git clone https://github.com/ries-lab/SMAPpy.git
    cd SMAPpy
    python -m venv .venv
    .venv/bin/python -m pip install -e .

## Update

Close SMAPpy first: on Windows, pip cannot replace the program files of a
running SMAPpy. Then, in the same environment you installed it into:

    pip install --upgrade smappy-smlm

`pip show smappy-smlm` tells you which version you have; the newest is on
[PyPI](https://pypi.org/project/smappy-smlm/). If you installed it as a uv
tool, update from SMAPpy (below) or run the command its *Copy command* gives:
`uv tool upgrade smappy-smlm` removes a PyTorch or a plugin's package added
afterwards and replaces a CUDA build with PyPI's. In a [pixi](https://pixi.sh)
project, `pixi upgrade smappy-smlm`. In a checkout, run `git pull`, then
`.venv/bin/python -m pip install -e .` again, which rebuilds the C++
extensions (in a pixi environment, `pixi reinstall smappy-smlm`).

SMAPpy itself looks for a newer version once a day when it starts and, if
there is one, says so at the bottom right of the control window. *Help → Check
for updates...* asks at any time. Its *Update and restart* closes SMAPpy,
installs the new version with pip (or uv, or pixi) and starts SMAPpy again; *Copy
command* gives the command for your installation instead. A checkout is asked
of git instead of PyPI -- new commits on its branch, or files changed since
SMAPpy started -- and updated by a fast-forward-only `git pull` and an install
again, so a checkout with local commits or changes in the way is left as it
is and SMAPpy says why. The daily check is turned off in the *General* tab of
*Preferences...*.

## Start

    smappy-gui

or, to open a localization file directly:

    smappy-gui FILE.hdf5

Files can also be dropped onto either window: a localization file opens as
with *File → Open*; a short TIFF (50 frames or fewer) or a PNG is added as an
image layer, as with *File → Open image*; and a longer stack (TIFF, an NDTiff
folder, `*.sim.yaml`) becomes the *file* of the fitter on the Localize tab,
ready to fit.

From a checkout, activate the venv first or run `.venv/bin/smappy-gui`.

### From a terminal

`smappy` runs everything SMAPpy does from a terminal; `smappy -h` lists it,
and `smappy COMMAND -h` says what a command takes:

    smappy gui FILE.hdf5 --open RCC     # the windows, with a plugin open
    smappy info FILE                    # what a file holds: files, camera, columns, ROIs
    smappy convert FILE_sml.mat         # as smappy HDF5, beside it
    smappy batch run JOB.batch.yaml     # a chain of plugins over many files

`smappy-gui`, `smappy-fit` and the other `smappy-…` commands still work.

## Tutorials and documentation

**Tutorials.** [ries-lab.github.io/SMAPpy](https://ries-lab.github.io/SMAPpy/)
has short guided tours on simulated data you can follow along with. Start with
[SMAPpy in three minutes](https://ries-lab.github.io/SMAPpy/quickstart/).
In the program, *Help → Tutorials* opens them in your browser.

**Help pages.** Every plugin and the main parts of the GUI have a help page.
It explains the theoretical background and every control. Open it with the
**?** in a plugin's or a Render-tab section's title bar, with F1 in any panel or
window, or from *Help → Plugin documentation*. The same pages are online at
[ries-lab.github.io/SMAPpy/help](https://ries-lab.github.io/SMAPpy/help/), and
`python -m smappy.docs -o DIR` writes them as a static website.

**Your own analysis.** When no plugin measures what you need, make one:
describe it to an AI assistant started in your plugin folder (*Plugins → Show
my plugin folder*), or start from the example with *Plugins → New plugin...*.
A file saved there appears under *Plugins → User*. The help page
[Your own plugins](https://ries-lab.github.io/SMAPpy/help/panels-your-own-plugins.html)
explains how.

**An AI assistant.** Your own assistant -- Claude Code, Codex or the Claude
app -- is the help to ask when you know what you need but not how: tell it in
plain words, and it explains how to do it in SMAPpy, suggests the plugin and
its settings, or does it for you. *Assistant → Start assistant* starts it
beside the picture, and what it would change waits for you to open or
dismiss. The tutorial
[An AI assistant](https://ries-lab.github.io/SMAPpy/assistant/) shows it, and
the help page
[Assistant](https://ries-lab.github.io/SMAPpy/help/panels-assistant.html) has
the details.

**For developers.** [docs/GUI.md](docs/GUI.md) describes the architecture.
[docs/](docs/) holds design notes on the plugin system and individual
algorithms. [docs/NOTES.md](docs/NOTES.md) records design decisions and measurements.

## License

SMAPpy is free and open source, released under the GNU General Public License,
version 3 or any later version ([LICENSE](LICENSE)). Anyone may use it, in a
company too, and change it and pass it on; a program that includes SMAPpy's
code and is distributed must be under the GPL as well.

**To use SMAPpy's code in a product that is not under the GPL**, please contact
Jonas Ries ([Ries lab](https://github.com/ries-lab)) about a commercial license.

SMAPpy includes work of others under their own licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Versions up to 0.7.21 were
released under the BSD 3-Clause license.
