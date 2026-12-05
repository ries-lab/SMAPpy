"""Plugins maintained outside SMAPpy that a user installs from the Plugins menu.

Some analyses live in packages of their own, with dependencies a plain
SMAPpy should not carry (LocMoFit: JAX, a quarter of a gigabyte).  Such a
package declares its folder of plugin files in the entry point group
`plugins.ENTRY_POINT_GROUP`, so once it is installed discovery finds its
plugins like any other root's.  Until then the Plugins menu shows the
entry at the plugin's place, *(not installed)*, and opens a window with an
*Install* button (`gui/optional_install.py`), as the PSF window offers
*Install PyTorch* for the uipsf extra.

The list is curated on purpose: installing a package runs its code, so an
entry is added by a pull request that SMAPpy's maintainers review, and it
installs a PyPI name, never a URL a user types.  Every entry names an extra
of SMAPpy that holds its distribution (`pyproject.toml`; a test checks):
the command line installs it that way, and an update keeps it -- a uv
tool's *Update and restart* reinstalls SMAPpy with every extra whose
packages are present (`updater.extras_present`), whatever put them there.

Nothing here imports the packages: whether one is installed is read from
its metadata, as `torch_install.problem` reads torch's.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class OptionalPlugin:
    name: str           # what the menu shows: "LocMoFit"
    group: str          # where, as the plugin's @register path: "Analysis/Measure"
    description: str    # one line: the menu's tooltip, the window's first line
    distribution: str   # what pip installs, and how it is told installed: "LocMoFitPy"
    extra: str          # SMAPpy's extra of that distribution: "locmofit"
    homepage: str       # where its code and documentation are
    note: str = ""      # what the install brings: "brings JAX, about 0.2 GB"


OPTIONAL_PLUGINS: List[OptionalPlugin] = [
    OptionalPlugin(
        name="LocMoFit",
        group="Analysis/Measure",
        description="fits a geometric model (rings, caps and composites of them) to each ROI",
        distribution="LocMoFitPy",
        extra="locmofit",
        homepage="https://github.com/lanceXwq/LocMoFitPy",
        note="brings JAX, about 0.2 GB",
    ),
]


def installed(entry: OptionalPlugin) -> bool:
    """Whether the entry's distribution is in this environment, from its
    metadata alone: nothing is imported."""
    from importlib import metadata
    try:
        metadata.distribution(entry.distribution)
    except metadata.PackageNotFoundError:
        return False
    return True


def missing() -> List[OptionalPlugin]:
    """The entries the Plugins menu offers to install."""
    return [entry for entry in OPTIONAL_PLUGINS if not installed(entry)]


def find(name: str) -> OptionalPlugin:
    """The entry called ``name``; KeyError for none."""
    for entry in OPTIONAL_PLUGINS:
        if entry.name == name:
            return entry
    raise KeyError(name)


def install_command(entry: OptionalPlugin) -> List[str]:
    """The command that installs the entry into this Python: this Python's
    pip, else uv's pip aimed at it (a uv tool has no pip) -- as *Install
    PyTorch* installs, so that what one keeps through an update the other
    does too."""
    from .torch_install import installer
    return [*installer(), entry.distribution]
