"""Asking before a run writes over a file that is already there.

A run that writes a file -- a picture, a fit's localizations, a calibration -- names it in a file
field (`Plugin.writes`).  Where that file exists, the run asks first: overwrite it, or keep it and
write under the next free name (``picture_2.png``).  Without anyone to ask -- the assistant with no
window -- it keeps the file and takes the free name, and says so.

Why at Run and not only in the file dialog: Qt's save dialog asks when a file is *picked*, but a path
typed into the field, a fit's own ``<acquisition>_locs.hdf5``, a chain's step and the assistant's
`run_plugin` never pass through that dialog, and they overwrote in silence.  A usage log of 2026-11
lost a series of exported pictures that way.

What is not asked about, because replacing it is the point:

* a file this session has written already (`remember`): the same picture exported again after
  changing the contrast, a fit run again on the same movie in one sitting;
* *Save smappy HDF5* over the file that is open, which is File > Save (its empty *file*, which
  `writes` does not report);
* a batch's outputs in its own folder, which do not pass through here.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

#: endings kept whole when a number is put before them: ``run.ome.tif`` -> ``run_2.ome.tif``
_DOUBLE = (".ome.tif", ".ome.tiff", ".sim.yaml", ".chain.yaml", ".batch.yaml")


def _split(path: Path) -> Tuple[str, str]:
    name = path.name
    for ending in _DOUBLE:
        if name.lower().endswith(ending):
            return name[:-len(ending)], name[-len(ending):]
    return path.stem, path.suffix


def free_name(path: Path, taken: Iterable[Path] = ()) -> Path:
    """The next name beside ``path`` that is neither on disk nor in ``taken``: ``x.png`` ->
    ``x_2.png``, ``x_2.png`` -> ``x_3.png``."""
    path = Path(path)
    taken = {Path(p).resolve() for p in taken}
    stem, ending = _split(path)
    match = re.fullmatch(r"(.*)_(\d+)", stem)
    base, k = (match.group(1), int(match.group(2)) + 1) if match else (stem, 2)
    while True:
        candidate = path.with_name(f"{base}_{k}{ending}")
        if not candidate.exists() and candidate.resolve() not in taken:
            return candidate
        k += 1


def _written(session) -> set:
    if session is None:
        return set()
    written = getattr(session, "written_files", None)
    if written is None:
        written = set()
        try:
            session.written_files = written
        except AttributeError:
            pass
    return written


def remember(session, paths: Iterable[Path]) -> None:
    """Note ``paths`` as this session's own: written again later without asking."""
    written = _written(session)
    written.update(Path(p).expanduser().resolve() for p in paths)


#: files the user agreed to replace in a save dialog (Qt's asks when an existing file is picked):
#: not asked about a second time at Run
_confirmed: set = set()


def confirmed_in_dialog(path) -> None:
    """A save dialog's answer: ``path`` was picked, over the file there if there was one."""
    if path:
        _confirmed.add(Path(path).expanduser().resolve())


def existing(plugin, ctx, settings, session=None) -> List[Tuple[str, Path]]:
    """The files a run would write over: ``(field, path)`` for each one on disk that this session
    has not written itself, nor the user picked over in a save dialog."""
    try:
        planned = plugin.writes(ctx, settings)
    except Exception:              # a hook that cannot tell must not stop the run it guards
        return []
    known = _written(session) | _confirmed
    return [(name, path) for name, path in planned
            if path.is_file() and path.resolve() not in known]


def with_paths(settings, replaced: Sequence[Tuple[str, Path]]):
    """``settings`` with each dotted field set to its new path (a copy; parts copied too)."""
    out = dataclasses.replace(settings) if dataclasses.is_dataclass(settings) else settings
    for name, path in replaced:
        *parts, leaf = name.split(".")
        holder = out
        for part in parts:                       # copy each part on the way down, never edit the form's
            child = dataclasses.replace(getattr(holder, part))
            setattr(holder, part, child)
            holder = child
        setattr(holder, leaf, str(path))
    return out


def renamed(found: Sequence[Tuple[str, Path]]) -> List[Tuple[str, Path]]:
    """Each found file's next free name, none two alike."""
    out, taken = [], []
    for name, path in found:
        new = free_name(path, taken)
        taken.append(new)
        out.append((name, new))
    return out


def question(plugin, ctx, settings, session=None):
    """The question to put before a run that would write over a file, or None.

    A `PreflightQuestion` whose plain yes overwrites and whose one alternative writes under free
    names instead, with the settings that do so."""
    from .plugins import PreflightChoice, PreflightQuestion
    found = existing(plugin, ctx, settings, session)
    if not found:
        return None
    new = renamed(found)
    files = ", ".join(path.name for _, path in found)
    where = found[0][1].parent
    text = (f"{files} {'exists' if len(found) == 1 else 'exist'} already in {where}.  "
            "Overwrite, or keep it and save under a new name?")
    label = "Keep, save as " + ", ".join(p.name for _, p in new)
    return PreflightQuestion(text=text, run_label="Overwrite",
                             choices=(PreflightChoice(label, with_paths(settings, new)),))


def kept(plugin, ctx, settings, session=None) -> Tuple[Any, List[Tuple[Path, Path]]]:
    """For a run nobody can be asked about: ``settings`` with every file that exists replaced by its
    free name, and the ``(old, new)`` pairs to report."""
    found = existing(plugin, ctx, settings, session)
    if not found:
        return settings, []
    new = renamed(found)
    return with_paths(settings, new), [(old, path) for (_, old), (_, path) in zip(found, new)]


def is_overwrite_question(question_) -> bool:
    return getattr(question_, "run_label", None) == "Overwrite"


def remember_run(plugin, ctx, settings, session=None) -> None:
    """After a run is started: what it writes is this session's from now on."""
    try:
        remember(session, [p for _, p in plugin.writes(ctx, settings)])
    except Exception:
        pass
