"""ROIs to a file and back: the ROI manager's shapes, in nm, as JSON.

ROIs are saved with the localization file already (`ROIProject.to_dict`).  What that does not do is
carry one ROI to another data set -- the same 24 µm square on every field of a sample, a region
drawn once on the widefield image and used on each acquisition of it -- which a usage log of
2026-11 did with three scripts of its own.  So the ROIs alone, their shape and what was set on them
by hand (keywords, named lines, the angle, the frame and z ranges, *use*, the comment), without
their results, which belong to the data they were measured on.

Read back, each becomes a new ROI of the file it is added to, numbered on from the project's
counter: a file's ROIs and a saved set never share an id.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Optional
from uuid import uuid4

#: the file's own name for its kind, and the version of its layout
KIND = "smappy ROIs"
VERSION = 1

#: what an ROI carries that is its own place in a project, not its shape: given anew when added
_PLACE = ("id", "number", "file_id")


def rois_document(project, roi_ids: Iterable[str]) -> dict:
    """The ROIs ``roi_ids`` of ``project`` as the file holds them."""
    rois = [project.rois[i] for i in roi_ids if i in project.rois]
    names = {r.file_id: getattr(project.sources.get(r.file_id), "name", "") for r in rois}
    return {"kind": KIND, "version": VERSION, "units": "nm",
            "shape": project.shape, "size_nm": project.size_nm,
            "rois": [{**{k: v for k, v in asdict(r).items() if k not in _PLACE},
                      "from_number": r.number, "from_file": names.get(r.file_id, "")}
                     for r in rois]}


def write_rois(path, project, roi_ids: Iterable[str]) -> Path:
    """Write the ROIs to ``path`` (JSON); the path written."""
    path = Path(path).expanduser()
    document = rois_document(project, roi_ids)
    if not document["rois"]:
        raise ValueError("no ROIs to save")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, default=float), encoding="utf-8")
    return path


def read_rois(path) -> dict:
    """The document in ``path``, refused when it is not an ROI file of this or an older layout."""
    path = Path(path).expanduser()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: not an ROI file ({error})") from None
    if not isinstance(document, dict) or document.get("kind") != KIND:
        raise ValueError(f"{path.name}: not an ROI file (saved by Save ROIs)")
    if int(document.get("version", 0)) > VERSION:
        raise ValueError(f"{path.name}: written by a newer smappy")
    return document


def add_rois(project, file_id: str, document: dict, replace: bool = False,
             label: str = "Load ROIs") -> List:
    """The document's ROIs added to ``file_id`` of ``project``, in one undo step; ``replace``
    removes the file's ROIs first.  The new ROIs."""
    from .core import ROI
    if file_id not in project.sources:
        raise KeyError(f"no file {file_id!r} in the ROI manager")
    added = []
    with project.edit(label) as step:
        if replace:
            for roi in project.rois_of(file_id):
                project.rois.pop(roi.id, None)
        for saved in document.get("rois", []):
            roi = ROI.from_dict({**{k: v for k, v in saved.items()
                                    if k not in ("from_number", "from_file")},
                                 "file_id": file_id})
            roi.id = uuid4().hex
            roi.number = project.next_number
            project.next_number += 1
            project.rois[roi.id] = roi
            added.append(roi)
        step.label = f"{label}: {len(added)} ROIs"
    return added


def default_file(project) -> Optional[str]:
    """The file ROIs are loaded onto: the one the manager shows, else the only one."""
    from ..plugins.roi import current_file
    return current_file(project)
