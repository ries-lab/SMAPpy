"""The papers behind the plugins: which one a plugin rests on, and its reference.

A plugin names what its method, its idea or its code came from in ``cites``::

    cites = (Cite("10.1364/OE.22.015982", "redundant cross-correlation"),)

and one that offers several methods says when each paper applies, by the value
of a setting::

    cites = (Cite("10.1038/nmeth.3579", "Voronoi clustering",
                  when={"algorithm": "voronoi"}),)

A paper is named by its DOI -- the one name for it that nobody has to agree on
-- and its reference is in ``data/references.yaml``, once, however many plugins
cite it.  A plugin outside SMAPpy, whose paper is not in that file, gives the
reference with it (``reference="Smith J, ... (2020)."``).

Not every plugin cites: a loader, a filter or a histogram has no paper, and
inventing one would dilute the list.  Nor is every paper on a plugin's *page*
here: a page also cites what explains or compares.  `methods` puts the list
together for a data set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

REFERENCES = Path(__file__).resolve().parent / "data" / "references.yaml"
#: SMAPpy's own paper until it has one: the package it comes from
SMAPPY = "10.1038/s41592-020-0938-1"


@dataclass(frozen=True)
class Cite:
    """One paper a plugin rests on: ``key`` its DOI (or its name in
    ``references.yaml``), ``what`` it is cited for, in a few words, and
    ``when`` the settings under which it is used, ``{"part.field": value}``
    (a tuple: any of these); all of them must hold.  ``reference`` for a
    paper SMAPpy's own list does not have."""
    key: str
    what: str = ""
    when: Mapping[str, Any] = field(default_factory=dict)
    reference: str = ""

    def applies(self, settings) -> bool:
        """Whether a run with ``settings`` used it.  A setting that is not
        there -- a plugin changed since -- does not leave a paper out: one too
        many is deleted by its reader, one missing is not noticed."""
        for name, wanted in self.when.items():
            value = settings
            for part in name.split("."):
                value = getattr(value, part, None)
            if value is None:
                continue
            if value not in (wanted if isinstance(wanted, tuple) else (wanted,)):
                return False
        return True

    def to_dict(self) -> Dict[str, str]:
        return {k: v for k, v in (("key", self.key), ("what", self.what),
                                  ("reference", self.reference)) if v}


def cited(plugin, settings=None) -> List[Dict[str, str]]:
    """The papers a run of ``plugin`` (a class or an instance) with
    ``settings`` used, as plain data, each once."""
    out: Dict[str, Dict[str, str]] = {}
    for cite in getattr(plugin, "cites", ()) or ():
        if cite.key not in out and (settings is None or cite.applies(settings)):
            out[cite.key] = cite.to_dict()
    return list(out.values())


@lru_cache(maxsize=1)
def references() -> Dict[str, Dict[str, Any]]:
    """``references.yaml``: ``{key: {authors, title, journal, year, ...}}``."""
    import yaml
    return yaml.safe_load(REFERENCES.read_text(encoding="utf-8"))


def doi(key: str) -> str:
    return key if key.startswith("10.") else ""


def url(key: str) -> str:
    found = references().get(key) or {}
    return found.get("url") or (f"https://doi.org/{key}" if doi(key) else "")


def short(cite: Mapping[str, str]) -> str:
    """"Li et al. 2018", as in a sentence."""
    entry = references().get(cite["key"])
    if entry is None:
        year = re.search(r"\b(?:19|20)\d\d\b", cite.get("reference", ""))
        first = cite.get("reference", "").split()
        if first and year:
            return f"{first[0].strip(',.')} {year[0]}"
        return cite["key"]
    names = [a.split(",")[0] for a in entry["authors"]]
    who = names[0] if len(names) == 1 else (
        " and ".join(names) if len(names) == 2 else f"{names[0]} et al.")
    return f"{who} {entry['year']}"


def _initials(author: str) -> str:
    family, _, given = author.partition(",")
    letters = "".join(w[0] for w in re.split(r"[\s.\-]+", given.strip()) if w)
    return f"{family} {letters}".strip()


def reference(cite: Mapping[str, str]) -> str:
    """The whole reference on one line, its link last."""
    entry = references().get(cite["key"])
    link = url(cite["key"])
    if entry is None:
        text = cite.get("reference") or cite["key"]
        return text if not link or cite["key"] in text else f"{text} {link}"
    names = [_initials(a) for a in entry["authors"]]
    who = ", ".join(names if len(names) <= 6 else names[:3] + ["et al"])
    where = " ".join(str(x) for x in (entry.get("journal"), entry.get("volume")) if x)
    if entry.get("pages"):
        where += f", {entry['pages']}"
    parts = [f"{who}.", f"{entry['title']}.", f"{where} ({entry['year']})."]
    return " ".join(p for p in parts + [link] if p)


def bibtex(cites: Iterable[Mapping[str, str]],
           used_for: Optional[Mapping[str, str]] = None) -> str:
    """``cites`` as a .bib file.  ``used_for`` maps a key to what it was used
    for, written as the entry's ``note``, so the plugin stays with its paper
    in a reference manager too."""
    taken, out = set(), []
    for cite in cites:
        entry = references().get(cite["key"])
        name = re.sub(r"\W", "", short(cite).replace("et al.", ""))
        label, n = name, 1
        while label in taken:
            n += 1
            label = f"{name}{chr(96 + n)}"
        taken.add(label)
        note = (used_for or {}).get(cite["key"], "")
        if entry is None:
            fields = {"note": "; ".join(x for x in (cite.get("reference"), note) if x)}
            kind = "misc"
        else:
            kind = {"preprint": "misc", "chapter": "incollection",
                    "software": "misc"}.get(entry.get("type"), "article")
            venue = {"misc": "howpublished", "incollection": "booktitle"}.get(kind, "journal")
            fields = {"author": " and ".join(entry["authors"]),
                      "title": "{" + entry["title"] + "}", venue: entry.get("journal"),
                      "volume": entry.get("volume"),
                      "pages": str(entry.get("pages") or "").replace("-", "--"),
                      "year": entry["year"], "note": note}
        fields["doi"] = doi(cite["key"])
        if not fields["doi"]:
            fields["url"] = url(cite["key"])
        body = ",\n".join(f"  {k} = {{{_tex(k, v)}}}" for k, v in fields.items() if v)
        out.append(f"@{kind}{{{label},\n{body}\n}}")
    return "\n\n".join(out) + ("\n" if out else "")


def _tex(name: str, value) -> str:
    text = str(value)
    if name in ("doi", "url"):
        return text
    return re.sub(r"(?<!\\)([&%#_])", r"\\\1", text)
