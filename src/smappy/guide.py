"""A guide: the assistant's plan for a larger task, run by the user step by step.

`docs/ai-integration.md` ("Guided suggestions") has the decisions; the ones
that shape this module:

* **The assistant writes it; SMAPpy runs it, without the assistant.**  A
  guide is the chain format (`chain.py`) with, per step, the few keys a
  person needs to make the step themselves: why, what to look at afterwards,
  what a good result looks like and, where the assistant knows the result's
  numbers, a condition on them.  Nothing in it waits for the model: MCP
  answers calls and cannot be woken by a click, and a plan that runs in the
  GUI needs no waking.

* **A step is a unit of meaning** -- "correct the drift with RCC" -- of one
  of three kinds: a plugin, its panel opened filled in for the user to run;
  a GUI action (`do_action`'s, one click); or a place to look at, a panel,
  tab or window brought forward with its fields outlined.

* **Checks, three kinds side by side**: the text, always, for the user to
  judge; the plugin's own warnings and notice, with nothing written for
  them; and a condition on the result's numbers in *Filter ROIs*' syntax
  (`roi_manager.order.condition`) -- read from `Result.values` and the
  scalars of `Result.data`.  A condition on a name the result lacks is not
  failed but said: "the result has no ..." would only confuse as a failure.

* **What a step needs** is the columns it names (``needs``), checked against
  the table before the step.  Plugins do not declare what they read, so the
  assistant, which knows, says it; SMAPpy says which earlier step made the
  column, from the columns each run added (``made``), or that the steps
  before it are not done.

* **Dependencies between steps are the plugins' *auto*.**  A value that
  follows from an earlier result is left on *auto* or said in the step's
  text; there are no references between steps (``step2.x * 2``).

* **A finished guide saves as an ordinary chain** (`to_chain`): its plugin
  steps with the values they ran with, so it runs again in the GUI and in a
  batch without guidance.  Its actions and looks are not a chain's and are
  left out, said in the chain's description.

Qt-free: the window is `gui/guide_panel.py`, the assistant's tools
`write_guide` and `read_guide`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "smappy-guide-v1"
SUFFIX = ".guide.yaml"
# what a step is
PLUGIN, ACTION, LOOK = "plugin", "action", "look"
# where a step is: not begun, its panel opened, run (or done), passed over
STATES = ("todo", "opened", "done", "skipped")
# the keys a step's dict may hold; anything else is a mistake said back
STEP_KEYS = ("title", "plugin", "values", "fields", "action", "arguments", "window",
             "why", "look", "good", "check", "needs", "status", "ran_with",
             "outcome", "made", "result")


class GuideError(ValueError):
    """A guide that cannot be read: the message says why."""


@dataclass
class Outcome:
    """What a step's run showed: its checks, as the guide shows them."""
    passed: Optional[bool] = None       # the condition: True, False, None (none, or unread)
    said: str = ""                      # why the condition read as it did
    warnings: List[str] = field(default_factory=list)   # the plugin's ctx.warn
    notice: str = ""                    # the panel's notice after the run
    numbers: Dict[str, Any] = field(default_factory=dict)  # the result's, for the condition
    text: str = ""                      # the result's text, its start

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.passed is not None:
            out["passed"] = self.passed
        for key in ("said", "notice", "text"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.warnings:
            out["warnings"] = list(self.warnings)
        if self.numbers:
            out["numbers"] = dict(self.numbers)
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Outcome":
        raw = raw or {}
        return cls(passed=raw.get("passed"), said=str(raw.get("said") or ""),
                   warnings=[str(w) for w in raw.get("warnings") or []],
                   notice=str(raw.get("notice") or ""),
                   numbers=dict(raw.get("numbers") or {}),
                   text=str(raw.get("text") or ""))

    @property
    def troubled(self) -> bool:
        """Whether the user should look again: a failed condition or a warning."""
        return self.passed is False or bool(self.warnings)


@dataclass
class GuideStep:
    title: str
    plugin: str = ""                    # a plugin's path: its panel, filled in
    values: Dict[str, Any] = field(default_factory=dict)   # suggested, by dotted name
    fields: List[str] = field(default_factory=list)        # outlined; empty: values' names
    action: str = ""                    # a GUI action, do_action's name
    arguments: Dict[str, Any] = field(default_factory=dict)
    window: str = ""                    # a panel, tab or window to look at, read_gui's name
    why: str = ""
    look: str = ""                      # what to look at afterwards
    good: str = ""                      # what a good result looks like
    check: str = ""                     # a condition on the result's numbers
    needs: List[str] = field(default_factory=list)          # columns read
    # where it stands, kept in the file so a guide can be picked up again
    status: str = "todo"
    ran_with: Optional[Dict[str, Any]] = None   # the settings the user ran it with
    outcome: Optional[Outcome] = None
    made: List[str] = field(default_factory=list)          # columns its run added
    result: str = ""                    # the assistant's id of its kept result

    @property
    def kind(self) -> str:
        return PLUGIN if self.plugin else ACTION if self.action else LOOK

    def outlined(self) -> List[str]:
        return list(self.fields) or list(self.values)

    def changed(self) -> Dict[str, Tuple[Any, Any]]:
        """What the user ran with that differs from the suggestion:
        ``{name: (suggested, ran)}``."""
        if not self.ran_with:
            return {}
        return {k: (v, self.ran_with.get(k)) for k, v in self.values.items()
                if k in self.ran_with and not _same(v, self.ran_with[k])}

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"title": self.title}
        for key in ("plugin", "action", "window"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        for key in ("values", "arguments"):
            if getattr(self, key):
                out[key] = dict(getattr(self, key))
        for key in ("fields", "needs"):
            if getattr(self, key):
                out[key] = list(getattr(self, key))
        for key in ("why", "look", "good", "check"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.status != "todo":
            out["status"] = self.status
        if self.ran_with is not None:
            out["ran_with"] = dict(self.ran_with)
        if self.outcome is not None:
            out["outcome"] = self.outcome.to_dict()
        if self.made:
            out["made"] = list(self.made)
        if self.result:
            out["result"] = self.result
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], number: int = 0) -> "GuideStep":
        where = f"step {number}" if number else "a step"
        if not isinstance(raw, dict):
            raise GuideError(f"{where} is not a mapping: {raw!r}")
        unknown = sorted(set(raw) - set(STEP_KEYS))
        if unknown:
            raise GuideError(f"{where} has no key {', '.join(unknown)}; a step takes "
                             + ", ".join(STEP_KEYS[:12]))
        title = str(raw.get("title") or "").strip()
        if not title:
            raise GuideError(f"{where} needs a `title`: what the step does, in a few words")
        kinds = [k for k in ("plugin", "action", "window") if raw.get(k)]
        if len(kinds) != 1:
            raise GuideError(f"{where} ({title!r}) needs one of `plugin`, `action` or "
                             f"`window`, not {' and '.join(kinds) or 'none'}")
        for key in ("values", "arguments"):
            if not isinstance(raw.get(key) or {}, dict):
                raise GuideError(f"{where} ({title!r}): `{key}` must be a mapping")
        if raw.get("values") and not raw.get("plugin"):
            raise GuideError(f"{where} ({title!r}): `values` are a plugin's settings; "
                             "an action takes `arguments`")
        status = str(raw.get("status") or "todo")
        if status not in STATES:
            raise GuideError(f"{where}: status {status!r} is not one of {', '.join(STATES)}")
        check = str(raw.get("check") or "").strip()
        if check:
            names_in(check)             # a condition that cannot be read is refused now
        from .plugins import moved
        plugin, values = (moved(str(raw["plugin"]), dict(raw.get("values") or {}))
                          if raw.get("plugin") else ("", {}))
        outcome = raw.get("outcome")
        return cls(title=title, plugin=plugin, values=dict(values),
                   fields=_names(raw.get("fields")),
                   action=str(raw.get("action") or ""),
                   arguments=dict(raw.get("arguments") or {}),
                   window=str(raw.get("window") or ""),
                   why=str(raw.get("why") or ""), look=str(raw.get("look") or ""),
                   good=str(raw.get("good") or ""), check=check,
                   needs=_names(raw.get("needs")), status=status,
                   ran_with=dict(raw["ran_with"]) if raw.get("ran_with") else None,
                   outcome=Outcome.from_dict(outcome) if outcome else None,
                   made=_names(raw.get("made")), result=str(raw.get("result") or ""))


@dataclass
class Guide:
    title: str
    steps: List[GuideStep] = field(default_factory=list)
    description: str = ""
    origin: Optional[Path] = None       # the file it was read from; not written

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"schema": SCHEMA, "title": self.title}
        if self.description:
            out["description"] = self.description
        out["steps"] = [s.to_dict() for s in self.steps]
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], origin: Optional[Path] = None) -> "Guide":
        if not isinstance(raw, dict):
            raise GuideError("a guide is a mapping: title, description, steps")
        schema = raw.get("schema", SCHEMA)
        if schema != SCHEMA:
            raise GuideError(f"a {schema!r} file is not a guide ({SCHEMA})")
        steps = raw.get("steps")
        if not isinstance(steps, list) or not steps:
            raise GuideError("a guide needs `steps`, a list of at least one")
        title = str(raw.get("title") or "").strip()
        if not title:
            raise GuideError("a guide needs a `title`: the task, in a few words")
        return cls(title=title, description=str(raw.get("description") or ""),
                   steps=[GuideStep.from_dict(s, i + 1) for i, s in enumerate(steps)],
                   origin=origin)

    # ------------------------------------------------------------ where it is
    def current(self) -> Optional[int]:
        """The first step not done nor passed over, or None when all are."""
        return next((i for i, s in enumerate(self.steps)
                     if s.status in ("todo", "opened")), None)

    def finished(self) -> bool:
        return self.current() is None

    def missing(self, index: int, columns) -> List[str]:
        """What step ``index`` needs that the table lacks, a sentence each:
        which earlier step makes it, or that the steps before are not done.
        ``columns`` the table's column names now."""
        have = set(columns or ())
        step = self.steps[index]
        out = []
        for name in step.needs:
            if name in have:
                continue
            maker = next((j for j in range(index) if name in self.steps[j].made), None)
            if maker is not None:
                out.append(f"needs `{name}`, which step {maker + 1} "
                           f"({self.steps[maker].title}) made; the table has lost it since")
                continue
            # a look makes nothing: only a plugin or an action could
            undone = [j + 1 for j in range(index) if self.steps[j].kind != LOOK
                      and self.steps[j].status in ("todo", "opened")]
            if undone:
                out.append(f"needs `{name}`, which the table has not got yet; step"
                           f"{'s' if len(undone) > 1 else ''} "
                           f"{', '.join(map(str, undone))} before it "
                           f"{'are' if len(undone) > 1 else 'is'} not done")
            else:
                out.append(f"needs `{name}`, which the table has not got")
        return out

    def state(self) -> Dict[str, Any]:
        """The guide as the assistant reads it back (`read_guide`): every
        step with where it stands and what differs from its suggestion."""
        steps = []
        for i, s in enumerate(self.steps):
            entry = {"step": i + 1, "title": s.title, "kind": s.kind, "status": s.status}
            if s.plugin:
                entry["plugin"] = s.plugin
            changed = s.changed()
            if changed:
                entry["changed_by_user"] = {k: {"suggested": a, "ran": b}
                                            for k, (a, b) in changed.items()}
            if s.outcome is not None:
                entry["outcome"] = s.outcome.to_dict()
            if s.made:
                entry["made"] = list(s.made)
            if s.result:
                entry["result"] = s.result
            steps.append(entry)
        current = self.current()
        return {"title": self.title, "steps": steps,
                "current": None if current is None else current + 1,
                "finished": current is None}

    # ------------------------------------------------------------ as a chain
    def to_chain(self, title: str = ""):
        """The guide as an ordinary chain (`chain.ChainSpec`): its plugin
        steps not passed over, each with the values it ran with where it
        ran, else its suggestion.  Actions and looks are no chain's: the
        description says which were left out."""
        from .chain import ChainSpec, Step
        from . import plugins
        steps, left = [], []
        for s in self.steps:
            if s.status == "skipped":
                continue
            if s.kind != PLUGIN:
                left.append(s.title)
                continue
            try:
                version = getattr(plugins.get(s.plugin), "version", "")
            except Exception:
                version = ""
            values = dict(s.ran_with) if s.ran_with is not None else dict(s.values)
            steps.append(Step(plugin=s.plugin, label=s.title, values=values,
                              version=str(version or "")))
        if not steps:
            raise GuideError("the guide has no plugin step to make a chain of")
        description = self.description or f"from the guide {self.title!r}"
        if left:
            description += ("; done by hand in the guide and not in the chain: "
                            + "; ".join(left))
        return ChainSpec(steps=steps, description=description,
                         path=f"Analysis/Chains/{title or self.title}")


# ---------------------------------------------------------------- the checks

def names_in(check: str) -> List[str]:
    """The names a condition reads; a GuideError for one that cannot be read."""
    from .roi_manager.order import condition
    try:
        return condition(check)[1]
    except ValueError as error:
        raise GuideError(f"the check {check!r}: {error}") from None


def numbers_of(result) -> Dict[str, Any]:
    """A result's numbers by name, for a condition: `Result.values`, then the
    scalars of `Result.data` (one level of nested mappings as ``a.b``).
    Numbers and short text only: arrays are not a check's."""
    out: Dict[str, Any] = {}

    def take(name, value):
        if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
            value = value.item()
        if isinstance(value, bool) or isinstance(value, (int, float)):
            out.setdefault(name, value)
        elif isinstance(value, str) and len(value) <= 80:
            out.setdefault(name, value)

    for name, value in (getattr(result, "values", None) or {}).items():
        take(str(name), value)
    for name, value in (getattr(result, "data", None) or {}).items():
        if isinstance(value, dict):
            for inner, v in value.items():
                take(f"{name}.{inner}", v)
        else:
            take(str(name), value)
    return out


def judge(check: str, numbers: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    """A step's condition on its result's numbers: ``(passed, said)``.
    None where there is no condition or the result lacks a name it reads --
    said, not failed."""
    if not check:
        return None, ""
    from .roi_manager.order import condition
    test, names = condition(check)
    absent = [n for n in names if n not in numbers]
    if absent:
        have = ", ".join(sorted(numbers)[:12]) or "none"
        return None, (f"not checked: the result has no {', '.join(absent)} "
                      f"(it has {have})")
    shown = ", ".join(f"{n} = {_short(numbers[n])}" for n in dict.fromkeys(names))
    if test(numbers):
        return True, f"{check}: yes ({shown})"
    return False, f"{check}: no ({shown})"


def outcome_of(step: GuideStep, result, warnings=(), notice: str = "") -> Outcome:
    """What a step's run showed, its condition judged."""
    numbers = numbers_of(result)
    passed, said = judge(step.check, numbers)
    wanted = names_in(step.check) if step.check else []
    return Outcome(passed=passed, said=said, warnings=[str(w) for w in warnings],
                   notice=notice or "",
                   numbers={k: _plain(numbers[k]) for k in wanted if k in numbers},
                   text=(getattr(result, "text", "") or "")[:600])


# ---------------------------------------------------------------- the file

def read(path) -> Guide:
    import yaml
    path = Path(path).expanduser()
    return Guide.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")), origin=path)


def parse(text: str) -> Guide:
    """A guide from its YAML (or JSON) text."""
    import yaml
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise GuideError(f"not YAML: {error}") from None
    return Guide.from_dict(raw)


def write(guide: Guide, path) -> Path:
    import yaml
    from .chain import _plain as plain
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(plain(guide.to_dict()), sort_keys=False,
                                   default_flow_style=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def _names(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _plain(value):
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value
