"""Each plugin's page: what it does, how, and every setting it has.

A page is written by hand -- the explanation, the theory, the references --
and completed from the plugin itself, so the parts that can go out of date by
themselves never do:

* the title, where the plugin sits in the menus, its version and the one-line
  summary come from the class (`Plugin.description`);
* the parameter table comes from `Plugin.specs()` -- label, default, unit,
  bounds, choices and the ``help`` that is also the tooltip -- with a page's
  own ``### name`` notes under *Parameters* merged into the rows;
* a ```` ```figure ```` block is Python that draws with the plugin's own
  functions, run when the page is shown, so a figure shows what the code does
  today rather than what it did when somebody took a screenshot.

What cannot be generated is the prose, and for that the page records which
`Plugin.version` it describes.  A version is bumped when a change moves the
numbers, which is exactly when an explanation of the algorithm may have
become wrong, and ``tests/test_plugin_docs.py`` fails until the page has been
re-read and its version brought along.  A refactor that changes nothing a
user could see is not caught, and should not be.

Where a page lives: ``<root>/docs/<plugin path>.md`` for any plugin root --
the shipped pages are ``src/smappy/plugins/docs/`` -- or, for a plugin
dropped in as a single file, ``<file>.md`` beside ``<file>.py``.  A plugin
with no page still gets one, generated: the summary and the parameters.

The page format::

    ---
    version: "1"                          # the Plugin.version described
    covers: [smappy.rcc.estimate_drift_rcc]   # the code the prose explains
    ---
    ## What it does
    ...  $\\sigma = S/\\sqrt{N}$  ...

    ```figure What the caption says.
    fig.set_size_inches(6, 2.5)           # `fig` is a matplotlib Figure
    ax = fig.subplots()
    ...
    ```

    ## Parameters
    ### max_drift_nm
    A longer note than the tooltip, shown in the row.

A ```` ```figure-setup ```` block is run once for all the page's figures --
the simulation they draw from -- and only when one of them is not cached.

``covers`` names the functions whose behaviour the prose describes.  They must
exist (a test checks), and their modules' source is part of a figure's cache
key, so a figure is redrawn when the code under it changes.

Maths is ``$...$`` and ``$$...$$``, set by ziamath with matplotlib's mathtext
as the fallback (see "the maths" below); a page is written in what both
accept.

`render` gives HTML plus the images it refers to, as bytes, and knows nothing
about Qt: the Help window hands the images to its document, and
``python -m smappy.docs`` writes them next to the HTML.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import importlib
import io
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .markup import Converter

DOCS_DIR = "docs"
# a figure's source, hashed with the code it draws; bump to redraw them all
_FIGURE_CACHE_VERSION = "1"


# ---------------------------------------------------------------------- pages
@dataclass
class Page:
    """A page as written: its front matter and its Markdown body."""
    path: Optional[Path]
    body: str = ""
    version: Optional[str] = None
    covers: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)   # the whole front matter

    @property
    def written(self) -> bool:
        return self.path is not None


def page_file(plugin_path: str, origin: Optional[Path] = None) -> Optional[Path]:
    """The Markdown file documenting ``plugin_path``, or None.

    Looked for under every plugin root, the user's first so a user can
    rewrite a shipped page as they can shadow a shipped plugin, then beside the
    plugin's own file.
    """
    from .. import plugins
    for _, root in reversed(plugins.roots()):
        candidate = Path(root) / DOCS_DIR / f"{plugin_path}.md"
        if candidate.is_file():
            return candidate
    if origin is not None and Path(origin).suffix == ".py":
        beside = Path(origin).with_suffix(".md")
        if beside.is_file():
            return beside
    return None


def read_page(file: Optional[Path]) -> Page:
    """Split front matter from body.  A missing file is an empty page."""
    if file is None:
        return Page(None)
    text = Path(file).read_text(encoding="utf-8")
    meta: Dict[str, Any] = {}
    match = re.match(r"---\s*\n(.*?)\n---\s*\n", text, flags=re.S)
    if match:
        import yaml
        meta = yaml.safe_load(match.group(1)) or {}
        text = text[match.end():]
    version = meta.get("version")
    covers = meta.get("covers") or []
    if isinstance(covers, str):
        covers = [covers]
    return Page(Path(file), text, None if version is None else str(version),
                [str(c) for c in covers], dict(meta))


# ------------------------------------------------------------------ panels
PANELS = Path(__file__).with_name("panels")
PANEL_ROOT = "Panels"


@dataclass
class Panel:
    """A page for what is not a plugin: a tab, a window, a tool.

    It stands where a plugin class would in `render` -- a path, a name, a
    summary -- with no settings to generate a table from: those panels build
    their widgets by hand, so the page names its controls itself, one
    ``### label`` each under *Controls*, and a test checks the labels against
    the widget (the front matter's ``widget``) so a renamed control fails.
    Its path is under ``Panels/``, so a page links to one as to a plugin
    (``plugin:Panels/Render tab``).
    """
    path: str
    name: str
    file: Path
    description: str = ""
    widget: str = ""
    version = None
    per_region = False
    live = False
    __doc__ = ""

    @staticmethod
    def has_preview() -> bool:
        return False

    @staticmethod
    def specs() -> dict:
        return {}


def panels() -> Dict[str, Panel]:
    """Every panel page shipped, by path."""
    out: Dict[str, Panel] = {}
    for file in sorted(PANELS.glob("*.md")):
        page = read_page(file)
        name = str(page.meta.get("title") or file.stem)
        path = f"{PANEL_ROOT}/{file.stem}"
        out[path] = Panel(path, name, file, str(page.meta.get("summary") or ""),
                          str(page.meta.get("widget") or ""))
    return out


def page_for(plugin_cls, origin: Optional[Path] = None) -> Page:
    if isinstance(plugin_cls, Panel):
        return read_page(plugin_cls.file)
    if origin is None:
        origin = _origin(plugin_cls)
    return read_page(page_file(plugin_cls.path, origin))


def _origin(plugin_cls) -> Optional[Path]:
    import sys
    file = getattr(sys.modules.get(plugin_cls.__module__), "__file__", None)
    return Path(file) if file else None


def resolve(dotted: str):
    """``"smappy.rcc.estimate_drift_rcc"`` -> the object, or raise."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise ImportError(dotted)


# ------------------------------------------------------------ generated parts
def _format_default(spec) -> str:
    value = spec.default
    info = spec.info
    if value is None:
        return "auto" if spec.optional else "&ndash;"
    if info.auto_value is not None and value == info.auto_value:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    choices = info.choices
    if callable(choices):
        try:
            choices = choices()
        except Exception:
            choices = None
    if choices:
        for choice in choices:
            if isinstance(choice, (tuple, list)) and choice[0] == value:
                return html.escape(str(choice[1]))
    if isinstance(value, str):
        return html.escape(value) if value else "&ndash;"
    if isinstance(value, float):
        text = f"{value:g}"
    elif isinstance(value, (list, tuple)):
        text = ", ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in value)
    elif dataclasses.is_dataclass(value):
        return "&ndash;"
    else:
        text = str(value)
    return html.escape(text + (f" {info.unit}" if info.unit else ""))


def _bounds(info) -> str:
    unit = f" {info.unit}" if info.unit else ""
    if info.min == 0 and info.max is None:
        return ""                      # "not negative" goes without saying
    if info.min is not None and info.max is not None:
        return f"{info.min:g} to {info.max:g}{unit}"
    if info.min is not None:
        return f"at least {info.min:g}{unit}"
    if info.max is not None:
        return f"at most {info.max:g}{unit}"
    return ""


def _choices(info) -> str:
    if not info.choices or callable(info.choices):
        return ""
    labels = [str(c[1]) if isinstance(c, (tuple, list)) else str(c)
              for c in info.choices]
    return "; ".join(labels)


def parameter_notes(body: str) -> Tuple[str, Dict[str, str]]:
    """Take the ``### name`` notes out of a page's *Parameters* section.

    Returns the body without them, and the notes by dotted field name.  The
    rest of the section -- an introduction before the first note -- stays
    where it was, and the table goes after it.
    """
    match = re.search(r"^##\s+Parameters\s*$", body, flags=re.M)
    if not match:
        return body, {}
    start = match.end()
    after = re.search(r"^##\s+\S", body[start:], flags=re.M)
    end = start + after.start() if after else len(body)
    section = body[start:end]
    notes: Dict[str, str] = {}
    pieces = re.split(r"^###\s+(\S+)\s*$", section, flags=re.M)
    intro = pieces[0]
    for name, text in zip(pieces[1::2], pieces[2::2]):
        notes[name.strip("`")] = text.strip()
    return body[:start] + intro.rstrip() + "\n\n<!--parameters-->\n\n" + body[end:], notes


_SETUP = re.compile(r"^```figure-setup[^\n]*\n(.*?)^```[^\n]*\n?", flags=re.S | re.M)


def figure_setup(body: str) -> Tuple[str, str]:
    """Take the ```` ```figure-setup ```` blocks out: ``(body, their code)``."""
    return _SETUP.sub("", body), "\n".join(_SETUP.findall(body))


def leaves(specs, prefix: str = ""):
    """``(dotted name, spec, part path)`` for every field, parts expanded."""
    for name, spec in specs.items():
        if spec.info.hidden:
            continue
        dotted = prefix + name
        if spec.children is not None:
            yield from leaves(spec.children, dotted + ".")
        elif spec.items is not None:
            # a list of parts: the list, then an item's fields, named without
            # an index -- each is explained once, for every item
            yield dotted, spec
            yield from leaves(spec.items, dotted + ".")
        else:
            yield dotted, spec


def _sentence(text: str) -> str:
    """A tooltip as a sentence: capitalised, with a full stop.

    Only a plain word is capitalised; a tooltip that opens with a name or an
    expression (``x_nm=xnm, ...``) means it as written.
    """
    text = text.strip()
    first = text.split(" ", 1)[0].rstrip(":,;")
    if first.isalpha() and first.islower():
        text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def parameter_table(specs, notes: Dict[str, str], converter: Converter) -> str:
    """Every setting as a row: what it is called, its default, what it does."""
    if not specs:
        return "<p><i>This plugin has no settings.</i></p>"
    rows = ['<table class="params" width="100%" cellspacing="0" cellpadding="5">',
            '<tr><th align="left">setting</th><th align="left">default</th>'
            '<th align="left">what it does</th></tr>']

    def emit(specs, prefix: str, depth: int) -> None:
        for name, spec in specs.items():
            info = spec.info
            if info.hidden:
                continue
            dotted = prefix + name
            if spec.children is not None:
                doc = (spec.type.__doc__ or "").strip().split("\n\n")[0]
                doc = " ".join(doc.split()) if not doc.startswith(
                    spec.type.__name__ + "(") else ""
                doc = doc.replace("``", "`")        # a docstring's literal
                note = notes.get(dotted, "")
                text = converter.inline(doc)
                if note:
                    text += "".join(converter._blocks(note.splitlines()))
                rows.append(f'<tr class="part"><td colspan="3"><b>'
                            f'{html.escape(info.label or name)}</b>'
                            f'{" &ndash; " + text if text else ""}</td></tr>')
                emit(spec.children, dotted + ".", depth + 1)
                continue
            if spec.items is not None:
                note = notes.get(dotted, "")
                text = converter.inline(_sentence(info.help)) if info.help else ""
                if note:
                    text += "".join(converter._blocks(note.splitlines()))
                rows.append(f'<tr class="part"><td colspan="3"><b>'
                            f'{html.escape(info.label or name)}</b> (a list; each '
                            f'item has the settings below)'
                            f'{" &ndash; " + text if text else ""}</td></tr>')
                emit(spec.items, dotted + ".", depth + 1)
                continue
            label = html.escape(info.label or name)
            more = ' <span class="more">(more)</span>' if info.advanced else ""
            parts = []
            if info.help:
                parts.append(converter.inline(_sentence(info.help)))
            note = notes.get(dotted)
            if note:
                parts.append("".join(converter._blocks(note.splitlines())))
            extra = [x for x in (_choices(info) and "Choices: " + _choices(info),
                                 _bounds(info)) if x]
            if extra:
                parts.append(f'<span class="range">{html.escape("; ".join(extra))}'
                             f'</span>')
            indent = "&nbsp;&nbsp;&nbsp;" * depth
            rows.append(f"<tr><td>{indent}<b>{label}</b>{more}<br>{indent}"
                        f'<code class="name">{html.escape(dotted)}</code></td>'
                        f"<td>{_format_default(spec)}</td>"
                        f"<td>{' '.join(parts) or '&ndash;'}</td></tr>")

    emit(specs, "", 0)
    rows.append("</table>")
    return "\n".join(rows)


def header(plugin_cls) -> str:
    """The generated top of every page: name, place, what it is."""
    path = plugin_cls.path or ""
    crumbs = " &rsaquo; ".join(html.escape(p) for p in path.split("/")[:-1])
    facts = ([] if plugin_cls.version is None
             else [f"version {html.escape(str(plugin_cls.version))}"])
    if getattr(plugin_cls, "per_region", False):
        facts.append("can run once per region")
    try:
        if plugin_cls.has_preview():
            facts.append("has a preview")
    except Exception:
        pass
    if getattr(plugin_cls, "follow_roi", False):
        facts.append("can follow the ROI")
    out = [f"<h1>{html.escape(plugin_cls.name or path)}</h1>",
           f'<p class="crumbs">{" &middot; ".join([crumbs] + facts)}</p>']
    summary = plugin_cls.description or (plugin_cls.__doc__ or "").strip().split("\n")[0]
    if summary:
        # formatted, not escaped: a description may name a `column`
        out.append(f'<p class="summary">{Converter().inline(summary)}</p>')
    return "\n".join(out)


# ---------------------------------------------------------------- the images
@dataclass
class Rendered:
    """A page as HTML, and the images it names, as bytes by name.

    A name's extension says what the bytes are: ``.png``, or ``.svg`` for a
    formula drawn by ziamath.
    """
    html: str
    images: Dict[str, bytes] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


_FIGURE_CACHE: Dict[str, bytes] = {}
# rendered at this many device pixels per logical one, and shown at 1/SCALE,
# so the images stay sharp on a high-density screen
SCALE = 2.0


# -------------------------------------------------------------------- the maths
#
# Two renderers.  ziamath lays a formula out as TeX does, from the maths
# tables of an OpenType maths font (STIX Two Math): full-size fractions on a
# line of their own, brackets that grow with what they hold, TeX's spacing --
# which is what makes a formula look typeset rather than drawn.  It is pure
# Python and writes SVG.  matplotlib's mathtext, in Computer Modern, is the
# fallback: already installed and fast, but it sets every fraction small and
# does not size brackets.  A formula ziamath refuses falls back on its own, and
# ``SMAPPY_DOCS_MATH=mathtext`` falls back for everything (the test renders
# every page's maths with both, so the fallback never meets a formula it
# cannot draw).
#
# About 80 ms a displayed formula with ziamath, against a few with mathtext,
# so formulas are cached in memory and on disk like the figures.

@dataclass
class MathImage:
    """One formula: the image, and where its baseline is, in logical pixels."""
    data: bytes
    ext: str                    # "svg" or "png"
    width: float
    height: float
    depth: float                # how far it reaches below the baseline
    renderer: str = ""

    def on_line(self, line: "QtLine") -> "MathImage":
        """Padded so that Qt, centring it, puts its baseline on the text's.

        A viewer that can only centre an inline image (Qt's
        ``vertical-align: middle``) does not centre it on a fixed height: Qt
        gives the image an ascent of ``(height + x/2) / 2`` and a descent of
        ``(height - x/2) / 2`` (`QTextDocumentLayout::resizeInlineObject`),
        the line takes the larger of those and the font's own, and the image
        is drawn in the middle of that line.  So where it lands depends on
        how tall it is against the text: centring every formula a quarter of
        an x-height up, which is right only for one taller than the line,
        left the usual inline formula a pixel or more above the text.

        The padding is found by bisection: padding the top raises the
        image's centre faster than it raises the line's, padding the bottom
        lowers it faster, so the mismatch is monotonic in either.
        """
        above0, below0 = self.height - self.depth, self.depth

        def mismatch(top: float, bottom: float) -> float:
            above, below = above0 + top, below0 + bottom
            height = above + below
            line_above = max(line.ascent, (height + line.half_x) / 2)
            line_below = max(line.descent, (height - line.half_x) / 2)
            return (above - below) - (line_above - line_below)

        start = mismatch(0.0, 0.0)
        if abs(start) < 1e-3:
            return self
        side = (lambda pad: mismatch(pad, 0.0)) if start < 0 else \
            (lambda pad: -mismatch(0.0, pad))
        low, high = 0.0, 1.0
        while side(high) < 0:
            high *= 2
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if side(mid) < 0 else (low, mid)
        top, bottom = (high, 0.0) if start < 0 else (0.0, high)
        if self.ext == "svg":
            data = _pad_svg(self.data, top, bottom)
        else:
            data = _pad_png(self.data, top * SCALE, bottom * SCALE)
        return MathImage(data, self.ext, self.width, self.height + top + bottom,
                         self.depth + bottom, self.renderer)


@dataclass
class QtLine:
    """The text line Qt sets an inline formula in, in logical pixels: the
    font's ascent and descent, and half its x-height as Qt rounds it."""
    ascent: float
    descent: float
    half_x: float


_MATH_CACHE: Dict[str, MathImage] = {}


def math_renderer() -> str:
    """The renderer asked for: ``ziamath`` unless ``SMAPPY_DOCS_MATH`` says
    ``mathtext``, or ziamath is not installed."""
    import os
    wanted = os.environ.get("SMAPPY_DOCS_MATH", "ziamath").strip().lower()
    if wanted == "ziamath":
        from importlib.util import find_spec
        if find_spec("ziamath") is None:
            return "mathtext"
    return "mathtext" if wanted == "mathtext" else "ziamath"


def math_image(tex: str, display: bool, color: str = "black",
               size_pt: float = 10.0, renderer: Optional[str] = None) -> MathImage:
    """One formula, the size of the text around it (``size_pt``)."""
    renderer = renderer or math_renderer()
    key = hashlib.sha1(repr((_math_version(renderer), tex, display, color,
                             size_pt)).encode()).hexdigest()
    if key in _MATH_CACHE:
        return _MATH_CACHE[key]
    cached = _disk_cache() / "math" / f"{key}.json" if _disk_cache() else None
    if cached is not None and cached.is_file():
        try:
            import base64
            import json
            saved = json.loads(cached.read_text(encoding="utf-8"))
            saved["data"] = base64.b64decode(saved["data"])
            _MATH_CACHE[key] = MathImage(**saved)
            return _MATH_CACHE[key]
        except (OSError, ValueError, TypeError, KeyError):
            pass
    if renderer == "ziamath":
        try:
            image = _ziamath(tex, display, color, size_pt)
        except Exception:
            # what latex2mathml does not know, mathtext may; if neither
            # does, mathtext's error is the one reported
            return math_image(tex, display, color, size_pt, "mathtext")
    else:
        image = _mathtext(tex, display, color, size_pt)
    _MATH_CACHE[key] = image
    if cached is not None:
        try:
            import base64
            import json
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps({**dataclasses.asdict(image),
                                          "data": base64.b64encode(image.data).decode()}),
                              encoding="utf-8")
        except OSError:
            pass
    return image


def _math_version(renderer: str) -> str:
    try:
        from importlib.metadata import version
        return f"{renderer} {version(renderer if renderer == 'ziamath' else 'matplotlib')}"
    except Exception:
        return renderer


def _ziamath(tex: str, display: bool, color: str, size_pt: float) -> MathImage:
    import ziamath

    # SVG 1.1: the SVG 2 output shares glyphs through <symbol>, which Qt's SVG
    # renderer does not draw -- the formula comes out as its fraction bars
    ziamath.config.svg2 = False
    # px at 96 dpi; displayed maths a touch larger, as a book sets it.
    # STIX has a smaller x-height than the sans-serif text around it, so it
    # is set 15% larger to look the same size
    size = size_pt * 96 / 72 * 1.15 * (1.1 if display else 1.0)
    svg = ziamath.Latex(tex, size=size, inline=not display, color=color).svg()
    x, y, width, height = (float(v) for v in
                           re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    # the baseline is y = 0 of the view box, so what lies below it is its depth
    return MathImage(svg.encode(), "svg", width, height, max(y + height, 0.0), "ziamath")


def _mathtext(tex: str, display: bool, color: str, size_pt: float) -> MathImage:
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser, math_to_image

    size = size_pt * (1.1 if display else 1.0)
    prop = FontProperties(size=size, math_fontfamily="cm")
    text = f"${tex}$"
    # logical px at 96 dpi: the size a sentence around it is drawn at
    parsed = MathTextParser("path").parse(text, dpi=96, prop=prop)
    buffer = io.BytesIO()
    math_to_image(text, buffer, prop=prop, dpi=96 * SCALE, format="png", color=color)
    # parsed.height is the whole height, depth included: adding the depth
    # again declared the image taller than it is, and every formula was
    # stretched upright -- the "squeezed" look
    return MathImage(buffer.getvalue(), "png", float(parsed.width),
                     float(parsed.height), float(parsed.depth), "mathtext")


def _pad_svg(svg: bytes, top: float, bottom: float) -> bytes:
    text = svg.decode()
    x, y, width, height = (float(v) for v in
                           re.search(r'viewBox="([^"]+)"', text).group(1).split())
    new_height = height + top + bottom
    text = re.sub(r'viewBox="[^"]+"',
                  f'viewBox="{x:g} {y - top:g} {width:g} {new_height:g}"', text, count=1)
    text = re.sub(r'(<svg[^>]*?)height="[^"]+"', rf'\g<1>height="{new_height:g}"',
                  text, count=1)
    return text.encode()


def _pad_png(png: bytes, top: float, bottom: float) -> bytes:
    from PIL import Image
    image = Image.open(io.BytesIO(png))
    padded = Image.new(image.mode, (image.width, image.height + round(top) + round(bottom)))
    padded.paste(image, (0, round(top)))
    buffer = io.BytesIO()
    padded.save(buffer, format="PNG")
    return buffer.getvalue()


def _figure_key(code: str, covers: List[str]) -> str:
    digest = hashlib.sha1((_FIGURE_CACHE_VERSION + code).encode())
    for dotted in covers:
        try:
            obj = resolve(dotted)
            module = obj if hasattr(obj, "__file__") else \
                importlib.import_module(obj.__module__)
            digest.update(Path(module.__file__).read_bytes())
        except Exception:
            digest.update(dotted.encode())
    return digest.hexdigest()


def draw_figure(code: str, covers: List[str] = (), setup: str = "",
                shared: Optional[Dict[str, Any]] = None) -> bytes:
    """Run a figure block and return it as a PNG.

    The block gets ``fig`` (a `matplotlib.figure.Figure`, 6 x 3 inches unless
    it says otherwise) and ``np``, and draws with the plugin's own functions.
    No pyplot: the figure is drawn off screen, whatever backend the program
    runs, and nothing is left open afterwards.

    ``setup`` is the page's ```` ```figure-setup ```` code -- a simulation
    several figures draw from -- run at most once per page into ``shared``,
    and only if some figure is not already cached.
    """
    key = _figure_key(setup + "\n" + code, list(covers))
    if key in _FIGURE_CACHE:
        return _FIGURE_CACHE[key]
    cached = _disk_cache() / f"{key}.png" if _disk_cache() else None
    if cached is not None and cached.is_file():
        _FIGURE_CACHE[key] = cached.read_bytes()
        return _FIGURE_CACHE[key]

    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    shared = {} if shared is None else shared
    if not shared:
        shared.update({"np": np, "__name__": "figure"})
        if setup:
            exec(compile(setup, "<figure-setup>", "exec"), shared)
    fig = Figure(figsize=(6, 3))
    FigureCanvasAgg(fig)
    exec(compile(code, "<figure>", "exec"), {**shared, "fig": fig})
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=96 * SCALE, bbox_inches="tight",
                facecolor="white")
    png = buffer.getvalue()
    _FIGURE_CACHE[key] = png
    if cached is not None:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(png)
        except OSError:
            pass
    return png


def _disk_cache() -> Optional[Path]:
    try:
        from .. import config
        return config.config_dir() / "cache" / "docs"
    except Exception:
        return None


def _png_size(png: bytes) -> Tuple[int, int]:
    """Width and height from a PNG's header, without decoding it."""
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


# ------------------------------------------------------------------ rendering
def render(plugin_cls, color: str = "black", size_pt: float = 10.0,
           figures: bool = True, link=None, origin: Optional[Path] = None,
           qt_line: Optional[QtLine] = None) -> Rendered:
    """The whole page for ``plugin_cls``: generated and written parts together.

    ``color`` is the text colour the maths is drawn in, so a dark palette gets
    light formulas.  An inline formula is put on the baseline with
    ``vertical-align`` by its depth, which a browser honours; a viewer that
    can only centre an image (Qt) passes ``qt_line`` -- the line it centres
    one in -- and gets formulas padded to suit (`MathImage.on_line`).  ``link`` rewrites a link target (the exporter turns
    ``plugin:`` links into files).  A figure that fails is shown as its error
    rather than failing the page; `Rendered.errors` collects them.
    """
    page = page_for(plugin_cls, origin)
    out = Rendered("")
    counter = [0]

    def name(kind: str, ext: str = "png") -> str:
        counter[0] += 1
        return f"{kind}{counter[0]}.{ext}"

    def math(tex: str, display: bool) -> str:
        try:
            image = math_image(tex, display, color, size_pt)
        except Exception as error:
            out.errors.append(f"maths {tex!r}: {error}")
            return f"<code>{html.escape(tex)}</code>"
        if not display and qt_line is not None:
            image = image.on_line(qt_line)
        file = name("math", image.ext)
        out.images[file] = image.data
        align = ("" if display else ' style="vertical-align: middle"'
                 if qt_line is not None else
                 f' style="vertical-align: {-image.depth:.1f}px"')
        img = (f'<img src="{file}" width="{image.width:.0f}" '
               f'height="{image.height:.0f}"{align}>')
        return f'<p class="math" align="center">{img}</p>' if display else img

    def figure(code: str, caption: str) -> str:
        cap = f'<p class="caption">{converter.inline(caption)}</p>' if caption else ""
        if not figures:
            return cap
        try:
            png = draw_figure(code, page.covers, setup, shared)
        except Exception:
            error = traceback.format_exc(limit=-2)
            out.errors.append(f"figure {caption!r}: {error}")
            return (f'<p class="error">This figure could not be drawn:</p>'
                    f"<pre>{html.escape(error)}</pre>{cap}")
        file = name("figure")
        out.images[file] = png
        width, height = _png_size(png)
        return (f'<p class="figure" align="center"><img src="{file}" '
                f'width="{width / SCALE:.0f}" height="{height / SCALE:.0f}"></p>{cap}')

    converter = Converter(math=math, figure=figure, link=link)
    body, setup = figure_setup(page.body)
    shared: Dict[str, Any] = {}
    body, notes = parameter_notes(body)
    try:
        specs = plugin_cls.specs()
    except Exception as error:
        specs = {}
        out.errors.append(f"settings: {error}")
    if isinstance(plugin_cls, Panel):
        pass              # its controls are written on the page: no table
    else:
        table = parameter_table(specs, notes, converter)
        if "<!--parameters-->" in body:
            body = body.replace("<!--parameters-->", table)
        else:
            body = body.rstrip() + "\n\n## Parameters\n\n" + table + "\n"
    if not page.written:
        body = ('<p class="missing">No written page for this plugin yet: what '
                'follows is generated from the plugin itself.</p>\n\n' + body)
    text = header(plugin_cls) + "\n" + converter.convert(body)
    if page.written and page.version is not None and \
            page.version != str(plugin_cls.version):
        text = text.replace(
            "</h1>", "</h1>\n" + f'<p class="stale">This page was written for version '
            f"{html.escape(page.version)}; the plugin is at version "
            f"{html.escape(str(plugin_cls.version))} and its numbers may have "
            f"moved since.</p>", 1)
    out.html = text
    return out


STYLE = """
body { line-height: 135%; }
h1 { margin-bottom: 0; }
h2 { margin-top: 18px; }
p.crumbs { color: #777; margin-top: 2px; }
p.summary { font-size: large; }
p.caption { color: #555; font-size: small; margin-left: 24px; margin-right: 24px; }
p.missing, p.stale { color: #9a6700; }
p.error { color: #b00020; }
table.params th, table.grid th { background: #eceff3; }
table.params td, table.grid td { border-bottom: 1px solid #ddd; vertical-align: top; }
tr.part td { background: #f4f6f8; padding-top: 8px; }
span.more, span.range, code.name { color: #777; }
table.note { background: #f1f5fb; }
code { font-family: monospace; }
"""

#: `STYLE` on a dark palette (the Help window, white on black): the light
#: tints behind the tables would otherwise carry white text on near-white
DARK_STYLE = STYLE + """
p.crumbs, span.more, span.range, code.name { color: #b0b0b0; }
p.caption { color: #c8c8c8; }
p.missing, p.stale { color: #e0b040; }
p.error { color: #ff6b6b; }
table.params th, table.grid th { background: #2a2d33; }
table.params td, table.grid td { border-bottom: 1px solid #444; }
tr.part td { background: #22252a; }
table.note { background: #1b2433; }
"""
