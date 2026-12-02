"""Trained models that come with SMAPpy without being in its wheel: listed here, downloaded on first use.

A tracking network is about 10 MB (2.5 M weights in float32), the wheel 5 MB: inside it, every platform's wheel
of every release would carry every model, though most users never track kinesin.  So the models live on a
share -- u:cloud's, where the usage logs go too (`usage_log`), a public read-only link -- and the registry,
``data/shipped_models.json``, says what each is, what it was trained for and its sha256.

**A model is named, never pathed.**  A model field holds ``shipped: NAME`` (`TOKEN`), which a chain, a batch or
a saved GUI keeps as it is, so the same file runs on another machine; the fitter resolves it at the run
(`resolve`), downloading it once into the configuration directory's ``models`` (`config.config_dir`; a test's
own through ``SMAPPY_CONFIG_DIR``).

**The sha256 is the model.**  A share's files can be replaced behind its link, which a DOI's cannot: a file that
differs from the registry's hash is refused, never used, and a cached file is checked again before each use.
An entry lists several ``urls``: a u:cloud share first, a Zenodo record or other mirror later, tried in turn,
so a model moved or published elsewhere is one more line with the same hash and older installs fall through
to it.  A share link (``https://host/index.php/s/TOKEN``) is read through Nextcloud's public WebDAV, the newer
path first and the older after, as `usage_log.upload` writes; any other URL is fetched as it is.

**The share** is the registry's ``share``: a u:cloud folder whose public link is read-only (permissions ``RG``:
read, no write, create, rename or delete) -- anyone downloads, nobody through the link changes anything; its
owner uploads with their own account (the web page, the client or WebDAV with an app password).

**Adding a model** is `scripts/publish_model.py`: it puts the file into the share's ``models/<kind>/`` with the
owner's u:cloud login, reads it back through the public link and writes its entry (name, kind, file relative to
the share, sha256, bytes, description, trained_for from the model's own record; ``urls`` only for mirrors) into
``data/shipped_models.json``.  A release then offers it.

**Leniency about the microscope.**  A model runs on any camera: positions are put in nm with the data's pixel,
and a Gaussian model's widths too (`gaussian_psf.as_widths`), so another pixel is another range of widths in
nm, the same in pixels -- and pixels differ between setups less than the wavelength moves sigma.  So
``trained_for`` keeps ``widths_px``, and choosing between models compares the data's spots in its own pixels
with that (and photons and background), never the pixel size as such; models for other pixels only if a range
in pixels is not covered.

The registry's fields per model: ``name`` (what the menu shows and the token names), ``kind`` (``tracking``:
*Fit moving spots (network)*), ``file``, ``sha256``, ``bytes``, ``urls``, ``description`` (one line) and
``trained_for`` (photons, background, widths, motion: what a selection between models reads).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .config import config_dir

#: a model field's value naming a shipped model: ``shipped: kinesin dim``
TOKEN = "shipped: "
#: the registry inside the package; ``SMAPPY_SHIPPED_MODELS`` names another (tests, a lab's own list)
REGISTRY = Path(__file__).parent / "data" / "shipped_models.json"
#: bytes read at a time while downloading, and between progress lines
CHUNK = 1 << 20
TIMEOUT = 60


def is_shipped(value) -> bool:
    return isinstance(value, str) and value.startswith(TOKEN)


def token(name: str) -> str:
    return f"{TOKEN}{name}"


def registry_path() -> Path:
    return Path(os.environ.get("SMAPPY_SHIPPED_MODELS") or REGISTRY)


def entries(kind: Optional[str] = None) -> List[dict]:
    """The registry's models, of ``kind`` if given; [] when it lists none or cannot be read.  A model without
    ``urls`` is behind the registry's ``share`` (u:cloud's read-only link) alone."""
    try:
        registry = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    share = [registry["share"]] if registry.get("share") else []
    return [{**e, "urls": e.get("urls") or share} for e in registry.get("models") or []
            if isinstance(e, dict) and e.get("name") and (kind is None or e.get("kind") == kind)]


def entry(value: str) -> dict:
    """The registry's entry a token or a bare name names; ValueError when it lists none so named."""
    name = value[len(TOKEN):] if is_shipped(value) else value
    for e in entries():
        if e["name"] == name:
            return e
    raise ValueError(f"no shipped model named {name!r}: this SMAPpy lists "
                     + (", ".join(e["name"] for e in entries()) or "none"))


def local_path(e: dict) -> Path:
    """Where the model is kept once downloaded: by its hash, so a model replaced in the registry is a new file."""
    return config_dir() / "models" / f"{e['sha256'][:12]}-{Path(e['file']).name}"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def is_downloaded(e: dict) -> bool:
    path = local_path(e)
    return path.is_file() and path.stat().st_size == e.get("bytes", path.stat().st_size)


def choices(kind: str) -> List[Tuple[str, str]]:
    """``(token, label)`` for a model field's menu: each shipped model of ``kind``, said whether it is here."""
    out = []
    for e in entries(kind):
        size = f"{e.get('bytes', 0) / 1e6:.0f} MB to download" if not is_downloaded(e) else "downloaded"
        out.append((token(e["name"]), f"shipped: {e['name']} -- {e.get('description', '')} ({size})"))
    return out


def requests_for(url: str, name: str) -> List[Tuple[str, Dict[str, str]]]:
    """The GETs to try for ``name`` behind ``url``: a share link's two public WebDAV paths, else the URL itself."""
    import urllib.parse

    from .usage_log import _basic, parse_link
    headers = {"User-Agent": "smappy-models"}
    try:
        host, share = parse_link(url)
    except ValueError:
        return [(url, headers)]
    target = urllib.parse.quote(name)
    dav = {**headers, "X-Requested-With": "XMLHttpRequest"}
    return [(f"{host}/public.php/dav/files/{share}/{target}", {**dav, "Authorization": _basic("anonymous", "")}),
            (f"{host}/public.php/webdav/{target}", {**dav, "Authorization": _basic(share, "")})]


def fetch(value: str, report: Optional[Callable[[str], None]] = None, opener=None) -> Path:
    """The shipped model ``value`` names, as a local file: the cached one when its hash is the registry's, else
    downloaded from the first of its URLs that answers with that hash.  OSError, saying each URL's answer,
    when none does."""
    import urllib.error
    import urllib.request
    e = entry(value)
    path = local_path(e)
    if path.is_file():
        if sha256_of(path) == e["sha256"]:
            return path
        path.unlink()                                   # changed since: downloaded again, never trusted
    report = report or (lambda text: None)
    opener = opener or urllib.request.urlopen
    path.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    for url in e.get("urls") or []:
        for address, headers in requests_for(url, e["file"]):
            try:
                with opener(urllib.request.Request(address, headers=headers), timeout=TIMEOUT) as response:
                    got = _write(response, path.parent, e, report)
            except urllib.error.HTTPError as error:
                problems.append(f"{address}: HTTP {error.code} {error.reason}")
                continue
            except (urllib.error.URLError, OSError) as error:
                problems.append(f"{address}: {getattr(error, 'reason', error)}")
                continue
            digest = sha256_of(got)
            if digest != e["sha256"]:
                got.unlink()
                problems.append(f"{address}: a file other than the registry's (sha256 {digest[:12]}..., "
                                f"expected {e['sha256'][:12]}...)")
                continue
            os.replace(got, path)
            report(f"shipped model {e['name']}: downloaded to {path}")
            return path
    raise OSError(f"could not download the shipped model {e['name']}: " + ("; ".join(problems) or "no URL listed"))


def _write(response, folder: Path, e: dict, report) -> Path:
    """The response into a temporary file beside the cache, with a progress line per CHUNK * 4."""
    total = e.get("bytes") or int(getattr(response, "headers", {}).get("Content-Length") or 0)
    done = 0
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".download-", delete=False) as f:
        try:
            for block in iter(lambda: response.read(CHUNK), b""):
                f.write(block)
                done += len(block)
                if done % (4 * CHUNK) < len(block):
                    report(f"shipped model {e['name']}: {done / 1e6:.0f}"
                           + (f" of {total / 1e6:.0f}" if total else "") + " MB")
        except BaseException:                       # a broken connection leaves no half file behind
            f.close()
            Path(f.name).unlink(missing_ok=True)
            raise
    return Path(f.name)


def resolve(value: str, report: Optional[Callable[[str], None]] = None, opener=None) -> str:
    """A model field's value as a file: a shipped model downloaded if need be, any other value as it is."""
    return str(fetch(value, report, opener)) if is_shipped(value) else value
