"""Publish a trained model as a shipped one (`smappy.shipped_models`): upload, check, list.

    python scripts/publish_model.py MODEL.safetensors --name "kinesin dim" --kind tracking \\
        --description "far-red dyes: 30 - 600 photons on 5 - 30" [--file kinesin_dim.safetensors] [--replace]

1. **Upload** into the registry's share folder, ``models/<kind>/<file>``, over the owner's own WebDAV
   (``remote.php/dav/files/<user>/<folder>/``): the public link is read-only, so a model goes up only with the
   owner's login.  The user and the folder are asked once and kept in the configuration directory's
   ``publish_models.json``, never in the repository; the password is a u:cloud app password from the macOS
   Keychain (``--keychain-service``, by default the usage logs' ``smappy-usage-logs``) or
   ``SMAPPY_UCLOUD_PASSWORD``.  A different file already there under that name is refused without ``--replace``:
   installs that listed its hash would refuse it from then on.
2. **Check** it through the public link, as SMAPpy will download it: the bytes read back must have the hash.
A model's record names the files it was trained from by their paths on the training host (its calibration,
its test set): the published copy keeps their names alone (`without_paths`), so no host's folders go public.

3. **List** it in ``src/smappy/data/shipped_models.json`` (an entry of the same name replaced), with what it was
   trained for read from the model's own record: photons, background, widths, pixel, motion, frames read.

Then commit the registry; the next release offers the model.  ``--dry-run`` does none of it and prints the entry.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
from smappy import shipped_models as sm  # noqa: E402
from smappy.config import config_dir  # noqa: E402

SETTINGS = "publish_models.json"
HOST = "https://ucloud.univie.ac.at"


def trained_for(path: Path) -> dict:
    """What the model was trained on, from its own record (`training.model_file.read_metadata`)."""
    from smappy.training import model_file
    meta = model_file.read_metadata(path)
    sim = (meta.get("settings") or {}).get("simulation") or {}
    psf = meta.get("psf") or {}
    motion = sim.get("motion") or {}
    out = {"photons": sim.get("photons_range"), "background": sim.get("background"),
           "widths_nm": psf.get("sigma_nm"), "pixel_nm": psf.get("pixel_nm") or meta.get("settings", {})
           .get("camera", {}).get("pixel_nm"), "frames_read": meta.get("window"), "method": meta.get("method"),
           "motion": {k: motion[k] for k in ("kinds", "speed_px", "step_px", "exposure") if k in motion} or None}
    track = ((((meta.get("settings") or {}).get("parts") or {}).get("backbone") or {}).get("settings") or {}) \
        .get("track") or {}
    out["track_outputs"] = sorted(k for k, v in track.items() if v and k != "sigma_floor_px") or None
    from smappy.training.predictors import fourpi, two_channel
    out["channels"] = 4 if fourpi(meta) else 2 if two_channel(meta) else 1
    # the camera's excess noise it was trained with: the fitter reads its ranges in the data's photons, an
    # sCMOS model's doubled on EMCCD data (`training.suited.on_camera`)
    from smappy.training.suited import excess_noise
    out["excess_noise"] = excess_noise(meta)
    # the widths in the training's pixels: what a model measures and what choosing between models compares, so
    # a camera of another pixel is another range in nm, not another model (`gaussian_psf.as_widths`)
    if out.get("widths_nm") and out.get("pixel_nm"):
        px = float(np.sqrt(np.prod(np.broadcast_to(np.asarray(out["pixel_nm"], float), 2))))
        out["widths_px"] = [round(w / px, 3) for w in out["widths_nm"]]
    return {k: v for k, v in out.items() if v is not None}


def _named(value):
    """A record's value with every absolute path cut to its file's name (`without_paths`)."""
    if isinstance(value, dict):
        return {k: _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    if isinstance(value, str) and (value.startswith("/") or (len(value) > 2 and value[1:3] in (":\\", ":/"))):
        return Path(value.replace("\\", "/")).name
    return value


def without_paths(model: Path, folder: Path) -> Path:
    """A copy of ``model`` in ``folder`` whose record names its files by name, not by the training host's
    paths (``calibration_source``, the settings' ``calibration`` and ``test_set``); the weights unchanged.
    The model itself when its record holds no path."""
    from smappy.training import model_file
    tensors, meta = model_file.read(model)
    named = _named(meta)
    if named == meta:
        return model
    return model_file.write(folder / model.name, tensors, named)


#: what each kind is (the fitter that offers it): checked against the model's own record before anything goes up
KINDS = {"tracking": "Fit moving spots (network): a model trained with moving molecules (track offsets)",
         "gaussian": "the DECODE fitter: a one-channel network trained on 2D Gaussians, static molecules"}


def kind_problem(kind: str, made: dict) -> str:
    """Why a model is not of ``kind`` ("" if it is), from `trained_for`'s reading of its record."""
    if kind not in KINDS:
        return f"no kind {kind!r}: " + "; ".join(f"{k} -- {v}" for k, v in KINDS.items())
    tracks = "offsets" in (made.get("track_outputs") or [])
    if kind == "tracking" and not tracks:
        return "it predicts no track offsets: train it with molecules move on"
    if kind == "gaussian" and (tracks or not made.get("widths_nm") or made.get("channels", 1) != 1):
        return "a gaussian model is one channel, trained on Gaussians (PSF Gaussian), without track outputs"
    return ""


def login(args) -> tuple:
    """(WebDAV folder URL, Authorization header): the owner's, kept in the configuration directory."""
    kept_at = config_dir() / SETTINGS
    kept = json.loads(kept_at.read_text(encoding="utf-8")) if kept_at.is_file() else {}
    user = args.user or kept.get("user") or input("u:cloud user (the full address): ").strip()
    folder = args.folder or kept.get("folder") or input("the shared folder in that account: ").strip().strip("/")
    kept_at.parent.mkdir(parents=True, exist_ok=True)
    kept_at.write_text(json.dumps({"user": user, "folder": folder}, indent=1), encoding="utf-8")
    password = os.environ.get("SMAPPY_UCLOUD_PASSWORD") or subprocess.run(
        ["security", "find-generic-password", "-s", args.keychain_service, "-w"],
        capture_output=True, text=True).stdout.strip()
    if not password:
        sys.exit(f"no app password: store one with  security add-generic-password -a {user} "
                 f"-s {args.keychain_service} -w   (or set SMAPPY_UCLOUD_PASSWORD)")
    url = f"{HOST}/remote.php/dav/files/{urllib.parse.quote(user)}/{urllib.parse.quote(folder)}/"
    return url, "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def dav(method, url, auth, data=None, depth=None):
    headers = {"Authorization": auth}
    if depth is not None:
        headers["Depth"] = str(depth)
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.status, response.read()


def exists(url, auth) -> bool:
    try:
        dav("PROPFIND", url, auth, depth=0)
        return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def upload(model: Path, rel: str, args, sha: str) -> None:
    base, auth = login(args)
    parts = rel.split("/")
    for k in range(1, len(parts)):                       # models/, models/<kind>/
        folder = base + "/".join(urllib.parse.quote(p) for p in parts[:k]) + "/"
        if not exists(folder, auth):
            dav("MKCOL", folder, auth)
    target = base + urllib.parse.quote(rel)
    if exists(target, auth) and not args.replace:
        _, body = dav("GET", target, auth)
        import hashlib
        if hashlib.sha256(body).hexdigest() != sha:
            sys.exit(f"{rel} is already on the share and differs: installs that list its hash would refuse it "
                     "from now on -- choose another --file, or --replace")
        print(f"{rel}: already on the share, the same file")
        return
    status, _ = dav("PUT", target, auth, data=model.read_bytes())
    print(f"{rel}: uploaded (HTTP {status})")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path)
    p.add_argument("--name", required=True, help="what the menu shows: shipped: NAME")
    p.add_argument("--kind", default="tracking", choices=sorted(KINDS), help="the fitter it is for: " + "; ".join(
        f"{k} -- {v}" for k, v in KINDS.items()))
    p.add_argument("--description", required=True, help="one line: what data it is for")
    p.add_argument("--file", default="", help="its name on the share (default: the name, lower case, underscores)")
    p.add_argument("--replace", action="store_true", help="replace a different file of that name on the share")
    p.add_argument("--user", default="", help="the u:cloud user (kept)")
    p.add_argument("--folder", default="", help="the shared folder in that account (kept)")
    p.add_argument("--keychain-service", default="smappy-usage-logs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    import tempfile
    model = without_paths(args.model.resolve(), Path(tempfile.mkdtemp(prefix="publish-")))
    file = args.file or args.name.lower().replace(" ", "_") + model.suffix
    rel = f"models/{args.kind}/{file}"
    sha = sm.sha256_of(model)
    entry = {"name": args.name, "kind": args.kind, "file": rel, "sha256": sha, "bytes": model.stat().st_size,
             "description": args.description, "trained_for": trained_for(model)}
    problem = kind_problem(args.kind, entry["trained_for"])
    if problem:
        sys.exit(f"not a {args.kind} model: {problem}")
    if args.dry_run:
        print(json.dumps(entry, indent=1))
        return
    upload(model, rel, args, sha)
    registry = json.loads(sm.registry_path().read_text(encoding="utf-8"))
    # read back as an install will: through the public link, the share's WebDAV, as anonymous
    got = None
    for address, headers in sm.requests_for(registry["share"], rel):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=300) as r:
                got = r.read()
            break
        except urllib.error.HTTPError:
            continue
    import hashlib
    if got is None or hashlib.sha256(got).hexdigest() != sha:
        sys.exit(f"{rel} could not be read back through the public link with its hash: not listed")
    registry["models"] = [e for e in registry.get("models", []) if e.get("name") != args.name] + [entry]
    sm.registry_path().write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"listed as shipped: {args.name} in {sm.registry_path()} -- commit it")


if __name__ == "__main__":
    main()
