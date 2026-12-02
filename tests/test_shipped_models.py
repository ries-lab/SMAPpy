"""Shipped models: listed in a registry, downloaded once from a share, used only with the registry's hash."""
import hashlib
import io
import json
import urllib.error

import pytest

from smappy import shipped_models as sm

SHARE = "https://ucloud.univie.ac.at/index.php/s/AbC123xYz"
MIRROR = "https://zenodo.org/records/1/files/kinesin_dim.safetensors"
GOOD = b"weights" * 1000


class Served:
    """A fake `urlopen`: each URL's bytes, or a 404; records what was asked."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.asked.append((url, request.headers.get("Authorization")))
        if url not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        body = io.BytesIO(self.files[url])

        class Response:
            headers = {}
            read = body.read

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return Response()


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    path = tmp_path / "shipped_models.json"
    path.write_text(encoding="utf-8", data=json.dumps({"models": [
        {"name": "kinesin dim", "kind": "tracking", "file": "kinesin_dim.safetensors",
         "sha256": hashlib.sha256(GOOD).hexdigest(), "bytes": len(GOOD), "urls": [SHARE, MIRROR],
         "description": "far-red: 30 - 600 photons on 5 - 30"}]}))
    monkeypatch.setenv("SMAPPY_SHIPPED_MODELS", str(path))
    return path


DAV = "https://ucloud.univie.ac.at/public.php/dav/files/AbC123xYz/kinesin_dim.safetensors"


def test_a_shipped_model_is_downloaded_once_from_the_share_and_named_by_its_token(registry):
    served = Served({DAV: GOOD})
    path = sm.resolve("shipped: kinesin dim", opener=served)
    assert open(path, "rb").read() == GOOD and len(served.asked) == 1
    assert served.asked[0][1].startswith("Basic ")              # the public share's WebDAV, as anonymous
    assert sm.resolve("shipped: kinesin dim", opener=served) == path and len(served.asked) == 1
    assert sm.choices("tracking")[0][0] == "shipped: kinesin dim" and "downloaded" in sm.choices("tracking")[0][1]
    assert sm.resolve("/my/model.safetensors") == "/my/model.safetensors"


def test_a_file_other_than_the_registrys_is_refused_and_the_next_url_tried(registry):
    served = Served({DAV: b"replaced behind the link", MIRROR: GOOD})
    path = sm.fetch("kinesin dim", opener=served)
    assert open(path, "rb").read() == GOOD
    assert [u for u, _ in served.asked][-1] == MIRROR
    with pytest.raises(OSError, match="other than the registry's"):
        sm.local_path(sm.entry("kinesin dim")).unlink()
        sm.fetch("kinesin dim", opener=Served({DAV: b"replaced behind the link"}))
    assert not list(sm.local_path(sm.entry("kinesin dim")).parent.glob(".download-*"))


def test_a_cached_file_that_changed_is_downloaded_again(registry):
    path = sm.fetch("kinesin dim", opener=Served({DAV: GOOD}))
    path.write_bytes(b"tampered")
    assert open(sm.fetch("kinesin dim", opener=Served({DAV: GOOD})), "rb").read() == GOOD


def test_a_share_link_is_read_through_both_public_webdav_paths_and_any_other_url_as_it_is():
    tried = [url for url, _ in sm.requests_for(SHARE, "a b.safetensors")]
    assert tried == ["https://ucloud.univie.ac.at/public.php/dav/files/AbC123xYz/a%20b.safetensors",
                     "https://ucloud.univie.ac.at/public.php/webdav/a%20b.safetensors"]
    assert [url for url, _ in sm.requests_for(MIRROR, "x")] == [MIRROR]


def test_the_tracking_fitter_offers_shipped_models_and_takes_their_token(registry):
    from smappy.plugins.fit_tracks_net import FitTracksNet, NetTrackFitSettings, tracking_model_problem
    state = FitTracksNet().describe(None, NetTrackFitSettings())
    assert ("shipped: kinesin dim" in dict(state.choices["model.path"])
            and "shipped: kinesin dim" in dict(state.choices["model.path_2"]))
    assert tracking_model_problem("shipped: kinesin dim") is None
    assert "no shipped model named" in tracking_model_problem("shipped: gone")


def test_a_model_without_urls_is_behind_the_registrys_share(registry):
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["share"] = SHARE
    data["models"][0].pop("urls")
    registry.write_text(json.dumps(data), encoding="utf-8")
    assert sm.entry("kinesin dim")["urls"] == [SHARE]
    assert open(sm.fetch("kinesin dim", opener=Served({DAV: GOOD})), "rb").read() == GOOD


def test_the_shipped_registry_names_a_share_and_lists_only_complete_entries():
    data = json.loads(sm.REGISTRY.read_text(encoding="utf-8"))
    assert data["share"].startswith("https://ucloud.univie.ac.at/index.php/s/")
    for e in data["models"]:
        assert {"name", "kind", "file", "sha256", "bytes"} <= set(e) and len(e["sha256"]) == 64


def test_the_decode_fitter_offers_only_shipped_gaussian_models_and_downloads_none_while_the_form_asks(registry):
    from smappy.plugins import fit_decode
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["models"].append({**data["models"][0], "name": "static 2D", "kind": "gaussian",
                           "file": "models/gaussian/static_2d.safetensors"})
    registry.write_text(json.dumps(data), encoding="utf-8")
    state = fit_decode.DecodeFit().describe(None, fit_decode.DecodeFitSettings())
    assert list(dict(state.choices["model.path"])) == ["shipped: static 2D"]
    with pytest.raises(ValueError, match="downloaded at the first run"):
        fit_decode.read_model("shipped: static 2D")
    with pytest.raises(ValueError, match="no model for this fitter"):
        fit_decode.read_model("shipped: kinesin dim")
    assert not sm.local_path(sm.entry("static 2D")).exists()
