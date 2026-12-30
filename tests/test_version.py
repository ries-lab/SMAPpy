"""The version SMAPpy says it is, which every file it writes carries."""
import tomllib
from pathlib import Path

import smappy

ROOT = Path(__file__).resolve().parents[1]


def checkout(tmp_path, text):
    (tmp_path / "src" / "smappy").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    return tmp_path / "src" / "smappy" / "__init__.py"


def test_a_checkout_says_the_version_of_its_code_not_of_its_last_install():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert smappy.__version__ == project["version"]


def test_a_later_version_in_the_file_is_the_one_read(tmp_path):
    text = '[build-system]\nversion = "1"\n\n[project]\nname = "smappy-smlm"\nversion = "9.8.7"\n\n[tool.x]\nversion = "2"\n'
    assert smappy._checkout_version(checkout(tmp_path, text)) == "9.8.7"


def test_another_projects_file_is_not_smappys_version(tmp_path):
    text = '[project]\nname = "other"\nversion = "3.0"\n'
    assert smappy._checkout_version(checkout(tmp_path, text)) == ""


def test_without_a_checkout_the_installed_version_is_said(tmp_path, monkeypatch):
    from importlib import metadata
    assert smappy._checkout_version(tmp_path / "site-packages" / "smappy" / "__init__.py") == ""
    monkeypatch.setattr(smappy, "_CHECKOUT_VERSION", "")
    monkeypatch.setattr(metadata, "version", lambda name: "1.2.3")
    assert smappy.__version__ == "1.2.3"
