"""Every trainer TraceOtter writes configs for can be installed as an extra."""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_each_targeted_trainer_has_an_extra():
    extras = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"][
        "optional-dependencies"]
    for extra, package in {"llamafactory": "llamafactory", "trl": "trl", "verl": "verl"}.items():
        assert any(req.startswith(package) for req in extras[extra]), extra
