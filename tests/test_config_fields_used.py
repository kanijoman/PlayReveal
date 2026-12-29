"""Every configuration field is read somewhere outside the config modules (#113).

A field nothing reads looks tunable (also through PLAYREVEAL_*) and does nothing. The check is
static: an attribute access with the field's name in any other module of the product or scripts.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest
from pydantic import BaseModel

import playreveal.config as config_module
import playreveal.config_broadcast as broadcast_module
import playreveal.config_court as court_module
import playreveal.config_matches as matches_module
import playreveal.config_people as people_module
import playreveal.config_signals as signals_module

ROOT = Path(__file__).resolve().parent.parent
_SOURCES = [*(ROOT / "playreveal").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
_CONFIG_MODULES = (config_module, broadcast_module, court_module, matches_module, people_module, signals_module)
_CONFIG_FILES = {Path(str(m.__file__)).resolve() for m in _CONFIG_MODULES}


def _config_models() -> list[type[BaseModel]]:
    return [
        obj
        for module in _CONFIG_MODULES
        for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == module.__name__
    ]


@cache
def _attribute_names_outside_config() -> set[str]:
    names: set[str] = set()
    for path in _SOURCES:
        if path.resolve() in _CONFIG_FILES:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
    return names


# Fields read as a whole object by name, not attribute, by another configuration: none yet.
_FIELDS = [(m.__name__, f) for m in _config_models() for f in m.model_fields]


@pytest.mark.unit
@pytest.mark.parametrize(("model", "field"), _FIELDS, ids=[f"{m}.{f}" for m, f in _FIELDS])
def test_every_config_field_is_read_outside_config(model: str, field: str) -> None:
    assert field in _attribute_names_outside_config(), (
        f"{model}.{field} is never read: wire it or delete it"
    )
