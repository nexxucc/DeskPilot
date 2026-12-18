import importlib

import pytest


@pytest.mark.parametrize("name", ["observe", "listen", "infer", "execute"])
def test_subpackages_import(name):
    assert importlib.import_module(f"deskpilot.{name}")
