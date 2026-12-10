"""Tests for the decorators for processing step functions."""

import importlib
import sys

import pytest

from playnano.utils.decorators import versioned_filter


def test_versioned_filter_sets_the_version():
    """Test that versioned_filter sets __version__ on the function."""

    @versioned_filter("1.2.3")
    def step(frame):
        return frame

    assert step.__version__ == "1.2.3"


def test_old_versioning_module_still_works_with_a_warning(monkeypatch):
    """Test that the old versioning module still works, with a DeprecationWarning."""
    monkeypatch.delitem(sys.modules, "playnano.utils.versioning", raising=False)
    with pytest.warns(DeprecationWarning, match="playnano.utils.decorators"):
        old = importlib.import_module("playnano.utils.versioning")
    assert old.versioned_filter is versioned_filter
