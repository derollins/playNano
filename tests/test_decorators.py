"""Tests for the decorators for processing step functions."""

import importlib
import sys

import pytest

from playnano.utils.decorators import (
    takes_frame_metadata,
    uses_frame_metadata,
    versioned_filter,
)


def test_versioned_filter_sets_the_version():
    """Test that versioned_filter sets __version__ on the function."""

    @versioned_filter("1.2.3")
    def step(frame):
        return frame

    assert step.__version__ == "1.2.3"


def test_takes_frame_metadata():
    """Test that takes_frame_metadata looks for a frame_metadata parameter."""
    assert takes_frame_metadata(lambda frame, frame_metadata=None: frame)
    assert not takes_frame_metadata(lambda frame: frame)
    assert not takes_frame_metadata(print)  # a built-in


def test_uses_frame_metadata_records_the_keys():
    """Test that uses_frame_metadata stores the keys on the function."""

    @uses_frame_metadata("timestamp", "frame_pixel_size_nm")
    def step(frame, frame_metadata=None):
        return frame

    assert step.frame_metadata_keys == ("timestamp", "frame_pixel_size_nm")


def test_uses_frame_metadata_needs_a_frame_metadata_parameter():
    """Test that uses_frame_metadata rejects a function without the parameter."""
    with pytest.raises(TypeError, match="no frame_metadata parameter"):
        uses_frame_metadata("timestamp")(lambda frame: frame)


def test_old_versioning_module_still_works_with_a_warning(monkeypatch):
    """Test that the old versioning module still works, with a DeprecationWarning."""
    monkeypatch.delitem(sys.modules, "playnano.utils.versioning", raising=False)
    with pytest.warns(DeprecationWarning, match="playnano.utils.decorators"):
        old = importlib.import_module("playnano.utils.versioning")
    assert old.versioned_filter is versioned_filter
