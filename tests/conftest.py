"""Provides pytest fixtures for test resource paths."""

import json
import os
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from playnano.processing.filters import register_filters
from playnano.processing.mask_generators import register_masking

os.environ["QT_QPA_PLATFORM"] = "offscreen"

#: True when the GUI's optional dependency (``playnano[gui]``) is installed.
GUI_INSTALLED = find_spec("PySide6") is not None

# Without PySide6 (CI runs the suite once without it), the GUI tests cannot be
# collected; every other test must pass.
collect_ignore = [] if GUI_INSTALLED else ["test_gui.py"]


@pytest.fixture(scope="session", autouse=True)
def ensure_qapplication():
    """
    Make sure there is a single QApplication for all tests that need it.

    This runs before any test, so any import/instantiation of QWidget will
    see a valid QApp and won't blow up.
    """
    if not GUI_INSTALLED:
        return None
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        # Passing sys.argv is usually fine; could also do [] if you prefer.
        _app = QApplication(sys.argv)
        return _app
    return app


@pytest.fixture
def resource_path():
    """Fixture returning the path to the test resources directory."""
    return Path(__file__).parent / "resources"


@pytest.fixture(autouse=True)
def register_all_filters_and_masks():
    """Fixtrue for registering all filteres and masks before tests."""
    # Automatically run before every test
    register_filters()
    register_masking()


class FakeDistribution(metadata.Distribution):
    """An installed package that exists only in memory, for fake plugins."""

    def __init__(self, name: str, version: str, editable: bool = False):
        """Store the package's name, version and whether it is editable."""
        self._files = {"METADATA": f"Metadata-Version: 2.1\nName: {name}\n"}
        self._files["METADATA"] += f"Version: {version}\n"
        if editable:
            self._files["direct_url.json"] = json.dumps(
                {"url": "file:///src/fake", "dir_info": {"editable": True}}
            )

    def read_text(self, filename):
        """Return one of the package's metadata files, or None."""
        return self._files.get(filename)

    def locate_file(self, path):
        """Return a path inside the (non-existent) package folder."""
        return Path("/nonexistent") / path


def make_fake_entry_point(
    name, function, package="fakepkg", version="1.2.3", editable=False
):
    """
    Return an object that behaves like a plugin's entry point.

    ``package=None`` gives an entry point with no distribution, whose function is
    in ``loose_module``.
    """
    distribution = (
        None if package is None else FakeDistribution(package, version, editable)
    )

    def load():
        if isinstance(function, Exception):
            raise function
        return function

    return SimpleNamespace(
        name=name,
        value=f"{package or 'loose_module'}.module:{name}",
        dist=distribution,
        load=load,
    )


@pytest.fixture
def fake_entry_point():
    """Return :func:`make_fake_entry_point`, for tests that make fake plugins."""
    return make_fake_entry_point


@pytest.fixture
def fake_plugins(monkeypatch):
    """
    Return a function that installs fake plugins for one test.

    Call it with ``{"playnano.filters": [entry_point, ...], ...}``, using
    the ``fake_entry_point`` fixture. The registry's plugin cache is cleared before
    and after the test.
    """
    from playnano.processing import registry

    def install(entry_points_by_group):
        monkeypatch.setattr(
            registry.metadata,
            "entry_points",
            lambda group=None: list(entry_points_by_group.get(group, [])),
        )
        registry.load_plugins.cache_clear()

    yield install
    registry.load_plugins.cache_clear()


@pytest.fixture(scope="session")
def analysis_pipeline_schema():
    """Create a schema for testing the anlaysis output."""
    return {
        "type": "object",
        "required": ["environment", "analysis", "provenance"],
        "properties": {
            "environment": {"type": "object"},  # Could be more detailed if you want
            "analysis": {
                "type": "object",
                "additionalProperties": {
                    "type": "object"
                },  # Each step's outputs are objects
            },
            "provenance": {
                "type": "object",
                "required": ["steps", "results_by_name", "frame_times"],
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": [
                                "index",
                                "name",
                                "params",
                                "timestamp",
                                "version",
                                "analysis_key",
                            ],
                            "properties": {
                                "index": {"type": "integer"},
                                "name": {"type": "string"},
                                "params": {"type": "object"},
                                "timestamp": {"type": "string", "format": "date-time"},
                                "version": {
                                    "anyOf": [{"type": "string"}, {"type": "null"}]
                                },
                                "analysis_key": {"type": "string"},
                            },
                        },
                    },
                    "results_by_name": {
                        "type": "object",
                        "additionalProperties": {
                            "anyOf": [
                                {"type": "object"},  # old single-output case
                                {
                                    "type": "array",
                                    "items": {"type": "object"},
                                },  # new multi-output case
                            ]
                        },
                    },
                    "frame_times": {"anyOf": [{"type": "array"}, {"type": "null"}]},
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }
