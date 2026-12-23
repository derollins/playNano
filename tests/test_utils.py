"""Tests for the utility functions."""

import importlib.metadata
import logging
import platform
import re
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pytest

from playnano.utils.colormaps import (
    DEFAULT_CMAP,
    get_available_cmaps,
    is_valid_cmap,
    register_custom_colormaps,
    resolve_cmap,
)
from playnano.utils.io_utils import (
    FRAME_METADATA_KEYS,
    build_frame_metadata,
    compute_zscale_range,
    convert_height_units_to_nm,
    ensure_not_input_path,
    guess_height_data_units,
    normalize_to_uint8,
)
from playnano.utils.system_info import gather_environment_info
from playnano.utils.time_utils import utc_now_iso

logger = logging.getLogger(__name__)


def test_normalize_to_uint8():
    """Test of normalization function."""
    img = np.linspace(0, 1, 100).reshape(10, 10)
    norm_img = normalize_to_uint8(img)
    assert norm_img.dtype == np.uint8
    assert norm_img.min() == 0
    assert norm_img.max() == 255


class TestGuessHeightDataUnits(unittest.TestCase):
    """Tests for the guess_height_data_units function."""

    def test_picometers(self):
        """Detects picometer scale data range."""
        data = np.array([0, 2e5])  # range 2e5 > 1e4 → 'pm'
        self.assertEqual(guess_height_data_units(data), "pm")

    def test_nanometers(self):
        """Detects nanometer scale data range."""
        data = np.array([0, 5e-2])  # 1e-2 < 5e-2 <= 1e4 → 'nm'
        self.assertEqual(guess_height_data_units(data), "nm")

    def test_micrometers(self):
        """Detects micrometer scale data range."""
        data = np.array([0, 5e-3])  # 1e-4 < 5e-3 <= 1e-2 → 'um'
        self.assertEqual(guess_height_data_units(data), "um")

    def test_millimeters(self):
        """Detects millimeter scale data range."""
        data = np.array([0, 5e-5])  # 1e-5 < 5e-5 <= 1e-4 → 'mm'
        self.assertEqual(guess_height_data_units(data), "mm")

    def test_meters(self):
        """Detects meter scale data range."""
        data = np.array([0, 5e-6])  # <= 1e-5 → 'm'
        self.assertEqual(guess_height_data_units(data), "m")

    def test_zero_range(self):
        """Handles zero range data by falling back to 'm'."""
        data = np.full((10,), 42)  # all constant values → 'm' fallback
        self.assertEqual(guess_height_data_units(data), "m")

    def test_non_finite_values(self):
        """Ignores non-finite values when guessing units."""
        data = np.array([np.nan, np.inf, -np.inf, 10, 20])
        self.assertEqual(guess_height_data_units(data), "nm")  # range = 10

    def test_no_finite_raises(self):
        """Raises ValueError if no finite data values exist."""
        data = np.array([np.nan, np.inf, -np.inf])
        with self.assertRaises(ValueError):
            guess_height_data_units(data)


def test_convert_height_units_to_nm():
    """Test conversion of height units to nanometers."""
    data = np.array([[1e-3, 2e-3]])  # pretend this is in meters
    expected = np.array([[1e6, 2e6]])  # nanometers
    result = convert_height_units_to_nm(data, "m")
    np.testing.assert_allclose(result, expected)


# ---Time Utils---


def test_utc_now_iso():
    """Test that utc_now_iso() returns the correct ISO 8601 UTC format."""
    fixed_time = datetime(2025, 6, 25, 12, 0, 0, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_time

    with patch("playnano.utils.time_utils.datetime", FixedDateTime):
        result = utc_now_iso()
        assert result == "2025-06-25T12:00:00Z"


# --- System Info ---


def test_gather_environment_info_keys():
    """Test that gather_environment_info returns required top-level keys."""
    info = gather_environment_info()

    # Check required keys
    assert "timestamp" in info
    assert "python_version" in info
    assert "platform" in info
    assert "playnano_version" in info


def test_timestamp_format():
    """Test that the timestamp is in ISO 8601 format and ends with 'Z'."""
    info = gather_environment_info()
    assert info["timestamp"].endswith("Z")
    iso8601_regex = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z"
    assert re.match(iso8601_regex, info["timestamp"])


def test_python_version():
    """Test that the reported Python version matches the running interpreter."""
    info = gather_environment_info()
    assert sys.version.split()[0] in info["python_version"]


def test_platform_info():
    """Test that the platform info contains the current system name."""
    info = gather_environment_info()
    assert platform.system().lower() in info["platform"].lower()


@pytest.mark.parametrize("pkg", ["numpy", "scipy", "pandas"])
def test_dependency_versions(pkg):
    """Test that dependency versions are correctly included or omitted if missing."""
    info = gather_environment_info()
    try:
        expected_version = importlib.metadata.version(pkg)
        assert info[f"{pkg}_version"] == expected_version
    except importlib.metadata.PackageNotFoundError:
        assert f"{pkg}_version" not in info


def test_playnano_version_is_the_package_version():
    """Test that playnano_version is playnano.__version__, not installed metadata."""
    import playnano

    with patch("importlib.metadata.version") as mock_version:

        def side_effect(pkg):
            if pkg == "playnano":
                return "0.0.stale"
            return "1.0.0"

        mock_version.side_effect = side_effect

        info = gather_environment_info()
        assert info["playnano_version"] == playnano.__version__


def test_missing_dependency_skipped():
    """Test that missing dependencies are skipped from the environment info."""
    with patch("importlib.metadata.version") as mock_version:

        def side_effect(pkg):
            if pkg == "scipy":
                raise importlib.metadata.PackageNotFoundError
            return "1.0.0"

        mock_version.side_effect = side_effect

        info = gather_environment_info()
        assert "scipy_version" not in info
        assert "numpy_version" in info  # assuming numpy is in KEY_DEPENDENCIES


# --- Test IO utils ---


@pytest.mark.parametrize("zmin", [{"bad": "dict"}, object(), [1, 2]])
def test_compute_zscale_invalid_zmin_type(zmin):
    """Test that compute_zscale raises and error if zmin is invalid."""
    data = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="zmin must be a float, 'auto', or None."):
        compute_zscale_range(data, zmin=zmin, zmax="auto")


@pytest.mark.parametrize("zmax", [{"bad": "dict"}, object(), [1, 2]])
def test_compute_zscale_invalid_zmax_type(zmax):
    """Test that compute_zscale raises and error if zmax is invalid."""
    data = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="zmax must be a float, 'auto', or None."):
        compute_zscale_range(data, zmin="auto", zmax=zmax)


def test_compute_zscale_zmin_greater_than_zmax():
    """Test that compute_zscale raises a error is zmax is smaller than zmin."""
    data = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="zmin must be less than or equal to zmax."):
        compute_zscale_range(data, zmin=5.0, zmax=1.0)


def test_compute_zscale_valid_manual_values():
    """Test that manual z limits are returned by compute_zscale."""
    data = np.array([[1, 2], [3, 4]])
    zmin, zmax = compute_zscale_range(data, zmin=1.0, zmax=4.0)
    assert zmin == 1.0
    assert zmax == 4.0


def test_build_frame_metadata_full():
    """Test that all keys are populated and all cast to native Python types."""
    md = build_frame_metadata(
        timestamp=1.5,
        frame_pixel_size_nm=0.5,
        frame_duration_s=0.9,
        start_epoch_ms=1_700_000_000_000,
        scan_direction="bottomUp",
        line_rate=100.0,
    )
    assert set(md.keys()) == set(FRAME_METADATA_KEYS)
    # native-Python cast so json.dumps works downstream
    assert isinstance(md["timestamp"], float)
    assert isinstance(md["frame_pixel_size_nm"], float)
    assert isinstance(md["frame_duration_s"], float)
    assert isinstance(md["start_epoch_ms"], int)
    assert isinstance(md["scan_direction"], str)
    assert isinstance(md["line_rate"], float)


def test_build_frame_metadata_minimal():
    """Test that with only required kwargs a minimal metadata dict is created."""
    md = build_frame_metadata(timestamp=0.0, frame_pixel_size_nm=1.0)
    assert set(md.keys()) == set(FRAME_METADATA_KEYS)
    assert md["timestamp"] == 0.0
    assert md["frame_pixel_size_nm"] == 1.0
    assert md["frame_duration_s"] is None
    assert md["start_epoch_ms"] is None
    assert md["scan_direction"] is None
    assert md["line_rate"] is None


def test_build_frame_metadata_casts_numpy():
    """Test that numpy scalars are coerced to native Python types (JSON-safe)."""
    import numpy as np

    md = build_frame_metadata(
        timestamp=np.float64(2.0),
        frame_pixel_size_nm=np.float32(0.5),
        start_epoch_ms=np.int64(1234),
        line_rate=np.float64(50.0),
    )
    assert isinstance(md["timestamp"], float)
    assert isinstance(md["frame_pixel_size_nm"], float)
    assert isinstance(md["start_epoch_ms"], int)
    assert isinstance(md["line_rate"], float)


# --- Test colormap ---


def test_resolve_cmap_returns_default_and_logs_bad_input(caplog):
    """Test the resolve_camp() returns the default cmap and lofs the warning."""
    bad_cmap = "not_a_camp"
    with caplog.at_level(logging.WARNING):
        cmap = resolve_cmap(bad_cmap)
        assert cmap == DEFAULT_CMAP


def test_colormap_load_failure_logs_error(monkeypatch, caplog):
    """Log an error if a custom colormap fails to load."""

    def mock_loadtxt(*args, **kwargs):
        """Mock loadtext."""
        raise ValueError("boom")

    monkeypatch.setattr(np, "loadtxt", mock_loadtxt)

    with caplog.at_level("ERROR"):
        register_custom_colormaps()

    assert any(
        "Failed to load colormap playnano_gold" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "cmap",
    [
        123,  # non-string
        None,  # non-string
        object(),  # non-string
        "definitely_not_a_cmap",  # non-existent colormap
    ],
)
def test_invalid_cmap_returns_false(cmap):
    """Return False for non-string or unregistered colormap inputs."""
    assert is_valid_cmap(cmap) is False


def test_get_available_cmaps_returns_sorted_list_of_strings():
    """Return a sorted list of available Matplotlib colormap names."""
    cmaps = get_available_cmaps()

    assert isinstance(cmaps, list)
    assert cmaps == sorted(cmaps)
    assert all(isinstance(cmap, str) for cmap in cmaps)


def test_ensure_not_input_path_raises_for_same_file(tmp_path):
    """The same path, written differently, is refused."""
    inp = tmp_path / "in.h5"
    inp.write_bytes(b"data")
    with pytest.raises(ValueError, match="Refusing to overwrite the input file"):
        ensure_not_input_path(tmp_path / "sub" / ".." / "in.h5", inp)


def test_ensure_not_input_path_allows_other_files(tmp_path):
    """A different file, a missing input and no input are all allowed."""
    inp = tmp_path / "in.h5"
    inp.write_bytes(b"data")
    ensure_not_input_path(tmp_path / "in.json", inp)
    ensure_not_input_path(tmp_path / "out.h5", tmp_path / "missing.h5")
    ensure_not_input_path(tmp_path / "in.h5", None)
