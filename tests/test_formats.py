"""Test for loading various file types."""

import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

from playnano.afm_stack import AFMImageStack
from playnano.io.formats import read_aris, read_asd, read_jpk_folder, read_spm_folder
from playnano.io.formats._afmreader import unpack_afmreader_result
from playnano.io.formats.read_aris import (
    _aris_global_pixel_to_nm_scaling_h5,
    _get_channel_names,
    _get_sorted_frame_keys,
    load_aris,
    load_frames_and_scaling,
)
from playnano.io.formats.read_asd import _standardize_units_to_nm, load_asd_file
from playnano.io.formats.read_h5jpk import (
    _frame_timing_h5,
    _get_z_scaling_h5,
    _get_z_unit_h5,
    _guess_and_standardize_units_to_nm,
    apply_z_unit_conversion,
    load_h5jpk,
)
from playnano.io.formats.read_jpk_folder import (
    _bidirectional_from_timing,
    load_jpk_folder,
)
from playnano.io.formats.read_spm_folder import load_spm_folder, parse_spm_header
from playnano.io.loader import get_loader_for_file, get_loader_for_folder
from playnano.utils.io_utils import FRAME_METADATA_KEYS


def test_load_afm_stack_file_calls_correct_loader(tmp_path):
    """
    Test that `load_afm_stack()` calls h5-jpk loader when a .h5-jpk file is provided.

    Ensures:
    - The appropriate loader function is called.
    - The returned object is an instance of AFMImageStack.
    - The image stack has the expected shape.
    """
    test_file = tmp_path / "sample.h5-jpk"
    test_file.touch()

    dummy_stack = AFMImageStack(
        data=np.zeros((1, 5, 5)),
        pixel_size_nm=1.0,
        channel="height_trace",
        file_path=Path(test_file),
        frame_metadata=[{}],
    )

    with patch(
        "playnano.io.loader.load_h5jpk",
        return_value=dummy_stack,
    ) as mock_loader:
        mock_loader.__name__ = "load_h5jpk_file"
        result = AFMImageStack.load_data(test_file)

        mock_loader.assert_called_once_with(test_file, channel="height_trace")
        assert isinstance(result, AFMImageStack)
        assert result.data.shape == (1, 5, 5)


@pytest.mark.parametrize(
    "filename, expected_ext, loader_func_name",
    [
        ("example.JPK", ".jpk", "load_jpk_folder"),
        ("file1.JpK", ".jpk", "load_jpk_folder"),
        ("file.spm", ".spm", "load_spm_folder"),
    ],
)
def test_load_afm_stack_file_calls_correct_folder_loader(
    tmp_path, filename, expected_ext, loader_func_name
):
    """
    Parametrized test that `load_afm_stack()` identifies the appropriate loader.

    Ensures:
    - Folders containing supported AFM file types with various capitalizations load.
    - The correct loader is called based on the file extension.
    - The returned object is an instance of AFMImageStack.
    - Extension detection in `get_loader_for_folder()` is case-insensitive.
    """
    (tmp_path / filename).touch()
    (tmp_path / "subfolder").mkdir()  # extra content to ensure robustness

    dummy_stack = AFMImageStack(
        data=np.zeros((1, 5, 5)),
        pixel_size_nm=1.0,
        channel="height_trace",
        file_path=str(tmp_path),
        frame_metadata=[{}],
    )

    patch_path = f"playnano.io.loader.{loader_func_name}"

    with patch(patch_path, return_value=dummy_stack) as mock_loader:
        mock_loader.__name__ = loader_func_name
        result = AFMImageStack.load_data(tmp_path)
        mock_loader.assert_called_once_with(tmp_path, channel="height_trace")
        assert isinstance(result, AFMImageStack)

    folder_loaders = {
        ".jpk": lambda p: None,
        ".spm": lambda p: None,
    }
    detected_ext, _ = get_loader_for_folder(tmp_path, folder_loaders)
    assert detected_ext.lower() == expected_ext


def test_load_data_with_multiple_files(tmp_path):
    """
    Test `AFMImageStack.load_data()` loads supported files if mixed ext are present.

    Ensures:
    - The loader is selected correctly even with unrelated files in the folder.
    """
    (tmp_path / "data1.txt").touch()
    (tmp_path / "data2.JPK").touch()
    (tmp_path / "readme.md").touch()

    dummy_stack = AFMImageStack(
        data=np.zeros((1, 5, 5)),
        pixel_size_nm=1.0,
        channel="height_trace",
        file_path=str(tmp_path),
        frame_metadata=[{}],
    )

    with patch(
        "playnano.io.loader.load_jpk_folder", return_value=dummy_stack
    ) as mock_loader:
        mock_loader.__name__ = "load_jpk_folder"
        result = AFMImageStack.load_data(tmp_path)
        mock_loader.assert_called_once_with(tmp_path, channel="height_trace")
        assert isinstance(result, AFMImageStack)


def test_load_afm_stack_raises_with_unknown_extension(tmp_path):
    """
    Test that `load_afm_stack()` raises FileNotFoundError.

    Ensures:
    - An appropriate exception is raised for unsupported folder contents.
    """
    (tmp_path / "file.unknown").touch()

    with pytest.raises(
        FileNotFoundError, match="No supported AFM files found in the folder."
    ):
        AFMImageStack.load_data(tmp_path)


def test_load_afm_stack_raises_with_unknown_extension_file(tmp_path):
    """
    Test that `load_afm_stack()` raises ValueError when an unsupported file is passed.

    Ensures:
    - File-based validation works for bad extensions (e.g. .unknown).
    """
    test_file = tmp_path / "sample.unknown"
    test_file.touch()

    with pytest.raises(ValueError, match="Unsupported file type: .unknown"):
        AFMImageStack.load_data(test_file)


def test_get_loader_for_folder_detects_extension(tmp_path):
    """
    Test that `get_loader_for_folder()` correctly detects file extensions in folders.

    Ensures:
    - The first valid extension found is returned.
    - Case-insensitivity in extension matching works as intended.
    """
    (tmp_path / "file1.JPK").touch()
    (tmp_path / "file2.txt").touch()

    folder_loaders = {
        ".jpk": lambda p: None,
        ".spm": lambda p: None,
    }

    ext, loader = get_loader_for_folder(tmp_path, folder_loaders)
    assert ext.lower() == ".jpk"
    assert callable(loader)


def dummy_file_loader():
    """Make a dummy file loader for testing."""
    pass


def test_returns_correct_loader():
    """Test that get_loader_for_file returns correct file loader."""
    file_loaders = {".txt": dummy_file_loader}
    folder_loaders = {}

    ext, loader = get_loader_for_file(Path("test.txt"), file_loaders, folder_loaders)

    assert ext == ".txt"
    assert loader is dummy_file_loader


def test_file_loader_raises_for_folder_loader_extension():
    """Test that get_loader_for_file rises ValueError if passed folder loader file."""
    file_loaders = {}
    folder_loaders = {".hsa": "placeholder"}

    with pytest.raises(ValueError) as excinfo:
        get_loader_for_file(Path("frame.hsa"), file_loaders, folder_loaders)

    assert "pass the full folder instead" in str(excinfo.value)


def test_get_loader_for_file_raises_for_unsupported_extension():
    """Test that get_loader_for_file raises a ValueError for an invalid extension."""
    file_loaders = {}
    folder_loaders = {}

    with pytest.raises(ValueError) as excinfo:
        get_loader_for_file(Path("data.weird"), file_loaders, folder_loaders)

    assert "Unsupported file type" in str(excinfo.value)


def test_get_loader_for_file_handles_multi_suffix():
    """Test that get_loader_for_file handles multi suffix extentions."""
    file_loaders = {".ome.tif": dummy_file_loader}
    folder_loaders = {}
    file = "test.ome.tif"
    ext, loader = get_loader_for_file(Path(file), file_loaders, folder_loaders)

    assert ext == ".ome.tif"
    assert loader is dummy_file_loader


def test_raises_for_missing_extension():
    """Test that get_loader_for_file raises a ValueError for missing extension."""
    file_loaders = {}
    folder_loaders = {}

    with pytest.raises(ValueError) as excinfo:
        get_loader_for_file(Path("noextension"), file_loaders, folder_loaders)

    assert "has no extension" in str(excinfo.value)


@pytest.mark.parametrize(
    "loader,fixture,channel",
    [
        (load_asd_file, "asd_sample_0.asd", "TP"),
        (load_spm_folder, "spm_folder_0", "Height"),
        (load_jpk_folder, "jpk_folder_0", "height_trace"),
        (load_h5jpk, "sample_0.h5-jpk", "height_trace"),
    ],
)
def test_frame_metadata_schema(loader, fixture, channel, resource_path):
    """Every reader emits exactly FRAME_METADATA_KEYS on every frame."""
    stack = loader(resource_path / fixture, channel)

    expected = set(FRAME_METADATA_KEYS)
    for i, md in enumerate(stack.frame_metadata):
        assert set(md.keys()) == expected, (
            f"{loader.__name__} frame {i}: "
            f"missing {expected - set(md)}, extra {set(md) - expected}"
        )

    # Required-key contract: never None on any frame
    for md in stack.frame_metadata:
        assert md["timestamp"] is not None
        assert md["frame_pixel_size_nm"] is not None


@pytest.mark.parametrize(
    "ext",
    [
        ".h5-jpk",
        ".asd",
        ".aris",
        ".npz",
        ".h5",
        ".tif",
        ".ome.tif",
        ".tiff",
        ".ome.tiff",
    ],
)
def test_get_loader_for_file_valid_all_formats(ext):
    """Test that all file loaders open valid extensions."""

    # Create a different dummy loader per extension
    def dummy_loader():
        """Make a dummy loader for testing."""
        return f"loaded {ext}"

    file_loaders = {ext: dummy_loader}
    folder_loaders = {}

    # Simulate input file in lowercase
    file_path = Path(f"test{ext}")

    returned_ext, returned_loader = get_loader_for_file(
        file_path, file_loaders, folder_loaders
    )

    assert returned_ext == ext
    assert returned_loader is dummy_loader


def test_get_loader_for_file_folder_conflict():
    """Test that get_loader_for_file raises a ValueError when given a file format."""
    file_loaders = {}
    folder_loaders = {".jpk": dummy_file_loader}

    with pytest.raises(ValueError):
        get_loader_for_file(Path("frame.jpk"), file_loaders, folder_loaders)


def test_get_loader_for_file_unsupported():
    """Test that get_loader_for_file raises a ValueError for unknown extension."""
    file_loaders = {}
    folder_loaders = {}

    with pytest.raises(ValueError):
        get_loader_for_file(Path("data.unknown"), file_loaders, folder_loaders)


def test_get_loader_for_file_no_extension():
    """Test that get_loader_for_file raises a ValueError for no extension."""
    with pytest.raises(ValueError):
        get_loader_for_file(Path("noext"), {}, {})


@pytest.mark.parametrize("flip_image", [True, False])
def test_load_jpk_folder_flips_once(resource_path, flip_image):
    """Frames match AFMReader's load_jpk with the same flip_image (one flip, #119)."""
    from AFMReader.jpk import load_jpk

    folder = resource_path / "jpk_folder_0"
    stack = load_jpk_folder(folder, "height_trace", flip_image=flip_image)
    for i, f in enumerate(sorted(folder.glob("*.jpk"))):
        expected, _, _ = unpack_afmreader_result(
            load_jpk(f, "height_trace", flip_image=flip_image)
        )
        np.testing.assert_array_equal(stack.data[i], expected)
    # The test frames must not be symmetric, or the test would prove nothing.
    assert not np.array_equal(stack.data[0], np.flipud(stack.data[0]))


def test_open_file(resource_path):
    """Test if the file can be read."""
    with h5py.File(resource_path / "sample_0.h5-jpk", "r") as f:
        assert list(f.keys())  # Just trigger reading


def test_h5jpk_file_is_hdf5(resource_path):
    """Check if the file is a valid HDF5 file before opening."""
    file_path = resource_path / "sample_0.h5-jpk"

    assert file_path.exists(), f"File does not exist: {file_path}"
    assert h5py.is_hdf5(file_path), f"File is not a valid HDF5 file: {file_path}"


def test_h5jpk_file_is_valid(resource_path):
    """Safely check if a .h5-jpk file is a valid HDF5 file."""
    file_path = resource_path / "sample_0.h5-jpk"  # Adjust to your test file
    try:
        with h5py.File(file_path, "r") as f:
            assert isinstance(f, h5py.File)
            assert len(f.keys()) > 0  # Ensure it has some content
    except OSError as e:
        pytest.fail(f"Failed to open HDF5 file: {e}")


@pytest.fixture
def h5_file_missing_scaling(tmp_path):
    """Create a test hdf5 file without scaling attributes for testing."""
    file_path = tmp_path / "test_missing_scaling.h5"
    with h5py.File(file_path, "w") as f:
        f.create_group("channel")
    return h5py.File(file_path, "r")


def test_get_z_scaling_logs_warning(caplog, h5_file_missing_scaling):
    """Test _get_z_scaling logs warnings if scaling attributes are not in h5-jpk."""
    grp = h5_file_missing_scaling["channel"]

    with caplog.at_level("WARNING"):
        multiplier, offset = _get_z_scaling_h5(grp)

    assert multiplier == 1.0
    assert offset == 0.0

    # Check that both warnings were logged
    assert "Missing attribute 'net-encoder.scaling.multiplier'" in caplog.text
    assert "Missing attribute 'net-encoder.scaling.offset'" in caplog.text


@pytest.mark.parametrize(
    (
        "file_name",
        "channel",
        "flip_image",
        "pixel_to_nm_scaling",
        "stack_shape",
        "image_dtype",
        "metadata_dtype",
        "stack_sum",
    ),
    [
        pytest.param(
            "sample_0.h5-jpk",
            "height_trace",
            True,
            1.171875,
            (4, 128, 128),
            float,
            dict,
            48525583.047271535,
            id="test image 0",
        )
    ],
)
def test_read_h5jpk_valid_file(
    file_name: str,
    channel: str,
    flip_image: bool,
    pixel_to_nm_scaling: float,
    stack_shape: tuple[int, int, int],
    image_dtype: type[np.floating],
    metadata_dtype: type,
    stack_sum: float,
    resource_path: Path,
) -> None:
    """Test the normal operation of loading a .h5-jpk file."""
    result = load_h5jpk(resource_path / file_name, channel, flip_image)

    assert isinstance(result, AFMImageStack)
    assert result.pixel_size_nm == pixel_to_nm_scaling
    assert isinstance(result.data, np.ndarray)
    assert result.data.shape == stack_shape
    assert result.data.dtype == np.dtype(image_dtype)
    assert isinstance(result.frame_metadata, list)
    assert all(isinstance(frame, metadata_dtype) for frame in result.frame_metadata)
    assert result.data.sum() == stack_sum
    assert len(result.frame_metadata) == result.data.shape[0]


def test_frame_timing_h5_fallback_uses_scan_rate(monkeypatch, caplog):
    """When start-times/end-times are absent, fall back to scan-rate timing."""

    class FakeGroup:
        attrs = {"timing-settings.scanRate": 60.0}

        def __getitem__(self, key):
            raise KeyError(key)  # start-times / end-times absent

    with caplog.at_level(logging.WARNING):
        timestamps, _, start_ms = _frame_timing_h5(FakeGroup(), 5, 256)

    assert len(timestamps) == 5
    # 256 lines / 60 lines-per-second = 4.267 s per frame (unidirectional)
    assert timestamps[1] == pytest.approx(256 / 60)
    assert all(s is None for s in start_ms)
    assert "unavailable" in caplog.text.lower()


def test_get_loader_for_folder_no_valid_files(tmp_path):
    """Test to raise FileNotFoundError when no supported files are present."""
    (tmp_path / "file.txt").touch()
    folder_loaders = {".jpk": lambda p: None}
    with pytest.raises(FileNotFoundError):
        get_loader_for_folder(tmp_path, folder_loaders)


@pytest.mark.parametrize(
    (
        "file_name",
        "channel",
        "pixel_to_nm_scaling",
        "stack_shape",
        "image_dtype",
        "metadata_dtype",
        "stack_sum",
    ),
    [
        pytest.param(
            "asd_sample_0.asd",
            "TP",
            0.5,
            (32, 200, 200),
            float,
            dict,
            -251179816.91781396,
            id="test image 0",
        )
    ],
)
def test_read_asd_valid_file(
    file_name: str,
    channel: str,
    pixel_to_nm_scaling: float,
    stack_shape: tuple[int, int, int],
    image_dtype: type[np.floating],
    metadata_dtype: type,
    stack_sum: float,
    resource_path: Path,
) -> None:
    """Test the normal operation of loading a .asd file."""
    result = load_asd_file(resource_path / file_name, channel)

    assert isinstance(result, AFMImageStack)
    assert result.pixel_size_nm == pixel_to_nm_scaling
    assert isinstance(result.data, np.ndarray)
    assert result.data.shape == stack_shape
    assert result.data.dtype == np.dtype(image_dtype)
    assert isinstance(result.frame_metadata, list)
    assert all(isinstance(frame, metadata_dtype) for frame in result.frame_metadata)
    assert result.data.sum() == pytest.approx(stack_sum, rel=1e-12)
    assert len(result.frame_metadata) == result.data.shape[0]


class TestStandardizeUnitsToNM(unittest.TestCase):
    """Tests ofr the standardisation of units to nm in the asd reader."""

    def test_pm_conversion(self):
        """Test if input is in pm, range is 100000 → guessed unit 'pm'."""
        data = np.array([[100000, 200000]])  # pm
        expected = np.array([[100.0, 200.0]])  # in nm
        result = _standardize_units_to_nm(data.copy(), "TP")
        np.testing.assert_allclose(result, expected)

    def test_um_conversion(self):
        """Test if input has range 2e-5 → guessed unit 'um'."""
        data = np.array([[0.0, 2e-4]])  # um
        expected = np.array([[0.0, 0.2]])  # in nm
        result = _standardize_units_to_nm(data.copy(), "TP")
        np.testing.assert_allclose(result, expected)

    def test_ignore_non_topography_channel(self):
        """Test that non-topography channel aren't converted."""
        data = np.array([[1.0, 2.0]])
        result = _standardize_units_to_nm(data.copy(), "CP")
        np.testing.assert_array_equal(result, data)

    def test_fallback_to_nm_on_invalid_data(self):
        """Test that if no unit is guessed nm is assumed."""
        data = np.array([[np.nan, np.nan]])
        result = _standardize_units_to_nm(data.copy(), "TP")
        self.assertTrue(np.all(np.isnan(result)))

    def test_returns_same_array(self):
        """Test that when sata has a range of 1 the same array is returned."""
        data = np.array([[1.0, 2.0]])
        result = _standardize_units_to_nm(data, "TP")
        self.assertIs(result, data)


@pytest.mark.parametrize(
    (
        "folder_name",
        "channel",
        "flip_image",
        "pixel_to_nm_scaling",
        "stack_shape",
        "image_dtype",
        "metadata_dtype",
        "stack_sum",
    ),
    [
        pytest.param(
            "jpk_folder_0",
            "height_trace",
            True,
            1.953125,
            (3, 512, 512),
            float,
            dict,
            304613162.9259033,
            id="test image 0",
        )
    ],
)
def test_read_jpk_valid_files(
    folder_name: str,
    channel: str,
    flip_image: bool,
    pixel_to_nm_scaling: float,
    stack_shape: tuple[int, int, int],
    image_dtype: type[np.floating],
    metadata_dtype: type,
    stack_sum: float,
    resource_path: Path,
) -> None:
    """Test the normal operation of loading a .jpk folder."""
    result = load_jpk_folder(resource_path / folder_name, channel, flip_image)

    assert isinstance(result, AFMImageStack)
    assert result.pixel_size_nm == pixel_to_nm_scaling
    assert isinstance(result.data, np.ndarray)
    assert result.data.shape == stack_shape
    assert result.data.dtype == np.dtype(image_dtype)
    assert isinstance(result.frame_metadata, list)
    assert all(isinstance(frame, metadata_dtype) for frame in result.frame_metadata)
    # The sum does not depend on orientation, but the summation order does.
    assert result.data.sum() == pytest.approx(stack_sum, rel=1e-12)
    assert len(result.frame_metadata) == result.data.shape[0]


def test_frame_timing_jpk_fallback_uses_scan_rate(monkeypatch, tmp_path, caplog):
    """Test when StartDate/EndDate tags unreadable, fallback to scan-rate timing."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import _frame_timing

    # Fake three .jpk files on disk , the paths need to exist for
    # _bidirectional_from_blob to open them, but their contents
    # don't matter because we patch what reads them.
    jpk_files = []
    for i in range(3):
        fp = tmp_path / f"frame_{i}.jpk"
        fp.write_bytes(b"")  # empty; never actually read
        jpk_files.append(fp)

    # _frame_times raises KeyError when the date tags are missing.
    # Trigger the fallback path in _frame_timing.
    def fake_frame_times(_path):
        raise KeyError("32771")  # TAG_START_DATE

    # Fallback needs a scan rate. Return 60 lines/s.
    def fake_extract_scan_rate(_path):
        return 60.0

    # Fallback also asks whether the acquisition is bidirectional. Return False.
    def fake_bidirectional_from_blob(_path):
        return False

    monkeypatch.setattr(read_jpk_folder, "_frame_times", fake_frame_times)
    monkeypatch.setattr(read_jpk_folder, "_extract_scan_rate", fake_extract_scan_rate)
    monkeypatch.setattr(
        read_jpk_folder, "_bidirectional_from_blob", fake_bidirectional_from_blob
    )

    lines_per_frame = 256
    with caplog.at_level(logging.WARNING):
        timestamps, durations, starts = _frame_timing(jpk_files, lines_per_frame)

    # Unidirectional interval: 256 lines / 60 lines/sec = 4.267 s per frame.
    expected_interval = lines_per_frame / 60.0
    assert len(timestamps) == 3
    assert timestamps[0] == pytest.approx(0.0)
    assert timestamps[1] == pytest.approx(expected_interval)
    assert timestamps[2] == pytest.approx(2 * expected_interval)
    assert all(d == pytest.approx(expected_interval) for d in durations)
    assert all(s is None for s in starts)
    assert "unreadable" in caplog.text.lower()


def test_frame_timing_jpk_fallback_bidirectional_halves_interval(monkeypatch, tmp_path):
    """Fallback halves the interval when the blob says bidirectional."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import _frame_timing

    jpk_files = []
    for i in range(3):
        fp = tmp_path / f"frame_{i}.jpk"
        fp.write_bytes(b"")
        jpk_files.append(fp)

    monkeypatch.setattr(
        read_jpk_folder,
        "_frame_times",
        lambda _p: (_ for _ in ()).throw(KeyError("32771")),
    )
    monkeypatch.setattr(read_jpk_folder, "_extract_scan_rate", lambda _p: 60.0)
    monkeypatch.setattr(read_jpk_folder, "_bidirectional_from_blob", lambda _p: True)

    lines_per_frame = 256
    timestamps, durations, _ = _frame_timing(jpk_files, lines_per_frame)

    # Bidirectional: interval is halved.
    expected_interval = lines_per_frame / 60.0 / 2.0
    assert timestamps[1] == pytest.approx(expected_interval)
    assert durations[0] == pytest.approx(expected_interval)


def test_frame_timing_jpk_no_dates_no_rate_raises(monkeypatch, tmp_path):
    """Test if both StartDate/EndDate AND scan rate are unreadable, raise."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import _frame_timing

    jpk_files = [tmp_path / "frame_0.jpk"]
    jpk_files[0].write_bytes(b"")

    monkeypatch.setattr(
        read_jpk_folder, "_frame_times", lambda _p: (_ for _ in ()).throw(KeyError("x"))
    )
    monkeypatch.setattr(read_jpk_folder, "_extract_scan_rate", lambda _p: None)

    with pytest.raises(ValueError, match="cannot time frames"):
        _frame_timing(jpk_files, 256)


def test_bidirectional_from_timing_threshold():
    """Test the threshold for bidirectional detection from timing."""
    # ratio = duration * scanrate / slow_lines
    # bidirectional: True when ratio < 0.7
    is_bi, ratio = _bidirectional_from_timing(
        duration_s=0.6, scanrate_hz=60, slow_lines=100
    )
    assert ratio == pytest.approx(0.36)
    assert is_bi is True

    is_bi, ratio = _bidirectional_from_timing(
        duration_s=1.5, scanrate_hz=60, slow_lines=100
    )
    assert ratio == pytest.approx(0.9)
    assert is_bi is False


def test_bidirectional_from_blob_true(monkeypatch, tmp_path):
    """Reads yaxis.interlace = true from the settings blob."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import (
        TAG_SETTINGS,
        _bidirectional_from_blob,
    )

    jpk_file = tmp_path / "frame.jpk"
    jpk_file.write_bytes(b"")

    blob = (
        "fast-imaging.something-else : false\n"
        "fast-imaging.feed-forward-parameters.yaxis.interlace : true\n"
        "another.setting : 42\n"
    )

    class FakeTag:
        def __init__(self, value):
            self.value = value

    class FakeTags:
        def __init__(self, mapping):
            self._m = mapping

        def __contains__(self, k):
            return k in self._m

        def __getitem__(self, k):
            return FakeTag(self._m[k])

    class FakePage:
        tags = FakeTags({TAG_SETTINGS: blob})

    class FakeTiff:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(read_jpk_folder.tifffile, "TiffFile", lambda _p: FakeTiff())

    assert _bidirectional_from_blob(jpk_file) is True


def test_bidirectional_from_blob_false(monkeypatch, tmp_path):
    """Reads yaxis.interlace = false and returns False."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import (
        TAG_SETTINGS,
        _bidirectional_from_blob,
    )

    jpk_file = tmp_path / "frame.jpk"
    jpk_file.write_bytes(b"")

    blob = "fast-imaging.feed-forward-parameters.yaxis.interlace : false\n"

    class FakeTag:
        def __init__(self, value):
            self.value = value

    class FakeTags:
        def __init__(self, m):
            self._m = m

        def __contains__(self, k):
            return k in self._m

        def __getitem__(self, k):
            return FakeTag(self._m[k])

    class FakePage:
        tags = FakeTags({TAG_SETTINGS: blob})

    class FakeTiff:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(read_jpk_folder.tifffile, "TiffFile", lambda _p: FakeTiff())

    assert _bidirectional_from_blob(jpk_file) is False


def test_bidirectional_from_blob_missing_setting_warns(monkeypatch, tmp_path, caplog):
    """Test when the interlace key isn't in the blob, warn and return False."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import (
        TAG_SETTINGS,
        _bidirectional_from_blob,
    )

    jpk_file = tmp_path / "frame.jpk"
    jpk_file.write_bytes(b"")

    # A settings blob that doesn't contain the interlace key.
    blob = "some.other.setting : true\n"

    class FakeTag:
        def __init__(self, value):
            self.value = value

    class FakeTags:
        def __init__(self, m):
            self._m = m

        def __contains__(self, k):
            return k in self._m

        def __getitem__(self, k):
            return FakeTag(self._m[k])

    class FakePage:
        tags = FakeTags({TAG_SETTINGS: blob})

    class FakeTiff:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(read_jpk_folder.tifffile, "TiffFile", lambda _p: FakeTiff())

    with caplog.at_level("WARNING"):
        result = _bidirectional_from_blob(jpk_file)

    assert result is False
    assert "interlace setting not found" in caplog.text.lower()


def test_bidirectional_from_blob_no_settings_tag(monkeypatch, tmp_path, caplog):
    """Test when settings tag is absent, blob is empty and it warns/returns False."""
    from playnano.io.formats import read_jpk_folder
    from playnano.io.formats.read_jpk_folder import _bidirectional_from_blob

    jpk_file = tmp_path / "frame.jpk"
    jpk_file.write_bytes(b"")

    class FakeTags:
        def __contains__(self, _k):
            return False  # TAG_SETTINGS absent

        def __getitem__(self, k):
            raise KeyError(k)

    class FakePage:
        tags = FakeTags()

    class FakeTiff:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(read_jpk_folder.tifffile, "TiffFile", lambda _p: FakeTiff())

    with caplog.at_level("WARNING"):
        result = _bidirectional_from_blob(jpk_file)

    assert result is False
    assert "interlace setting not found" in caplog.text.lower()


class TestGetZUnitH5(unittest.TestCase):
    """Tests for the `_get_z_unit_h5` helper function."""

    def test_returns_unit_string(self):
        """Should return the unit string from group attributes."""
        mock_group = MagicMock()
        mock_group.attrs.get.return_value = "nm"
        self.assertEqual(_get_z_unit_h5(mock_group), "nm")

    def test_returns_numeric_unit_as_string(self):
        """Should return numeric unit converted to string."""
        mock_group = MagicMock()
        mock_group.attrs.get.return_value = 1.0
        self.assertEqual(_get_z_unit_h5(mock_group), "1.0")

    def test_returns_none_on_missing_attr(self):
        """Should return None if attribute access fails."""
        mock_group = MagicMock()
        mock_group.attrs.get.side_effect = Exception("broken")
        self.assertIsNone(_get_z_unit_h5(mock_group))


class TestGuessAndStandardizeUnitsToNM(unittest.TestCase):
    """Tests for `_guess_and_standardize_units_to_nm` conversion logic."""

    def test_converts_pm_to_nm(self):
        """Should convert picometer input to nanometers."""
        data = np.array([[100000.0, 200000.0]])  # pm → expect [100.0, 200.0] nm
        expected = np.array([[100.0, 200.0]])
        result = _guess_and_standardize_units_to_nm(data.copy())
        np.testing.assert_allclose(result, expected)

    def test_converts_um_to_nm(self):
        """Should convert micrometer input to nanometers."""
        data = np.array([[0.0, 2e-4]])  # um → expect [1000.0, 2000.0] nm
        expected = np.array([[0.0, 0.2]])
        result = _guess_and_standardize_units_to_nm(data.copy())
        np.testing.assert_allclose(result, expected)

    def test_handles_nan_only_data(self):
        """Should leave NaN-only data unchanged."""
        data = np.array([[np.nan, np.nan]])
        result = _guess_and_standardize_units_to_nm(data.copy())
        self.assertTrue(np.all(np.isnan(result)))

    def test_returns_same_array_instance(self):
        """Should perform in-place modification of the original array."""
        data = np.array([[1.0, 2.0]])
        result = _guess_and_standardize_units_to_nm(data)
        self.assertIs(result, data)


class TestZUnitBlock:
    """Tests for apply_z_unit_conversion."""

    @patch("playnano.io.formats.read_h5jpk._get_z_unit_h5", return_value="um")
    @patch(
        "playnano.io.formats.read_h5jpk.convert_height_units_to_nm",
        side_effect=lambda img, unit: img * 1000,
    )
    def test_known_unit_conversion(self, mock_convert, mock_get_unit):
        """Should convert units like 'um' to nm."""
        images = np.array([[1e-3, 2e-3]])
        channel_group = MagicMock()

        result = apply_z_unit_conversion(images.copy(), channel_group)

        np.testing.assert_allclose(result, [[1.0, 2.0]])

        mock_convert.assert_called_once()
        called_args, _ = mock_convert.call_args
        np.testing.assert_allclose(called_args[0], np.array([[1e-3, 2e-3]]))
        assert called_args[1] == "um"

    @patch("playnano.io.formats.read_h5jpk._get_z_unit_h5", return_value="deg")
    def test_passthrough_for_non_scaled_units(self, mock_get_unit):
        """Should not modify images if unit is in ['V', 'v', 'deg']."""
        images = np.array([[0.3, 0.7]])
        channel_group = MagicMock()

        result = apply_z_unit_conversion(images.copy(), channel_group)

        np.testing.assert_array_equal(result, images)

    @patch("playnano.io.formats.read_h5jpk._get_z_unit_h5", return_value=None)
    @patch(
        "playnano.io.formats.read_h5jpk._guess_and_standardize_units_to_nm",
        side_effect=lambda img: img * 1e9,
    )
    def test_fallback_to_guessing(self, mock_guess, mock_get_unit):
        """Should guess and convert if no unit is present."""
        images = np.array([[1e-9, 2e-9]])
        channel_group = MagicMock()

        result = apply_z_unit_conversion(images.copy(), channel_group)

        np.testing.assert_allclose(result, [[1.0, 2.0]])
        mock_guess.assert_called_once()


def test_parse_spm_header_skips_malformed_lines():
    """Test that `parse_spm_header` skips malformed header lines."""
    # Create a temporary file with malformed and valid header lines
    malformed_header = (
        "\\Scan Rate 2.0\n"  # Missing colon (malformed)
        "\\Scan Size: 1.0\n"  # Valid
        "\\AnotherMalformed\n"  # Also malformed
        "\\Valid: entry\n"  # Valid
    )

    with tempfile.NamedTemporaryFile("w+b", delete=False) as temp:
        temp.write(malformed_header.encode("latin1"))
        temp_path = Path(temp.name)

    # Run parser
    header = parse_spm_header(temp_path)

    # Check that only the valid lines were included
    assert header == {
        "Scan Size": "1.0",
        "Valid": "entry",
    }

    # Clean up temp file
    temp_path.unlink()


def test_load_spm_folder_raises_if_not_directory(tmp_path):
    """Test that `load_spm_folder` raises ValueError if the path is not a directory."""
    fake_file = tmp_path / "not_a_dir.txt"
    fake_file.write_text("I'm not a folder")

    with pytest.raises(ValueError, match="is not a directory"):
        load_spm_folder(fake_file, channel="height")


def test_load_spm_folder_raises_if_no_spm_files(tmp_path):
    """Test `load_spm_folder` raises FileNotFoundError if no .spm files are found."""
    # Add unrelated file
    (tmp_path / "something.txt").write_text("Not an spm file")

    with pytest.raises(FileNotFoundError, match="No .spm files found"):
        load_spm_folder(tmp_path, channel="height")


@patch("playnano.io.formats.read_spm_folder.spm.load_spm")
@patch("playnano.io.formats.read_spm_folder.parse_spm_header")
def test_load_spm_folder_missing_line_rate_raises(
    mock_parse_header, mock_load_spm, tmp_path
):
    """Test `load_spm_folder` raises ValueError if 'Scan Rate' is missing in header."""
    dummy_file = tmp_path / "frame1.spm"
    dummy_file.write_text("placeholder")

    # Mock image loading: valid shape and pixel size
    mock_load_spm.return_value = (np.ones((10, 10)), 1.0)

    # Simulate missing "Scan Rate" in header
    mock_parse_header.return_value = {}

    with pytest.raises(ValueError, match="Missing data: line_rate=None"):
        load_spm_folder(tmp_path, channel="height")


@patch("playnano.io.formats.read_spm_folder.spm.load_spm")
@patch("playnano.io.formats.read_spm_folder.parse_spm_header")
def test_load_spm_folder_inconsistent_shape_raises(
    mock_parse_header, mock_load_spm, tmp_path
):
    """Test `load_spm_folder` raises ValueError for inconsistent image shapes."""
    # Create two dummy .spm files
    f1 = tmp_path / "frame1.spm"
    f2 = tmp_path / "frame2.spm"
    f1.write_text("placeholder")
    f2.write_text("placeholder")

    # First image has 10x10, second has 8x8
    mock_load_spm.side_effect = [
        (np.ones((10, 10)), 1.0),
        (np.ones((8, 8)), 1.0),
    ]
    mock_parse_header.return_value = {"Scan Rate": "10"}

    with pytest.raises(ValueError, match="Inconsistent image shape"):
        load_spm_folder(tmp_path, channel="height")


@pytest.mark.parametrize(
    (
        "folder_name",
        "channel",
        "pixel_to_nm_scaling",
        "stack_shape",
        "image_dtype",
        "metadata_dtype",
        "stack_sum",
    ),
    [
        pytest.param(
            "spm_folder_0",
            "Height",
            1.953125,
            (4, 256, 512),
            float,
            dict,
            -78983151.45184162,
            id="test image 0",
        )
    ],
)
def test_read_spm_valid_files(
    folder_name: str,
    channel: str,
    pixel_to_nm_scaling: float,
    stack_shape: tuple[int, int, int],
    image_dtype: type[np.floating],
    metadata_dtype: type,
    stack_sum: float,
    resource_path: Path,
) -> None:
    """Test the normal operation of loading a .spm folder."""
    result = load_spm_folder(resource_path / folder_name, channel)

    assert isinstance(result, AFMImageStack)
    assert result.pixel_size_nm == pixel_to_nm_scaling
    assert isinstance(result.data, np.ndarray)
    assert result.data.shape == stack_shape
    assert result.data.dtype == np.dtype(image_dtype)
    assert isinstance(result.frame_metadata, list)
    assert all(isinstance(frame, metadata_dtype) for frame in result.frame_metadata)
    assert result.data.sum() == pytest.approx(stack_sum, rel=1e-12)
    assert len(result.frame_metadata) == result.data.shape[0]


def test_load_spm_folder_real_timing_captures_jitter(monkeypatch, tmp_path):
    """When every .spm file has 'Relative frame time', use real per-frame gaps."""
    from playnano.io.formats import read_spm_folder
    from playnano.io.formats.read_spm_folder import load_spm_folder

    # Four empty .spm files on disk — paths are real, contents don't matter
    # because the readers that touch them are patched below.
    spm_files = []
    for i in range(4):
        fp = tmp_path / f"frame_{i:03d}.spm"
        fp.write_bytes(b"")
        spm_files.append(fp)

    # AFMReader.spm.load_spm returns a tiny dummy frame + pixel size.
    def fake_load_spm(_path, _channel):
        return np.zeros((8, 8), dtype=np.float32), 1.0

    monkeypatch.setattr(read_spm_folder.spm, "load_spm", fake_load_spm)

    # parse_spm_header is called on the first file to get the fallback Scan Rate.
    monkeypatch.setattr(
        read_spm_folder,
        "parse_spm_header",
        lambda _fp, max_bytes=65536: {"Scan Rate": "100"},
    )

    # Uneven real timing: 120 s, 150 s, 130 s gaps. These are the kind of
    # inter-frame jitter the synth 'lines / scan_rate' estimate would miss.
    rel_ts_by_name = {
        "frame_000.spm": 1000.0,
        "frame_001.spm": 1120.0,
        "frame_002.spm": 1270.0,
        "frame_003.spm": 1400.0,
    }
    monkeypatch.setattr(
        read_spm_folder,
        "_read_spm_header_fields",
        lambda fp: (rel_ts_by_name[fp.name], None, None),
    )

    stack = load_spm_folder(tmp_path, "Height")

    # Timestamps normalised to frame zero.
    ts = [m["timestamp"] for m in stack.frame_metadata]
    assert ts == pytest.approx([0.0, 120.0, 270.0, 400.0])

    # Each frame's duration is the gap to the next frame; the last frame
    # has no 'next' and is None (NaN sentinel converted in the loader).
    durations = [m["frame_duration_s"] for m in stack.frame_metadata]
    assert durations[:3] == pytest.approx([120.0, 150.0, 130.0])
    assert durations[3] is None


def test_load_spm_folder_real_timing_single_frame(monkeypatch, tmp_path):
    """Single-frame real-timing: timestamp 0, duration None (no next frame)."""
    from playnano.io.formats import read_spm_folder
    from playnano.io.formats.read_spm_folder import load_spm_folder

    fp = tmp_path / "frame_000.spm"
    fp.write_bytes(b"")

    monkeypatch.setattr(
        read_spm_folder.spm,
        "load_spm",
        lambda _p, _c: (np.zeros((8, 8), dtype=np.float32), 1.0),
    )
    monkeypatch.setattr(
        read_spm_folder,
        "parse_spm_header",
        lambda _fp, max_bytes=65536: {"Scan Rate": "100"},
    )
    monkeypatch.setattr(
        read_spm_folder,
        "_read_spm_header_fields",
        lambda _fp: (500.0, None, None),
    )

    stack = load_spm_folder(tmp_path, "Height")

    assert len(stack.frame_metadata) == 1
    assert stack.frame_metadata[0]["timestamp"] == pytest.approx(0.0)
    assert stack.frame_metadata[0]["frame_duration_s"] is None


# --- ARIS loader tests ---


def create_aris_file_on_disk(
    path: Path, num_frames=3, override_second_frame=False, data_units="nm"
):
    """
    Create an in-memory ARIS-like HDF5 file for testing.

    Do not have .ARIS  test data, so create some.

    Parameters
    ----------
    num_frames : int, optional
        Number of synthetic frames to generate (default: 3).
    override_second_frame : bool, optional
        If True, applies a per-frame pixel-scaling override to Frame 1
        to test per-frame scan parameter handling.
    data_units : str, bytes or None, optional
        ``DataUnits`` attribute of the channel; None leaves it out. Default is
        ``"nm"``, so values load unchanged.

    Returns
    -------
    h5py.File
        An in-memory HDF5 file configured like an ARIS dataset.
    """

    with h5py.File(path, "w") as f:
        # --- DataSet structure ---
        data_group = f.create_group("/DataSet/Resolution 0")
        for i in range(num_frames):
            frame_g = data_group.create_group(f"Frame {i}")
            ch_g = frame_g.create_group("height_trace")
            ch_g.create_dataset("Image", data=np.full((4, 4), i, float))

        # --- DataSetInfo ---
        info = f.create_group("/DataSetInfo")
        info.attrs["ChannelNames"] = [b"height_trace"]
        dims = info.create_group("Global/Channels/height_trace/ImageDims")
        if data_units is not None:
            # Bytes are written as a variable-length ASCII string, as ARIS files
            # store the degree sign (the Latin-1 byte 0xB0) for phase.
            dtype = (
                h5py.string_dtype("ascii") if isinstance(data_units, bytes) else None
            )
            dims.attrs.create("DataUnits", data_units, dtype=dtype)

        # Global params
        gscan = info.create_group("Global/Parameters/Scan")
        gscan.attrs["FastScanSize"] = 2e-6
        gscan.attrs["ScanPoints"] = 256
        gscan.attrs["ScanRate"] = 350.0

        frames = info.create_group("Frames")

        for i in range(num_frames):
            p = frames.create_group(f"Frame {i}").create_group("Parameters/Scan")
            p.attrs["FastScanSize"] = 2e-6
            p.attrs["ScanPoints"] = 256

        if override_second_frame and num_frames > 1:
            p2 = frames["Frame 1"]["Parameters/Scan"]
            p2.attrs["FastScanSize"] = 1e-6
            p2.attrs["ScanPoints"] = 256

        series = info.create_group("Series")
        series.create_dataset("Time", data=np.arange(num_frames))

    return path


def test_get_channel_names(tmp_path):
    """Test extraction of ARIS channel names."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    with h5py.File(file_path, "r") as f:
        info = f["/DataSetInfo"]
        channels = _get_channel_names(info)

    assert channels == ["height_trace"]


def test_global_pixel_scaling(tmp_path):
    """Test computing global pixel size in nanometres."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    with h5py.File(file_path, "r") as f:
        info = f["/DataSetInfo"]
        pixel_size = _aris_global_pixel_to_nm_scaling_h5(info)

    assert np.isclose(pixel_size, 7.8125)


def test_sorted_frame_keys(tmp_path):
    """Test numeric sorting of ARIS frame keys."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    with h5py.File(file_path, "r") as f:
        data = f["/DataSet/Resolution 0"]
        keys = _get_sorted_frame_keys(data)

    assert keys == ["Frame 0", "Frame 1", "Frame 2"]


def test_load_frames_without_override(tmp_path):
    """Test frame loading when no per-frame scaling override is used."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    with h5py.File(file_path, "r") as f:
        data = f["/DataSet/Resolution 0"]
        info = f["/DataSetInfo"]
        stack, pixel_sizes = load_frames_and_scaling(data, info, "height_trace")

    assert stack.shape == (3, 4, 4)
    assert np.all(stack[2] == 2)
    assert all(np.isclose(px, pixel_sizes[0]) for px in pixel_sizes)


def test_load_frames_with_override(tmp_path):
    """Test per-frame scaling override for Frame 1."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path, override_second_frame=True)

    with h5py.File(file_path, "r") as f:
        data = f["/DataSet/Resolution 0"]
        info = f["/DataSetInfo"]
        stack, pixel_sizes = load_frames_and_scaling(data, info, "height_trace")

    assert not np.isclose(pixel_sizes[0], pixel_sizes[1])


def test_load_frames_reverts_to_global_pixel_size(tmp_path):
    """Test per-frame scaling falls back to global scale when missing."""
    file_path = tmp_path / "missing_frame_pixel.aris"
    create_aris_file_on_disk(file_path)

    # Set a new global FastScanSize to verify fallback behaviour
    new_global_scan_size = 2e-7  # 0.2 µm
    expected_pixel_nm = (new_global_scan_size / 256) * 1e9

    with h5py.File(file_path, "a") as f:
        # Modify global scan size
        f["/DataSetInfo/Global/Parameters/Scan"].attrs[
            "FastScanSize"
        ] = new_global_scan_size

        # Remove per-frame scan metadata (so loader must fall back)
        for i in range(3):
            try:
                del f[f"/DataSetInfo/Frames/Frame {i}/Parameters/Scan"]
            except KeyError:
                pass  # already missing -> fine

        data = f["/DataSet/Resolution 0"]
        info = f["/DataSetInfo"]
        _, pixel_sizes = load_frames_and_scaling(data, info, "height_trace")

    # Validate fallback for all frames
    for px in pixel_sizes:
        assert np.isclose(px, expected_pixel_nm)


def test_load_aris_returns_correct_type(tmp_path):
    """Test that load_aris returns an AFMImageStack."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    result = load_aris(file_path, "height_trace")

    assert isinstance(result, AFMImageStack)
    assert result.data.shape == (3, 4, 4)


def test_load_aris_raises_missing_channel(tmp_path):
    """Test error raised when loading a missing ARIS channel."""
    file_path = tmp_path / "test.aris"
    create_aris_file_on_disk(file_path)

    with pytest.raises(ValueError, match="Available channels: height_trace"):
        load_aris(file_path, "nonexistent")


def test_load_aris_timestamp_mismatch(tmp_path):
    """Test error raised when timestamps do not match frame count."""
    file_path = tmp_path / "bad.aris"
    create_aris_file_on_disk(file_path)

    # Replace timestamps with too few values
    with h5py.File(file_path, "a") as f:
        del f["/DataSetInfo/Series/Time"]
        f["/DataSetInfo/Series"].create_dataset("Time", data=np.array([0.0, 1.0]))

    with pytest.raises(ValueError):
        load_aris(file_path, "height_trace")


@pytest.mark.parametrize(
    ("data_units", "factor"),
    [("m", 1e9), ("nm", 1.0), ("um", 1e3), ("\u00b5m", 1e3), ("V", 1.0), ("deg", 1.0)],
)
def test_load_aris_converts_length_units_to_nm(tmp_path, data_units, factor):
    """Channels with a length unit are converted to nm; others are unchanged (#118)."""
    file_path = tmp_path / "units.aris"
    create_aris_file_on_disk(file_path, data_units=data_units)
    stack = load_aris(file_path, "height_trace")
    expected = np.stack([np.full((4, 4), i, float) for i in range(3)]) * factor
    np.testing.assert_allclose(stack.data, expected)


def test_load_aris_latin1_degree_unit_left_unchanged(tmp_path, caplog):
    """A Latin-1 degree sign (phase) is read as the unit, not guessed."""
    file_path = tmp_path / "phase.aris"
    create_aris_file_on_disk(file_path, data_units=b"\xb0")
    with h5py.File(file_path, "r") as f:
        unit = read_aris._get_channel_unit(f["/DataSetInfo"], "height_trace")
    assert unit == "\u00b0"
    with caplog.at_level(logging.WARNING):
        stack = load_aris(file_path, "height_trace")
    np.testing.assert_array_equal(stack.data[2], np.full((4, 4), 2.0))
    assert "guessed" not in caplog.text


def test_load_aris_missing_unit_is_guessed_with_warning(tmp_path, caplog):
    """Without DataUnits the unit is guessed from the data range, with a warning."""
    file_path = tmp_path / "nounit.aris"
    create_aris_file_on_disk(file_path, data_units=None)
    with h5py.File(file_path, "a") as f:  # values in metres
        for i in range(3):
            img = f[f"/DataSet/Resolution 0/Frame {i}/height_trace/Image"]
            img[...] = np.full((4, 4), i * 1e-9)
    with caplog.at_level(logging.WARNING):
        stack = load_aris(file_path, "height_trace")
    assert "guessed 'm'" in caplog.text
    np.testing.assert_allclose(stack.data[2], np.full((4, 4), 2.0))


def test_load_aris_real_file(resource_path):
    """Real ARIS file (Zenodo 10670413, CC BY 4.0): heights in nm (#118)."""
    from playnano.processing.pipeline import ProcessingPipeline

    path = resource_path / "aris_sample_0.aris"
    stack = load_aris(path, "HeightTrace")

    assert stack.data.shape == (2, 256, 256)
    assert stack.pixel_size_nm == pytest.approx(2e-6 / 256 * 1e9)
    assert [m["frame_pixel_size_nm"] for m in stack.frame_metadata] == pytest.approx(
        [stack.pixel_size_nm] * 2
    )
    assert stack.frame_metadata[0]["timestamp"] == 0.0
    assert stack.frame_metadata[1]["timestamp"] > 0.0
    assert stack.frame_metadata[0]["start_epoch_ms"] is not None

    # Exactly the stored values (metres) in nm.
    with h5py.File(path, "r") as f:
        stored = np.stack(
            [
                f[f"/DataSet/Resolution 0/Frame {i}/HeightTrace/Image"][:]
                for i in range(2)
            ]
        )
    np.testing.assert_allclose(stack.data, stored * 1e9, rtol=1e-6)

    # After levelling, DNA origami (2 to 5 nm high) stands a few nm above the
    # surface; in metres this would be about 5e-9.
    pipeline = ProcessingPipeline(stack)
    pipeline.add_filter("row_median_align")
    pipeline.add_filter("polynomial_flatten")
    pipeline.run()
    assert 2.0 < np.percentile(stack.data[0], 99) < 10.0


# --- AFMReader 0.0.7 (tuple) and 0.0.8 (AFMScan) results ---


def _afmscan_like(image, pixel_to_nm, metadata=None):
    """Mimic AFMReader 0.0.8's AFMScan, whatever version is installed."""
    return SimpleNamespace(
        image=image,
        pixel_to_nanometre_scaling=pixel_to_nm,
        z_units="nm",
        metadata=metadata,
    )


def test_unpack_afmreader_two_item_tuple():
    """load_jpk and load_spm in AFMReader 0.0.7 return (image, pixel_to_nm)."""
    image = np.ones((2, 3))
    out_image, px, meta = unpack_afmreader_result((image, 1.5))
    np.testing.assert_array_equal(out_image, image)
    assert px == 1.5
    assert meta == {}


def test_unpack_afmreader_three_item_tuple():
    """Test that load_asd in AFMReader 0.0.7 returns (image, pixel_to_nm, metadata)."""
    image = np.ones((4, 2, 3))
    _, px, meta = unpack_afmreader_result((image, 0.5, {"num_frames": 4}))
    assert px == 0.5
    assert meta == {"num_frames": 4}


def test_unpack_afmreader_afmscan():
    """Test thatAFMReader 0.0.8 returns an AFMScan; missing metadata becomes {}."""
    image = np.ones((2, 3))
    out_image, px, meta = unpack_afmreader_result(_afmscan_like(image, 2.0))
    np.testing.assert_array_equal(out_image, image)
    assert px == 2.0
    assert meta == {}


@pytest.mark.parametrize("bad", [np.ones((2, 2)), (np.ones((2, 2)),), None])
def test_unpack_afmreader_rejects_unknown_result(bad):
    """An unexpected result names the AFMReader version instead of failing to unpack."""
    with pytest.raises(TypeError, match="playNano supports AFMReader"):
        unpack_afmreader_result(bad)


@pytest.mark.parametrize(
    ("owner", "func_name", "loader", "path", "channel"),
    [
        (read_asd, "load_asd", read_asd.load_asd_file, "asd_sample_0.asd", "TP"),
        (
            read_jpk_folder,
            "load_jpk",
            read_jpk_folder.load_jpk_folder,
            "jpk_folder_0",
            "height_trace",
        ),
        (
            read_spm_folder.spm,
            "load_spm",
            read_spm_folder.load_spm_folder,
            "spm_folder_0",
            "Height",
        ),
    ],
    ids=["asd", "jpk", "spm"],
)
@pytest.mark.parametrize("style", ["tuple", "afmscan"])
def test_readers_accept_both_afmreader_result_types(
    monkeypatch, resource_path, owner, func_name, loader, path, channel, style
):
    """Each reader gives the same stack from a 0.0.7 tuple or a 0.0.8 AFMScan."""
    expected = loader(resource_path / path, channel)
    real = getattr(owner, func_name)

    def fake(*args, **kwargs):
        image, px, meta = unpack_afmreader_result(real(*args, **kwargs))
        if style == "afmscan":
            return _afmscan_like(image, px, meta)
        return (image, px, meta) if func_name == "load_asd" else (image, px)

    monkeypatch.setattr(owner, func_name, fake)
    result = loader(resource_path / path, channel)

    assert result.pixel_size_nm == expected.pixel_size_nm
    np.testing.assert_array_equal(result.data, expected.data)
    assert len(result.frame_metadata) == len(expected.frame_metadata)


@pytest.mark.parametrize(
    ("resource", "real_channel"),
    [
        ("sample_0.h5-jpk", "height_trace"),
        ("jpk_folder_0", "height_trace"),
        ("spm_folder_0", "Height Sensor"),
        ("asd_sample_0.asd", "TP"),
        ("aris_sample_0.aris", "HeightTrace"),
    ],
)
def test_wrong_channel_error_lists_available_channels(
    resource_path, resource, real_channel
):
    """Every reader names the channels a file has when asked for one it lacks."""
    from playnano.io.loader import load_afm_stack

    with pytest.raises(ValueError) as excinfo:
        load_afm_stack(resource_path / resource, "not_a_channel")
    message = str(excinfo.value)
    assert "not_a_channel" in message
    assert real_channel in message


def test_process_load_error_keeps_the_reason(resource_path):
    """process_stack's LoadError says why loading failed (#50)."""
    from playnano.errors import LoadError
    from playnano.processing.core import process_stack

    with pytest.raises(LoadError, match="Available channels: .*height_trace"):
        process_stack(resource_path / "sample_0.h5-jpk", "not_a_channel", [])


# --- Frame order in folder formats (#142) ---


def _copy_frames(src_folder, dest, names):
    """Copy the first len(names) frame files of src_folder to dest under new names."""
    import shutil

    dest.mkdir()
    sources = sorted(p for p in src_folder.iterdir() if p.is_file())
    for src, name in zip(sources, names, strict=False):
        shutil.copy(src, dest / name)
    return dest


def _frame_numbers(stack, reference):
    """Return, for each frame of stack, its 1-based position in reference."""
    return [
        next(k for k in range(len(reference)) if np.array_equal(f, reference[k])) + 1
        for f in stack.data
    ]


def test_natural_sort_key_orders_numbers_as_numbers():
    """frame_2 sorts before frame_10, and the extension's case is ignored."""
    from playnano.io.formats._frame_order import natural_sort_key

    names = ["frame_10.spm", "frame_2.SPM", "frame_1.spm"]
    ordered = sorted((Path(n) for n in names), key=natural_sort_key)
    assert [p.name for p in ordered] == ["frame_1.spm", "frame_2.SPM", "frame_10.spm"]


@pytest.mark.parametrize(
    ("times", "expected_order", "expected_rule"),
    [
        ([3.0, 1.0, 2.0], [1, 2, 0], "acquisition_time"),
        ([1.0, None, 2.0], [0, 1, 2], "file_name"),  # one file has no time
        ([1.0, 1.0, 2.0], [0, 1, 2], "file_name"),  # two times are equal
    ],
)
def test_order_frame_files_uses_time_only_when_complete_and_distinct(
    times, expected_order, expected_rule
):
    """Times are used only if every file has one and no two are equal."""
    from playnano.io.formats._frame_order import order_frame_files

    files = [Path(f"f{i}.spm") for i in range(3)]
    order, rule = order_frame_files(files, times, "test")
    assert order == expected_order
    assert rule == expected_rule


def test_spm_folder_unpadded_names_load_in_order(resource_path, tmp_path):
    """frame_1, frame_2, frame_10 load in that order, not 1, 10, 2."""
    reference = load_spm_folder(resource_path / "spm_folder_0", "Height").data
    folder = _copy_frames(
        resource_path / "spm_folder_0",
        tmp_path / "unpadded",
        ["frame_1.spm", "frame_2.spm", "frame_10.spm"],
    )
    stack = load_spm_folder(folder, "Height")
    assert _frame_numbers(stack, reference) == [1, 2, 3]


def test_spm_folder_ordered_by_time_when_names_disagree(
    resource_path, tmp_path, caplog
):
    """Recorded times win over names, with a warning naming the files."""
    reference = load_spm_folder(resource_path / "spm_folder_0", "Height").data
    folder = _copy_frames(
        resource_path / "spm_folder_0",
        tmp_path / "reversed",
        ["c.spm", "b.spm", "a.spm"],
    )
    with caplog.at_level("WARNING", logger="playnano.io.formats._frame_order"):
        stack = load_spm_folder(folder, "Height")
    assert _frame_numbers(stack, reference) == [1, 2, 3]
    assert "not in acquisition order (Date)" in caplog.text
    assert "'c.spm' by time but 'a.spm' by name" in caplog.text
    assert stack.acquisition["frame_order"] == "acquisition_time"
    assert stack.acquisition["frame_order_source"] == "Date"


def test_jpk_folder_ordered_by_start_date(resource_path, tmp_path, caplog):
    """JPK frames follow StartDate: times increase, and a misnamed file is found."""
    stack = load_jpk_folder(resource_path / "jpk_folder_0", "height_trace")
    times = stack.get_frame_times()
    assert times == sorted(times) and times[0] == 0.0
    assert stack.acquisition["frame_order"] == "acquisition_time"
    assert stack.acquisition["frame_order_source"] == "StartDate"

    # A name that sorts first although the frame was recorded second.
    folder = _copy_frames(
        resource_path / "jpk_folder_0",
        tmp_path / "misnamed",
        ["a_first_0.jpk", "a_first 1.jpk", "a_first_2.jpk"],
    )
    with caplog.at_level("WARNING", logger="playnano.io.formats._frame_order"):
        renamed = load_jpk_folder(folder, "height_trace")
    np.testing.assert_array_equal(renamed.data, stack.data)
    assert "not in acquisition order (StartDate)" in caplog.text


def test_jpk_folder_finds_upper_case_extension(resource_path, tmp_path):
    """Files ending in .JPK are found on case-sensitive file systems."""
    folder = _copy_frames(
        resource_path / "jpk_folder_0",
        tmp_path / "upper",
        ["f_0.JPK", "f_1.JPK", "f_2.JPK"],
    )
    stack = load_jpk_folder(folder, "height_trace")
    assert stack.data.shape[0] == 3


def test_spm_folder_times_from_date_without_relative_frame_time(resource_path):
    """Without Relative frame time, distinct Dates give the frame times (#142)."""
    from playnano.io.formats.read_spm_folder import _read_spm_header_fields

    folder = resource_path / "spm_folder_0"
    stack = load_spm_folder(folder, "Height")
    starts = sorted(_read_spm_header_fields(f)[1] for f in folder.iterdir())
    expected = [(s - starts[0]).total_seconds() for s in starts]
    assert stack.get_frame_times() == expected
    assert stack.acquisition["frame_order_source"] == "Date"
    # frame_duration_s is still the scan time, lines / Scan Rate.
    durations = {md["frame_duration_s"] for md in stack.frame_metadata}
    assert len(durations) == 1
