"""Tests for the functions within io module."""

import json
import re
import tempfile
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import h5py
import jsonschema
import numpy as np
import pytest
import tifffile
from matplotlib import colormaps as cm
from ome_types import from_tiff
from PIL import Image, ImageSequence
from tifffile import TiffWriter

from playnano.afm_stack import AFMImageStack
from playnano.analysis.pipeline import AnalysisPipeline
from playnano.analysis.utils.common import (
    export_to_hdf5,
    make_json_safe,
    sanitize_analysis_for_logging,
)
from playnano.io.data_loaders import (
    load_h5_bundle,
    load_npz_bundle,
    load_ome_tiff_stack,
)
from playnano.io.export_data import (
    check_path_is_path,
    export_bundles,
    save_h5_bundle,
    save_npz_bundle,
    save_ome_tiff_stack,
)
from playnano.io.formats.read_asd import load_asd_file
from playnano.io.formats.read_h5jpk import load_h5jpk
from playnano.io.formats.read_jpk_folder import load_jpk_folder
from playnano.io.formats.read_spm_folder import load_spm_folder
from playnano.io.gif_export import create_gif_with_scale_and_timestamp, export_gif
from playnano.io.image_sequence_export import (
    create_image_sequence,
    export_image_sequence,
)
from playnano.io.loader import (
    get_loader_for_file,
    get_loader_for_folder,
    load_afm_stack,
)
from playnano.io.render_utils import (
    DEFAULT_FONT_SCALE,
    MIN_FRAME_HEIGHT,
    render_frame,
    resolve_stack_data,
)
from playnano.io.video_export import create_video_with_scale_and_timestamp, export_video
from playnano.processing.pipeline import ProcessingPipeline
from playnano.utils.io_utils import normalize_to_uint8


@pytest.fixture
def no_provenance_file(monkeypatch):
    """Stop exporters writing provenance files, for tests that mock the writing."""
    for module in ("gif_export", "video_export", "image_sequence_export"):
        monkeypatch.setattr(
            f"playnano.io.{module}.write_provenance_sidecar_safely",
            lambda *args, **kwargs: None,
        )


class DummyAFM:
    """A dummy AFMImageStack for testing purposes."""

    def __init__(self):
        """Initialize a dummy AFMImageStack for testing."""
        self.data = np.zeros((5, 10, 10))
        self.pixel_size_nm = 1.0
        self.frame_metadata = [{"timestamp": i} for i in range(5)]
        self.channel = "Height"
        self.file_path = Path("dummy.jpk")
        self.processed = {"raw": self.data}

    def apply(self):
        """Simulate processing with a dummy apply method."""
        return self.data + 1  # simulate filtered result

    @property
    def image_shape(self):
        """Return the shape of the image data."""
        return self.data.shape[1:]

    # Only needed if _export_* methods rely on specific attributes/methods
    def __getitem__(self, key):
        """Allow dict-like access to data."""
        return self.data  # fallback for dict-like access if used in your code


def test_get_loader_for_file_with_no_extension_raises(tmp_path):
    """Test that get_loader_for_file raises ValueError for files with no extension."""
    no_ext_file = tmp_path / "afm_stackfile"
    no_ext_file.write_text("dummy content")

    file_loaders = {".asd": lambda x: x, ".h5-jpk": lambda x: x}
    folder_loaders = {".jpk": lambda x: x, ".spm": lambda x: x}

    expected_pattern = re.escape(f"{no_ext_file} has no extension")
    with pytest.raises(ValueError, match=expected_pattern):
        get_loader_for_file(no_ext_file, file_loaders, folder_loaders)


def create_dummy_afm():
    """Create a dummy AFMImageStack for testing purposes."""
    return DummyAFM()


@pytest.mark.parametrize(
    "filename, expected_ext",
    [
        ("example.JPK", ".jpk"),
        ("file1.JpK", ".jpk"),
        ("file.spm", ".spm"),
    ],
)
def test_get_loader_for_folder_detects_extensions(tmp_path, filename, expected_ext):
    """Test that get_loader_for_folder detects file extension and returns loader."""
    (tmp_path / filename).touch()
    (tmp_path / "subfolder").mkdir()

    folder_loaders = {
        ".jpk": load_jpk_folder,
        ".spm": load_spm_folder,
    }

    ext, loader = get_loader_for_folder(tmp_path, folder_loaders)
    assert ext.lower() == expected_ext
    assert callable(loader)


def test_numeric_extension_treated_as_spm(tmp_path):
    """Test that numeric extensions like .001 are treated as .spm."""
    test_file = tmp_path / "image.001"
    test_file.write_text("dummy")

    # Dummy loader
    called = {}

    def fake_loader(folder_path, channel="Height"):
        called["called"] = True
        return "fake stack"

    folder_loaders = {".spm": fake_loader}

    ext, loader = get_loader_for_folder(tmp_path, folder_loaders)
    assert ext == ".spm"
    assert loader is fake_loader


def test_load_spm_folder_handles_numeric_extensions(tmp_path, monkeypatch):
    """Test that load_spm_folder can handle numeric extensions like .001."""
    # Create dummy .001 file
    test_file = tmp_path / "frame.001"
    test_file.write_bytes(b"\\Scan Rate: 2.0\n")  # minimal valid header

    # Patch spm.load_spm to return dummy data
    import numpy as np

    dummy_img = np.ones((5, 5), dtype=np.float32)
    dummy_pixel_size = 1.0

    from playnano.io.formats import read_spm_folder

    # monkeypatch, so AFMReader's real load_spm is restored for later tests
    monkeypatch.setattr(
        read_spm_folder.spm,
        "load_spm",
        lambda f, channel: (dummy_img, dummy_pixel_size),
    )

    # Load
    stack = load_spm_folder(tmp_path, channel="Height")

    assert stack.data.shape == (1, 5, 5)
    assert stack.pixel_size_nm == 1.0
    assert stack.frame_metadata[0]["timestamp"] == 0.0


def test_load_afm_stack_raises_on_unsupported_folder(tmp_path):
    """Test load_afm_stack raises error when folder contains only unsupported files."""
    (tmp_path / "data.txt").touch()

    with pytest.raises(
        FileNotFoundError, match="No supported AFM files found in the folder."
    ):
        load_afm_stack(tmp_path)


def test_get_loader_for_folder_raises_file_not_found():
    """Test get_loader_for_folder raises FileNotFoundError with no files present."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        tmpdir = Path(tmpdirname)

        folder_loaders = {
            ".jpk": load_jpk_folder,
            ".spm": load_spm_folder,
        }

        with pytest.raises(FileNotFoundError):
            get_loader_for_folder(tmpdir, folder_loaders)


def test_get_loader_for_folder_returns_callable():
    """Test that a callable is returned when a supported file extension is detected."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        tmpdir = Path(tmpdirname)
        (tmpdir / "example.JPK").touch()

        folder_loaders = {
            ".jpk": load_jpk_folder,
            ".spm": load_spm_folder,
        }

        ext, loader = get_loader_for_folder(tmpdir, folder_loaders)
        assert ext.lower() == ".jpk"
        assert callable(loader)


def test_get_loader_for_folder_ignores_directories():
    """Test that get_loader_for_folder ignores subdirectories when finding loaders."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        tmpdir = Path(tmpdirname)
        (tmpdir / "file.spm").touch()
        (tmpdir / "subfolder").mkdir()

        folder_loaders = {
            ".jpk": load_jpk_folder,
            ".spm": load_spm_folder,
        }

        ext, loader = get_loader_for_folder(tmpdir, folder_loaders)
        assert ext == ".spm"
        assert callable(loader)


def test_get_loader_for_folder_case_insensitive():
    """Test get_loader_for_folder detects file extensions in a case-insensitive way."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        tmpdir = Path(tmpdirname)
        (tmpdir / "file1.JpK").touch()
        (tmpdir / "file2.AsD").touch()

        folder_loaders = {
            ".jpk": load_jpk_folder,
            ".spm": load_spm_folder,
        }

        ext, loader = get_loader_for_folder(tmpdir, folder_loaders)
        assert ext.lower() == ".jpk"
        assert callable(loader)


@pytest.mark.parametrize(
    "filename, expected_ext",
    [
        ("example.h5-JPK", ".h5-jpk"),
        ("file1.h5-JpK", ".h5-jpk"),
        ("file.asd", ".asd"),
    ],
)
def test_get_loader_for_file_detects_extensions(tmp_path, filename, expected_ext):
    """Test that get_loader_for_file detects file extension and returns loader."""
    (tmp_path / filename).touch()
    file_path = tmp_path / filename

    file_loaders = {
        ".h5-jpk": load_h5jpk,
        ".asd": load_asd_file,
    }
    folder_loaders = {
        ".jpk": load_jpk_folder,
        ".spm": load_spm_folder,
    }
    ext, loader = get_loader_for_file(file_path, file_loaders, folder_loaders)
    assert callable(loader)
    assert ext.lower() == expected_ext


def test_get_loader_for_file_known_extension():
    """Test get_loader_for_file returns correct loader for supported file extension."""
    fake_path = Path("/fake/path/sample.h5-jpk")

    file_loaders = {
        ".h5-jpk": load_h5jpk,
        ".asd": load_asd_file,
    }
    folder_loaders = {
        ".jpk": load_jpk_folder,
        ".spm": load_spm_folder,
    }

    ext, loader = get_loader_for_file(fake_path, file_loaders, folder_loaders)
    assert callable(loader)
    assert loader == load_h5jpk
    assert ext == ".h5-jpk"


def test_get_loader_for_file_folder_extension_raises():
    """Test get_loader_for_file raises ValueError when given folder-like extensions."""
    fake_path = Path("/fake/path/sample.jpk")

    file_loaders = {
        ".h5-jpk": load_h5jpk,
    }
    folder_loaders = {
        ".jpk": load_jpk_folder,
    }

    with pytest.raises(ValueError, match="typically a single-frame export"):
        get_loader_for_file(fake_path, file_loaders, folder_loaders)


def test_get_loader_for_file_unknown_extension_raises():
    """Test get_loader_for_file raises ValueError for unsupported file extensions."""
    fake_path = Path("/fake/path/sample.unknown")

    file_loaders = {
        ".h5-jpk": load_h5jpk,
    }
    folder_loaders = {
        ".jpk": load_jpk_folder,
    }

    with pytest.raises(ValueError, match="Unsupported file type"):
        get_loader_for_file(fake_path, file_loaders, folder_loaders)


def test_load_afm_stack_folder_calls_correct_loader(tmp_path):
    """Test load_afm_stack calls folder loader and returns valid AFMImageStack."""
    dummy_file = tmp_path / "frame1.jpk"
    dummy_file.touch()

    dummy_afm_stack = np.zeros((1, 10, 10))
    mock_stack = AFMImageStack(
        data=dummy_afm_stack,
        pixel_size_nm=1.0,
        channel="height_trace",
        file_path=str(tmp_path),
        frame_metadata=[{}],
    )

    with patch(
        "playnano.io.loader.load_jpk_folder", return_value=mock_stack
    ) as mock_loader:
        mock_loader.__name__ = "load_jpk_folder"
        result = load_afm_stack(tmp_path)

        mock_loader.assert_called_once_with(tmp_path, channel="height_trace")
        assert isinstance(result, AFMImageStack)
        assert result.data.shape == (1, 10, 10)


def test_normalize_to_uint8_handles_nan_and_constant_range():
    """
    Test normalize_to_uint8 handles NaNs, infinities, and constant images correctly.

    This checks that:
    - NaNs and infinite values are replaced with 0.
    - Constant images return zero-valued arrays of dtype uint8.
    - Values are scaled correctly between 0 and 255.
    """
    # NaN and constant image
    image_nan = np.full((5, 5), np.nan)
    image_inf = np.full((5, 5), np.inf)
    image_const = np.ones((5, 5)) * 42
    image_varied = np.array([[0.0, 1.0], [2.0, 3.0]])

    assert np.all(normalize_to_uint8(image_nan) == 0)
    assert np.all(normalize_to_uint8(image_inf) == 0)
    assert np.all(normalize_to_uint8(image_const) == 0)
    result = normalize_to_uint8(image_varied)
    assert result.dtype == np.uint8
    assert result.min() == 0
    assert result.max() == 255


def test_create_gif_with_scale_and_timestamp_outputs_gif(tmp_path):
    """
    Test create_gif_with_scale_and_timestamp creates a valid animated GIF file.

    This verifies that:
    - A GIF file is created at the given path.
    - The number of frames in the GIF matches the number of input frames.
    - The image content is RGB and has expected size.
    """
    # Create a 3-frame dummy image stack
    stack = np.random.rand(3, 10, 10)
    timestamps = [0.0, 1.0, 2.0]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_path = tmp_path / "test_output.gif"

    create_gif_with_scale_and_timestamp(
        image_stack=stack,
        pixel_sizes_nm=pixel_sizes_nm,
        timestamps=timestamps,
        scale_bar_length_nm=5,
        output_path=output_path,
        fps=6,
        cmap_name="afmhot",
    )

    assert output_path.exists()

    # Check frame count and image size
    with Image.open(output_path) as img:
        frames = [frame.copy() for frame in ImageSequence.Iterator(img)]
        assert len(frames) == 3
        assert all(f.size == (512, 512) for f in frames)  # default size from code
        assert all(f.mode in ("P", "RGB", "RGBA") for f in frames)  # Flexible for GIFs


@pytest.mark.parametrize("fmt", ["mp4", "avi", "mov", "mkv"])
def test_create_video_with_scale_and_timestamp_outputs_video(tmp_path, fmt):
    """
    Test create_video_with_scale_and_timestamp creates a valid video file.

    This verifies that:
    - A video file is created at the given path.
    - The number of frames in the video matches the number of input frames.
    - The frame dimensions match the expected output size (min 512px height).
    """
    stack = np.random.rand(3, 10, 10)
    timestamps = [0.0, 1.0, 2.0]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_path = tmp_path / f"test_output.{fmt}"

    create_video_with_scale_and_timestamp(
        image_stack=stack,
        pixel_sizes_nm=pixel_sizes_nm,
        timestamps=timestamps,
        scale_bar_length_nm=5,
        output_path=output_path,
        fps=10.0,
        cmap_name="playnano_gold",
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(output_path))
    assert cap.isOpened(), f"cv2 could not open the output video: {output_path}"

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    assert frame_count == 3
    assert height == 512  # 10px input upscaled to minimum 512
    assert width == 512


@pytest.mark.parametrize("fmt", ["png", "jpg"])
def test_create_image_sequence_outputs_frames(tmp_path, fmt):
    """
    Test create_image_sequence creates valid individual image files.

    This verifies that:
    - The correct number of files is created.
    - Each file has the expected format and non-zero size.
    - Each frame has the expected output dimensions (min 512px height).
    """
    stack = np.random.rand(3, 10, 10)
    timestamps = [0.0, 1.0, 2.0]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_folder = tmp_path / "frames"

    create_image_sequence(
        image_stack=stack,
        pixel_sizes_nm=pixel_sizes_nm,
        timestamps=timestamps,
        scale_bar_length_nm=5,
        output_folder=output_folder,
        fmt=fmt,
        cmap_name="playnano_gold",
    )

    ext = "jpg" if fmt == "jpg" else "png"
    files = sorted(output_folder.glob(f"*.{ext}"))

    assert len(files) == 3
    assert all(f.stat().st_size > 0 for f in files)

    for f in files:
        with Image.open(f) as img:
            assert img.size == (512, 512)  # 10px input upscaled to minimum 512
            assert img.mode == "RGB"


def test_create_gif_with_flat_data(tmp_path):
    """Test that GIF creation handles flat data without crashing."""
    image_stack = np.zeros((3, 4, 4))  # flat stack
    timestamps = [0, 1, 2]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_path = tmp_path / "test.gif"

    with patch("PIL.Image.Image.save") as mock_save:
        create_gif_with_scale_and_timestamp(
            image_stack=image_stack,
            pixel_sizes_nm=pixel_sizes_nm,
            timestamps=timestamps,
            output_path=str(output_path),
            zmin=None,
            zmax=None,
        )

        # Verify save was called, but file wasn't actually written
        mock_save.assert_called_once()


def test_create_video_with_flat_data(tmp_path):
    """Test that video creation handles flat data without crashing."""
    image_stack = np.zeros((3, 4, 4))
    timestamps = [0, 1, 2]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_path = tmp_path / "test.mp4"

    create_video_with_scale_and_timestamp(
        image_stack=image_stack,
        pixel_sizes_nm=pixel_sizes_nm,
        timestamps=timestamps,
        output_path=output_path,
        zmin=None,
        zmax=None,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_create_image_sequence_with_flat_data(tmp_path):
    """Test that image sequence creation handles flat data without crashing."""
    image_stack = np.zeros((3, 4, 4))
    timestamps = [0, 1, 2]
    pixel_sizes_nm = [1.0, 1.0, 1.0]
    output_folder = tmp_path / "frames"

    create_image_sequence(
        image_stack=image_stack,
        pixel_sizes_nm=pixel_sizes_nm,
        timestamps=timestamps,
        output_folder=output_folder,
        zmin=None,
        zmax=None,
    )

    files = list(output_folder.glob("*.png"))
    assert len(files) == 3
    assert all(f.stat().st_size > 0 for f in files)


@pytest.mark.parametrize(
    "zmin,zmax",
    [
        (0.0, 1.0),  # normal case
        ("auto", "auto"),  # auto percentiles
        (1.0, 1.0),  # flat image: triggers black frame
        (None, None),  # fallback path (normalize_to_uint8)
    ],
)
def test_create_gif_with_various_zscales(zmin, zmax):
    """Test GIF creation with various zmin/zmax values."""
    # Setup: tiny stack of 2x2 images
    stack = np.stack(
        [
            np.array([[0.0, 0.5], [0.5, 1.0]]),
            np.array([[0.2, 0.2], [0.2, 0.2]]),  # flat if zmin == zmax == 0.2
        ]
    )

    timestamps = [0.0, 1.0]
    pixel_sizes_nm = [1.0, 1.0]

    with TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "test.gif"

        create_gif_with_scale_and_timestamp(
            image_stack=stack,
            pixel_sizes_nm=pixel_sizes_nm,
            timestamps=timestamps,
            scale_bar_length_nm=50,
            output_path=str(out_path),
            fps=3,
            cmap_name="viridis",
            zmin=zmin,
            zmax=zmax,
        )

        assert out_path.exists()
        assert out_path.stat().st_size > 0


@pytest.mark.parametrize(
    "zmin,zmax",
    [
        (0.0, 2.0),  # normal case
        ("auto", "auto"),  # auto percentiles
        (1.0, 1.0),  # flat image: triggers black frame
        (None, None),  # fallback path (normalize_to_uint8)
    ],
)
def test_create_video_with_various_zscales(zmin, zmax):
    """Test video creation with various zmin/zmax values."""
    # Setup: tiny stack of 2x2 images
    stack = np.stack(
        [
            np.array([[0.0, 0.5], [0.5, 1.0]]),
            np.array([[0.2, 0.2], [0.2, 0.2]]),  # flat if zmin == zmax == 0.2
        ]
    )

    timestamps = [0.0, 1.0]
    pixel_sizes_nm = [1.0, 1.0]

    with TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "test.mp4"

        create_video_with_scale_and_timestamp(
            image_stack=stack,
            pixel_sizes_nm=pixel_sizes_nm,
            timestamps=timestamps,
            scale_bar_length_nm=50,
            output_path=str(out_path),
            fps=10.0,
            cmap_name="afm_brown",
            zmin=zmin,
            zmax=zmax,
        )

        assert out_path.exists()
        assert out_path.stat().st_size > 0


@pytest.mark.parametrize(
    "zmin,zmax",
    [
        (0.0, 2.0),  # normal case
        ("auto", "auto"),  # auto percentiles
        (1.0, 1.0),  # flat image: triggers black frame
        (None, None),  # fallback path (normalize_to_uint8)
    ],
)
def test_create_sequence_with_various_zscales(zmin, zmax):
    """Test image sequence creation with various zmin/zmax values."""
    # Setup: tiny stack of 2x2 images
    stack = np.stack(
        [
            np.array([[0.0, 0.5], [0.5, 1.0]]),
            np.array([[0.2, 0.2], [0.2, 0.2]]),  # flat if zmin == zmax == 0.2
        ]
    )

    timestamps = [0.0, 1.0]
    pixel_sizes_nm = [1.0, 1.0]

    with TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "output_frames"

        create_image_sequence(
            image_stack=stack,
            pixel_sizes_nm=pixel_sizes_nm,
            timestamps=timestamps,
            scale_bar_length_nm=50,
            output_folder=str(out_path),
            fmt="png",
            cmap_name="classic_afm",
            zmin=zmin,
            zmax=zmax,
        )

        assert out_path.exists()
        files = list(out_path.glob("*.png"))
        assert len(files) == 2  # one per frame
        assert all(f.stat().st_size > 0 for f in files)


class DummyStack:
    """Class to create a dummy stack for testing."""

    def __init__(self, data, processed, metadata, pixel_size, path="dummy.jpk"):
        """Initialise the dummy stack."""
        self.data = data
        self.processed = processed
        self.frame_metadata = metadata
        self.pixel_size_nm = pixel_size
        self.file_path = path
        self.state_backups = {"frame_metadata_before_edit": []}


@pytest.mark.parametrize(
    "raw_flag,processed_keys,expected_suffix",
    [
        (False, {"raw": np.ones((2, 2, 2)), "other": np.ones((2, 2, 2))}, "_filtered"),
        (True, {"raw": np.ones((2, 2, 2))}, ""),  # use raw
        (True, {}, ""),  # fallback to stack.data
    ],
)
def test_export_gif_modes(raw_flag, processed_keys, expected_suffix):
    """Test that export_gif creates the expected path."""
    dummy_data = np.random.rand(2, 2, 2)
    dummy_meta = [{"timestamp": 0.0}, {"timestamp": 1.0}]
    dummy_stack = DummyStack(dummy_data, processed_keys, dummy_meta, pixel_size=1.0)

    with TemporaryDirectory() as tmp:
        export_gif(
            afm_stack=dummy_stack,
            make_gif=True,
            output_folder=tmp,
            output_name="test_gif",
            scale_bar_nm=50,
            raw=raw_flag,
            zmin=None,
            zmax=None,
        )
        expected_path = Path(tmp) / f"test_gif{expected_suffix}.gif"
        assert expected_path.exists()
        assert expected_path.stat().st_size > 0


@pytest.mark.parametrize(
    "bad_timestamps",
    [
        [{}, 1.0],  # TypeError when float({}) is attempted
        ["bad", 1.0],  # ValueError when float("bad")
    ],
)
def test_fallback_to_index_on_bad_timestamp(bad_timestamps, tmp_path):
    """Test that gif timestamps fallback to frame index."""
    image_stack = np.ones((2, 2, 2), dtype=float)
    expected_len = image_stack.shape[0]

    ts = list(bad_timestamps)
    if len(ts) > expected_len:
        ts = ts[:expected_len]
    elif len(ts) < expected_len:
        ts += [0.0] * (expected_len - len(ts))

    output_path = tmp_path / "test.gif"

    with patch("playnano.io.render_utils.draw_scale_and_timestamp") as mock_draw:
        mock_draw.side_effect = lambda img, timestamp, **kwargs: img

        create_gif_with_scale_and_timestamp(
            image_stack=image_stack,
            pixel_sizes_nm=[1.0, 1.0],
            timestamps=ts,
            output_path=output_path,
            scale_bar_length_nm=50,
        )

        timestamps_used = [
            call.kwargs["timestamp"] for call in mock_draw.call_args_list
        ]
        assert timestamps_used == [0, 1]


@pytest.mark.parametrize(
    "bad_timestamps",
    [
        [{}, 1.0],
        ["bad", 1.0],
    ],
)
def test_video_fallback_to_index_on_bad_timestamp(bad_timestamps, tmp_path):
    """Test that video timestamps fallback to frame index on bad input."""
    image_stack = np.ones((2, 4, 4), dtype=float)
    ts = list(bad_timestamps)

    with patch("playnano.io.render_utils.draw_scale_and_timestamp") as mock_draw:
        mock_draw.side_effect = lambda img, timestamp, **kwargs: img
        create_video_with_scale_and_timestamp(
            image_stack=image_stack,
            pixel_sizes_nm=[1.0, 1.0],
            timestamps=ts,
            output_path=tmp_path / "test.mp4",
            scale_bar_length_nm=50,
        )
        timestamps_used = [
            call.kwargs["timestamp"] for call in mock_draw.call_args_list
        ]
        assert timestamps_used == [0, 1]


@pytest.mark.parametrize(
    "bad_timestamps",
    [
        [{}, 1.0],
        ["bad", 1.0],
    ],
)
def test_image_sequence_fallback_to_index_on_bad_timestamp(bad_timestamps, tmp_path):
    """Test that image sequence timestamps fallback to frame index on bad input."""
    image_stack = np.ones((2, 4, 4), dtype=float)
    ts = list(bad_timestamps)

    with patch("playnano.io.render_utils.draw_scale_and_timestamp") as mock_draw:
        mock_draw.side_effect = lambda img, timestamp, **kwargs: img
        create_image_sequence(
            image_stack=image_stack,
            pixel_sizes_nm=[1.0, 1.0],
            timestamps=ts,
            output_folder=tmp_path / "frames",
            scale_bar_length_nm=50,
        )
        timestamps_used = [
            call.kwargs["timestamp"] for call in mock_draw.call_args_list
        ]
        assert timestamps_used == [0, 1]


def test_export_video_returns_early_when_make_video_false(tmp_path):
    """export_video should return immediately without writing anything."""
    with patch(
        "playnano.io.video_export.create_video_with_scale_and_timestamp"
    ) as mock_create:
        export_video(
            afm_stack=make_stack(),
            make_video=False,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=100,
        )
        mock_create.assert_not_called()


def test_export_video_raises_on_invalid_format(tmp_path):
    """export_video should raise ValueError for unsupported format strings."""
    with pytest.raises(ValueError, match="Unsupported video format"):
        export_video(
            afm_stack=make_stack(),
            make_video=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=100,
            fmt="wmv",
        )


def test_export_image_sequence_returns_early_when_make_sequence_false(tmp_path):
    """export_image_sequence should return immediately without writing anything."""
    with patch(
        "playnano.io.image_sequence_export.create_image_sequence"
    ) as mock_create:
        export_image_sequence(
            afm_stack=make_stack(),
            make_sequence=False,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=100,
        )
        mock_create.assert_not_called()


def test_export_image_sequence_raises_on_invalid_format(tmp_path):
    """export_image_sequence should raise ValueError for unsupported format strings."""
    with pytest.raises(ValueError, match="Unsupported image format"):
        export_image_sequence(
            afm_stack=make_stack(),
            make_sequence=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=100,
            fmt="bmp",
        )


def test_video_export_uses_raw_data_when_raw_true(tmp_path, no_provenance_file):
    """export_video should pass processed['raw'] to create_* when raw=True."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.video_export.create_video_with_scale_and_timestamp"
    ) as mock_create:
        export_video(
            afm_stack=stack,
            make_video=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=True,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.processed["raw"])


def test_gif_export_uses_raw_data_when_raw_true(tmp_path, no_provenance_file):
    """export_gif should pass processed['raw'] to create_* when raw=True."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.gif_export.create_gif_with_scale_and_timestamp"
    ) as mock_create:
        export_gif(
            afm_stack=stack,
            make_gif=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=True,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.processed["raw"])


def test_gif_export_uses_stack_data_when_raw_false(tmp_path, no_provenance_file):
    """export_gif should pass stack.data to create_* when raw=False."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.gif_export.create_gif_with_scale_and_timestamp"
    ) as mock_create:
        export_gif(
            afm_stack=stack,
            make_gif=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=False,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.data)


def test_image_sequence_export_uses_raw_data_when_raw_true(
    tmp_path, no_provenance_file
):
    """export_image_sequence should pass processed['raw'] to create_* when raw=True."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.image_sequence_export.create_image_sequence"
    ) as mock_create:
        export_image_sequence(
            afm_stack=stack,
            make_sequence=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=True,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.processed["raw"])


def test_image_sequence_export_uses_stack_data_when_raw_false(
    tmp_path, no_provenance_file
):
    """export_image_sequence should pass stack.data to create_* when raw=False."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.image_sequence_export.create_image_sequence"
    ) as mock_create:
        export_image_sequence(
            afm_stack=stack,
            make_sequence=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=False,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.data)


def test_video_export_uses_stack_data_when_raw_false(tmp_path, no_provenance_file):
    """export_video should pass stack.data to create_* when raw=False."""
    stack = make_stack(has_raw=True)

    with patch(
        "playnano.io.video_export.create_video_with_scale_and_timestamp"
    ) as mock_create:
        export_video(
            afm_stack=stack,
            make_video=True,
            output_folder=str(tmp_path),
            output_name="test",
            scale_bar_nm=50,
            raw=False,
        )
        args, kwargs = mock_create.call_args
        assert np.array_equal(args[0], stack.data)


def test_fallback_to_index_if_no_timestamps(tmp_path):
    """Test that gif_export falls back to frame index if there are no timestamps."""
    image_stack = np.ones((2, 2, 2), dtype=float)
    bad_timestamps = "invalid type"
    pixel_sizes_nm = [1.0, 1.0]

    output_path = tmp_path / "test.gif"

    with patch("playnano.io.render_utils.draw_scale_and_timestamp") as mock_draw:
        mock_draw.side_effect = lambda img, timestamp, **kwargs: img

        create_gif_with_scale_and_timestamp(
            image_stack=image_stack,
            pixel_sizes_nm=pixel_sizes_nm,
            timestamps=bad_timestamps,
            output_path=output_path,
            scale_bar_length_nm=50,
        )

        timestamps_used = [
            call.kwargs["timestamp"] for call in mock_draw.call_args_list
        ]
        assert timestamps_used == [0, 1]


def test_using_jpk_resource(resource_path):
    """Test that the jpk_folder_0 can be found."""
    resource_dir = resource_path / "jpk_folder_0"
    jpk_file = resource_dir / "jpk_sample_0.jpk"

    assert jpk_file.exists(), "Test .jpk file is missing!"


def test_using_h5jpk_resource(resource_path):
    """Test that the jpk_folder_0 can be found."""
    resource_dir = resource_path
    jpk_file = resource_dir / "sample_0.h5-jpk"

    assert jpk_file.exists(), "Test .h5-jpk file is missing!"


def test_get_loader_for_file_prioritizes_file_loader():
    """File extension loader should be used even if folder loader exists."""
    fake_path = Path("/path/sample.h5-jpk")

    ext, loader = get_loader_for_file(
        fake_path,
        file_loaders={".h5-jpk": load_h5jpk},
        folder_loaders={".jpk": load_jpk_folder},
    )
    assert loader == load_h5jpk
    assert ext == ".h5-jpk"


def test_load_afm_stack_unsupported_file(tmp_path):
    """Test that unsupported file types raise an error."""
    file = tmp_path / "unsupported_file.xyz"
    file.touch()

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_afm_stack(file)


def test_get_loader_for_folder_picks_first_supported(tmp_path):
    """Should pick the first supported extension found in folder."""
    (tmp_path / "file1.spm").touch()
    (tmp_path / "file2.jpk").touch()

    ext, loader = get_loader_for_folder(
        tmp_path, {".spm": load_spm_folder, ".jpk": load_jpk_folder}
    )
    assert ext.lower() in [".asd", ".jpk"]
    assert callable(loader)


@patch("playnano.io.gif_export.create_gif_with_scale_and_timestamp")
def test_export_gif_calls_create(mock_gif, no_provenance_file):
    """Test calls create_gif_with_scale_and_timestamp with correct parameters."""
    dummy = create_dummy_afm()
    export_gif(dummy, True, Path("."), "basename", scale_bar_nm=100, raw=False)
    assert mock_gif.called


# --- Test rendering ---


CMAP = cm.get_cmap("playnano_gold")  # Custom colormap to test registration


def make_frame(h=10, w=10):
    """Create a dummy frame with random float values."""
    rng = np.random.default_rng(0)
    return rng.random((h, w)).astype(np.float32)


def test_render_frame_returns_uint8_rgb():
    """Test that render_frame returns a uint8 RGB image."""
    result = render_frame(
        frame=make_frame(),
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=True,
        draw_scale=True,
    )
    assert result.dtype == np.uint8
    assert result.ndim == 3
    assert result.shape[2] == 3


def test_render_frame_upscales_small_input():
    """Frames smaller than MIN_FRAME_HEIGHT should be upscaled."""
    result = render_frame(
        frame=make_frame(10, 10),
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
    )
    assert result.shape[0] >= MIN_FRAME_HEIGHT


def test_render_frame_does_not_downscale_large_input():
    """Frames larger than MIN_FRAME_HEIGHT should not be shrunk."""
    large = make_frame(1024, 1024)
    result = render_frame(
        frame=large,
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
    )
    assert result.shape[0] == 1024


def test_render_frame_global_normalisation():
    """Providing zmin_val/zmax_val should not raise and return valid output."""
    result = render_frame(
        frame=make_frame(),
        cmap=CMAP,
        timestamp=1.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
        zmin_val=0.0,
        zmax_val=1.0,
    )
    assert result.dtype == np.uint8


def test_render_frame_flat_frame_is_black():
    """When zmin_val == zmax_val the frame should normalise to black (zeros)."""
    flat = np.ones((10, 10), dtype=np.float32) * 5.0
    result = render_frame(
        frame=flat,
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
        zmin_val=5.0,
        zmax_val=5.0,
    )
    # Colormap applied to zeros → first colormap colour, which for afmhot is black
    assert result.dtype == np.uint8


def test_render_frame_handles_nan_inf():
    """Test that NaN and inf values in the frame should not raise."""
    frame = make_frame()
    frame[0, 0] = np.nan
    frame[1, 1] = np.inf
    frame[2, 2] = -np.inf
    result = render_frame(
        frame=frame,
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
        zmin_val=0.0,
        zmax_val=1.0,
    )
    assert result.dtype == np.uint8
    assert not np.any(np.isnan(result.astype(float)))


def test_render_frame_annotations_disabled():
    """draw_ts=False, draw_scale=False should still return a valid frame."""
    result = render_frame(
        frame=make_frame(),
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=5,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=False,
    )
    assert result.shape[2] == 3


def get_scale_bar_width_px(result: np.ndarray, color: tuple = (255, 255, 255)) -> int:
    """
    Measure the width of the drawn scale bar.

    Scan the bottom portion of the image for a contiguous horizontal run of the
    annotation colour.

    Returns the length of the longest contiguous horizontal run of `color`
    pixels found in the bottom 20% of the image.
    """
    h, w = result.shape[:2]
    bottom_region = result[int(h * 0.8) :, :, :]

    max_run = 0
    for row in bottom_region:
        # Find pixels matching the annotation color
        matches = np.all(row == np.array(color), axis=1)
        # Count longest contiguous run
        run = 0
        for m in matches:
            if m:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
    return max_run


def expected_bar_width(bar_length_nm, pixel_size_nm, resize_scale) -> int:
    """Mirror the formula in draw_scale_and_timestamp."""
    return int(bar_length_nm / pixel_size_nm * resize_scale)


@pytest.mark.parametrize(
    "frame_h, bar_length_nm, pixel_size_nm",
    [
        (
            10,
            5,
            1.0,
        ),  # frame is 10nm wide, 5nm bar fits — bar_w = int(5 * 51.2) = 256px
        (512, 100, 1.0),  # reference height — resize_scale = 1.0
        (1024, 100, 1.0),  # large frame, no resize — resize_scale = 1.0
        (512, 50, 0.5),  # smaller bar, smaller pixel size
        (512, 200, 2.0),  # larger pixel size
    ],
)
def test_scale_bar_width_is_physically_accurate(frame_h, bar_length_nm, pixel_size_nm):
    """
    Test that the drawn scale bar width in pixels matches the expected physical length.

    The drawn scale bar width must exactly match bar_length_nm / pixel_size_nm
    scaled by the resize factor, regardless of frame size.
    """
    frame = make_frame(frame_h, frame_h)
    target_height = max(MIN_FRAME_HEIGHT, frame_h)
    resize_scale = target_height / frame_h

    result = render_frame(
        frame=frame,
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=pixel_size_nm,
        scale_bar_length_nm=bar_length_nm,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=True,
        zmin_val=0.0,
        zmax_val=1.0,
    )

    measured = get_scale_bar_width_px(result)
    expected = expected_bar_width(bar_length_nm, pixel_size_nm, resize_scale)

    assert measured == expected, (
        f"Scale bar width {measured}px does not match expected {expected}px "
        f"for bar_length_nm={bar_length_nm}, pixel_size_nm={pixel_size_nm}, "
        f"frame_h={frame_h}, resize_scale={resize_scale:.3f}"
    )


def test_scale_bar_width_independent_of_annotation_scale():
    """
    Test scale bar width is consistent across frames with the same physical parameters.

    Changing frame size (which changes annotation_scale) must not affect
    the physical accuracy of the scale bar length.
    Two frames with the same pixel_size_nm and bar_length_nm but different
    resolutions should produce the same bar_w when resize_scale is the same.
    Both are above MIN_FRAME_HEIGHT so resize_scale=1.0 in both cases.
    """
    shared_kwargs = dict(
        cmap=CMAP,
        timestamp=0.0,
        pixel_size_nm=1.0,
        scale_bar_length_nm=100,
        font_scale=DEFAULT_FONT_SCALE,
        draw_ts=False,
        draw_scale=True,
        zmin_val=0.0,
        zmax_val=1.0,
    )

    result_512 = render_frame(frame=make_frame(512, 512), **shared_kwargs)
    result_1024 = render_frame(frame=make_frame(1024, 1024), **shared_kwargs)

    bar_512 = get_scale_bar_width_px(result_512)
    bar_1024 = get_scale_bar_width_px(result_1024)

    assert bar_512 == bar_1024, (
        f"Scale bar width differs between 512px ({bar_512}px) and "
        f"1024px ({bar_1024}px) frames despite identical physical parameters"
    )


def make_stack(has_raw=False, has_filtered=False, has_state_backups=False):
    """Build a minimal fake AFMImageStack using SimpleNamespace."""
    stack = types.SimpleNamespace()
    stack.data = np.zeros((3, 10, 10), dtype=np.float32)
    stack.frame_metadata = [
        {"timestamp": i, "frame_pixel_size_nm": 1.0} for i in range(3)
    ]
    stack.processed = {}
    stack.state_backups = {}
    stack.file_path = "dummy.jpk"
    stack.pixel_size_nm = 1.0
    if has_raw:
        stack.processed["raw"] = np.ones((3, 10, 10), dtype=np.float32)
    if has_filtered:
        stack.processed["gaussian"] = np.ones((3, 10, 10), dtype=np.float32) * 2
    if has_state_backups:
        stack.state_backups["frame_metadata_before_edit"] = [
            {"timestamp": i * 2, "frame_pixel_size_nm": 1.0} for i in range(3)
        ]

    return stack


def test_resolve_stack_data_default_uses_data():
    """Test that resolve_stack_data returns stack.data and metadata by default."""
    stack = make_stack()
    data, meta, is_filtered = resolve_stack_data(stack, raw=False)
    assert data is stack.data
    assert meta is stack.frame_metadata
    assert is_filtered is False


def test_resolve_stack_data_filtered_flag_set_when_processed_exists():
    """is_filtered should be True when non-raw processed data exists."""
    stack = make_stack(has_raw=True, has_filtered=True)
    data, meta, is_filtered = resolve_stack_data(stack, raw=False)
    assert data is stack.data
    assert is_filtered is True


def test_resolve_stack_data_raw_mode_uses_raw_array():
    """Test that resolve_stack_data returns processed['raw'] when raw=True."""
    stack = make_stack(has_raw=True)
    data, meta, is_filtered = resolve_stack_data(stack, raw=True)
    assert data is stack.processed["raw"]
    assert is_filtered is False


def test_resolve_stack_data_raw_mode_uses_state_backup_metadata():
    """Test that resolve_stack_data returns state backup metadata when raw=True."""
    stack = make_stack(has_raw=True, has_state_backups=True)
    data, meta, is_filtered = resolve_stack_data(stack, raw=True)
    assert meta is stack.state_backups["frame_metadata_before_edit"]


def test_resolve_stack_data_raw_mode_falls_back_when_no_raw():
    """raw=True but no processed['raw'] → should fall back to stack.data."""
    stack = make_stack(has_raw=False)
    data, meta, is_filtered = resolve_stack_data(stack, raw=True)
    assert data is stack.data
    assert is_filtered is False


def test_resolve_stack_data_only_raw_in_processed_not_filtered():
    """Test that when the only processed entry is 'raw' is_filtered should be False."""
    stack = make_stack(has_raw=True, has_filtered=False)
    data, meta, is_filtered = resolve_stack_data(stack, raw=False)
    assert is_filtered is False


@pytest.fixture
def dummy_stack():
    """Create a dummy image stack."""
    data = np.random.rand(3, 4, 4).astype(np.float32)
    timestamps = [0.0, 1.0, 2.0]
    metadata = [{"timestamp": t} for t in timestamps]
    for frame in metadata:
        frame["frame_pixel_size_nm"] = 1.0
    px2nm = 1.0
    return data, timestamps, metadata, px2nm


@pytest.fixture
def afm_stack_obj(dummy_stack):
    """Generate a dummy AFMImageStack object."""
    data, timestamps, metadata, px2nm = dummy_stack
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=px2nm,
        frame_metadata=metadata,
        file_path="dummy_path.h5-jpk",
        channel="height_trace",
    )
    # Add raw to test raw handling
    stack.processed["raw"] = data.copy()
    return stack


def test_save_ome_tiff_stack_creates_file(dummy_stack):
    """Test that save_tiff_bundle creates a file."""
    data, timestamps, metadata, px2nm = dummy_stack
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=px2nm,
        file_path="dummy_path.h5-jpk",
        frame_metadata=metadata,
        channel="height_trace",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test.ome.tif"
        save_ome_tiff_stack(out_path, stack, raw=False)
        assert out_path.exists()
        with tifffile.TiffFile(out_path) as tif:
            assert tif.series[0].shape[:1] == (3,)  # 3 frames


def test_save_npz_bundle_creates_file(dummy_stack):
    """Test that save_npz_bundle creates a file."""
    data, timestamps, metadata, px2nm = dummy_stack
    stack = AFMImageStack(
        data=data,
        file_path="dummy_path.h5-jpk",
        pixel_size_nm=px2nm,
        frame_metadata=metadata,
        channel="height_trace",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test"
        save_npz_bundle(out_path, stack, raw=False)
        npz_path = out_path.with_suffix(".npz")
        assert npz_path.exists()
        # Properly close file after reading
        with np.load(npz_path) as contents:
            assert "data" in contents and "pixel_size_nm" in contents
        npz_path.unlink()


def test_save_h5_bundle_creates_file(dummy_stack):
    """Test that save_h5_bundle creates a file."""
    data, timestamps, metadata, px2nm = dummy_stack
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=px2nm,
        file_path="dummy_path.h5-jpk",
        frame_metadata=metadata,
        channel="height_trace",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test"
        save_h5_bundle(out_path, stack, raw=False)
        h5_path = out_path.with_suffix(".h5")
        assert h5_path.exists()
        with h5py.File(h5_path, "r") as f:
            assert "data" in f
            assert f.attrs["channel"] == "height_trace"


def test_export_bundles_all_formats_unfiltered(afm_stack_obj):
    """Test that export bundles exports raw data without _filtered suffix."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        export_bundles(afm_stack_obj, out_dir, "test_stack", ["tif", "npz", "h5"])
        assert (out_dir / "test_stack.ome.tif").exists()
        assert (out_dir / "test_stack.npz").exists()
        assert (out_dir / "test_stack.h5").exists()


def test_export_bundles_all_formats_filtered(afm_stack_obj):
    """Test that export bundles exports filtered data with _filtered suffix."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        # Ensure raw data exists
        afm_stack_obj.processed["raw"] = afm_stack_obj.data.copy()
        # Simulate presence of filtered data
        afm_stack_obj.processed["filtered"] = afm_stack_obj.data.copy()
        export_bundles(
            afm_stack_obj, out_dir, "test_stack", ["tif", "npz", "h5"], raw=False
        )
        assert (out_dir / "test_stack_filtered.ome.tif").exists()
        assert (out_dir / "test_stack_filtered.npz").exists()
        assert (out_dir / "test_stack_filtered.h5").exists()


def test_accepts_path_object():
    """Returns Path unchanged if input is already a Path."""
    p = Path("/some/path")
    assert check_path_is_path(p) == p


def test_converts_string_to_path():
    """Converts string input to a Path object."""
    path_str = "/some/path"
    result = check_path_is_path(path_str)
    assert isinstance(result, Path)
    assert result == Path(path_str)


def test_raises_type_error_on_invalid_type():
    """Raises TypeError for unsupported input types."""
    with pytest.raises(TypeError):
        check_path_is_path(123)


def test_export_bundles_invalid_format_raises(afm_stack_obj):
    """Test that export_bundles raises ValueError if an unknown format is passed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="Unsupported export format"):
            export_bundles(afm_stack_obj, Path(tmpdir), "bad_format", ["abc"])


def test_export_bundles_refuses_to_overwrite_input(afm_stack_obj, tmp_path):
    """Exporting into the input's folder under its name leaves the input intact."""
    input_file = tmp_path / "in.h5"
    input_file.write_bytes(b"original bundle")
    afm_stack_obj.file_path = input_file

    with pytest.raises(ValueError, match="Refusing to overwrite the input file"):
        export_bundles(afm_stack_obj, tmp_path, "in", ["npz", "h5"], raw=True)

    assert input_file.read_bytes() == b"original bundle"
    # Nothing is written when any requested output would replace the input.
    assert not (tmp_path / "in.npz").exists()


def test_export_bundles_raw_flag(afm_stack_obj):
    """Test that data is saved without _filtered tag when raw flag is true."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        export_bundles(afm_stack_obj, out_dir, "stack_raw", ["tif"], raw=True)
        assert (out_dir / "stack_raw.ome.tif").exists()


@pytest.fixture
def sample_record():
    """Create a sample record for testing."""
    return {
        "metadata": {
            "experiment": "test",
            "version": 1.0,
        },
        "results": {
            "values": [
                {"id": 1, "area": 100.0, "label": "A"},
                {"id": 2, "area": 200.0, "label": "B"},
            ]
        },
    }


def test_missing_provenance_json(tmp_path):
    """Test ValueError when 'provenance_json' is missing."""
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json=json.dumps([{}]),
    )
    with pytest.raises(ValueError, match="missing 'provenance_json'"):
        load_npz_bundle(tmp_path / "test.npz")


def test_invalid_provenance_json(tmp_path):
    """Test ValueError for corrupted JSON in 'provenance_json'."""
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json=json.dumps([{}]),
        provenance_json="not-a-json",
    )
    with pytest.raises(ValueError, match="invalid JSON in 'provenance_json'"):
        load_npz_bundle(tmp_path / "test.npz")


def test_missing_frame_metadata_json_raises(tmp_path):
    """Test ValueError when 'frame_metadata_json' is missing."""
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
    )
    with pytest.raises(ValueError, match="missing 'frame_metadata_json'"):
        load_npz_bundle(tmp_path / "test.npz")


def test_invalid_json_in_frame_metadata(tmp_path):
    """Test ValueError for corrupted JSON in 'frame_metadata_json'."""
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json="not-a-json",
    )
    with pytest.raises(ValueError, match="invalid JSON in 'frame_metadata_json'"):
        load_npz_bundle(tmp_path / "test.npz")


def test_state_backups_json_parsing(tmp_path):
    """Test that state_backups_json is parsed and attached."""
    valid_json = json.dumps({"some_state": "value"})
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json=json.dumps([{}]),
        provenance_json=json.dumps({}),
        state_backups_json=valid_json,
    )
    stack = load_npz_bundle(tmp_path / "test.npz")
    assert stack.state_backups == {"some_state": "value"}


def test_invalid_state_backups_json(tmp_path):
    """Test ValueError for corrupted JSON in 'state_backups_json'."""
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json=json.dumps([{}]),
        provenance_json=json.dumps({}),
        state_backups_json="not-a-json",
    )
    with pytest.raises(ValueError, match="invalid JSON in 'state_backups_json'"):
        load_npz_bundle(tmp_path / "test.npz")


def test_masks_key_parsing(tmp_path):
    """Test that masks__<mask> keys are parsed correctly."""
    mask_data = np.ones((1, 10, 10), dtype=bool)
    np.savez(
        tmp_path / "test.npz",
        data=np.zeros((1, 10, 10)),
        pixel_size_nm=1.0,
        channel="height_trace",
        frame_metadata_json=json.dumps([{}]),
        provenance_json=json.dumps({}),
        masks__test=mask_data,
    )
    stack = load_npz_bundle(tmp_path / "test.npz")
    assert "test" in stack.masks
    assert np.array_equal(stack.masks["test"], mask_data)


def test_npz_export_and_reload_synthetic(tmp_path):
    """Ensure exporting and reloading a synthetic AFMImageStack as NPZ retains data."""
    # Create synthetic AFM stack
    n_frames, H, W = 3, 8, 8
    raw_data = np.random.rand(n_frames, H, W).astype(np.float32)
    processed_data = raw_data + 1.0
    meta = [{"timestamp": i} for i in range(n_frames)]

    stack = AFMImageStack(
        data=processed_data,
        pixel_size_nm=2.0,
        channel="height_trace",
        file_path=Path("synthetic.h5-jpk"),
        frame_metadata=meta,
    )
    stack.processed["raw"] = raw_data
    stack.provenance["processing"]["steps"] = ["dummy_filter"]
    stack.provenance["analysis"] = {"results": np.array([1, 2, 3])}

    # Save to NPZ
    out_path = tmp_path / "stack_export"
    save_npz_bundle(out_path, stack, raw=False)

    # Reload and verify
    loaded = load_afm_stack(out_path.with_suffix(".npz"), channel="height_trace")
    assert loaded.data.shape == (3, 8, 8)
    assert loaded.pixel_size_nm == 2.0
    assert loaded.frame_metadata == meta
    prov = loaded.provenance
    print(prov)
    assert prov["processing"]["steps"] == ["dummy_filter"]


def test_npz_export_from_real_resource(tmp_path, resource_path):
    """Test loading a real AFM file and saving to NPZ format."""

    in_path = resource_path / "sample_0.h5-jpk"
    assert in_path.exists(), "Resource file missing"

    stack = load_afm_stack(in_path)
    assert stack.data.ndim == 3
    assert stack.pixel_size_nm > 0
    assert isinstance(stack.frame_metadata, list)

    out_path = tmp_path / "real_stack"
    save_npz_bundle(out_path, stack, raw=False)

    npz = out_path.with_suffix(".npz")
    assert npz.exists()

    contents = load_afm_stack(npz, channel="height_trace")
    assert np.allclose(contents.data, stack.data)
    assert contents.pixel_size_nm == 1.171875
    assert contents.data.shape == stack.data.shape


def test_h5_export_and_reload_synthetic(tmp_path):
    """Ensure exporting and reloading a synthetic AFMImageStack as .h5 retains data."""
    # Create synthetic AFM stack
    n_frames, H, W = 3, 8, 8
    raw_data = np.random.rand(n_frames, H, W).astype(np.float32)
    processed_data = raw_data + 1.0
    meta = [{"timestamp": i} for i in range(n_frames)]

    stack = AFMImageStack(
        data=processed_data,
        pixel_size_nm=2.0,
        channel="height_trace",
        file_path=Path("synthetic.h5-jpk"),
        frame_metadata=meta,
    )
    stack.processed["raw"] = raw_data
    stack.provenance["processing"]["steps"] = ["dummy_filter"]
    stack.provenance["analysis"] = {"results": np.array([1, 2, 3])}

    # Save to H5
    out_path = tmp_path / "stack_export"
    save_h5_bundle(out_path, stack, raw=False)

    # Reload and verify
    loaded = load_afm_stack(out_path.with_suffix(".h5"), channel="height_trace")
    assert loaded.data.shape == (3, 8, 8)
    assert loaded.pixel_size_nm == 2.0
    assert loaded.frame_metadata == meta
    prov = loaded.provenance
    print(prov)
    assert prov["processing"]["steps"] == ["dummy_filter"]


def test_h5_export_from_real_resource(tmp_path, resource_path):
    """Test loading a real AFM file and saving to HDF5 format."""

    in_path = resource_path / "sample_0.h5-jpk"
    assert in_path.exists(), "Resource file missing"

    stack = load_afm_stack(in_path)
    assert stack.data.ndim == 3
    assert stack.pixel_size_nm > 0
    assert isinstance(stack.frame_metadata, list)

    out_path = tmp_path / "real_stack"
    save_h5_bundle(out_path, stack, raw=False)

    h5 = out_path.with_suffix(".h5")
    assert h5.exists()

    contents = load_afm_stack(h5, channel="height_trace")
    assert np.allclose(contents.data, stack.data)
    assert contents.pixel_size_nm == 1.171875
    assert contents.data.shape == stack.data.shape


def test_h5_missing_provenance_json(tmp_path):
    """Test ValueError when 'provenance_json' is missing in HDF5."""
    import h5py

    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 10, 10)))
        f.attrs["pixel_size_nm"] = 1.0
        f.attrs["channel"] = "height_trace"
        f.create_dataset("frame_metadata_json", data=json.dumps([{}]).encode("utf-8"))
    with pytest.raises(ValueError, match="missing 'provenance_json'"):
        load_h5_bundle(path)


def test_h5_invalid_state_backups_json(tmp_path):
    """Test ValueError for corrupted 'state_backups_json' in HDF5."""
    import h5py

    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 10, 10)))
        f.attrs["pixel_size_nm"] = 1.0
        f.attrs["channel"] = "height_trace"
        f.create_dataset("frame_metadata_json", data=json.dumps([{}]).encode("utf-8"))
        f.create_dataset("provenance_json", data=json.dumps({}).encode("utf-8"))
        f.create_dataset("state_backups_json", data=b"not-a-json")
    with pytest.raises(ValueError, match="invalid 'state_backups_json'"):
        load_h5_bundle(path)


def test_h5_valid_state_backups_json(tmp_path):
    """Test that valid 'state_backups_json' is attached to stack."""
    import h5py

    path = tmp_path / "test.h5"
    state_json = json.dumps({"step": "value"}).encode("utf-8")
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 10, 10)))
        f.attrs["pixel_size_nm"] = 1.0
        f.attrs["channel"] = "height_trace"
        f.create_dataset("frame_metadata_json", data=json.dumps([{}]).encode("utf-8"))
        f.create_dataset("provenance_json", data=json.dumps({}).encode("utf-8"))
        f.create_dataset("state_backups_json", data=state_json)
    stack = load_h5_bundle(path)
    assert stack.state_backups == {"step": "value"}


def test_h5_missing_frame_metadata(tmp_path):
    """Test ValueError when 'frame_metadata_json' is missing in HDF5."""
    import h5py

    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 10, 10)))
        f.attrs["pixel_size_nm"] = 1.0
        f.attrs["channel"] = "height_trace"
        f.create_dataset("provenance_json", data=json.dumps({}).encode("utf-8"))
    with pytest.raises(ValueError, match="missing 'frame_metadata_json'"):
        load_h5_bundle(path)


def test_h5_invalid_frame_metadata_json(tmp_path):
    """Test ValueError for invalid JSON in 'frame_metadata_json'."""
    import h5py

    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 10, 10)))
        f.attrs["pixel_size_nm"] = 1.0
        f.attrs["channel"] = "height_trace"
        f.create_dataset("frame_metadata_json", data=b"not-a-json")
        f.create_dataset("provenance_json", data=json.dumps({}).encode("utf-8"))
    with pytest.raises(ValueError, match="invalid JSON metadata"):
        load_h5_bundle(path)


def test_ome_tif_export_and_reload_synthetic(tmp_path):
    """Ensure exporting and reloading a synthetic AFMImageStack as TIF retains data."""
    # Create synthetic AFM stack
    n_frames, H, W = 3, 8, 8
    raw_data = np.random.rand(n_frames, H, W).astype(np.float32)
    processed_data = raw_data + 1.0
    meta = [{"timestamp": i} for i in range(n_frames)]
    for frame in meta:
        frame["frame_pixel_size_nm"] = 2.0

    stack = AFMImageStack(
        data=processed_data,
        pixel_size_nm=2.0,
        channel="height_trace",
        file_path=Path("synthetic.h5-jpk"),
        frame_metadata=meta,
    )
    stack.processed["raw"] = raw_data
    stack.provenance["processing"]["steps"] = ["dummy_filter"]
    stack.provenance["analysis"] = {"results": np.array([1, 2, 3])}

    # Save to OME TIF
    out_path = tmp_path / "stack_export.ome.tif"
    print(out_path)

    save_ome_tiff_stack(out_path, stack, raw=False)

    # Reload and verify
    loaded = load_afm_stack(out_path.with_suffix(".tif"), channel="height_trace")
    assert loaded.data.shape == (3, 8, 8)
    assert loaded.pixel_size_nm == 2.0
    # A stack without Y sizes is saved with the X size for Y, so it reads back.
    assert loaded.frame_metadata == [
        {**frame, "frame_pixel_size_y_nm": 2.0} for frame in meta
    ]
    prov = loaded.provenance
    print(prov)
    # OME-TIFF has no raw layer: the steps are already in the data.
    assert prov["processing"]["steps"] == []
    assert prov["processing"]["steps_in_input_file"] == ["dummy_filter"]


def test_ome_tif_export_from_real_resource(tmp_path, resource_path):
    """Test loading a real AFM file and saving to OME TIF format."""
    in_path = resource_path / "sample_0.h5-jpk"
    assert in_path.exists(), "Resource file missing"

    stack = load_afm_stack(in_path)
    assert stack.data.ndim == 3
    assert stack.pixel_size_nm > 0
    assert isinstance(stack.frame_metadata, list)

    out_path = tmp_path / "real_stack.ome.tif"
    save_ome_tiff_stack(out_path, stack, raw=False)

    ome = out_path.with_suffix(".tif")
    print(ome)
    assert ome.exists()

    contents = load_afm_stack(ome, channel="height_trace")
    assert np.allclose(contents.data, stack.data)
    assert contents.pixel_size_nm == 1.171875
    assert contents.data.shape == stack.data.shape


def test_ome_tiff_invalid_image_description(tmp_path):
    """Test fallback when ImageDescription tag contains invalid JSON."""
    path = tmp_path / "test.ome.tif"
    data = np.zeros((1, 10, 10), dtype=np.uint16)
    tifffile.imwrite(path, data, description="not-a-json")
    stack = load_ome_tiff_stack(path)
    assert isinstance(stack, AFMImageStack)


def test_ome_tiff_invalid_shape(tmp_path):
    """Test ValueError for unsupported OME-TIFF shape."""

    path = tmp_path / "test_invalid.ome.tif"
    data = np.zeros((2, 3, 10, 10), dtype=np.uint16)  # 4D: not (T,Y,X) or 5D
    tifffile.imwrite(path, data)
    with pytest.raises(ValueError, match="Unexpected OME-TIFF shape"):
        load_ome_tiff_stack(path)


def test_ome_tiff_invalid_user_data_provenance(tmp_path):
    """Test fallback when UserDataProvenance contains invalid JSON."""
    path = tmp_path / "test_user_data.ome.tif"
    data = np.zeros((1, 10, 10), dtype=np.uint16)
    metadata = {"UserDataProvenance": "not-a-json"}
    tifffile.imwrite(path, data, description=json.dumps(metadata))
    stack = load_ome_tiff_stack(path)
    assert isinstance(stack.provenance, dict)


def test_ome_tiff_invalid_custom_tag(tmp_path):
    """Test warning and fallback when custom tag contains invalid JSON."""
    path = tmp_path / "test_custom.ome.tif"
    data = np.zeros((1, 10, 10), dtype=np.uint16)
    with TiffWriter(path) as tif:
        tif.write(
            data,
            metadata={"axes": "TYX"},
            description="{}",
            extratags=[(65000, "s", 1, b"not-a-json", True)],
        )
    stack = load_ome_tiff_stack(path)
    assert isinstance(stack, AFMImageStack)


def test_ome_tif_export_writes_units_and_timing(tmp_path):
    """
    Tests that the exported OME-TIFF includes correct spatial and temporal units.

    The exported OME-TIFF must carry explicit spatial/temporal units
    so external readers (napari, Fiji) display calibrated axes.
    """
    n_frames = 3
    data = np.random.rand(n_frames, 8, 8).astype(np.float32)
    meta = [
        {"timestamp": i * 1.28, "frame_pixel_size_nm": 2.0} for i in range(n_frames)
    ]
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=2.0,
        channel="height_trace",
        file_path=Path("synthetic.h5-jpk"),
        frame_metadata=meta,
    )

    out_path = tmp_path / "units.ome.tif"
    save_ome_tiff_stack(out_path, stack, raw=False)

    px = from_tiff(out_path.with_suffix(".tif")).images[0].pixels
    # units are present and correct — the regression guard
    assert px.physical_size_x_unit.value == "µm"
    assert px.physical_size_y_unit.value == "µm"
    assert px.time_increment_unit.value == "s"
    # values are right and consistent with pixel_size_nm
    assert px.physical_size_x == pytest.approx(2.0e-3)
    assert px.time_increment == pytest.approx(1.28)
    # per-plane timing survives and defaults to seconds
    assert len(px.planes) == n_frames
    assert px.planes[1].delta_t == pytest.approx(1.28)
    assert px.planes[0].delta_t_unit.value == "s"


def validate_analysis_record(record):
    """Validate structure and basic integrity of an AnalysisPipeline output record."""
    assert isinstance(record, dict)
    for key in ("environment", "analysis", "provenance"):
        assert key in record, f"Missing top-level key: {key}"
        assert isinstance(record[key], dict), f"{key} must be a dict"

    prov = record["provenance"]
    for key in ("steps", "results_by_name", "frame_times"):
        assert key in prov, f"Missing provenance key: {key}"
    assert isinstance(prov["steps"], list), "provenance['steps'] must be a list"
    assert isinstance(
        prov["results_by_name"], dict
    ), "provenance['results_by_name'] must be a dict"
    assert prov["frame_times"] is None or isinstance(prov["frame_times"], list)

    analysis_keys = set(record["analysis"].keys())
    step_analysis_keys = set()
    for step in prov["steps"]:
        for field in (
            "index",
            "name",
            "params",
            "timestamp",
            "version",
            "analysis_key",
        ):
            assert field in step, f"Step missing field: {field}"
        step_analysis_keys.add(step["analysis_key"])

    missing_keys = step_analysis_keys - analysis_keys
    assert not missing_keys, f"Missing analysis keys for steps: {missing_keys}"

    # Ensure each step output is a dict
    for key in step_analysis_keys:
        assert isinstance(
            record["analysis"][key], dict
        ), f"Step output {key} must be a dict"


@pytest.mark.parametrize(
    "ext,save_func",
    [
        (".npz", save_npz_bundle),
        (".h5", save_h5_bundle),
        (".ome.tif", save_ome_tiff_stack),
    ],
)
def test_analysis_pipeline_across_formats(tmp_path, resource_path, ext, save_func):
    """Test AnalysisPipeline from exported NPZ/HDF5/TIF data to JSON/HDF5 outputs."""
    # STEP 1: Load real AFM stack
    input_path = resource_path / "sample_0.h5-jpk"
    stack = load_afm_stack(input_path)

    # STEP 2: Export to target format
    export_path = tmp_path / f"exported_stack{ext}"
    save_func(export_path, stack, raw=False)

    # STEP 3: Reload exported stack for analysis
    reloaded = load_afm_stack(export_path, channel="height_trace")

    # STEP 4: Run analysis pipeline
    pipeline = AnalysisPipeline()
    pipeline.add("count_nonzero")
    pipeline.add("feature_detection", mask_fn="mask_threshold", threshold=1)
    pipeline.add("particle_tracking")
    record = pipeline.run(reloaded)

    # STEP 5: Validate output structure
    validate_analysis_record(record)

    step_keys = [step["analysis_key"] for step in record["provenance"]["steps"]]
    assert step_keys, "No analysis steps found in record provenance"

    # STEP 6: Save analysis results JSON + HDF5
    out_dir = tmp_path / "analysis_results"
    out_dir.mkdir()
    json_path = out_dir / "summary_analysis.json"
    h5_path = out_dir / "summary_analysis.h5"
    record_group_name = "analysis_record"

    with open(json_path, "w") as f:
        json.dump(make_json_safe(record), f, indent=2)

    export_to_hdf5(record, h5_path, dataset_name=record_group_name)

    # STEP 7: Verify JSON contents
    assert json_path.exists()
    with open(json_path) as f:
        loaded_json = json.load(f)
    # Re-validate loaded JSON structure (optional but recommended)
    validate_analysis_record(loaded_json)

    # Check JSON analysis results
    for step in record["provenance"]["steps"]:
        key = step["analysis_key"]
        assert key in loaded_json["analysis"], f"{key} missing in JSON analysis"
        expected_vals = record["analysis"][key]
        actual_vals = loaded_json["analysis"][key]
        assert "results_by_name" in record["provenance"]
        assert isinstance(record["provenance"]["results_by_name"], dict)
        assert "frame_times" in record["provenance"]
        env = record["environment"]
        assert "python_version" in env
        assert "platform" in env

        # frame_times can be None or a list/array of floats
        ft = record["provenance"]["frame_times"]
        assert ft is None or (
            isinstance(ft, (list, tuple))
            and all(isinstance(t, (float, int)) for t in ft)
        )

        # Flexible value comparisons
        for k, expected_val in expected_vals.items():
            actual_val = actual_vals.get(k)
            assert actual_val is not None, f"{key}.{k} missing in JSON analysis"
            # Skip summary-only dicts without 'values'
            if (
                isinstance(actual_val, dict)
                and "_summary" in actual_val
                and "values" not in actual_val
            ):
                continue
            # Skip lists of summaries
            if isinstance(actual_val, list) and all(
                isinstance(x, dict) and "_summary" in x for x in actual_val
            ):
                continue
            # Numeric scalar comparison
            if isinstance(expected_val, (int, float)):
                assert np.isclose(
                    expected_val, actual_val
                ), f"{key}.{k} scalar mismatch"
            # Arrays/lists comparison
            elif isinstance(expected_val, (list, np.ndarray)):
                if isinstance(actual_val, dict) and "values" in actual_val:
                    actual_val = actual_val["values"]
                assert np.allclose(
                    expected_val, actual_val
                ), f"{key}.{k} array mismatch"

    # STEP 8: Verify HDF5 contents
    assert h5_path.exists()
    with h5py.File(h5_path, "r") as f:
        assert record_group_name in f, f"{record_group_name} group missing in HDF5"
        analysis_group = f[record_group_name]["analysis"]

        for step in record["provenance"]["steps"]:
            key = step["analysis_key"]
            assert key in analysis_group, f"{key} missing in HDF5 analysis group"
            step_group = analysis_group[key]
            expected_vals = record["analysis"][key]
            assert "results_by_name" in record["provenance"]
            assert isinstance(record["provenance"]["results_by_name"], dict)
            assert "frame_times" in record["provenance"]
            env = record["environment"]
            assert "python_version" in env
            assert "platform" in env
            # frame_times can be None or a list/array of floats
            ft = record["provenance"]["frame_times"]
            assert ft is None or (
                isinstance(ft, (list, tuple))
                and all(isinstance(t, (float, int)) for t in ft)
            )

            for k, expected_val in expected_vals.items():
                # Skip non-dataset keys or summaries without raw values
                if k not in step_group:
                    continue
                ds = step_group[k]
                # If dataset contains "values" group
                if isinstance(ds, h5py.Group) and "values" in ds:
                    actual_data = ds["values"][()]
                elif isinstance(ds, h5py.Dataset):
                    actual_data = ds[()]
                else:
                    continue
                expected_array = np.array(expected_val)
                assert np.allclose(
                    actual_data, expected_array
                ), f"{key}.{k} HDF5 data mismatch"


@pytest.mark.parametrize(
    "ext,save_func",
    [
        (".npz", save_npz_bundle),
        (".h5", save_h5_bundle),
        (".ome.tif", save_ome_tiff_stack),
    ],
)
def test_analysis_pipeline_schema(
    tmp_path, resource_path, ext, save_func, analysis_pipeline_schema
):
    """Test analysis record against the JSON schema after pipeline execution."""
    input_path = resource_path / "sample_0.h5-jpk"
    stack = load_afm_stack(input_path)

    export_path = tmp_path / f"exported_stack{ext}"
    save_func(export_path, stack, raw=False)

    reloaded = load_afm_stack(export_path, channel="height_trace")

    pipeline = AnalysisPipeline()
    pipeline.add("count_nonzero")
    pipeline.add("feature_detection", mask_fn="mask_threshold", threshold=1)
    pipeline.add("particle_tracking")
    record = pipeline.run(reloaded)

    # Validate the overall record against the schema
    jsonschema.validate(instance=record, schema=analysis_pipeline_schema)


def test_pipeline_clear_and_reuse(tmp_path, resource_path):
    """Test pipeline clearing and reuse for a second analysis run."""
    input_path = resource_path / "sample_0.h5-jpk"
    stack = load_afm_stack(input_path)

    # Process

    processing_pipeline = ProcessingPipeline(stack)
    processing_pipeline.add_filter("remove_plane")
    processing_pipeline.run()

    # First run
    pipeline = AnalysisPipeline()
    pipeline.add("count_nonzero")
    pipeline.add("feature_detection", mask_fn="mask_threshold", threshold=1)
    record1 = pipeline.run(stack)
    assert record1["analysis"], "First pipeline run produced no output"

    # Clear the pipeline
    pipeline.clear()
    assert pipeline.steps == []
    assert pipeline._module_cache == {}

    # Reuse the same instance for a new run
    pipeline.add("log_blob_detection")
    pipeline.add(
        "x_means_clustering",
        detection_module="log_blob_detection",
        coord_columns=("x", "y"),
    )
    new_stack = load_afm_stack(input_path)  # simulate clean start
    processing_pipeline_2 = ProcessingPipeline(new_stack)
    processing_pipeline_2.add_filter("zero_mean")
    processing_pipeline_2.run()
    record2 = pipeline.run(new_stack)

    assert record2["analysis"], "Second pipeline run produced no output"
    expected_keys = ["step_1_log_blob_detection", "step_2_x_means_clustering"]
    actual_keys = list(record2["analysis"].keys())
    assert actual_keys == expected_keys, f"Unexpected analysis keys: {actual_keys}"

    validate_analysis_record(record2)


def test_make_json_safe_handles_numpy_types():
    """Test make_json_safe handles NumPy scalars and arrays without error."""
    raw_record = {
        "environment": {
            "python_version": np.str_("3.11"),
            "float": np.float32(1.5),
        },
        "analysis": {"step_1": {"array": np.array([1.0, 2.0])}},
        "provenance": {
            "steps": [],
            "results_by_name": {},
            "frame_times": None,
        },
    }
    safe = make_json_safe(raw_record)
    dumped = json.dumps(safe)  # Should not raise
    assert isinstance(dumped, str)


def test_sanitize_analysis_for_logging_numpy_types():
    """Test that NumPy types are sanitized into JSON-safe formats."""
    raw = {
        "array": np.array([1.0, 2.0]),
        "float": np.float32(1.5),
        "int": np.int64(2),
    }
    sanitized = sanitize_analysis_for_logging(raw)
    dumped = json.dumps(sanitized)  # Should succeed
    assert isinstance(dumped, str)


def test_validate_analysis_record_minimal():
    """Test that a minimal valid analysis record passes validation."""
    record = {
        "environment": {"python_version": "3.x", "platform": "test"},
        "analysis": {"step_1_dummy": {}},
        "provenance": {
            "steps": [
                {
                    "index": 1,
                    "name": "dummy",
                    "params": {},
                    "timestamp": "2025-01-01T00:00:00Z",
                    "version": None,
                    "analysis_key": "step_1_dummy",
                }
            ],
            "results_by_name": {"dummy": [{}]},
            "frame_times": None,
        },
    }
    validate_analysis_record(record)


# --- NPZ bundles must load without running pickled code ---


class _MarkerPayload:
    """Pickles to a call that creates a file, standing in for malicious code."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def _object_array(value):
    """0-d object array, as save_npz_bundle wrote text before 0.5.4."""
    arr = np.empty((), dtype=object)
    arr[()] = value
    return arr


def _legacy_npz(path: Path, **overrides) -> Path:
    """Write a bundle the way save_npz_bundle did before 0.5.4 (text as objects)."""
    arrays = {
        "data": np.zeros((2, 4, 4), dtype=np.float32),
        "timestamps": np.array([0.0, 1.0]),
        "pixel_size_nm": np.array(1.5, dtype=np.float32),
        "channel": _object_array("height_trace"),
        "frame_metadata_json": _object_array(
            json.dumps([{"timestamp": 0.0}, {"timestamp": 1.0}])
        ),
        "provenance_json": _object_array(json.dumps({"processing": {}}).encode()),
        "state_backups_json": _object_array(json.dumps({})),
        "processed__raw": np.ones((2, 4, 4), dtype=np.float32),
        "masks__m": np.ones((2, 4, 4), dtype=bool),
    }
    arrays.update(overrides)
    np.savez_compressed(path, **arrays)
    return path


@pytest.mark.parametrize("key", ["channel", "provenance_json", "extra"])
def test_load_npz_bundle_does_not_run_pickled_code(tmp_path, key):
    """A crafted object array is refused and its payload never runs."""
    marker = tmp_path / "payload_ran"
    path = _legacy_npz(
        tmp_path / "evil.npz", **{key: _object_array(_MarkerPayload(marker))}
    )
    with pytest.raises(ValueError, match="not plain text"):
        load_npz_bundle(path)
    assert not marker.exists()


def test_load_npz_bundle_reads_pre_054_bundles(tmp_path):
    """Bundles with text stored as object arrays (before 0.5.4) still load."""
    stack = load_npz_bundle(_legacy_npz(tmp_path / "old.npz"))
    assert stack.channel == "height_trace"
    assert stack.pixel_size_nm == 1.5
    assert [m["timestamp"] for m in stack.frame_metadata] == [0.0, 1.0]
    # Missing parts of the saved provenance get the defaults (#142).
    assert stack.provenance["processing"] == {"steps": [], "keys_by_name": {}}
    assert np.array_equal(stack.processed["raw"], np.ones((2, 4, 4)))
    assert stack.masks["m"].all()


def test_save_npz_bundle_writes_no_pickled_arrays(tmp_path):
    """New bundles open with allow_pickle=False and round-trip their text."""
    stack = AFMImageStack(
        data=np.random.rand(2, 4, 4),
        pixel_size_nm=2.0,
        channel="height_trace",
        file_path=tmp_path / "in.h5-jpk",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 0.5}],
    )
    stack.provenance["note"] = "µm and ° survive"
    path = tmp_path / "new.npz"
    save_npz_bundle(path, stack)

    with np.load(path, allow_pickle=False) as npz:
        for key in npz.files:
            assert not npz[key].dtype.hasobject, key

    loaded = load_npz_bundle(path)
    assert loaded.channel == "height_trace"
    assert loaded.provenance["note"] == "µm and ° survive"
    assert [m["timestamp"] for m in loaded.frame_metadata] == [0.0, 0.5]
    np.testing.assert_allclose(loaded.data, stack.data.astype(np.float32))


def test_load_npz_bundle_reads_numpy1_text_arrays(tmp_path):
    """Object arrays pickled by NumPy 1 (numpy.core.multiarray) also load."""
    import io
    import pickle
    import zipfile

    path = _legacy_npz(tmp_path / "np1.npz")
    blob = pickle.dumps(_object_array("height_trace"), protocol=3)
    blob = blob.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
    assert b"numpy.core.multiarray" in blob
    npy = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        npy, {"descr": "|O", "fortran_order": False, "shape": ()}
    )
    npy.write(blob)

    rewritten = tmp_path / "np1_rewritten.npz"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(rewritten, "w") as dst:
        for item in src.infolist():
            data = npy.getvalue() if item.filename == "channel.npy" else src.read(item)
            dst.writestr(item.filename, data)

    assert load_npz_bundle(rewritten).channel == "height_trace"


# --- Export and reload of timestamps, OME-TIFF edge cases and provenance (#142) ---


def _stack_with_times(n=6):
    """Return an n-frame stack with timestamps 0, 1, 2, ... s."""
    metadata = [{"timestamp": float(i), "frame_pixel_size_nm": 1.0} for i in range(n)]
    data = np.random.default_rng(0).normal(size=(n, 8, 8))
    return AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="height",
        file_path="times.npz",
        frame_metadata=metadata,
    )


@pytest.mark.parametrize(
    ("save", "load", "suffix"),
    [
        (save_npz_bundle, load_npz_bundle, ".npz"),
        (save_h5_bundle, load_h5_bundle, ".h5"),
    ],
)
def test_raw_export_keeps_times_from_before_frame_drops(tmp_path, save, load, suffix):
    """A raw export after drop_frames reloads with the original frames' times."""
    from playnano.processing.pipeline import ProcessingPipeline

    stack = _stack_with_times(6)
    pipeline = ProcessingPipeline(stack)
    pipeline.add_filter("drop_frames", indices_to_drop=[0, 1])
    pipeline.run()

    save(tmp_path / "raw", stack, raw=True)
    back = load((tmp_path / "raw").with_suffix(suffix))

    assert back.data.shape[0] == 6
    assert back.get_frame_times() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert len(back.frame_metadata) == 6


def test_ome_tiff_export_without_timestamps(tmp_path):
    """Frames without a time are exported with their index as the time."""
    stack = _stack_with_times(3)
    for md in stack.frame_metadata:
        del md["timestamp"]
    save_ome_tiff_stack(tmp_path / "no_times.ome.tif", stack)
    back = load_ome_tiff_stack(tmp_path / "no_times.ome.tif")
    assert back.get_frame_times() == [0.0, 1.0, 2.0]


def test_single_frame_ome_tiff_round_trip(tmp_path):
    """A one-frame OME-TIFF reloads as a one-frame stack."""
    stack = _stack_with_times(1)
    save_ome_tiff_stack(tmp_path / "one.ome.tif", stack)
    back = load_ome_tiff_stack(tmp_path / "one.ome.tif")
    assert back.data.shape == (1, 8, 8)
    np.testing.assert_allclose(back.data[0], stack.data[0].astype(np.float32))


def test_plain_tiff_can_be_processed_and_warns_about_pixel_size(tmp_path, caplog):
    """A plain (non-OME) TIFF loads with default provenance and can be processed."""
    from playnano.processing.pipeline import ProcessingPipeline

    path = tmp_path / "plain.tif"
    # minisblack: 3 greyscale frames, not one RGB image.
    tifffile.imwrite(
        path, np.ones((3, 8, 8), dtype=np.float32), photometric="minisblack"
    )
    with caplog.at_level("WARNING"):
        stack = load_afm_stack(path, channel="height")
    assert "pixel size assumed to be 1.0 nm" in caplog.text
    assert stack.provenance["bundle"]["bundle_type"] == "ome-tiff"

    pipeline = ProcessingPipeline(stack)
    pipeline.add_filter("zero_mean")
    pipeline.run()
    assert len(stack.provenance["processing"]["steps"]) == 1


@pytest.mark.parametrize(
    ("save", "load", "suffix"),
    [
        (save_npz_bundle, load_npz_bundle, ".npz"),
        (save_h5_bundle, load_h5_bundle, ".h5"),
    ],
)
def test_bundles_save_to_a_string_path(tmp_path, save, load, suffix):
    """NPZ and HDF5 bundles accept the output path as a str as well as a Path."""
    stack = _stack_with_times(3)
    save(str(tmp_path / "out" / "stack"), stack)
    back = load(tmp_path / "out" / f"stack{suffix}")
    assert back.get_frame_times() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "save, load, suffix",
    [
        (save_npz_bundle, load_npz_bundle, ".npz"),
        (save_h5_bundle, load_h5_bundle, ".h5"),
    ],
)
def test_reprocessing_a_saved_bundle_matches_processing_the_file(
    resource_path, tmp_path, save, load, suffix
):
    """Processing a saved bundle again starts from its raw frames."""

    def pipeline(stack):
        return (
            ProcessingPipeline(stack)
            .add_filter("remove_plane")
            .add_filter("drop_frames", indices_to_drop=[0])
            .add_filter("zero_mean")
        )

    stack = AFMImageStack.load_data(resource_path / "sample_0.h5-jpk")
    pipeline(stack).run()
    reference = stack.data.copy()
    save(tmp_path / "bundle", stack)

    reloaded = load(tmp_path / f"bundle{suffix}")
    pipeline(reloaded).run()

    assert reloaded.data.shape == reference.shape
    # Bundles store float32, so the raw frames differ from the file's by rounding.
    np.testing.assert_allclose(reloaded.data, reference, atol=1e-4)
    assert len(reloaded.frame_metadata) == reference.shape[0]
