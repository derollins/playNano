"""Unit tests for AFMImageStack class and related timestamp/filter/mask utilities."""

import json
import logging
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pytest

import playnano.afm_stack as afm_stack_module
from playnano.afm_stack import AFMImageStack, normalise_timestamps
from playnano.errors import ProcessingError
from playnano.processing.pipeline import ProcessingPipeline
from playnano.utils.io_utils import build_frame_metadata

logger = logging.getLogger(__name__)


def test_init_invalid_data_type():
    """Test that AFMImageStack raises TypeError for invalid data type."""
    with pytest.raises(TypeError):
        AFMImageStack(
            data=[[1, 2, 3]], pixel_size_nm=5.0, channel="height", file_path="dummy"
        )


def test_init_invalid_data_dim():
    """Test that AFMImageStack raises ValueError for invalid data dimensions."""
    data_2d = np.ones((10, 10))
    with pytest.raises(ValueError):
        AFMImageStack(
            data=data_2d, pixel_size_nm=5.0, channel="height", file_path="dummy"
        )


@pytest.mark.parametrize("given", ["data/video.h5-jpk", Path("data/video.h5-jpk")])
def test_file_path_is_stored_as_path(given):
    """file_path is a pathlib.Path whether a str or a Path is given."""
    stack = AFMImageStack(np.zeros((1, 4, 4)), 1.0, "height", given)
    assert isinstance(stack.file_path, Path)
    assert stack.file_path == Path("data/video.h5-jpk")


def test_init_invalid_pixel_size():
    """Test that AFMImageStack raises ValueError for invalid pixel size."""
    data = np.ones((5, 10, 10))
    with pytest.raises(ValueError):
        AFMImageStack(data=data, pixel_size_nm=0, channel="height", file_path="dummy")


def test_normalise_timestamps_various_formats():
    """Convert ISO strings, datetimes, and numeric timestamps into floats or None."""
    md_list = [
        {"timestamp": "2025-05-20T12:00:00Z"},
        {"timestamp": datetime(2025, 5, 20, 12, 0, 1)},
        {"timestamp": 2.5},
        {"timestamp": None},
        {"timestamp": "not-a-date"},
    ]
    normalised = normalise_timestamps(md_list)
    assert isinstance(normalised[0]["timestamp"], float)
    assert isinstance(normalised[1]["timestamp"], float)
    assert normalised[2]["timestamp"] == 2.5
    assert normalised[3]["timestamp"] is None
    assert normalised[4]["timestamp"] is None


def test_metadata_padding_when_shorter():
    """Pad frame_metadata with empty dicts if shorter than data frames."""
    data = np.zeros((3, 4, 4))
    small_meta = [{"timestamp": 0.0}]
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="ch",
        file_path=".",
        frame_metadata=small_meta,
    )
    assert len(stack.frame_metadata) == 3
    assert stack.frame_metadata[1] == {"timestamp": None}
    assert stack.frame_metadata[2] == {"timestamp": None}


def test_metadata_error_when_longer():
    """Raise ValueError if frame_metadata length exceeds number of data frames."""
    data = np.zeros((2, 4, 4))
    long_meta = [{"timestamp": 0.0}, {"timestamp": 0.1}, {"timestamp": 0.2}]
    with pytest.raises(ValueError):
        AFMImageStack(
            data=data,
            pixel_size_nm=1.0,
            channel="ch",
            file_path=".",
            frame_metadata=long_meta,
        )


def test_unknown_frame_metadata_keys_logged(caplog):
    """AFMImageStack.__init__ warns on frame_metadata keys outside the schema."""
    data = np.zeros((2, 4, 4), dtype=np.float32)
    frame_metadata = [
        {"timestamp": 0.0, "motion": "bottomUp"},  # 'motion' is not in schema
        {"timestamp": 1.0},
    ]
    with caplog.at_level(logging.WARNING, logger="playnano.afm_stack"):
        AFMImageStack(
            data=data,
            pixel_size_nm=1.0,
            channel="Height",
            file_path=".",
            frame_metadata=frame_metadata,
        )
    warnings = [r.message for r in caplog.records if "unknown keys" in r.message]
    assert any("motion" in w for w in warnings)


def test_known_frame_metadata_keys_silent(caplog):
    """Schema-conformant frame_metadata triggers no drift warning."""
    data = np.zeros((1, 4, 4), dtype=np.float32)
    frame_metadata = [build_frame_metadata(timestamp=0.0, frame_pixel_size_nm=1.0)]
    with caplog.at_level(logging.WARNING, logger="playnano.afm_stack"):
        AFMImageStack(
            data=data,
            pixel_size_nm=1.0,
            channel="Height",
            file_path=".",
            frame_metadata=frame_metadata,
        )
    assert not any("unknown keys" in r.message for r in caplog.records)


def test_get_frames_returns_all_frames(stack_with_times):
    """Test get_frames returns a list of all 2D frames using get_frame method."""
    # Assuming n_frames property is derived from self.data.shape[0]
    stack_with_times.data = np.zeros((3, 10, 10))  # 3 frames, each 10x10

    # Mock get_frame to return corresponding frames from self.data
    def mock_get_frame(i):
        return stack_with_times.data[i]

    stack_with_times.get_frame = mock_get_frame

    frames = stack_with_times.get_frames()

    assert isinstance(frames, list)
    assert len(frames) == 3

    for i, frame in enumerate(frames):
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (10, 10)
        # Check frame matches the underlying data slice
        assert np.array_equal(frame, stack_with_times.data[i])


def test_get_frame_and_metadata():
    """Retrieve correct frame data and metadata by index."""
    arr = np.arange(9, dtype=float).reshape((1, 3, 3))
    meta = [{"timestamp": 5.0, "foo": "bar"}]
    stack = AFMImageStack(
        data=arr, pixel_size_nm=1.0, channel="ch", file_path=".", frame_metadata=meta
    )
    np.testing.assert_array_equal(stack.get_frame(0), arr[0])
    assert stack.get_frame_metadata(0) == {"timestamp": 5.0, "foo": "bar"}


def test_get_frame_metadata_index_error():
    """Raise IndexError when requesting metadata for out-of-range index."""
    data = np.zeros((1, 2, 2))
    stack = AFMImageStack(
        data=data, pixel_size_nm=1.0, channel="ch", file_path=".", frame_metadata=[{}]
    )
    with pytest.raises(IndexError):
        stack.get_frame_metadata(5)


def test_channel_for_frame_with_and_without_override():
    """Test that channel_for_frame returns per-frame channel if present, else global."""
    data = np.zeros((2, 2, 2), dtype=float)
    meta = [
        {"channel": "frame-specific"},  # overrides
        {},  # uses global
    ]

    stack = AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="global-channel",
        file_path="dummy",
        frame_metadata=meta,
    )

    assert stack.channel_for_frame(0) == "frame-specific"
    assert stack.channel_for_frame(1) == "global-channel"


def test_acquisition_property_exposes_provenance_slot(dummy_stack):
    """Test that acquisition returns provenance['acquisition'] and is writable."""
    dummy_stack.acquisition["bidirectional"] = True
    dummy_stack.acquisition["some_reader_field"] = 42

    # Round-trips through provenance
    assert dummy_stack.provenance["acquisition"]["bidirectional"] is True
    assert dummy_stack.provenance["acquisition"]["some_reader_field"] == 42


def test_acquisition_survives_repeated_reads(dummy_stack):
    """Reading acquisition twice returns the same dict (setdefault semantics)."""
    a = dummy_stack.acquisition
    a["marker"] = "sentinel"
    assert dummy_stack.acquisition["marker"] == "sentinel"


def test_frames_with_metadata_iterator():
    """Yield correct (index, frame, metadata) tuples in sequence."""
    arr = np.array([[[1]], [[2]]])
    meta = [{"a": 1}, {"b": 2}]
    stack = AFMImageStack(
        data=arr, pixel_size_nm=1.0, channel="ch", file_path=".", frame_metadata=meta
    )
    results = list(stack.frames_with_metadata())
    assert results == [
        (0, arr[0], {"a": 1, "timestamp": None}),
        (1, arr[1], {"b": 2, "timestamp": None}),
    ]


def test_getitem_single_frame():
    """Test that __getitem__ returns a single frame as a numpy array."""
    data = np.arange(27).reshape(3, 3, 3).astype(float)
    stack = AFMImageStack(data.copy(), 1.0, "height", "dummy")
    frame1 = stack[1]
    assert isinstance(frame1, np.ndarray)
    assert frame1.shape == (3, 3)
    assert np.allclose(frame1, data[1])


def test_getitem_slice_creates_new_stack():
    """Test that __getitem__ with a slice returns a new AFMImageStack."""
    data = np.random.rand(4, 5, 5)
    stack = AFMImageStack(data.copy(), 2.0, "height", "dummy")
    substack = stack[1:3]
    assert isinstance(substack, AFMImageStack)
    assert substack.n_frames == 2
    assert np.allclose(substack.data, data[1:3])
    # Check metadata length matches too:
    assert len(substack.frame_metadata) == 2


def test_getitem_invalid_index():
    """Test that __getitem__ raises IndexError for invalid index."""
    data = np.random.rand(2, 2, 2)
    stack = AFMImageStack(data.copy(), 1.0, "height", "dummy")
    with pytest.raises(TypeError):
        _ = stack["not_an_int_or_slice"]


def test_restore_raw(monkeypatch):
    """
    Test that restore_raw resets self.data to "raw".

    Test that the restore_raw method correctly resets self.data
    to the original raw snapshot stored in self.processed['raw'].

    - Applies a simple processing function (doubling pixel values)
    - Checks that processed data is different from original
    - Calls restore_raw and checks data matches the original again
    """
    data = np.ones((2, 2, 2))
    stack = AFMImageStack(data.copy(), 1.0, "ch", ".", [{}] * 2)

    def double(arr):
        return arr * 2

    monkeypatch.setitem(afm_stack_module.FILTER_MAP, "doubled", double)

    ProcessingPipeline(stack).add_filter("doubled").run()
    assert np.all(stack.data == 2)

    restored = stack.restore_raw()
    assert np.all(restored == 1)
    assert np.all(stack.data == 1)


def test_restore_raw_raises_keyerror_when_missing():
    """Test that restore_raw raises KeyError if no 'raw' snapshot exists."""
    data = np.zeros((2, 2, 2), dtype=float)
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="test",
        file_path="dummy",
        frame_metadata=[{}, {}],
    )

    # Ensure 'raw' is not in processed
    assert "raw" not in stack.processed

    with pytest.raises(KeyError, match="No raw data snapshot available to restore."):
        stack.restore_raw()


class DummyStack:
    """Dummy class that delegates processing steps to AFMImageStack."""

    def __init__(self):
        """Initiate the dummy class."""
        self.frame_metadata = [{"frame": i} for i in range(3)]
        self.state_backups = {}
        self.pixel_size_nm = 1.0

    def _execute_mask_step(self, mask_fn, arr, **kwargs):
        """Execute a mask step using AFMImageStack's implementation."""
        return AFMImageStack._execute_mask_step(self, mask_fn, arr, **kwargs)

    def _execute_filter_step(self, filter_fn, arr, mask, step_name, **kwargs):
        """Execute a filter step using AFMImageStack's implementation."""
        return AFMImageStack._execute_filter_step(
            self, filter_fn, arr, mask, step_name, **kwargs
        )

    def _execute_stack_edit_step(self, stack_edit_fn, arr, **kwargs):
        """Execute a stack edit step using AFMImageStack's implementation."""
        return AFMImageStack._execute_stack_edit_step(
            self, stack_edit_fn, arr, **kwargs
        )

    def _execute_video_processing_step(self, video_filter_fn, arr, **kwargs):
        """Execute a video filter step using AFMImageStack's implementation."""
        return AFMImageStack._execute_video_processing_step(
            self, video_filter_fn, arr, **kwargs
        )


def test_execute_video_processing_success():
    """Test that a video processing function successfully modifies the image stack."""
    arr = np.ones((5, 10, 10))
    video_fn = Mock(return_value=arr * 2)
    stack = DummyStack()
    result = stack._execute_video_processing_step(video_fn, arr)
    assert np.array_equal(result, arr * 2)


def test_execute_video_processing_without_kwargs():
    """A video function that takes no keyword arguments runs when none are given."""
    arr = np.ones((5, 10, 10))

    def video_fn(arr):
        return arr * 3

    stack = DummyStack()
    result = stack._execute_video_processing_step(video_fn, arr)
    assert np.array_equal(result, arr * 3)


def test_execute_stack_edit_step_successful_edit():
    """Test successful structural edit and metadata update with frame removal."""
    arr = np.ones((5, 10, 10))
    new_arr = arr[:3]

    def edit_fn(arr, **kwargs):
        return arr[:3]

    stack = DummyStack()
    stack.frame_metadata = ["f0", "f1", "f2", "f3", "f4"]
    stack.state_backups = {}

    result = stack._execute_stack_edit_step(edit_fn, arr, indices_to_drop=[3, 4])
    assert np.array_equal(result, new_arr)
    assert stack.frame_metadata == ["f0", "f1", "f2"]
    assert stack.state_backups["frame_metadata_before_edit"] == [
        "f0",
        "f1",
        "f2",
        "f3",
        "f4",
    ]


def test_execute_stack_edit_step_metadata_mismatch():
    """Test a RuntimeError is raised when metadata length mismatches edited array."""
    arr = np.ones((5, 10, 10))

    def edit_fn(arr, **kwargs):
        return arr[:2]  # mismatch with metadata

    stack = DummyStack()
    stack.frame_metadata = ["f0", "f1", "f2", "f3", "f4"]
    stack.state_backups = {}

    with pytest.raises(RuntimeError, match="frame_metadata length mismatch"):
        stack._execute_stack_edit_step(edit_fn, arr, indices_to_drop=[3, 4])


@pytest.fixture
def arr_and_mask():
    """Fixture that returns a sample array and corresponding boolean mask."""
    arr = np.ones((2, 3, 3), dtype=float)
    mask = np.zeros_like(arr, dtype=bool)
    return arr, mask


def test_masked_filter_success(arr_and_mask):
    """Test successful application of a masked filter function."""
    arr, mask = arr_and_mask
    masked_fn = Mock(return_value=np.zeros((3, 3)))

    with patch("playnano.afm_stack.MASK_FILTERS_MAP", {"dummy": masked_fn}):
        out = DummyStack()._execute_filter_step(None, arr, mask, "dummy")
        assert np.all(out == 0)
        assert masked_fn.call_count == 2


def test_unmasked_filter_success(arr_and_mask):
    """Test successful application of an unmasked filter function."""
    arr, _ = arr_and_mask
    fn = Mock(return_value=np.full((3, 3), 7))
    out = DummyStack()._execute_filter_step(fn, arr, None, "noop")
    assert np.all(out == 7)


# --- Fixtures for AFMImageStack with time metadata ---


@pytest.fixture
def stack_with_times():
    """Test AFMImageStack with explicit and implicit timestamps."""
    # Create small data and metadata
    data = np.zeros((4, 2, 2), dtype=float)
    # frame_metadata: first has timestamp 0.0, second missing, third 2.5, fourth missing
    meta = [{"timestamp": 0.0}, {}, {"timestamp": 2.5}, {}]
    # Use TemporaryDirectory for file_path
    with TemporaryDirectory() as td:
        stack = AFMImageStack(
            data.copy(),
            pixel_size_nm=1.0,
            channel="h",
            file_path=Path(td),
            frame_metadata=meta,
        )
        yield stack


@pytest.fixture
def stack_with_frame_px():
    """Test AFMImageStack with frame_pixel_size_nm values."""
    # Create small data and metadata
    data = np.zeros((4, 2, 2), dtype=float)
    # frame_metadata: first has timestamp 0.0, second missing, third 2.5, fourth missing
    meta = [{"frame_pixel_size_nm": 2.0}, {}, {"frame_pixel_size_nm": 3.0}, {}]
    # Use TemporaryDirectory for file_path
    with TemporaryDirectory() as td:
        stack = AFMImageStack(
            data.copy(),
            pixel_size_nm=1.0,
            channel="h",
            file_path=Path(td),
            frame_metadata=meta,
        )
        yield stack


# --- Tests for AFMImageStack time methods ---


def test_time_for_frame_with_and_without_timestamp(stack_with_times):
    """time_for_frame should return timestamp or index as float."""
    stack = stack_with_times
    assert stack.time_for_frame(0) == 0.0
    # missing timestamp: fallback to index
    assert stack.time_for_frame(1) == 1.0
    assert pytest.approx(stack.time_for_frame(2)) == 2.5
    assert stack.time_for_frame(3) == 3.0


def test_scaling_for_frame_with_and_without_frame_pixel_size(stack_with_frame_px):
    """scaling_for_frame should return frame pixel value or the initial as float."""
    stack = stack_with_frame_px
    assert stack.scaling_for_frame(0) == 2.0
    # missing timestamp: fallback to index
    assert stack.scaling_for_frame(1) == 1.0
    assert pytest.approx(stack.scaling_for_frame(2)) == 3.0
    assert stack.scaling_for_frame(3) == 1.0


def test_get_frame_times(stack_with_times):
    """get_frame_times should return list of 4 floats with fallbacks."""
    stack = stack_with_times
    times = stack.get_frame_times()
    assert isinstance(times, list) and len(times) == 4
    assert times == [0.0, 1.0, 2.5, 3.0]


# --- Export logs ---


def test_export_processing_log_creates_json_file(tmp_path, stack_with_times):
    """Test export_processing_log writes populated provenance to JSON."""
    dummy_env = {"python_version": "3.10"}
    dummy_processing = {
        "steps": ["filter", "segment"],
        "keys_by_name": {"filter": "gauss"},
    }

    # export_processing_log reads self.provenance directly — populate it.
    stack_with_times.provenance["environment"] = dummy_env
    stack_with_times.provenance["processing"] = dummy_processing

    log_file = tmp_path / "logs" / "processing_log.json"
    stack_with_times.export_processing_log(str(log_file))

    assert log_file.exists()
    with open(log_file, "r") as f:
        data = json.load(f)

    assert data["environment"] == dummy_env
    assert data["processing"] == dummy_processing


@pytest.fixture
def dummy_stack(tmp_path):
    """Create dummy stack for testing."""
    data = np.random.rand(3, 4, 4)
    meta = [{"timestamp": float(i)} for i in range(3)]
    return AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="height",
        file_path=tmp_path,
        frame_metadata=meta,
    )


def test_export_processing_log_creates_file_and_dir(tmp_path, dummy_stack):
    """Test that export_processng_log creates file and folder."""
    dummy_stack.provenance["processing"]["steps"].append({"step": "dummy"})
    dummy_stack.provenance["environment"] = {"python": "3.11"}

    # Create nested path
    log_path = tmp_path / "logs" / "proc.json"
    dummy_stack.export_processing_log(str(log_path))

    assert log_path.exists()
    with open(log_path) as f:
        content = json.load(f)
    assert "processing" in content
    assert "environment" in content


def test_frames_with_metadata_skips_none_frame(caplog):
    """Test that frames with None are skipped."""
    # Step 1: create a valid AFMImageStack
    data = np.stack([np.ones((2, 2)), np.ones((2, 2)), np.zeros((2, 2))])
    meta = [{"timestamp": 0.0}, {"timestamp": 1.0}, {"timestamp": 2.0}]
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=meta,
    )

    # Step 2: overwrite .data with object array containing real None
    obj_data = np.empty(3, dtype=object)
    obj_data[0] = np.ones((2, 2))
    obj_data[1] = None  # <-- this will trigger the warning
    obj_data[2] = np.zeros((2, 2))
    stack.data = obj_data  # bypass validation — OK for this test

    # Step 3: trigger the method
    caplog.set_level("WARNING", logger="playnano.afm_stack")
    results = list(stack.frames_with_metadata())

    # Step 4: assert warning was issued and frame 1 was skipped
    assert len(results) == 2
    assert results[0][0] == 0
    assert results[1][0] == 2
    assert "Frame 1 is None and skipped" in caplog.text


@pytest.mark.parametrize(
    "name",
    [
        "get_frame",
        "get_frames",
        "restore_raw",
        "time_for_frame",
        "channel_for_frame",
        "export_processing_log",
        "load_data",
    ],
)
def test_stack_methods_are_not_steps(name):
    """Methods of the stack are not processing steps."""
    stack = AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )
    with pytest.raises(ValueError, match="Unrecognized step"):
        stack._resolve_step(name)


def test_resolve_step_plugin(monkeypatch):
    """Test that plugin steps are resolved."""
    # Create dummy stack
    stack = AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )

    # Create mock entry point with .name and .load()
    mock_fn = lambda x: x  # noqa
    mock_ep = Mock()
    mock_ep.name = "mock_filter"
    mock_ep.load.return_value = mock_fn

    # Patch importlib.metadata.entry_points to return our mock
    mock_eps = Mock()
    mock_eps.__iter__ = lambda self: iter([mock_ep])
    monkeypatch.setattr(
        "playnano.afm_stack.metadata.entry_points",
        lambda group=None: [mock_ep] if group == "playnano.filters" else [],
    )

    # Call _resolve_step and assert behavior
    step_type, fn = stack._resolve_step("mock_filter")
    assert step_type == "plugin"
    assert fn is mock_fn
    mock_ep.load.assert_called_once()


def test_resolve_step_video_plugin(monkeypatch):
    """Test that video plugin steps are resolved."""
    # Create dummy stack
    stack = AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )

    # Create mock entry point with .name and .load()
    mock_fn = lambda x: x  # noqa
    mock_ep = Mock()
    mock_ep.name = "mock_video_filter"
    mock_ep.load.return_value = mock_fn

    # Patch importlib.metadata.entry_points to return our mock
    mock_eps = Mock()
    mock_eps.__iter__ = lambda self: iter([mock_ep])
    monkeypatch.setattr(
        "playnano.afm_stack.metadata.entry_points",
        lambda group=None: [mock_ep] if group == "playnano.video_processing" else [],
    )

    # Call _resolve_step and assert behavior
    step_type, fn = stack._resolve_step("mock_video_filter")
    assert step_type == "video_plugin"
    assert fn is mock_fn
    mock_ep.load.assert_called_once()


def test_resolve_step_video_filter(monkeypatch):
    """Test that video filter steps are resolved from VIDEO_FILTER_MAP."""
    # Create small dummy stack
    stack = AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )

    # Create a fake filter function
    def fake_filter(arr):
        """Fake a video filter that just returns the input array."""
        return arr

    # Patch VIDEO_FILTER_MAP to contain a test filter
    monkeypatch.setattr(
        "playnano.afm_stack.VIDEO_FILTER_MAP",
        {"fake_video_filter": fake_filter},
        raising=True,
    )

    step_type, fn = stack._resolve_step("fake_video_filter")

    assert step_type == "video_filter"
    assert fn is fake_filter


def test_resolve_step_stack_edit(monkeypatch):
    """Test that stack edit steps are resolved from STACK_EDIT_MAP."""
    # small dummy stack again
    stack = AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )

    # Fake stack edit function
    def fake_edit(arr, **kwargs):
        return arr

    # Patch STACK_EDIT_MAP
    monkeypatch.setattr(
        "playnano.afm_stack.STACK_EDIT_MAP",
        {"fake_edit": fake_edit},
        raising=True,
    )

    step_type, fn = stack._resolve_step("fake_edit")

    assert step_type == "stack_edit"
    assert fn is fake_edit


def test_unrecognized_step_error_lists_public_step_names():
    """The error lists step names, not private or dunder methods."""
    stack = AFMImageStack(
        data=np.zeros((1, 4, 4)),
        pixel_size_nm=1.0,
        channel="height_trace",
        file_path="x",
        frame_metadata=[{"timestamp": 0.0}],
    )
    with pytest.raises(ValueError) as excinfo:
        stack._resolve_step("not_a_step")
    message = str(excinfo.value)
    assert "remove_plane" in message and "mask_threshold" in message
    assert "drop_frames" in message and "clear" in message
    assert "__init__" not in message and "_execute" not in message


# --- Deprecations and NumPy numbers (#144) ---


def _plain_stack(n: int = 6) -> AFMImageStack:
    """Return an n-frame stack with timestamps 0, 1, 2, ... s."""
    return AFMImageStack(
        np.random.default_rng(0).normal(size=(n, 8, 8)),
        1.0,
        "height",
        "x.h5",
        frame_metadata=[{"timestamp": float(i)} for i in range(n)],
    )


@pytest.mark.parametrize(
    "value", [np.float32(2.0), np.float64(2.0), np.int64(2), np.uint8(2), 2, 2.0]
)
def test_pixel_size_accepts_numpy_numbers(value):
    """Any positive real number is accepted and stored as a Python float."""
    stack = AFMImageStack(np.zeros((1, 4, 4)), value, "h", "x")
    assert stack.pixel_size_nm == 2.0
    assert isinstance(stack.pixel_size_nm, float)
    assert not isinstance(stack.pixel_size_nm, np.generic)


@pytest.mark.parametrize(
    "value", [0, -1.0, np.float32(0.0), float("nan"), np.inf, True, np.bool_(True), "2"]
)
def test_pixel_size_rejects_non_positive_and_non_numbers(value):
    """Zero, negative, NaN, infinite, bool and non-numbers are rejected."""
    with pytest.raises(ValueError, match="positive number"):
        AFMImageStack(np.zeros((1, 4, 4)), value, "h", "x")


@pytest.mark.parametrize("idx", [np.int64(1), np.int32(1), np.uint16(1), 1])
def test_getitem_accepts_numpy_integers(idx):
    """stack[i] works for NumPy integers, as from np.arange or np.where."""
    stack = _plain_stack(3)
    np.testing.assert_array_equal(stack[idx], stack.data[1])


def test_numpy_numbers_in_frame_metadata_are_stored_as_python_numbers():
    """Timestamps in NumPy types are kept, and all metadata can be saved as JSON."""
    metadata = [
        {"timestamp": np.float32(0.5), "frame_pixel_size_nm": np.float32(2.0)},
        {"timestamp": np.int64(1), "start_epoch_ms": np.int64(1234)},
    ]
    stack = AFMImageStack(np.zeros((2, 4, 4)), 2.0, "h", "x", metadata)
    assert stack.get_frame_times() == [0.5, 1.0]
    for md in stack.frame_metadata:
        assert not any(isinstance(v, np.generic) for v in md.values())
    json.dumps(stack.frame_metadata)  # would fail on np.float32 or np.int64


@pytest.mark.parametrize(
    "indices", [np.array([0, 1]), np.array([4]), [np.int64(0), np.int64(1)]]
)
def test_pipeline_drop_frames_accepts_numpy_indices(indices):
    """A NumPy index array in drop_frames drops the frames and their metadata."""
    from playnano.processing.pipeline import ProcessingPipeline

    stack = _plain_stack(6)
    expected = [t for i, t in enumerate(range(6)) if i not in set(map(int, indices))]
    ProcessingPipeline(stack).add_filter("drop_frames", indices_to_drop=indices).run()
    assert stack.data.shape[0] == len(expected)
    assert stack.get_frame_times() == [float(t) for t in expected]


def test_numpy_drop_indices_can_be_saved_in_bundles(tmp_path):
    """Provenance holding a NumPy index array still saves to every bundle format."""
    from playnano.io.data_loaders import load_h5_bundle, load_npz_bundle
    from playnano.io.export_data import (
        save_h5_bundle,
        save_npz_bundle,
        save_ome_tiff_stack,
    )
    from playnano.processing.pipeline import ProcessingPipeline

    stack = _plain_stack(6)
    drop = np.where(np.arange(6) % 2 == 0)[0]  # frames 0, 2, 4
    ProcessingPipeline(stack).add_filter("drop_frames", indices_to_drop=drop).run()

    save_h5_bundle(tmp_path / "s", stack)
    save_npz_bundle(tmp_path / "s", stack)
    save_ome_tiff_stack(tmp_path / "s.ome.tif", stack)
    assert load_h5_bundle(tmp_path / "s.h5").get_frame_times() == [1.0, 3.0, 5.0]
    assert load_npz_bundle(tmp_path / "s.npz").get_frame_times() == [1.0, 3.0, 5.0]


def test_function_attached_to_stack_is_not_a_step():
    """A function attached with setattr is not found; pass it with fn= (#153)."""
    from playnano.processing.pipeline import ProcessingPipeline

    stack = _plain_stack(2)

    def add_ten(frame):
        return frame + 10.0

    stack.add_ten = add_ten
    with pytest.raises(ValueError, match="Unrecognized step 'add_ten'"):
        ProcessingPipeline(stack).add_filter("add_ten")

    before = stack.data.copy()
    ProcessingPipeline(stack).add_filter("add_ten", fn=add_ten).run()
    np.testing.assert_allclose(stack.data, before + 10.0)


# --- Failed steps stop the run ---


def test_video_step_failure_raises_with_cause():
    """A failing video function raises ProcessingError naming it; the cause is kept."""
    arr = np.ones((5, 10, 10))

    def video_fn(arr, **kwargs):
        raise ValueError("fail")

    with pytest.raises(ProcessingError, match="'video_fn' failed: fail") as exc:
        DummyStack()._execute_video_processing_step(video_fn, arr)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("masked", [False, True])
def test_filter_failure_names_the_frame(masked, arr_and_mask):
    """A filter (or its masked version) failing on frame 1 raises, naming frame 1."""
    arr, mask = arr_and_mask

    def fails_on_second_frame(frame, *args, **kwargs):
        if fails_on_second_frame.calls == 1:
            raise RuntimeError("oops")
        fails_on_second_frame.calls += 1
        return frame

    fails_on_second_frame.calls = 0
    label = "Masked filter 'dummy'" if masked else "Filter 'dummy'"
    with patch("playnano.afm_stack.MASK_FILTERS_MAP", {"dummy": fails_on_second_frame}):
        with pytest.raises(ProcessingError, match=f"{label} failed on frame 1: oops"):
            DummyStack()._execute_filter_step(
                fails_on_second_frame, arr, mask if masked else None, "dummy"
            )


def test_type_error_inside_filter_is_not_retried(arr_and_mask):
    """A TypeError raised inside a filter stops the run; the filter is called once."""
    arr, _ = arr_and_mask
    fn = Mock(side_effect=TypeError("bad"))
    with pytest.raises(ProcessingError, match="bad"):
        DummyStack()._execute_filter_step(fn, arr, None, "noop", bad=True)
    fn.assert_called_once()


@pytest.mark.parametrize(
    "returned, message",
    [
        (None, "returned None for frame 0"),
        (np.zeros((2, 2)), r"shape \(2, 2\) for frame 0.*cannot change the frame size"),
        (5.0, r"shape \(\) for frame 0"),  # used to fill the whole frame with 5.0
        (np.full((3, 3), "a"), "of <U1 for frame 0.*of numbers"),
    ],
)
def test_filter_must_return_numbers_of_frame_shape(returned, message, arr_and_mask):
    """None, a wrong shape, a single number or text from a filter raises."""
    arr, _ = arr_and_mask
    with pytest.raises(ProcessingError, match=message):
        DummyStack()._execute_filter_step(
            lambda frame, **k: returned, arr, None, "bad_output"
        )


def test_filter_output_convertible_to_array_is_accepted(arr_and_mask):
    """A nested list of the frame's shape is converted with numpy.asarray."""
    arr, _ = arr_and_mask
    out = DummyStack()._execute_filter_step(
        lambda frame, **k: [[2.0] * 3] * 3, arr, None, "list_output"
    )
    np.testing.assert_array_equal(out, np.full(arr.shape, 2.0))


def test_mask_failure_raises_naming_the_frame():
    """A failing mask function raises ProcessingError naming it and the frame."""
    arr = np.ones((2, 3, 3))

    def faulty_mask_fn(frame, **kwargs):
        raise ValueError("Direct failure")

    with pytest.raises(
        ProcessingError, match="Mask 'faulty_mask_fn' failed on frame 0: Direct failure"
    ):
        DummyStack()._execute_mask_step(faulty_mask_fn, arr)


def test_mask_returning_none_raises():
    """A mask function returning None raises instead of giving an empty mask."""
    arr = np.ones((2, 3, 3))
    with pytest.raises(ProcessingError, match="returned None for frame 0"):
        DummyStack()._execute_mask_step(lambda frame, **k: None, arr)


def test_mask_must_be_boolean():
    """A mask of numbers raises, rather than treating every non-zero as True."""
    arr = np.ones((2, 3, 3))
    with pytest.raises(ProcessingError, match="boolean array.*of booleans"):
        DummyStack()._execute_mask_step(lambda frame, **k: frame * 0.5, arr)
